#include "strata/artifact/exl3_resident.hpp"
#include "strata/core/exl3_band8_permute.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
// ---- Windows: the few POSIX calls this file makes (this file only) ----
namespace {
constexpr int PROT_NONE = 0, PROT_READ = 1, PROT_WRITE = 2, MAP_PRIVATE = 0, MAP_ANONYMOUS = 0, MADV_DONTNEED = 0;
void* const MAP_FAILED = reinterpret_cast<void*>(static_cast<intptr_t>(-1));
// An anonymous mapping: committed memory, 2 MiB aligned inside a block with 2 MiB of padding.  The padding stays
// (VirtualFree releases whole regions only), so the caller's trimming and its final munmap are no-ops here.
inline void* mmap(void*, size_t n, int, int, int, long long) {
    constexpr size_t kAlign = (size_t) 2 << 20;
    void* raw = VirtualAlloc(nullptr, n + kAlign, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (raw == nullptr) return MAP_FAILED;
    return reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(raw) + kAlign - 1) & ~uintptr_t(kAlign - 1));
}
inline int munmap(void*, size_t) { return 0; }
inline int mprotect(void* q, size_t n, int prot) {
    DWORD old = 0;
    return VirtualProtect(q, n, prot == PROT_NONE ? PAGE_NOACCESS : PAGE_READWRITE, &old) ? 0 : -1;
}
inline int madvise(void*, size_t, int) { return 0; }
inline int mlock(const void*, size_t) { return -1; }      // the GPU registration (options.lock) pins what must stay
inline int munlock(const void*, size_t) { return 0; }
inline int posix_memalign(void** out, size_t, size_t n) { *out = std::malloc(n); return *out != nullptr ? 0 : 12; }   // freed with std::free; the alignment was for O_DIRECT
typedef long long exl3_ssize_t;
inline exl3_ssize_t pread(int fd, void* buf, size_t n, long long off) {   // positional, no shared file position
    const HANDLE h = (HANDLE) _get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) return -1;
    size_t done = 0;
    while (done < n) {
        const DWORD want = (DWORD) (n - done < ((size_t) 1 << 30) ? n - done : ((size_t) 1 << 30));
        OVERLAPPED ov{};
        const unsigned long long at = (unsigned long long) off + done;
        ov.Offset = (DWORD) (at & 0xffffffffull);
        ov.OffsetHigh = (DWORD) (at >> 32);
        DWORD got = 0;
        if (!ReadFile(h, (char*) buf + done, want, &got, &ov)) {
            if (GetLastError() == ERROR_HANDLE_EOF) break;
            return done > 0 ? (exl3_ssize_t) done : -1;
        }
        if (got == 0) break;
        done += got;
    }
    return (exl3_ssize_t) done;
}
inline int exl3_open(const char* path, int flags) { return ::_open(path, flags | _O_BINARY | _O_RANDOM); }
inline int exl3_close(int fd) { return ::_close(fd); }
}  // namespace
#define ssize_t exl3_ssize_t
#define off_t long long
#define open exl3_open
#define close exl3_close
#ifndef O_RDONLY
#define O_RDONLY _O_RDONLY
#endif
#endif

namespace strata {
namespace {
size_t add(size_t a, size_t b) {
    if (a > SIZE_MAX - b) throw std::runtime_error("resident EXL3: size overflow");
    return a + b;
}
size_t round_page(size_t n) { return add(n, 4095) & ~size_t(4095); }
// The runtime repack's bounded per-projection budget, deliberately the offline store's
// default (Exl3Band8BuildOptions::max_projection_bytes): one native trellis plane plus
// its packed twin must fit beside the arena without a second expert-sized allocation.
constexpr size_t kRepackMaxProjectionBytes = 32ull << 20;
struct Plane { std::string path; size_t source = 0, bytes = 0, target = 0; };
struct Expert {
    std::array<Exl3Linear, 3> mats;
    std::array<Plane, 9> planes;
    size_t offset = 0, span = 0;
    enum State { GPU, Returning, RAM } state = GPU;
    bool locked = false;
    bool gpu_pinned = false;
    bool os_mlocked = false;
};
}

struct Exl3ResidentBacking::Impl {
    std::unique_ptr<Exl3Model> source;
    std::map<std::pair<int,int>, Expert> experts;
    std::map<std::string, std::pair<std::pair<int,int>, int>> names;
    Exl3TrellisLayout layout = Exl3TrellisLayout::Native;
    Exl3ResidentRepack repack = Exl3ResidentRepack::None;
    size_t swz2_planes = 0, swz2_experts = 0;   // planes / whole experts converted to Avx2Swz2
    uint8_t* base = nullptr;
    size_t bytes = 0;
    size_t mapped_bytes = 0;
    bool active = false;
    Options options;
    uint64_t reads = 0, read_bytes = 0, returned = 0, released = 0;
    uint64_t registered_bytes = 0;
    // R1 prototype (STRATA_EXL3_RESIDENT_DIRECT_DMA) eligibility state - the backing's OWN
    // answer for bytes it committed, never a pointer-shape guess by a caller:
    //   * `spans` are the GPU-registered ranges sorted by arena offset;
    //   * `gpu_registered` is the registrar's own declaration (a trusted-caller assertion,
    //     see Options) - only the production CUDA registrar sets it;
    //   * `immutable_all` says the arena is the FULL, fully-committed, never-mutated set:
    //     activated with no GPU-only expert and untouched since.  The peer-complement
    //     exchange mutates (prepare_return/release_to_gpu between drained windows), so it
    //     never qualifies; any mutation clears the flag and disarms eligibility for every
    //     LATER question.
    bool gpu_registered = false;
    bool immutable_all = false;
    std::vector<std::pair<uint64_t,uint64_t>> spans;   // (offset, bytes) of GPU-registered spans
    std::vector<std::pair<size_t,size_t>> bulk_locks;  // batched GPU-registered chunks when fast_coalesced_load is used
    std::vector<std::pair<size_t,size_t>> mlock_chunks; // best-effort mlock chunks when GPU userptr registration is capped

    void lock(Expert& e) {
        std::string error;
        if (registered_bytes <= options.max_gpu_register_bytes &&
            e.span <= options.max_gpu_register_bytes - registered_bytes) {
            if (!options.lock(base + e.offset, e.span, error))
                throw std::runtime_error("resident EXL3: cannot lock expert RAM: " + error);
            e.gpu_pinned = true;
            registered_bytes += e.span;
        } else {
            if (options.check_headroom && !options.check_headroom(0, error))
                throw std::runtime_error("resident EXL3: cannot commit expert RAM: " + error);
            if (mlock(base + e.offset, e.span) == 0) e.os_mlocked = true;
        }
        e.locked = true;
    }
    void drop(Expert& e) {
        if (!bulk_locks.empty() || !mlock_chunks.empty())
            throw std::runtime_error("resident EXL3: per-expert drop unsupported on bulk-locked full arena");
        immutable_all = false;   // an exchange mutation: direct DMA is disarmed from here on
        if (e.gpu_pinned) {
            options.unlock(base + e.offset, e.span);
            e.gpu_pinned = false;
            if (registered_bytes >= e.span) registered_bytes -= e.span;
        }
        if (e.os_mlocked) { (void)munlock(base + e.offset, e.span); e.os_mlocked = false; }
        e.locked = false;
        if (madvise(base + e.offset, e.span, MADV_DONTNEED) != 0)
            throw std::runtime_error("resident EXL3: cannot release anonymous expert pages");
        if (mprotect(base + e.offset,e.span,PROT_NONE) != 0)
            throw std::runtime_error("resident EXL3: cannot protect GPU-only expert pages");
        e.state = Expert::GPU;
    }
};

Exl3ResidentBacking::Exl3ResidentBacking() : impl_(new Impl) {}
Exl3ResidentBacking::~Exl3ResidentBacking() {
    auto& m = *impl_;
    if (m.base) {
        if (!m.bulk_locks.empty()) {
            for (const auto& [off, len] : m.bulk_locks) m.options.unlock(m.base + off, len);
        } else {
            for (auto& [key, e] : m.experts) if (e.gpu_pinned) m.options.unlock(m.base + e.offset, e.span);
        }
        for (const auto& [off, len] : m.mlock_chunks) (void)munlock(m.base + off, len);
        for (auto& [key, e] : m.experts) if (e.os_mlocked) (void)munlock(m.base + e.offset, e.span);
        munmap(m.base, m.mapped_bytes ? m.mapped_bytes : m.bytes);
    }
}

std::shared_ptr<Exl3ResidentBacking> Exl3ResidentBacking::create(
        const std::string& dir, const std::vector<Group>& groups,
        std::shared_ptr<const Exl3ExpertBacking> source,
        Exl3ResidentRepack repack) {
    if (groups.empty()) throw std::runtime_error("resident EXL3: empty expert list");
    if (repack != Exl3ResidentRepack::None) {
        // The runtime repack reads the NATIVE shards and produces the packed bytes in RAM;
        // a source backing would either duplicate a packed copy or mix two sources.
        if (source && source->layout() != Exl3TrellisLayout::Native)
            throw std::runtime_error("resident EXL3: runtime repack needs the native shards - "
                                     "a packed source backing is already canonical (pass no "
                                     "source, or repack None)");
    }
    auto result = std::shared_ptr<Exl3ResidentBacking>(new Exl3ResidentBacking);
    auto& m = *result->impl_;
    m.source = std::make_unique<Exl3Model>(dir, std::move(source));
    m.layout = m.source->expert_layout();
    if (repack != Exl3ResidentRepack::None && m.layout != Exl3TrellisLayout::Native)
        throw std::runtime_error("resident EXL3: runtime repack needs a native-layout source");
    m.repack = repack;
    for (const auto& g : groups) {
        const auto key = std::make_pair(g.layer, g.expert);
        if (g.layer < 0 || g.expert < 0 || m.experts.count(key))
            throw std::runtime_error("resident EXL3: duplicate/invalid expert key");
        Expert e;
        e.offset = m.bytes;
        size_t at = 0;
        for (int p = 0; p < 3; ++p) {
            e.mats[p] = m.source->linear(g.projections[p]);
            if (e.mats[p].layout != m.layout || !m.names.emplace(g.projections[p], std::make_pair(key,p)).second)
                throw std::runtime_error("resident EXL3: duplicate projection or mixed layout");
            if (repack == Exl3ResidentRepack::ToBand8) {
                // The SAME packability rules the offline store enforces per projection,
                // checked here (before any arena byte exists): mul1 codebook, one of the
                // four feasibility-verified rates, H128-aligned dims (Exl3Model::linear
                // already proved those), and a bounded trellis plane for the scratch.
                const Exl3Linear& L = e.mats[p];
                if (L.cb != 2)
                    throw std::runtime_error("resident EXL3: runtime repack is mul1-only - " +
                                             g.projections[p] + " lacks the mul1 marker");
                if (!exl3_band8_verified_rate(L.bits, L.frac))
                    throw std::runtime_error("resident EXL3: runtime repack rate K=" +
                                             std::to_string(L.bits + 0.5 * L.frac) +
                                             " is outside the verified set {2, 2.5, 3, 3.5, 4, 4.5, 5} (" +
                                             g.projections[p] + ")");
                const size_t trellis = (size_t)L.ki * (size_t)L.nj * (size_t)L.words() * 2;
                if (trellis > kRepackMaxProjectionBytes)
                    throw std::runtime_error("resident EXL3: runtime repack trellis plane " +
                                             std::to_string(trellis >> 20) + " MiB exceeds the "
                                             "bounded budget " +
                                             std::to_string(kRepackMaxProjectionBytes >> 20) +
                                             " MiB (" + g.projections[p] + ")");
                // Final tag from the start: the arena WILL hold permuted bytes. Between
                // create() and activate() linear()/locate() throw (below), so the tag can
                // never label bytes that were not converted yet.
                e.mats[p].layout = Exl3TrellisLayout::Band8;
            } else if (repack == Exl3ResidentRepack::ToAvx2Swz2) {
                // Avx2Swz2 is decided EXPERT-WISE below (all three projections or none: the
                // CPU tier refuses a mixed-layout expert).  Here only the hard refusals -
                // the planes must be readable as uint32 dwords and fit the bounded scratch.
                const Exl3Linear& L = e.mats[p];
                const size_t trellis = (size_t)L.ki * (size_t)L.nj * (size_t)L.words() * 2;
                if (trellis > kRepackMaxProjectionBytes)
                    throw std::runtime_error("resident EXL3: runtime repack trellis plane " +
                                             std::to_string(trellis >> 20) + " MiB exceeds the " +
                                             "bounded budget " +
                                             std::to_string(kRepackMaxProjectionBytes >> 20) +
                                             " MiB (" + g.projections[p] + ")");
            }
            const char* suffix[] = {".trellis", ".suh", ".svh"};
            const auto& l = e.mats[p];
            const size_t expected[] = {(size_t)l.ki * l.nj * l.words() * 2, (size_t)l.in() * 2, (size_t)l.out() * 2};
            for (int q = 0; q < 3; ++q) {
                auto& plane = e.planes[p*3+q];
                if (!m.source->locate(g.projections[p] + suffix[q], plane.path, plane.source, plane.bytes) ||
                        plane.bytes != expected[q] || plane.source > SIZE_MAX - plane.bytes)
                    throw std::runtime_error("resident EXL3: missing/invalid plane " + g.projections[p] + suffix[q]);
                plane.target = at;
                at = add(at, plane.bytes);
            }
        }
        if (repack == Exl3ResidentRepack::ToAvx2Swz2) {
            // EXPERT-WISE tolerance: every integer-rate mul1 projection with an even nj is
            // convertible; convert the trio only when ALL THREE are (Exl3CpuMoe::add_layer
            // refuses a mixed-layout expert).  A half rate (frac != 0, e.g. K4.5), another
            // codebook or an odd nj leaves the whole expert Native - `avx2_tiles` on the
            // CPU tier, a plain GPU copy - never an exception, never a half-converted expert.
            bool all = true;
            for (int p = 0; p < 3 && all; ++p) {
                const Exl3Linear& L = e.mats[p];
                all = L.cb == 2 && (L.nj % 2) == 0 && exl3_avx2_swz2_verified_rate(L.bits, L.frac);
            }
            if (all) {
                for (int p = 0; p < 3; ++p) e.mats[p].layout = Exl3TrellisLayout::Avx2Swz2;
                m.swz2_planes += 3;
                ++m.swz2_experts;
            }
        }
        e.span = round_page(at);
        m.bytes = add(m.bytes, e.span);
        m.experts.emplace(key, std::move(e));
    }
    if (repack == Exl3ResidentRepack::ToBand8) m.layout = Exl3TrellisLayout::Band8;
    if (repack == Exl3ResidentRepack::ToAvx2Swz2 && m.swz2_experts != 0)
        m.layout = Exl3TrellisLayout::Avx2Swz2;   // the mode probe; each plane carries its own tag
    return result;
}

Exl3TrellisLayout Exl3ResidentBacking::layout() const noexcept { return impl_->layout; }
size_t Exl3ResidentBacking::avx2_swz2_planes() const noexcept { return impl_->swz2_planes; }
size_t Exl3ResidentBacking::avx2_swz2_experts() const noexcept { return impl_->swz2_experts; }
bool Exl3ResidentBacking::active() const noexcept { return impl_->active; }
bool Exl3ResidentBacking::memory_only() const noexcept { return active(); }
bool Exl3ResidentBacking::covers_tensor(const std::string& name) const {
    for (const char* suffix : {".trellis", ".suh", ".svh"}) {
        const size_t n = std::strlen(suffix);
        if (name.size() >= n && name.compare(name.size()-n,n,suffix) == 0)
            return impl_->names.count(name.substr(0,name.size()-n)) != 0;
    }
    return false;
}
bool Exl3ResidentBacking::linear(const std::string& name, Exl3Linear& out) const {
    const auto& m = *impl_;
    auto it = m.names.find(name);
    if (it == m.names.end()) return false;
    if (!m.active) {
        if (m.repack != Exl3ResidentRepack::None)
            throw std::runtime_error("resident EXL3: runtime repack not converted yet - the "
                                     "backing serves Band8 bytes only after activate() (native "
                                     "pointers must never travel under a Band8 mode probe)");
        if (!m.source) throw std::runtime_error("resident EXL3: source retired; activation incomplete");
        out = m.source->linear(name); return true;
    }
    const auto& e = m.experts.at(it->second.first);
    const int p = it->second.second;
    out = e.mats[p];
    out.trellis = (const uint16_t*)(m.base + e.offset + e.planes[p*3].target);
    out.suh = (const uint16_t*)(m.base + e.offset + e.planes[p*3+1].target);
    out.svh = (const uint16_t*)(m.base + e.offset + e.planes[p*3+2].target);
    return true;
}
bool Exl3ResidentBacking::locate(const std::string& name, std::string& path, size_t& off, size_t& bytes) const {
    if (impl_->active || !covers_tensor(name)) return false;
    if (impl_->repack != Exl3ResidentRepack::None)
        throw std::runtime_error("resident EXL3: runtime repack has no file tier - the packed "
                                 "bytes exist only in RAM after activate() (a pre-activation "
                                 "locate would leak unconverted native ranges)");
    if (!impl_->source) throw std::runtime_error("resident EXL3: source retired; activation incomplete");
    return impl_->source->locate(name,path,off,bytes);
}
uint64_t Exl3ResidentBacking::required_bytes(const std::vector<std::pair<int,int>>& gpu) const {
    std::set<std::pair<int,int>> skip;
    for (auto key : gpu) if (!impl_->experts.count(key) || !skip.insert(key).second)
        throw std::runtime_error("resident EXL3: unknown/duplicate GPU-only expert");
    uint64_t n = 0;
    for (const auto& [key,e] : impl_->experts) if (!skip.count(key)) n += e.span;
    return n;
}

void Exl3ResidentBacking::activate(const std::vector<std::pair<int,int>>& gpu, Options options) {
    auto& m = *impl_;
    if (m.base || m.active || !options.lock || !options.unlock)
        throw std::runtime_error("resident EXL3: activation needs fresh backing and lock/unlock callbacks");
    if (m.repack != Exl3ResidentRepack::None && !gpu.empty())
        throw std::runtime_error("resident EXL3: runtime in-memory repack supports the FULL arena "
                                 "only - a peer-complement activation would stage unconverted "
                                 "native bytes before conversion (refused, not guessed)");
    const uint64_t need = required_bytes(gpu);
    // Reserve one maximum-batch worth of return targets (256 MiB) beside the live
    // complement, so a copy-back cannot overcommit before incoming RAM is freed.
    if (need > options.available_bytes || options.headroom_bytes > options.available_bytes - need ||
            (256ull << 20) > options.available_bytes - need - options.headroom_bytes)
        throw std::runtime_error("resident EXL3: insufficient available RAM for resident weights + headroom + exchange");
    m.options = std::move(options);
    constexpr size_t kHugeAlign = 2u << 20;
    size_t map_len = m.bytes;
    void* base = MAP_FAILED;
    if (m.bytes > 0 && m.bytes <= SIZE_MAX - (kHugeAlign + 4096)) {
        const size_t aligned_len = round_page(m.bytes);
        const size_t padded = aligned_len + kHugeAlign;
        void* raw = mmap(nullptr, padded, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            const uintptr_t s = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t a = (s + kHugeAlign - 1) & ~uintptr_t(kHugeAlign - 1);
            if (a > s) (void) munmap(raw, a - s);
            const uintptr_t e = a + aligned_len, re = s + padded;
            if (re > e) (void) munmap(reinterpret_cast<void*>(e), re - e);
            base = reinterpret_cast<void*>(a);
            map_len = aligned_len;
        }
    }
    if (base == MAP_FAILED) {
        base = mmap(nullptr,m.bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        map_len = m.bytes;
    }
    if (base == MAP_FAILED) throw std::runtime_error("resident EXL3: anonymous reservation failed");
    m.base = (uint8_t*)base;
    m.mapped_bytes = map_len;
    std::set<std::pair<int,int>> skip(gpu.begin(),gpu.end());
    // Read via bounded, aligned O_DIRECT requests: no second 60–80 GiB file-cache
    // population beside pinned RAM. Never evict another process's file pages.
    size_t max_span = 0;
    for (const auto& [key,e] : m.experts) max_span = std::max(max_span,e.span);
    if (max_span > (256u << 20)) throw std::runtime_error("resident EXL3: expert exceeds 256 MiB load bound");
    const bool repack = m.repack != Exl3ResidentRepack::None;

    // Fast parallel pipelined loader for full-arena production startups (both Native and in-RAM ToBand8):
    // - Retires the source mmap first,
    // - Registers ~512-expert (~1 GiB) contiguous chunks on the main thread (48 calls instead of 24,576),
    // - Overlaps `load_threads` worker threads performing 1 coalesced pread + L2 Band-8 permutation per expert.
    if (m.options.fast_coalesced_load && m.options.load_threads > 1 && gpu.empty()) {
        m.source.reset();
        std::vector<Expert*> exp_list;
        exp_list.reserve(m.experts.size());
        std::map<std::string, int> path_to_id;
        std::vector<std::string> shard_paths;
        for (auto& [key, e] : m.experts) {
            exp_list.push_back(&e);
            for (const auto& p : e.planes) {
                if (path_to_id.emplace(p.path, static_cast<int>(shard_paths.size())).second)
                    shard_paths.push_back(p.path);
            }
        }
        struct MultiFiles {
            std::vector<int> fds;
            ~MultiFiles() { for (int f : fds) if (f >= 0) close(f); }
        } mfiles;
        mfiles.fds.resize(shard_paths.size(), -1);
        for (size_t fi = 0; fi < shard_paths.size(); ++fi) {
            int flags = O_RDONLY;
#if defined(O_DIRECT)
            if (m.options.direct_io) flags |= O_DIRECT;
#endif
            int fd = open(shard_paths[fi].c_str(), flags);
#if defined(O_DIRECT)
            if (fd < 0 && errno == EINVAL && (flags & O_DIRECT))
                fd = open(shard_paths[fi].c_str(), O_RDONLY);
#endif
            if (fd < 0)
                throw std::runtime_error("resident EXL3: load open " + shard_paths[fi] + ": " + std::strerror(errno));
            mfiles.fds[fi] = fd;
        }
        std::vector<std::array<int, 9>> plane_fds(exp_list.size());
        for (size_t i = 0; i < exp_list.size(); ++i) {
            for (int k = 0; k < 9; ++k)
                plane_fds[i][size_t(k)] = mfiles.fds[size_t(path_to_id.at(exp_list[i]->planes[size_t(k)].path))];
        }

        const size_t total_exp = exp_list.size();
        const int n_workers = std::min<int>(m.options.load_threads, static_cast<int>(std::max<size_t>(1, total_exp)));
        const size_t scratch_bytes = add(max_span, 8192);
        std::vector<std::unique_ptr<void, decltype(&std::free)>> scratches;
        scratches.reserve(size_t(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            void* buf = nullptr;
            if (posix_memalign(&buf, 4096, scratch_bytes) != 0) throw std::bad_alloc();
            scratches.emplace_back(buf, &std::free);
        }

        constexpr size_t kChunkExperts = 512;
        const size_t n_chunks = (total_exp + kChunkExperts - 1) / kChunkExperts;
        std::mutex cv_mu;
        std::condition_variable cv;
        std::condition_variable done_cv;
        std::vector<size_t> chunk_done(n_chunks, 0);
        std::atomic<size_t> allowed_end{std::min(total_exp, 2 * kChunkExperts)};
        std::atomic<size_t> next_idx{0};
        std::atomic<size_t> completed{0};
        std::atomic<bool> stop_flag{false};
        std::atomic<uint64_t> tot_reads{0}, tot_read_bytes{0};
        std::vector<std::exception_ptr> worker_err(static_cast<size_t>(n_workers));

        auto worker_fn = [&](int wid) {
            uint8_t* raw_buf = static_cast<uint8_t*>(scratches[size_t(wid)].get());
            uint64_t local_reads = 0, local_bytes = 0;
            auto pread_aligned = [&](int fd, const std::string& path, size_t offset, size_t n) -> const uint8_t* {
                const size_t start = offset & ~size_t(4095), prefix = offset - start;
                const size_t want = round_page(add(prefix, n));
                if (want > scratch_bytes)
                    throw std::runtime_error("resident EXL3: coalesced expert read exceeds scratch");
                ssize_t got;
                do { got = pread(fd, raw_buf, want, static_cast<off_t>(start)); } while (got < 0 && errno == EINTR);
                if (got < 0 || static_cast<size_t>(got) < prefix + n)
                    throw std::runtime_error("resident EXL3: short/error load " + path + ": " + std::strerror(errno));
                ++local_reads;
                local_bytes += static_cast<uint64_t>(got);
                return raw_buf + prefix;
            };
            try {
                for (;;) {
                    if (stop_flag.load(std::memory_order_relaxed)) break;
                    const size_t cur = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (cur >= total_exp) break;
                    while (cur >= allowed_end.load(std::memory_order_acquire)) {
                        if (stop_flag.load(std::memory_order_relaxed)) return;
                        std::unique_lock<std::mutex> lk(cv_mu);
                        cv.wait(lk, [&] {
                            return stop_flag.load(std::memory_order_relaxed) ||
                                   cur < allowed_end.load(std::memory_order_acquire);
                        });
                    }
                    Expert& e = *exp_list[cur];
                    const auto& fds_e = plane_fds[cur];
                    size_t lo = SIZE_MAX, hi = 0;
                    bool same_fd = true;
                    for (int k = 0; k < 9; ++k) {
                        same_fd &= (fds_e[size_t(k)] == fds_e[0]);
                        lo = std::min(lo, e.planes[size_t(k)].source);
                        hi = std::max(hi, e.planes[size_t(k)].source + e.planes[size_t(k)].bytes);
                    }
                    const bool coalesce = same_fd && (hi >= lo) && (hi - lo <= e.span);
                    const uint8_t* span_src = coalesce
                        ? pread_aligned(fds_e[0], e.planes[0].path, lo, hi - lo)
                        : nullptr;
                    for (int p = 0; p < 3; ++p) {
                        for (int q = 0; q < 3; ++q) {
                            const Plane& pl = e.planes[p * 3 + q];
                            const uint8_t* src = coalesce
                                ? (span_src + (pl.source - lo))
                                : pread_aligned(fds_e[size_t(p * 3 + q)], pl.path, pl.source, pl.bytes);
                            uint8_t* dst = m.base + e.offset + pl.target;
                            if (repack && q == 0 && e.mats[p].layout == Exl3TrellisLayout::Band8) {
                                exl3_band8_permute(reinterpret_cast<const uint16_t*>(src),
                                                   reinterpret_cast<uint16_t*>(dst),
                                                   static_cast<uint32_t>(e.mats[p].ki),
                                                   static_cast<uint32_t>(e.mats[p].nj),
                                                   static_cast<size_t>(e.mats[p].words()));
                            } else if (repack && q == 0 &&
                                       e.mats[p].layout == Exl3TrellisLayout::Avx2Swz2) {
                                // integer-rate plane -> Avx2Swz2 for the CPU tier; the scales
                                // (q != 0) stay verbatim copies either way
                                exl3_avx2_swz2_permute(reinterpret_cast<const uint16_t*>(src),
                                                       reinterpret_cast<uint16_t*>(dst),
                                                       static_cast<uint32_t>(e.mats[p].ki),
                                                       static_cast<uint32_t>(e.mats[p].nj),
                                                       e.mats[p].bits);
                            } else {
                                std::memcpy(dst, src, pl.bytes);
                            }
                        }
                    }
                    e.state = Expert::RAM;
                    e.locked = true;
                    {
                        const size_t cid = cur / kChunkExperts;
                        const size_t c_end = std::min(total_exp, (cid + 1) * kChunkExperts);
                        const size_t c_len = c_end - cid * kChunkExperts;
                        std::lock_guard<std::mutex> lk(cv_mu);
                        if (++chunk_done[cid] == c_len) done_cv.notify_one();
                    }
                    const size_t done_now = completed.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (m.options.progress && (done_now % 2048 == 0 || done_now == total_exp))
                        m.options.progress(done_now, total_exp);
                }
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(cv_mu);
                    worker_err[size_t(wid)] = std::current_exception();
                    stop_flag.store(true, std::memory_order_release);
                }
                cv.notify_all();
                done_cv.notify_all();
            }
            tot_reads.fetch_add(local_reads, std::memory_order_relaxed);
            tot_read_bytes.fetch_add(local_bytes, std::memory_order_relaxed);
        };

        std::vector<std::thread> pool;
        pool.reserve(size_t(n_workers));
        for (int w = 0; w < n_workers; ++w) pool.emplace_back(worker_fn, w);

        std::exception_ptr reg_err;
        for (size_t c = 0; c < n_chunks; ++c) {
            const size_t b0 = c * kChunkExperts;
            const size_t b1 = std::min(total_exp, b0 + kChunkExperts);
            const size_t c_len = b1 - b0;
            {
                std::unique_lock<std::mutex> lk(cv_mu);
                done_cv.wait(lk, [&] {
                    return stop_flag.load(std::memory_order_relaxed) || chunk_done[c] == c_len;
                });
            }
            if (stop_flag.load(std::memory_order_relaxed)) break;
            const size_t chunk_off = exp_list[b0]->offset;
            size_t chunk_bytes = 0;
            for (size_t i = b0; i < b1; ++i) chunk_bytes = add(chunk_bytes, exp_list[i]->span);
            std::string lerr;
            // All physical pages in [chunk_off, chunk_off + chunk_bytes) are now populated with
            // immutable expert bytes: MemAvailable reflects real committed RAM and GPU userptr
            // registration binds the final pages instead of unpopulated zero-page PTEs.
            if (m.registered_bytes <= m.options.max_gpu_register_bytes &&
                chunk_bytes <= m.options.max_gpu_register_bytes - m.registered_bytes) {
                if (!m.options.lock(m.base + chunk_off, chunk_bytes, lerr)) {
                    reg_err = std::make_exception_ptr(
                        std::runtime_error("resident EXL3: cannot lock expert RAM: " + lerr));
                    stop_flag.store(true, std::memory_order_release);
                    cv.notify_all();
                    break;
                }
                m.bulk_locks.emplace_back(chunk_off, chunk_bytes);
                m.registered_bytes += chunk_bytes;
                for (size_t i = b0; i < b1; ++i) exp_list[i]->gpu_pinned = true;
            } else {
                if (m.options.check_headroom && !m.options.check_headroom(0, lerr)) {
                    reg_err = std::make_exception_ptr(
                        std::runtime_error("resident EXL3: cannot commit expert RAM: " + lerr));
                    stop_flag.store(true, std::memory_order_release);
                    cv.notify_all();
                    break;
                }
                if (mlock(m.base + chunk_off, chunk_bytes) == 0)
                    m.mlock_chunks.emplace_back(chunk_off, chunk_bytes);
            }
            const size_t next_allow = std::min(total_exp, (c + 3) * kChunkExperts);
            {
                std::lock_guard<std::mutex> lk(cv_mu);
                if (next_allow > allowed_end.load(std::memory_order_relaxed))
                    allowed_end.store(next_allow, std::memory_order_release);
            }
            cv.notify_all();
        }
        {
            std::lock_guard<std::mutex> lk(cv_mu);
            allowed_end.store(total_exp, std::memory_order_release);
        }
        cv.notify_all();
        for (auto& th : pool) th.join();

        if (reg_err) std::rethrow_exception(reg_err);
        for (auto& we : worker_err) if (we) std::rethrow_exception(we);

        m.reads = tot_reads.load(std::memory_order_relaxed);
        m.read_bytes = tot_read_bytes.load(std::memory_order_relaxed);
        m.active = true;
        for (const auto& [off, len] : m.bulk_locks)
            m.spans.emplace_back(static_cast<uint64_t>(off), static_cast<uint64_t>(len));
        std::sort(m.spans.begin(), m.spans.end());
        m.gpu_registered = m.options.gpu_registered && !m.spans.empty();
        m.immutable_all = true;
        return;
    }

    void* raw = nullptr;
    if (posix_memalign(&raw,4096,add(max_span,8192)) != 0) throw std::bad_alloc();
    std::unique_ptr<void,decltype(&std::free)> scratch(raw,&std::free);
    // Initial GPU fills are drained before activation. All source ranges and
    // matrix metadata were captured in create(); direct loading needs no mapped
    // pointers. Retire the mmap BEFORE committing the new arena, not afterward:
    // a GPU runtime can retain pins on pageable source pages until unmapping.
    // Keeping those pages alongside the full RAM pool can defeat MemAvailable's
    // reclaimable-file estimate. No fallback is permitted after this point.
    m.source.reset();
    struct Files { std::map<std::string,int> fd; ~Files() { for (auto [p,f] : fd) close(f); } } files;
    auto read = [&](const std::string& path, size_t offset, size_t n) {
        auto it = files.fd.find(path);
        if (it == files.fd.end()) {
            int flags = O_RDONLY;
#if defined(O_DIRECT)
            if (m.options.direct_io) flags |= O_DIRECT;
#elif !defined(_WIN32)
            if (m.options.direct_io) throw std::runtime_error("resident EXL3: direct loading unsupported");
#endif
            const int fd = open(path.c_str(),flags);
            if (fd < 0) throw std::runtime_error("resident EXL3: load open " + path + ": " + std::strerror(errno));
            it = files.fd.emplace(path,fd).first;
        }
        const size_t start = offset & ~size_t(4095), prefix = offset-start;
        const size_t want = round_page(add(prefix,n));
        ssize_t got;
        do { got = pread(it->second,raw,want,(off_t)start); } while (got < 0 && errno == EINTR);
        if (got < 0 || (size_t)got < prefix+n)
            throw std::runtime_error("resident EXL3: short/error load " + path + ": " + std::strerror(errno));
        ++m.reads; m.read_bytes += got;
        return (const uint8_t*)raw + prefix;
    };
    size_t done = 0;
    for (auto& [key,e] : m.experts) {
        if (!skip.count(key)) {
            if (!repack) {
                size_t lo = SIZE_MAX, hi = 0;
                bool one_file = true;
                for (const auto& p : e.planes) {
                    one_file &= p.path == e.planes[0].path;
                    lo = std::min(lo,p.source); hi = std::max(hi,p.source+p.bytes);
                }
                if (one_file && hi-lo <= e.span) {
                    const auto* src = read(e.planes[0].path,lo,hi-lo);
                    for (const auto& p : e.planes) std::memcpy(m.base+e.offset+p.target,src+p.source-lo,p.bytes);
                } else for (const auto& p : e.planes)
                    std::memcpy(m.base+e.offset+p.target,read(p.path,p.source,p.bytes),p.bytes);
            } else {
                // Runtime repack: bounded native read + the ONE shared Band8 permutation
                // straight into the final registered RAM (one projection's trellis is in
                // the scratch at a time - no second expert-sized allocation); the scale
                // planes are verbatim copies. No file anywhere is written.
                for (int p = 0; p < 3; ++p)
                    for (int q = 0; q < 3; ++q) {
                        const Plane& pl = e.planes[p*3+q];
                        const uint8_t* src = read(pl.path,pl.source,pl.bytes);
                        uint8_t* dst = m.base+e.offset+pl.target;
                        if (q == 0 && e.mats[p].layout == Exl3TrellisLayout::Band8)
                            exl3_band8_permute((const uint16_t*)src,(uint16_t*)dst,
                                (uint32_t)e.mats[p].ki,(uint32_t)e.mats[p].nj,
                                (size_t)e.mats[p].words());
                        else if (q == 0 && e.mats[p].layout == Exl3TrellisLayout::Avx2Swz2)
                            exl3_avx2_swz2_permute((const uint16_t*)src,(uint16_t*)dst,
                                (uint32_t)e.mats[p].ki,(uint32_t)e.mats[p].nj,e.mats[p].bits);
                        else
                            std::memcpy(dst,src,pl.bytes);
                    }
            }
            m.lock(e); // commit/pin bounded expert after its physical RAM pages are populated
            e.state = Expert::RAM;
        } else if (mprotect(m.base+e.offset,e.span,PROT_NONE) != 0) {
            throw std::runtime_error("resident EXL3: cannot protect initial GPU-only expert pages");
        }
        if (m.options.progress && (++done % 256 == 0 || done == m.experts.size()))
            m.options.progress(done,m.experts.size());
    }
    m.active = true;
    // R1 eligibility: publish the GPU-registered spans (sorted by offset) and arm the answer
    // only for the FULL, fully-committed arena whose registrar really GPU-registered them.
    // A peer-complement activation keeps gpu_only non-empty and never arms it; a later exchange
    // mutation clears `immutable_all` in drop().
    for (const auto& [key,e] : m.experts)
        if (e.gpu_pinned) m.spans.emplace_back((uint64_t) e.offset,(uint64_t) e.span);
    std::sort(m.spans.begin(), m.spans.end());
    m.gpu_registered = m.options.gpu_registered && !m.spans.empty();
    m.immutable_all = gpu.empty();
}
bool Exl3ResidentBacking::direct_dma_pinned(const void* ptr, size_t bytes) const noexcept {
    const auto& m = *impl_;
    if (!m.active || !m.immutable_all || !m.gpu_registered || ptr == nullptr || bytes == 0)
        return false;
    // INTEGER range validation only: the API accepts FOREIGN pointers (callers probe, tests
    // pass stack/heap/other-mapping addresses), and comparing or subtracting unrelated
    // POINTERS is unspecified/undefined - so both sides go through uintptr_t first.  Every
    // arithmetic step is bounded below by the arena's own size, so nothing wraps.
    const uintptr_t base = (uintptr_t) m.base;
    const uintptr_t p = (uintptr_t) ptr;
    if (p < base) return false;                       // below the arena
    const uint64_t off = (uint64_t) (p - base);
    if (off >= m.bytes || bytes > (size_t) (m.bytes - off)) return false;   // the whole range is arena bytes
    // One DMA reads from ONE registration: the span containing the start must also contain
    // the end, so a range straddling two experts' committed spans is refused even though
    // every byte of it is pinned (a caller's nine planes never straddle - this guards the
    // contract, not an expected shape).  off + bytes <= m.bytes bounds the addition.
    const auto it = std::upper_bound(m.spans.begin(), m.spans.end(), off,
        [](uint64_t value, const std::pair<uint64_t,uint64_t>& s) { return value < s.first; });
    if (it == m.spans.begin()) return false;
    const auto& span = *(it - 1);
    return off + (uint64_t) bytes <= span.first + span.second;
}
bool Exl3ResidentBacking::resident(int l,int e) const {
    return impl_->experts.at({l,e}).state == Expert::RAM;
}
bool Exl3ResidentBacking::has_gpu_only() const {
    for (const auto& [key,e] : impl_->experts) if (e.state != Expert::RAM) return true;
    return false;
}
bool Exl3ResidentBacking::prepare_return(int l,int e) {
    auto& m = *impl_; auto& x = m.experts.at({l,e});
    if (!m.active) throw std::runtime_error("resident EXL3: return before activation");
    if (x.state == Expert::RAM) return false;
    if (x.state != Expert::GPU) throw std::runtime_error("resident EXL3: return already pending");
    if (mprotect(m.base+x.offset,x.span,PROT_READ|PROT_WRITE) != 0)
        throw std::runtime_error("resident EXL3: cannot open expert return target");
    try { m.lock(x); }
    catch (...) {
        (void)mprotect(m.base+x.offset,x.span,PROT_NONE);
        throw;
    }
    x.state = Expert::Returning;
    return true;
}
void Exl3ResidentBacking::finish_return(int l,int e) {
    auto& x = impl_->experts.at({l,e});
    if (x.state != Expert::Returning) throw std::runtime_error("resident EXL3: no pending return");
    x.state = Expert::RAM; ++impl_->returned;
}
void Exl3ResidentBacking::cancel_return(int l,int e) {
    auto& x = impl_->experts.at({l,e});
    if (x.state == Expert::Returning) impl_->drop(x);
}
void Exl3ResidentBacking::release_to_gpu(int l,int e) {
    auto& x = impl_->experts.at({l,e});
    if (!impl_->active || x.state != Expert::RAM) throw std::runtime_error("resident EXL3: release needs RAM owner");
    impl_->drop(x); ++impl_->released;
}
Exl3ResidentBacking::Stats Exl3ResidentBacking::stats() const {
    const auto& m = *impl_; Stats s{m.bytes,0,0,m.reads,m.read_bytes,m.returned,m.released};
    for (const auto& [key,e] : m.experts) {
        if (e.state == Expert::RAM) s.resident_bytes += e.span;
        if (e.locked) s.locked_bytes += e.span;
    }
    return s;
}
uint64_t Exl3ResidentBacking::gpu_registered_bytes() const noexcept {
    return impl_->registered_bytes;
}
std::string Exl3ResidentBacking::gpu_register_note() const {
    return impl_->options.gpu_register_note;
}
} // namespace strata
