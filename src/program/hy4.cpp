// Native text-only Hy4 Flash path. Weight and Engram storage stay in the original split GGUF, or in
// the EXL3 checkpoint directory that a DIRECTORY selects instead (opt-in; hy4_exl3.hpp).
#include "hy4_weights.hpp"
#ifdef STRATA_HY4_EXL3
#include "hy4_exl3.hpp"
#include "strata/core/exl3_band8_permute.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include "strata/kernels/f16_bits.hpp"
#endif
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/q8_0_pack.hpp"
#include "hy4_dfly.hpp"
#include "hy4_verify.hpp"
#include "hy4_adapt.hpp"
#ifdef STRATA_HY4_HIP
#include "hy4_hip.hpp"
#endif
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
#include "hy4_gpu.hpp"
#include "hy4_prefill.hpp"
#include "hy4_dfly_exl3.hpp"
#endif

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <immintrin.h>
#include <iostream>
#include <mutex>
#include <numeric>
#include <iomanip>
#include <omp.h>
#include <queue>
#include <random>
#include <sstream>
#include "hy4_platform.hpp"
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <thread>
#include <unordered_set>

namespace strata::hy4 {
namespace {
using namespace strata;
using Frequencies = std::array<std::array<uint64_t,E>,NL>;
constexpr const char* Prefix = "hy_v4_flash.";

struct Placement {
    int gpu = -1, peer = -1, main_slots = 0, peer_slots = 0;
    bool warm_all = false;
    bool require_warm = false;
    bool verify_experts = false;
    bool fast_experts = false;
    bool fast_prefill = false;
    bool split_host = false;
    bool bundle_attn = false;  // one round trip for the shared-input Q/KV/gate projections
    bool bundle_moe = false;   // ditto for the MoE latent/router projections (F32 router moves to the GPU)
    bool fused_ffn = false;    // GPU-resident shared-FFN chain: gate|up, SwiGLU, Q8_0 quantizer, down
    bool bucket_report = false;  // non-overlapping wall bucket report per phase
    std::string draft;         // --draft PATH: the official DFly2 sidecar (opt-in speculation)
    int spec_block = 4;        // --spec-block N|auto: draft block width incl. the anchor (2..8, or -1 for auto)
    int spec_threads = 0;      // --spec-threads N: drafter OpenMP threads (0: engine default)
    std::string profile, record;
    bool verify_exl3 = false;  // --verify-exl3: the EXL3 pack through its kernels (EXL3 builds)
    bool exl3_cpu = false;      // --exl3-cpu: accept the scalar CPU reference for the EXL3 dense weights
    int expert_ram_mib = 0;     // --expert-ram-mib N: repacked (banded) copy of hot EXL3 experts, host RAM
    bool expert_arena = false;  // --expert-arena: every routed expert staged in owned RAM (default on for EXL3 GPU runs)
    int expert_arena_mode = -1; // -1: auto (default on for EXL3 GPU runs), 0: --no-expert-arena, 1: --expert-arena
    bool arena_keep_pages = false;  // --expert-arena-keep-pages: leave the staged tensors' file pages cached
    bool no_band8 = false;      // --no-band8: keep Native tile order in --expert-arena instead of Band-8
    bool expert_adapt = false;  // --expert-adapt: the GPU expert caches fill and replace at run time (default on with arena+caches)
    int expert_adapt_mode = -1; // -1: auto (default on with --expert-arena + GPU caches), 0: --no-expert-adapt, 1: --expert-adapt
    std::string adapt_log;      // --adapt-log FILE: every fill and replacement of the runtime placement
    // ---- the EXL3 checkpoint on a HIP device ----
    // HY4_GPU_RESIDENT=0 keeps the older path (a host round trip per dense product, the attention on
    // the CPU); otherwise every layer runs on the GPU with the activations in VRAM (hy4_gpu.hpp).
    bool gpu_resident = true;
    int vram_reserve_mib = 512;   // --vram-reserve-mib N: free VRAM the main GPU keeps (the GPU-resident path)
    int peer_reserve_mib = 1792;  // --peer-reserve-mib N: the peer's reserve (the display card's desktop)
    int sparse_cap = 16384;       // pre-sized sparse KV capacity before auto expert cache probing
    bool kv_q8 = false;           // rotated Q8_0 latent KV on the resident HIP path
    int peer_p2p_mode = -1;       // -1: default auto (or HY4_P2P), 0: off, 1: auto, 2: on
};

// Non-overlapping wall buckets. GPU round trips time themselves inside the
// HIP layer (dispatch = enqueue wall, wait = stream sync wall); CPU scopes
// subtract any GPU time that landed inside them, so every bucket is a
// disjoint slice of the phase wall clock and they add up to it.
struct Profiler {
    struct Bank {
        std::atomic<int64_t> attn{0}, engram{0}, moe{0}, head{0}, draft{0}, wall{0};
    } prefill, decode;
    Bank* phase = &prefill;
#ifdef STRATA_HY4_HIP
    hy4::GemvStats dense, head, experts;
    struct Snapshot {
        int64_t dense = 0, head = 0, experts = 0;
        int64_t dense_dispatch = 0, dense_wait = 0, head_dispatch = 0, head_wait = 0;
        int64_t expert_dispatch = 0, expert_wait = 0;
        uint64_t dense_calls = 0, head_calls = 0, expert_calls = 0;
    };
    Snapshot gpu_snapshot() const {
        return {dense.total(), head.total(), experts.total(),
                dense.dispatch.load(std::memory_order_relaxed), dense.wait.load(std::memory_order_relaxed),
                head.dispatch.load(std::memory_order_relaxed), head.wait.load(std::memory_order_relaxed),
                experts.dispatch.load(std::memory_order_relaxed), experts.wait.load(std::memory_order_relaxed),
                dense.calls.load(std::memory_order_relaxed), head.calls.load(std::memory_order_relaxed),
                experts.calls.load(std::memory_order_relaxed)};
    }
    static int64_t gpu_span(const Snapshot& from, const Snapshot& to) {
        return (to.dense-from.dense) + (to.head-from.head) + (to.experts-from.experts);
    }
    Snapshot switch_gpu{};
    void next_phase() { phase = &decode; switch_gpu = gpu_snapshot(); }
#else
    struct Snapshot {};
    Snapshot gpu_snapshot() const { return {}; }
    static int64_t gpu_span(const Snapshot&, const Snapshot&) { return 0; }
    void next_phase() { phase = &decode; }
#endif
    int wall_depth = 0;  // only the outermost wall scope accumulates (spec rounds nest evals)
    // The GPU-resident forward's wall time (the engine's single sync a step included), prefill and
    // decode: the CPU buckets are empty on that path, so this is where the step's time goes.
    std::array<std::atomic<int64_t>, 2> resident{};
};
Profiler profiler;

struct ProfileScope {
    Profiler& p;
    std::atomic<int64_t>& bucket;
    Profiler::Snapshot gpu;
    std::chrono::steady_clock::time_point started;
    explicit ProfileScope(Profiler& pr, std::atomic<int64_t>& b)
        : p(pr), bucket(b), gpu(pr.gpu_snapshot()), started(std::chrono::steady_clock::now()) {}
    ~ProfileScope() {
        const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now()-started).count();
        bucket.fetch_add(ns-Profiler::gpu_span(gpu, p.gpu_snapshot()), std::memory_order_relaxed);
    }
};

struct WallScope {
    Profiler& p;
    std::chrono::steady_clock::time_point started;
    bool outermost = false;
    explicit WallScope(Profiler& pr) : p(pr), started(std::chrono::steady_clock::now()) {
        outermost = p.wall_depth++ == 0;
    }
    ~WallScope() {
        if (--p.wall_depth == 0 && outermost)
            p.phase->wall.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now()-started).count(),
                                    std::memory_order_relaxed);
    }
};

void require(bool good, const std::string& what) {
    if (!good) throw std::runtime_error("Hy4 Flash: " + what);
}

// Diagnostic (HY4_LOGITS_JOURNAL=FILE): every full logits row the runner computes for one decode
// position - a serial decode step, or a row of a speculative window - is appended as int64 position,
// int64 token, int64 vocabulary, uint64 context, then the floats.  The context is an FNV-1a over
// history[0..position], the row's token included, so a row is keyed by what it was conditioned on: a
// rejected draft's row and the same token at the same position under the accepted context are two
// rows.  tools/hy4_spec_parity.py matches the rows of a serial run and a speculative run by that key
// and compares them bit for bit.
uint64_t context_hash(const std::vector<int>& history, int pos) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i <= pos; ++i)
        for (int b = 0; b < 4; ++b) {
            h ^= uint64_t(uint32_t(history[size_t(i)]) >> (8 * b)) & 0xffu;
            h *= 1099511628211ull;
        }
    return h;
}

// Whether every full logits row is journaled (the GPU-resident forward then copies them back).
[[maybe_unused]] bool journal_active() {
    const char* path = getenv("HY4_LOGITS_JOURNAL");
    return path && *path;
}

void journal_logits(int pos, int token, const float* logits, int n, uint64_t context) {
    static std::ofstream* journal = [] {
        const char* path = getenv("HY4_LOGITS_JOURNAL");
        return path && *path ? new std::ofstream(path, std::ios::binary | std::ios::app) : nullptr;
    }();
    if (!journal) return;
    const int64_t header[3] = {pos, token, n};
    journal->write(reinterpret_cast<const char*>(header), sizeof header);
    journal->write(reinterpret_cast<const char*>(&context), sizeof context);
    journal->write(reinterpret_cast<const char*>(logits), std::streamsize(n) * sizeof(float));
}

#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
// ---- storage, for the expert arena's report ----
// One "key: N" line of a /proc file, as bytes (the unit is the key's: /proc/meminfo and VmSwap count
// KiB, /proc/self/io bytes).
uint64_t proc_value(const char* path, const char* key, uint64_t unit) {
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);)
        if (line.compare(0, std::strlen(key), key) == 0) {
            const auto a = line.find_first_of("0123456789"), b = line.find_last_of("0123456789");
            return a == std::string::npos ? 0 : std::strtoull(line.substr(a, b - a + 1).c_str(), nullptr, 10) * unit;
        }
    return 0;
}
// Bytes this process fetched from storage since it started (/proc/self/io read_bytes: what the block
// layer delivered for its reads and page faults; a page-cache hit fetches nothing).
uint64_t storage_read_bytes() { return proc_value("/proc/self/io", "read_bytes:", 1); }
uint64_t process_swap_bytes() { return proc_value("/proc/self/status", "VmSwap:", 1024); }
// Cumulative microseconds the whole system spent stalled on memory (PSI's total=), for the report.
uint64_t memory_pressure_us(const char* which) {
    std::ifstream in("/proc/pressure/memory");
    for (std::string line; std::getline(in, line);) {
        if (line.compare(0, std::strlen(which), which) != 0) continue;
        const auto at = line.find("total=");
        if (at == std::string::npos) break;
        return std::strtoull(line.c_str() + at + 6, nullptr, 10);
    }
    return 0;
}
#if !defined(_WIN32)
// How much of a byte range of a file mapping is in RAM (mincore): what a later read would NOT fetch.
size_t resident_bytes(const void* data, size_t bytes) {
    const long page_size = sysconf(_SC_PAGESIZE);
    if (!data || !bytes || page_size <= 0) return 0;
    const size_t page = size_t(page_size);
    const uintptr_t begin = reinterpret_cast<uintptr_t>(data), end = begin + bytes;
    const size_t first = begin / page, pages = (end + page - 1) / page - first;
    std::vector<unsigned char> state(pages);
    if (mincore(reinterpret_cast<void*>(first * page), pages * page, state.data()) != 0) return 0;
    size_t present = 0;
    for (unsigned char flag : state) present += (flag & 1u) != 0;
    return present * page;
}
#endif
#endif

template<class B, int N> struct Quant;

template<> struct Quant<block_q8_0, 32> {
    static void run(const float* x, int n, block_q8_0* dst) {
        for (int i = 0; i < n; i += 32, ++dst) {
            float amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::abs(x[i + j]));
            const float scale = amax / 127.f;
            const float inv = scale ? 1.f / scale : 0.f;
            dst->d = uint16_t(_cvtss_sh(scale, _MM_FROUND_TO_NEAREST_INT));
            const __m256 vi = _mm256_set1_ps(inv);
            const __m256 sign = _mm256_set1_ps(-0.f);
            for (int j = 0; j < 32; j += 8) {
                const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x+i+j),vi);
                const __m256 a = _mm256_andnot_ps(sign,v);
                const __m256i mag = _mm256_cvttps_epi32(a);
                const __m256 frac = _mm256_sub_ps(a,_mm256_cvtepi32_ps(mag));
                const auto tie = _mm256_castps_si256(_mm256_cmp_ps(frac,_mm256_set1_ps(.5f),_CMP_GE_OQ));
                const __m256i r = _mm256_sign_epi32(_mm256_sub_epi32(mag,tie),
                    _mm256_or_si256(_mm256_castps_si256(v),_mm256_set1_epi32(1)));
                const __m128i pos = _mm_packs_epi32(_mm256_castsi256_si128(r),_mm256_extracti128_si256(r,1));
                const __m128i q = _mm_packs_epi16(pos,pos);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst->qs+j),q);
            }
        }
    }
};
template<> struct Quant<block_q8_K, 256> {
    static void run(const float* x, int n, block_q8_K* dst) {
        for (int i = 0; i < n; i += 256, ++dst) {
            float mx = 0;
            for (int j = 0; j < 256; ++j) if (std::abs(x[i + j]) > std::abs(mx)) mx = x[i + j];
            const float inv = mx ? -127.f / mx : 0.f;
            dst->d = inv ? 1.f / inv : 0.f;
            for (int j = 0; j < 256; j += 16) {
                int sum = 0;
                for (int k = j; k < j + 16; ++k) {
                    dst->qs[k] = int8_t(std::min(127.f, std::nearbyint(x[i + k] * inv)));
                    sum += dst->qs[k];
                }
                dst->bsums[j / 16] = int16_t(sum);
            }
        }
    }
};

float dot(const float* w, const float* x, int n) {
    float y = 0;
    #pragma omp simd reduction(+:y)
    for (int i = 0; i < n; ++i) y += w[i] * x[i];
    return y;
}

void rows(const Tensor& w, const float* x, float* y, int begin, int end, const void* quant) {
#ifdef STRATA_HY4_EXL3
    if (w.type == kExl3) throw std::logic_error("Hy4 Flash: a trellis linear is not a row gather");
#endif
    if (quant) {
        kernels::cpu::kq256_rows(w.type, w.data, w.stride, w.cols, &quant, 1, &y, begin, end);
    } else if (w.type == 30) {
        kernels::cpu::bf16_rows_dot(reinterpret_cast<const uint16_t*>(w.data + begin * w.stride),
                                    end - begin, w.cols, x, y + begin);
    } else {
        for (int r = begin; r < end; ++r) y[r] = dot(w.as_f32() + size_t(r) * w.cols, x, w.cols);
    }
}

#ifdef STRATA_HY4_EXL3
// One EXL3 trellis linear for `tokens` rows of w.cols floats, `rows` outputs a row: the device
// copy when the weights were uploaded, else the scalar CPU reference, which decodes the whole
// matrix per call (slow on purpose: it is the GPU-independent oracle) and takes the activation in
// fp16, the precision the trellis itself is decoded to.
void exl3_gemv(const Tensor& w, const float* x, float* y, int tokens
#ifdef STRATA_HY4_HIP
               , hy4::GemvStats* stats
#endif
               ) {
    require(w.exl && tokens >= 1 && tokens <= MaxBatch, "invalid EXL3 product");
    const auto& L = *w.exl;
#ifdef STRATA_HY4_HIP
    if (w.exl_device) return w.exl_runtime->gemv(*w.exl_device, L.out, x, y, tokens, stats);
#endif
    const int in = L.in(), stored = L.nj * 16;
    std::vector<uint16_t> x16(size_t(tokens) * in);
    for (size_t i = 0; i < x16.size(); ++i) x16[i] = kernels::f16_from_f32(x[i]);
    std::vector<float> full(size_t(tokens) * stored);
    kernels::cpu::exl3_folded_gemv(L.trellis, L.ki, L.nj, L.bits, kernels::cpu::Exl3Codebook(L.cb), L.suh, L.svh,
                                   x16.data(), tokens, full.data(), L.frac);
    for (int t = 0; t < tokens; ++t)
        std::memcpy(y + size_t(t) * L.out, full.data() + size_t(t) * stored, size_t(L.out) * 4);
}
#endif

void mul(const Tensor& w, const float* x, float* y, bool parallel = true
#ifdef STRATA_HY4_HIP
         , hy4::GemvStats* stats = &profiler.dense
#endif
         ) {
#ifdef STRATA_HY4_EXL3
    if (w.type == kExl3) {
#ifdef STRATA_HY4_HIP
        return exl3_gemv(w, x, y, 1, stats);
#else
        return exl3_gemv(w, x, y, 1);
#endif
    }
#endif
    const auto compute = [&](const void* q) {
        constexpr int Batch = 64;
        #pragma omp parallel for schedule(static) if(parallel && int64_t(w.cols) * w.rows >= 262144)
        for (int r = 0; r < w.rows; r += Batch)
            rows(w, x, y, r, std::min(r + Batch, w.rows), q);
    };
    if (w.type == 8) {
        std::vector<block_q8_0> q(w.cols / 32);
        Quant<block_q8_0, 32>::run(x, w.cols, q.data());
#ifdef STRATA_HY4_HIP
        if (w.device) return w.hip->gemv(w.device, w.type, w.cols, w.rows, 1, q.data(), y, 1, stats);
#endif
        compute(q.data());
    } else {
#ifdef STRATA_HY4_HIP
        if (w.device) return w.hip->gemv(w.device, w.type, w.cols, w.rows, 1, x, y, 1, stats);
#endif
        compute(nullptr);
    }
}

Vec mul(const Tensor& w, const Vec& x
#ifdef STRATA_HY4_HIP
        , hy4::GemvStats* stats = &profiler.dense
#endif
        ) {
    Vec out(w.rows);
#ifdef STRATA_HY4_HIP
    mul(w, x.data(), out.data(), true, stats);
#else
    mul(w, x.data(), out.data());
#endif
    return out;
}


// One traversal of the weights for a tile of independent token columns.
Batch mul_batch(const Tensor& w, const Batch& input, int heads = 1, int head_stride = 0) {
    const int n = int(input.size()), rows_per_head = w.rows / heads;
    Batch output(n, Vec(w.rows));
    if (!head_stride) head_stride = w.cols;
#ifdef STRATA_HY4_EXL3
    if (w.type == kExl3) {
        require(heads == 1, "a trellis linear has no per-head slices");
        Vec flat, result(size_t(n) * w.rows);
        flat.reserve(size_t(n) * w.cols);
        for (const auto& row : input) flat.insert(flat.end(), row.begin(), row.begin() + w.cols);
#ifdef STRATA_HY4_HIP
        exl3_gemv(w, flat.data(), result.data(), n, &profiler.dense);
#else
        exl3_gemv(w, flat.data(), result.data(), n);
#endif
        for (int t = 0; t < n; ++t)
            output[t].assign(result.begin() + size_t(t) * w.rows, result.begin() + size_t(t + 1) * w.rows);
        return output;
    }
#endif
    std::vector<block_q8_0> quant;
    if (w.type == 8) {
        const int cols_blocks = w.cols / 32;
        quant.resize(n*heads*cols_blocks);
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < heads; ++h)
                Quant<block_q8_0,32>::run(input[t].data()+h*head_stride,w.cols,
                                         quant.data()+(t*heads+h)*cols_blocks);
    }
#ifdef STRATA_HY4_HIP
    if (w.device) {
        Vec x, y(size_t(n)*w.rows);
        if (w.type != 8) {
            // Every head's row is packed at its own stride, as the Q8_0 branch below does for its blocks.
            x.reserve(size_t(n)*heads*w.cols);
            for (const auto& row : input)
                for (int h = 0; h < heads; ++h)
                    x.insert(x.end(),row.begin()+h*head_stride,row.begin()+h*head_stride+w.cols);
        }
        w.hip->gemv(w.device,w.type,w.cols,rows_per_head,heads,
                    w.type == 8 ? static_cast<const void*>(quant.data()) : x.data(),y.data(),n,
                    &profiler.dense);
        for (int t = 0; t < n; ++t) std::copy_n(y.data()+size_t(t)*w.rows,w.rows,output[t].data());
        return output;
    }
#endif
    if (w.type != 8) {
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < heads; ++h)
                mul(w.slice(h*rows_per_head, rows_per_head), input[t].data()+h*head_stride,
                    output[t].data()+h*rows_per_head, heads == 1);
        return output;
    }
    constexpr int RowTile = 64;
    const int chunks = (rows_per_head+RowTile-1)/RowTile;
    #pragma omp parallel for schedule(static) if(int64_t(w.cols)*w.rows >= 262144)
    for (int j = 0; j < heads*chunks; ++j) {
        const int h = j/chunks, begin = (j%chunks)*RowTile;
        const auto v = w.slice(h*rows_per_head, rows_per_head);
        std::array<const void*,MaxBatch> x;
        std::array<float*,MaxBatch> y;
        for (int t = 0; t < n; ++t) {
            x[t] = quant.data()+(t*heads+h)*(w.cols/32);
            y[t] = output[t].data()+h*rows_per_head;
        }
        kernels::cpu::kq256_rows(8,v.data,v.stride,v.cols,x.data(),n,y.data(),begin,
                                 std::min(begin+RowTile,rows_per_head));
    }
    return output;
}

float inv_rms(const float* x, int n, float eps) { return 1.f / std::sqrt(dot(x, x, n) / float(n) + eps); }
void norm(float* x, int n, float eps, const float* w = nullptr) {
    const float d = inv_rms(x, n, eps);
    for (int j = 0; j < n; ++j) x[j] *= d * (w ? w[j] : 1.f);
}
void norm(Vec& x, const Tensor& w, float eps) { norm(x.data(), int(x.size()), eps, w.as_f32()); }

struct Rope {
    std::array<float, R/2> cs, sn;
    Rope(int pos, float base) {
        for (int j = 0; j < R/2; ++j) {
            const float t = float(pos) * std::pow(base, -2.f * float(j) / R);
            cs[j] = std::cos(t);
            sn[j] = std::sin(t);
        }
    }
    void apply(float* x) const {
        for (int j = 0; j < R/2; ++j) {
            const auto a = x[2*j], b = x[2*j + 1];
            x[2*j] = a * cs[j] - b * sn[j];
            x[2*j + 1] = b * cs[j] + a * sn[j];
        }
    }
};

std::vector<int> select_tokens(const Vec& scores, int pos, int max_groups) {
    const int g = pos / Group;
    if (g <= max_groups) {
        std::vector<int> selected(pos + 1);
        std::iota(selected.begin(), selected.end(), 0);
        return selected;
    }
    std::vector<int> groups(g);
    std::iota(groups.begin(), groups.end(), 0);
    std::partial_sort(groups.begin(), groups.begin() + max_groups, groups.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    groups.resize(max_groups);
    std::sort(groups.begin(), groups.end());
    std::vector<int> selected;
    selected.reserve((max_groups+1)*Group);
    for (int s : groups)
        for (int c = 0; c < Group; ++c) selected.push_back(s*Group + c);
    for (int c = 0; c <= pos % Group; ++c) selected.push_back(g*Group + c);
    return selected;
}

uint64_t engram_row(uint64_t h, uint64_t prime, uint64_t offset) { return h % prime + offset; }

void project_heads(const Tensor& w, const float* x, int x_stride, float* y, int heads) {
    const int rows = w.rows / heads;
#ifdef STRATA_HY4_HIP
    if (w.device) {
        // The GGUF's Q8_0 per-head matrices take quantized activations; a BF16 matrix (the EXL3
        // checkpoint's kv_b halves) takes the floats.  Either way each head's row is gathered into
        // one packed array: a head's input may be wider than the matrix (attn_k_b reads the first
        // NoR of a NoR+R query row).
        const bool quantized = w.type == 8;
        const int n = quantized ? w.cols / 32 : 0;
        std::vector<block_q8_0> q(quantized ? n * heads : 0);
        std::vector<float> floats(quantized ? 0 : size_t(heads) * w.cols);
        for (int h = 0; h < heads; ++h) {
            if (quantized) Quant<block_q8_0, 32>::run(x + h*x_stride, w.cols, q.data() + h*n);
            else std::copy_n(x + h*x_stride, w.cols, floats.data() + size_t(h) * w.cols);
        }
        w.hip->gemv(w.device, w.type, w.cols, rows, heads,
                    quantized ? static_cast<const void*>(q.data()) : static_cast<const void*>(floats.data()), y, 1,
                    &profiler.dense);
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < heads; ++h)
        mul(w.slice(h*rows, rows), x + h*x_stride, y + h*rows, false);
}

#ifdef STRATA_HY4_EXL3
// Known-answer values for the Engram hash and ring decode of the audited 3.08 bpw pack, computed
// from its own files with plain numpy int64 by an independent audit: the rows of the first six
// positions of `prompt` in each table, and the first eight values of the first position's sixteen
// rows in engram.layers.1.
constexpr int kKnownPrompt[] = {120000, 3462, 341, 220, 17, 10, 17, 30, 6144, 30361, 13};
constexpr int kKnownPositions = 6;
constexpr uint64_t kKnownRows1[] = {4258903, 16210259, 27260810, 31206235, 46090317, 56488174, 70058412, 75384515, 91716212, 103088154, 112241750, 118054132, 125718195, 134064584, 150441785, 156008176, 7489391, 19262037, 25211497, 37694485, 47933110, 56810961, 69280330, 75884118, 86399415, 93615862, 105789782, 114216956, 126839314, 141434532, 149187250, 159231583, 4660980, 11483685, 23564852, 41169864, 49301046, 58559253, 71591326, 73687405, 89361551, 94400200, 106444091, 114280959, 125195772, 142836023, 150995683, 164878858, 2155776, 18286742, 22846755, 33946103, 47634653, 58868325, 68557164, 81728882, 92104526, 98861751, 112567881, 116729556, 127939804, 136454830, 152494875, 159712130, 2121418, 12905357, 20921956, 30955888, 46651386, 56924274, 65863732, 80375929, 85897372, 102251526, 104036513, 122106205, 125613570, 141141796, 148060069, 164446077, 7917145, 12697844, 29157342, 39405267, 46922106, 57174651, 68170371, 76374471, 91629446, 100871675, 109066526, 122874283, 125334173, 142660082, 154216720, 163513173};  // table 1, position-major
constexpr uint64_t kKnownRows11[] = {8690649, 18892679, 27991400, 32040606, 51142787, 57587973, 70239854, 81037381, 88966790, 97868202, 106174224, 122701595, 132715616, 137355672, 149999284, 161327323, 9632212, 16663849, 23406535, 32759637, 41337212, 56702884, 70657635, 75480087, 85022159, 100543636, 103593821, 117260872, 131482688, 134116452, 147699928, 159826595, 3566643, 13330577, 22236943, 40975934, 51136972, 51733240, 62582883, 76229018, 83024762, 93915273, 103606445, 119301862, 126054690, 143351626, 148840563, 159732571, 2188630, 18076210, 24542000, 33058266, 51187698, 53472900, 64980062, 79970804, 87781724, 100414079, 106753563, 118804691, 124389536, 138732797, 147532233, 162844563, 4881082, 15903766, 28377006, 33592657, 47779145, 61280042, 62904028, 72465689, 85032893, 100765242, 108410343, 123251606, 126619789, 135818961, 154406209, 160966094, 5252233, 15824566, 26919321, 39070830, 50708413, 51775493, 62623734, 78351530, 90861249, 101035073, 112170103, 120133706, 133768630, 139468253, 150980731, 159789202};  // table 11, position-major
constexpr uint64_t kKnownRows21[] = {2399484, 12318022, 21541842, 35918609, 44294674, 58884830, 61915011, 79568820, 85505079, 102982219, 112948416, 120469004, 132121191, 136207943, 154161885, 157196059, 8218130, 12494716, 24029285, 35022066, 45933701, 54708630, 70634270, 76165645, 86313560, 100896091, 108751871, 121875761, 129347006, 134741551, 147248322, 157590731, 1657301, 17736971, 24391928, 37513299, 50937382, 58625922, 62267016, 76523521, 91990020, 97573038, 107357330, 120189949, 124548013, 135865271, 145212454, 162051453, 8661979, 16980902, 29562773, 32129878, 45199384, 60282396, 63371279, 76962629, 85790439, 97553393, 106111912, 117563969, 126513860, 137740952, 147244854, 163523019, 9247954, 12729117, 27733952, 31380947, 45369543, 55879998, 69919282, 73674787, 84446856, 100713483, 110696561, 115245988, 125303465, 143112397, 145949702, 160077212, 4186813, 11959421, 23223297, 33702735, 44193957, 57226454, 67738304, 78261938, 82579314, 102283983, 112711544, 116560824, 127458123, 139752650, 148506253, 160070649};  // table 21, position-major
constexpr uint64_t kKnownRows31[] = {6924139, 15313191, 22610185, 40860391, 48354844, 52970721, 66219453, 73209443, 89573798, 100807042, 104989603, 121676427, 130796421, 136243386, 151228204, 162805593, 4294081, 14851742, 23300655, 37817816, 45620943, 52691128, 71882025, 80153662, 87921852, 96030844, 110716756, 115554725, 132024966, 136146409, 148266461, 158328242, 3919412, 11680812, 28233523, 31249619, 48830699, 54145189, 62341029, 81885688, 89759026, 99997497, 107049283, 115513079, 126059428, 141262314, 154053553, 162204517, 6736620, 16579025, 24465109, 33508310, 45049284, 56356782, 66371467, 81938115, 87066720, 98239394, 112206431, 115884489, 129033091, 140598385, 153992891, 161904271, 463864, 13524517, 28102767, 36399063, 50769525, 57663454, 70788651, 74776980, 88251908, 98514823, 108846008, 119181927, 126258765, 136744324, 150609396, 161076921, 9402919, 19320367, 21066590, 40506235, 47886824, 54872244, 64789996, 77805473, 91769613, 96061108, 104572286, 123399203, 131035330, 136007804, 146801791, 163889427};  // table 31, position-major
constexpr uint64_t kKnownDecodedRows[] = {4258903, 16210259, 27260810, 31206235, 46090317, 56488174, 70058412, 75384515, 91716212, 103088154, 112241750, 118054132, 125718195, 134064584, 150441785, 156008176};
constexpr float kKnownDecoded[] = {0.1507490873336792, -0.8649625778198242, -0.03881162405014038, 1.0710654258728027, 0.23015975952148438, -0.24344006180763245, -1.916275978088379, 0.34444379806518555, -1.1639518737792969, -0.009388640522956848, 0.8946938514709473, -0.28063666820526123, 0.5909245014190674, -1.171553611755371, 1.1939973831176758, 0.8896374702453613, -0.3789710998535156, 0.866236686706543, -0.17367935180664062, 0.2627596855163574, 1.4648723602294922, 0.517033576965332, -0.02978229522705078, 1.210317611694336, -0.6486063003540039, 2.939544677734375, -1.886404037475586, 0.058703064918518066, -0.5398893356323242, 3.2840957641601562, -0.349198579788208, 0.08082032203674316, -0.35679709911346436, 0.6892232894897461, -0.21867483854293823, 0.6981806755065918, 1.7259416580200195, 0.533820390701294, 0.18738436698913574, 0.41373491287231445, 1.07586669921875, -0.5674152374267578, -1.1180362701416016, -0.42948436737060547, 1.1211433410644531, -2.5150222778320312, -0.4887580871582031, 0.31097412109375, 0.14304691553115845, -0.047785043716430664, 0.010326385498046875, 0.3769817352294922, 0.41612720489501953, -0.015048503875732422, -0.10290324687957764, -0.26922014355659485, -1.1061325073242188, -1.3970232009887695, 0.3276127576828003, -0.3164682388305664, -0.40880441665649414, -0.1461612582206726, -0.6801090240478516, 0.16726982593536377, 1.1752023696899414, 0.994837760925293, -0.025518417358398438, -0.4573292136192322, -1.1831483840942383, 0.36014795303344727, -0.14932399988174438, -1.648594856262207, 0.6135134696960449, 1.2313241958618164, 0.6072139739990234, -0.2856590747833252, -0.022317305207252502, 0.8403134346008301, 1.133218765258789, 0.0474315881729126, 1.2952466011047363, 0.9057068824768066, -1.1654577255249023, -0.1310492753982544, -0.5037872791290283, -0.11375951766967773, 1.2688140869140625, -2.2544965744018555, -1.3393430709838867, -0.3107988238334656, -0.1157224178314209, 1.0712931156158447, 0.8268728256225586, -0.7481710910797119, -0.3858153820037842, 0.2685890197753906, 0.2337195873260498, -0.5649619102478027, 1.5849018096923828, 0.8788886070251465, -0.7984509468078613, -1.7921924591064453, 1.2575736045837402, -0.9521694183349609, -0.6862843036651611, -1.3196959495544434, 0.8855447769165039, -0.228787362575531, -0.28510570526123047, 0.10875821113586426, 0.9063167572021484, 1.1629152297973633, 1.0078868865966797, -1.5871849060058594, -1.0172405242919922, 0.5265979766845703, -1.4482192993164062, -1.095346450805664, -1.0121650695800781, -1.3552398681640625, 0.991607666015625, -0.8547496795654297, 1.4817485809326172, -0.6947187185287476, -0.9478893280029297, -0.6815705299377441, 1.355142593383789, 0.31003236770629883};  // sixteen rows, first eight values each
#endif

#ifdef STRATA_HY4_EXL3
// FNV-1a over the fp16 bytes (little-endian, [in][out]) of a trellis linear reconstructed by the CPU
// reference, the hash an independent audit computed from this pack with the numpy specification
// (tools/exl3/reconstruct.py).
std::string reconstruction_hash(const TrellisLinear& L) {
    std::vector<uint16_t> what(size_t(L.in()) * L.nj * 16);
    hy4x::reconstruct(L, what.data());
    uint64_t h = 1469598103934665603ull;
    for (uint16_t v : what)
        for (int b = 0; b < 2; ++b) {
            h ^= uint64_t((v >> (8 * b)) & 0xffu);
            h *= 1099511628211ull;
        }
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << h;
    return out.str();
}
#endif

#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
// ---- the routed-expert caches of the EXL3 checkpoint (opt-in) ----

// A route profile as --record-routes wrote it: "strata-hy4-routes-v1", then the 512 experts' counts
// of every MoE layer (1..41).  A layer without an observation cannot be ranked and is refused.
void read_route_profile(const std::string& path, Frequencies& profile) {
    std::ifstream in(path);
    std::string header;
    require(bool(std::getline(in, header)) && header == "strata-hy4-routes-v1", "invalid Hy4 route profile");
    for (int l = 1; l < NL; ++l) {
        for (auto& count : profile[l]) {
            std::string text;
            require(bool(in >> text), "truncated route profile");
            const auto r = std::from_chars(text.data(), text.data() + text.size(), count);
            require(r.ec == std::errc{} && r.ptr == text.data() + text.size(), "invalid expert frequency");
        }
        require(std::any_of(profile[l].begin(), profile[l].end(), [](uint64_t n) { return n > 0; }),
                "route profile has a layer with no observations");
    }
    std::string extra;
    require(!(in >> extra), "unexpected data at end of route profile");
}

// The experts of one layer by profile frequency, the lower id first on a tie.
void rank_experts(const std::array<uint64_t,E>& counts, std::vector<int>& order) {
    order.resize(E);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[size_t(a)] > counts[size_t(b)]; });
}

// A cached route's row against the CPU tier's row for the same expert and activation, as a relative
// L2 distance.  The two never agree bit for bit: the tier quantizes each Hadamard'd activation row
// to int8 with one scale, the device chain keeps fp32 from the activation to the row.  This bound is
// what --verify-experts holds every GPU route to while it runs.
constexpr double kExpertTierTolerance = 0.1;

double norm2(const float* a, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += double(a[i]) * a[i];
    return std::sqrt(s);
}
double l2_distance(const float* a, const float* b, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(a[i]) - b[i];
        s += d * d;
    }
    return std::sqrt(s);
}

// One expert's FFN chain through the scalar CPU reference, the oracle of --verify-exl3: fp16
// activations, the tier's clamped or plain SwiGLU in fp32, the down product of its fp16 rounding.
std::array<float,F> scalar_expert_chain(const hy4x::Checkpoint::Expert& e, const float* x, float limit) {
    std::vector<uint16_t> act(F), half(F);
    for (int j = 0; j < F; ++j) act[j] = kernels::f16_from_f32(x[j]);
    const auto product = [&](const TrellisLinear& L, const std::vector<uint16_t>& a, float* y) {
        kernels::cpu::exl3_folded_gemv(L.trellis, L.ki, L.nj, L.bits, kernels::cpu::Exl3Codebook(L.cb), L.suh,
                                       L.svh, a.data(), 1, y);
    };
    std::array<float,F> g, u, y;
    product(e.gate, act, g.data());
    product(e.up, act, u.data());
    const float exp_max = 80.0f;
    for (int j = 0; j < F; ++j) {
        const float gv = limit > 0.f ? std::min(limit, g[size_t(j)]) : g[size_t(j)];
        const float uv = limit > 0.f ? std::min(limit, std::max(-limit, u[size_t(j)])) : u[size_t(j)];
        half[size_t(j)] = kernels::f16_from_f32(gv / (1.f + std::exp(std::min(-gv, exp_max))) * uv);
    }
    product(e.down, half, y.data());
    return y;
}

// The expert cache's kernels on uploaded experts, real or synthetic: the device chain against the
// scalar CPU chain, against the CPU tier, and against itself under another route order, another
// token count and another row mapping.  `routes` are the uploaded linears, `host` the same experts
// as the pack holds them, and `tier_ids` their expert ids on the CPU tier's `tier_layer`.  Prints
// each measurement and throws when one fails.
void check_expert_chain(hy4x::HipExl3Experts& device, kernels::cpu::Exl3CpuMoe& tier, int tier_layer,
                        const std::vector<int>& tier_ids, float clamp,
                        const std::vector<hy4x::DeviceExpert>& routes, const std::vector<hy4x::Checkpoint::Expert>& host,
                        const std::string& title, float wide_amplitude) {
    const int count = int(routes.size());
    require(count >= 3 && count <= hy4x::HipExl3Experts::kMaxTokens && host.size() == routes.size() &&
                tier_ids.size() == routes.size(),
            "the expert chain check needs 3..8 experts");
    uint64_t seed = 0x243F6A8885A308D3ull;
    const auto next = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return int(seed >> 33); };
    // Two activations per token row: fp16-exact values in [-1, 1], and values in [-wide, wide] that
    // send most gate and up pre-activations past the clamp, so the clamped and the plain chains differ
    // widely.  The real experts take the wide set at 64, the existing CPU tier check's amplitude; the
    // synthetic ones at 2, where the plain chain's intermediate still fits fp16.
    require(wide_amplitude > 0.f, "the wide activation amplitude");
    std::vector<float> narrow(size_t(count) * F), wide(size_t(count) * F);
    const float unit = wide_amplitude / 64.f;
    for (int t = 0; t < count; ++t)
        for (int j = 0; j < F; ++j) {
            narrow[size_t(t) * F + size_t(j)] = float(next() % 513 - 256) / 256.f;
            wide[size_t(t) * F + size_t(j)] = float(next() % 513 - 256) * (unit / 4.f);
        }
    std::array<int,hy4x::HipExl3Experts::kMaxTokens> tokens{}, rows{}, reversed{}, reversed_rows{};
    std::iota(tokens.begin(), tokens.begin() + count, 0);
    rows = tokens;
    std::vector<int> forward(size_t(count), 0), forward_rows(size_t(count), 0);
    std::iota(forward.begin(), forward.end(), 0);
    forward_rows = forward;
    for (int i = 0; i < count; ++i) { reversed[size_t(i)] = count - 1 - i; reversed_rows[size_t(i)] = count - 1 - i; }
    // Row i of the result belongs to expert routes[order[i]] and token row which[i] of x.
    const auto gpu = [&](const float* x, int token_count, const int* order, const int* which, float limit) {
        std::array<hy4x::DeviceExpert,hy4x::HipExl3Experts::kMaxTokens> picked;
        for (int i = 0; i < count; ++i) picked[size_t(i)] = routes[size_t(order[i])];
        device.begin(picked.data(), which, x, F, token_count, count, limit);
        const float* out = device.finish();
        return std::vector<float>(out, out + size_t(count) * F);
    };
    const auto gpu_one = [&](int expert, const float* x, float limit) {
        const int row = 0;
        device.begin(&routes[size_t(expert)], &row, x, F, 1, 1, limit);
        const float* out = device.finish();
        return std::vector<float>(out, out + F);
    };
    const auto tier_rows = [&](const float* x, float limit) {
        tier.set_activation_limit(tier_layer, limit);
        std::vector<float> out(size_t(count) * F);
        tier.run_rows(tier_layer, x, F, tier_ids.data(), tokens.data(), rows.data(), count, out.data(), F);
        return out;
    };
    // How far the gate and up pre-activations of the wide activations leave the clamp's range.
    {
        size_t outside = 0, total = 0;
        std::vector<uint16_t> act(F);
        std::vector<float> g(F), u(F);
        for (int j = 0; j < F; ++j) act[size_t(j)] = kernels::f16_from_f32(wide[size_t(j)]);
        const auto& e = host.front();
        kernels::cpu::exl3_folded_gemv(e.gate.trellis, e.gate.ki, e.gate.nj, e.gate.bits,
                                       kernels::cpu::Exl3Codebook(e.gate.cb), e.gate.suh, e.gate.svh, act.data(), 1, g.data());
        kernels::cpu::exl3_folded_gemv(e.up.trellis, e.up.ki, e.up.nj, e.up.bits, kernels::cpu::Exl3Codebook(e.up.cb),
                                       e.up.suh, e.up.svh, act.data(), 1, u.data());
        for (int j = 0; j < F; ++j) {
            outside += g[size_t(j)] > clamp || std::abs(u[size_t(j)]) > clamp;
            ++total;
        }
        std::cerr << "Hy4 EXL3 check: " << title << ", clamp " << clamp << "; on the wide activations "
                  << (100.0 * double(outside) / double(total)) << "% of one expert's gate/up values lie outside it\n";
    }
    char range[48];
    std::snprintf(range, sizeof range, "in [-%g, %g]", wide_amplitude, wide_amplitude);
    for (const auto& set : {std::pair<const char*, const float*>{"in [-1, 1]", narrow.data()}, {range, wide.data()}}) {
        std::vector<std::array<float,F>> scalar_clamped(size_t(count), std::array<float,F>{}),
            scalar_plain(size_t(count), std::array<float,F>{});
        for (int i = 0; i < count; ++i) {
            scalar_clamped[size_t(i)] = scalar_expert_chain(host[size_t(i)], set.second + size_t(i) * F, clamp);
            scalar_plain[size_t(i)] = scalar_expert_chain(host[size_t(i)], set.second + size_t(i) * F, 0.f);
        }
        const auto from_device = gpu(set.second, count, forward.data(), forward_rows.data(), clamp);
        const auto from_tier = tier_rows(set.second, clamp);
        tier.set_activation_limit(tier_layer, clamp);   // the layer's setting again
        double worst_scalar = 0, worst_tier = 0, tier_from_scalar = 0, cross = 0;
        for (int i = 0; i < count; ++i) {
            const float* got = from_device.data() + size_t(i) * F;
            const float* cpu = from_tier.data() + size_t(i) * F;
            const float* reference = scalar_clamped[size_t(i)].data();
            const double base = std::max(norm2(reference, F), 1e-30);
            for (int j = 0; j < F; ++j)
                require(std::isfinite(got[size_t(j)]) && std::isfinite(cpu[size_t(j)]) &&
                            std::isfinite(reference[size_t(j)]) && std::isfinite(scalar_plain[size_t(i)][size_t(j)]),
                        "non-finite expert output");
            const double to_scalar = l2_distance(got, reference, F) / base;
            const double to_tier = l2_distance(got, cpu, F) / base;
            const double tier_scalar = l2_distance(cpu, reference, F) / base;
            // The device row is within the tier's own distance from the oracle, to rounding.
            require(to_tier <= to_scalar + tier_scalar + 1e-9, "a device expert row lies outside the triangle of the scalar chain and the CPU tier");
            worst_scalar = std::max(worst_scalar, to_scalar);
            worst_tier = std::max(worst_tier, l2_distance(got, cpu, F) / std::max(norm2(cpu, F), 1e-30));
            tier_from_scalar = std::max(tier_from_scalar, l2_distance(cpu, reference, F) / std::max(norm2(cpu, F), 1e-30));
            cross = std::max(cross, l2_distance(got, scalar_plain[size_t(i)].data(), F) /
                                        std::max(norm2(scalar_plain[size_t(i)].data(), F), 1e-30));
        }
        std::cerr << "Hy4 EXL3 check: " << title << ", activations " << set.first << ": " << count
                  << " experts' device rows against the scalar CPU chain, worst relative error " << worst_scalar
                  << "; against the CPU tier " << worst_tier << " (the tier against the scalar chain "
                  << tier_from_scalar << "; tolerance " << kExpertTierTolerance
                  << "); the clamped device rows against the unclamped chain " << cross << '\n';
        require(worst_scalar < 1e-2, "the device expert chain is not the scalar chain");
        require(worst_tier < kExpertTierTolerance, "a device expert row is further from the CPU tier than its tolerance");
        if (set.second == wide.data()) require(cross > 0.2, "the clamp check does not reach the clamp");
    }
    // A route's row is the same bits whatever shares the call with it: the reversed order, one token
    // at a time, and two token rows spread over the routes.
    const auto base = gpu(wide.data(), count, forward.data(), forward_rows.data(), clamp);
    int differing = 0;
    const auto same = [&](const float* a, const float* b) {
        for (int j = 0; j < F; ++j) differing += std::memcmp(&a[size_t(j)], &b[size_t(j)], 4) != 0;
    };
    const auto backwards = gpu(wide.data(), count, reversed.data(), reversed_rows.data(), clamp);
    std::vector<float> two(size_t(2) * F);
    std::copy_n(narrow.data(), F, two.data());
    std::copy_n(wide.data() + F, F, two.data() + F);
    std::array<int,hy4x::HipExl3Experts::kMaxTokens> alternating{};
    for (int i = 0; i < count; ++i) alternating[size_t(i)] = i & 1;
    const auto spread = gpu(two.data(), 2, forward.data(), alternating.data(), clamp);
    for (int i = 0; i < count; ++i) {
        same(backwards.data() + size_t(i) * F, base.data() + size_t(count - 1 - i) * F);
        same(gpu_one(i, wide.data() + size_t(i) * F, clamp).data(), base.data() + size_t(i) * F);
        same(spread.data() + size_t(i) * F, gpu_one(i, two.data() + size_t(i & 1) * F, clamp).data());
    }
    std::cerr << "Hy4 EXL3 check: " << title << ": every row of the reversed, the one-token and the two-token-row "
              << "calls equals the forward call's row for the same expert and activation, " << differing
              << " differing values of " << size_t(count) * F * 3 << '\n';
    require(differing == 0, "an expert row depends on the routes or token rows that share its call");
}

// --self-test-hip in an EXL3 build: the expert cache's kernels on four synthetic K3 mul1 experts,
// against the scalar CPU chain and a CPU tier that holds the same experts.  No checkpoint needed.
bool exl3_expert_self_test(int device) {
    try {
        require(kernels::cpu::Exl3CpuMoe::supported(), "this CPU cannot run the EXL3 expert kernels");
        constexpr int Count = 4, N = F / 16;
        struct Raw { std::vector<uint16_t> trellis, suh, svh; };
        std::array<Raw,Count> gate, up, down;
        uint64_t seed = 0x243F6A8885A308D3ull;
        const auto next = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 11; };
        const auto fill = [&](Raw& m) {
            m.trellis.resize(size_t(N) * N * 48);   // K3: 16 * 3 words a tile
            for (auto& w : m.trellis) w = uint16_t(next());
            m.suh.resize(F);
            m.svh.resize(F);
            for (auto& v : m.suh) v = kernels::f16_from_f32(float(int(next() % 49) + 8) / 32.f);   // 0.25 .. 1.75
            for (auto& v : m.svh) v = kernels::f16_from_f32(float(int(next() % 49) + 8) / 32.f);
        };
        for (int i = 0; i < Count; ++i) fill(gate[size_t(i)]), fill(up[size_t(i)]), fill(down[size_t(i)]);
        std::array<hy4x::TrellisLinear,Count> gates, ups, downs;
        std::array<kernels::cpu::Exl3CpuMatrix,Count> cg, cu, cd;
        for (int i = 0; i < Count; ++i) {
            gates[size_t(i)] = {gate[size_t(i)].trellis.data(), gate[size_t(i)].suh.data(), gate[size_t(i)].svh.data(), N, N, 3, 2, F};
            ups[size_t(i)] = {up[size_t(i)].trellis.data(), up[size_t(i)].suh.data(), up[size_t(i)].svh.data(), N, N, 3, 2, F};
            downs[size_t(i)] = {down[size_t(i)].trellis.data(), down[size_t(i)].suh.data(), down[size_t(i)].svh.data(), N, N, 3, 2, F};
            cg[size_t(i)] = {gate[size_t(i)].trellis.data(), gate[size_t(i)].suh.data(), gate[size_t(i)].svh.data(), F, F, 3, 0};
            cu[size_t(i)] = {up[size_t(i)].trellis.data(), up[size_t(i)].suh.data(), up[size_t(i)].svh.data(), F, F, 3, 0};
            cd[size_t(i)] = {down[size_t(i)].trellis.data(), down[size_t(i)].suh.data(), down[size_t(i)].svh.data(), F, F, 3, 0};
        }
        kernels::cpu::Exl3CpuMoe tier;
        tier.add_layer(0, cg.data(), cu.data(), cd.data(), Count);
        hy4x::HipExl3Experts cache(device, 2048u << 20);
        const int ids[Count] = {5, 300, 7, 511};
        const size_t one = hy4x::HipExl3Experts::expert_bytes(gates[0], ups[0], downs[0]);
        std::vector<uint8_t> bytes(size_t(Count) * one);
        for (int i = 0; i < Count; ++i)
            hy4x::HipExl3Experts::gather_expert(bytes.data() + size_t(i) * one, gates[size_t(i)], ups[size_t(i)], downs[size_t(i)]);
        cache.reserve_cache(size_t(Count) * one);
        cache.configure_slots(1, Count, one, 3);
        cache.upload(0, ids, Count, bytes.data(), 3);
        require(cache.verify_bytes(0, ids[0], bytes.data()), "an uploaded expert differs from its bytes");
        require(cache.verify_bytes(0, ids[3], bytes.data() + 3 * one), "an uploaded expert differs from its bytes");
        // The runtime placement's primitives on the same experts: a withdrawn slot is free again and
        // receives an asynchronous fill, which is named only once it has landed; and the structural
        // guards: nothing moves a slot under a chain in flight, nothing is read back on a busy cache.
        {
            require(cache.holds(0, ids[1]) && cache.slot_of(0, ids[1]) == 1 && cache.owner(0, 1) == ids[1] &&
                        cache.free_slot(0, Count) < 0, "the slot tables do not describe the upload");
            const auto refused = [&](const char* what, auto&& call) {
                bool thrown = false;
                try { call(); } catch (const std::exception& e) { thrown = std::strstr(e.what(), what) != nullptr; }
                require(thrown, std::string("the slot guard did not refuse: ") + what);
            };
            const int row = 0;
            const float x[F] = {};
            cache.begin(&cache.expert(0, ids[0]), &row, x, F, 1, 1, 7.5f);   // a chain is now in flight
            refused("begin() while a chain is in flight", [&] { cache.begin(&cache.expert(0, ids[0]), &row, x, F, 1, 1, 7.5f); });
            refused("submit_fill() while a chain is in flight", [&] { cache.submit_fill(0, 2, ids[2], bytes.data() + 2 * one); });
            refused("withdraw() while a chain is in flight", [&] { (void)cache.withdraw(0, ids[1]); });
            std::vector<std::pair<int,int>> landed;
            refused("poll_fills() while a chain is in flight", [&] { (void)cache.poll_fills(landed); });
            refused("on a busy cache", [&] { (void)cache.verify_slot(0, 0, bytes.data()); });
            (void)cache.finish();
            require(cache.withdraw(0, ids[1]) == 1 && !cache.holds(0, ids[1]) && cache.owner(0, 1) < 0 &&
                        cache.free_slot(0, Count) == 1, "a withdrawn slot is not free");
            bool named = false;
            try { (void)cache.expert(0, ids[1]); named = true; } catch (const std::exception&) {}
            require(!named, "a withdrawn expert is still named");
            cache.submit_fill(0, 1, ids[1], bytes.data() + one);
            require(!cache.holds(0, ids[1]) && cache.fill_room() == hy4x::HipExl3Experts::kFillRing - 1,
                    "a fill in flight is named before it lands");
            int waits = 0;
            while (!cache.holds(0, ids[1])) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                (void)cache.poll_fills(landed);
                require(++waits < 10000, "a fill never lands");
            }
            require(landed.size() == 1 && landed[0].first == 0 && landed[0].second == ids[1] &&
                        cache.verify_bytes(0, ids[1], bytes.data() + one), "a landed fill is not the expert it carried");
            // A second fill and the blocking drain.
            (void)cache.withdraw(0, ids[2]);
            cache.submit_fill(0, 2, ids[2], bytes.data() + 2 * one);
            landed.clear();
            cache.drain_fills(landed);
            require(landed.size() == 1 && cache.holds(0, ids[2]) && cache.fills_in_flight() == 0 &&
                        cache.verify_bytes(0, ids[2], bytes.data() + 2 * one), "the drain did not land the fill");

            // Rank-major lend_tail() and restore_tail() check across 2 layers x 4 slots.
            hy4x::HipExl3Experts lm_cache(device, 2048u << 20);
            lm_cache.reserve_cache(2 * size_t(Count) * one);
            lm_cache.configure_slots(2, Count, one, 3);
            lm_cache.upload(0, ids, Count, bytes.data(), 3);
            lm_cache.upload(1, ids, Count, bytes.data(), 3);
            size_t lent_b = 0;
            std::vector<hy4x::HipExl3Experts::LentEntry> ev;
            uint8_t* lptr = lm_cache.lend_tail(2, &lent_b, ev);
            require(lptr != nullptr && lent_b == 4 * one && ev.size() == 4 && lm_cache.active_slots() == 2 &&
                        !lm_cache.holds(0, ids[2]) && !lm_cache.holds(1, ids[3]) && lm_cache.holds(0, ids[1]),
                    "lend_tail() did not release the contiguous tail ranks");
            struct RestoreCtx { const uint8_t* base; size_t rec; const int* ids; };
            RestoreCtx rctx{bytes.data(), one, ids};
            const double rms = lm_cache.restore_tail(
                ev,
                [](void* c, int, int exp) -> const uint8_t* {
                    const auto& rc = *static_cast<const RestoreCtx*>(c);
                    for (int k = 0; k < 4; ++k) if (rc.ids[k] == exp) return rc.base + size_t(k) * rc.rec;
                    return nullptr;
                },
                &rctx);
            require(rms >= 0.0 && lm_cache.active_slots() == Count &&
                        lm_cache.verify_bytes(0, ids[2], bytes.data() + 2 * one) &&
                        lm_cache.verify_bytes(1, ids[3], bytes.data() + 3 * one),
                    "restore_tail() did not restore the lent experts byte for byte");
        }
        std::vector<hy4x::DeviceExpert> routes;
        std::vector<hy4x::Checkpoint::Expert> host;
        for (int i = 0; i < Count; ++i) {
            routes.push_back(cache.expert(0, ids[i]));
            host.push_back({gates[size_t(i)], ups[size_t(i)], downs[size_t(i)]});
        }
        // The cache knows the four experts by ids; the tier registered them in its arrays' order.
        check_expert_chain(cache, tier, 0, {0, 1, 2, 3}, 7.5f, routes, host, "four synthetic K3 experts", 2.f);

        // Band-8 tile permutation check: pure tile permutation changes zero bits on device (begin/finish
        // and enqueue_device across 1..4 grouped rows) and on the AVX-512 Band-8 CPU tier.
        {
            std::array<Raw, Count> bg = gate, bu = up, bd = down;
            std::array<hy4x::TrellisLinear, Count> b_gates, b_ups, b_downs;
            for (int i = 0; i < Count; ++i) {
                strata::exl3_band8_permute(gate[size_t(i)].trellis.data(), bg[size_t(i)].trellis.data(), N, N, 48);
                strata::exl3_band8_permute(up[size_t(i)].trellis.data(), bu[size_t(i)].trellis.data(), N, N, 48);
                strata::exl3_band8_permute(down[size_t(i)].trellis.data(), bd[size_t(i)].trellis.data(), N, N, 48);
                b_gates[size_t(i)] = {bg[size_t(i)].trellis.data(), bg[size_t(i)].suh.data(), bg[size_t(i)].svh.data(), N, N, 3, 2, F};
                b_ups[size_t(i)] = {bu[size_t(i)].trellis.data(), bu[size_t(i)].suh.data(), bu[size_t(i)].svh.data(), N, N, 3, 2, F};
                b_downs[size_t(i)] = {bd[size_t(i)].trellis.data(), bd[size_t(i)].suh.data(), bd[size_t(i)].svh.data(), N, N, 3, 2, F};
            }
            hy4x::HipExl3Experts b8_cache(device, 2048u << 20);
            b8_cache.set_band8(true);
            std::vector<uint8_t> b8_bytes(size_t(Count) * one);
            for (int i = 0; i < Count; ++i)
                hy4x::HipExl3Experts::gather_expert(b8_bytes.data() + size_t(i) * one,
                                                    b_gates[size_t(i)], b_ups[size_t(i)], b_downs[size_t(i)]);
            b8_cache.reserve_cache(size_t(Count) * one);
            b8_cache.configure_slots(1, Count, one, 3);
            b8_cache.upload(0, ids, Count, b8_bytes.data(), 3);
            require(b8_cache.verify_bytes(0, ids[0], b8_bytes.data()), "Band-8 uploaded expert differs from its bytes");

            // 6 routes across 3 tokens (with repeated experts so max_grows > 1 is exercised)
            constexpr int RCount = 6, TCount = 3;
            std::vector<float> xin(size_t(TCount) * F);
            for (float& v : xin) v = float(int(next() % 1025) - 512) / 128.f;
            const int r_which[RCount] = {0, 1, 2, 0, 1, 2};
            const int r_exp[RCount] = {0, 0, 0, 1, 2, 3};
            hy4x::DeviceExpert nat_r[RCount], b8_r[RCount];
            for (int r = 0; r < RCount; ++r) {
                nat_r[r] = cache.expert(0, ids[r_exp[r]]);
                b8_r[r] = b8_cache.expert(0, ids[r_exp[r]]);
            }
            cache.begin(nat_r, r_which, xin.data(), F, TCount, RCount, 7.5f);
            std::vector<float> nat_out(size_t(RCount) * F), b8_out(size_t(RCount) * F);
            cache.finish_into(nat_out.data());
            b8_cache.begin(b8_r, r_which, xin.data(), F, TCount, RCount, 7.5f);
            b8_cache.finish_into(b8_out.data());
            size_t b8_diffs = 0;
            for (size_t k = 0; k < nat_out.size(); ++k)
                b8_diffs += std::memcmp(&nat_out[k], &b8_out[k], sizeof(float)) != 0;
            require(b8_diffs == 0, "Band-8 GPU begin/finish differs from Native (" + std::to_string(b8_diffs) + " values)");

            if (kernels::cpu::Exl3CpuMoe::band8_supported()) {
                std::array<kernels::cpu::Exl3CpuMatrix, Count> bcg, bcu, bcd;
                for (int i = 0; i < Count; ++i) {
                    bcg[size_t(i)] = {bg[size_t(i)].trellis.data(), bg[size_t(i)].suh.data(), bg[size_t(i)].svh.data(),
                                      F, F, 3, 0, kernels::cpu::Exl3CpuTrellisLayout::Band8};
                    bcu[size_t(i)] = {bu[size_t(i)].trellis.data(), bu[size_t(i)].suh.data(), bu[size_t(i)].svh.data(),
                                      F, F, 3, 0, kernels::cpu::Exl3CpuTrellisLayout::Band8};
                    bcd[size_t(i)] = {bd[size_t(i)].trellis.data(), bd[size_t(i)].suh.data(), bd[size_t(i)].svh.data(),
                                      F, F, 3, 0, kernels::cpu::Exl3CpuTrellisLayout::Band8};
                }
                kernels::cpu::Exl3CpuMoe b8_tier;
                b8_tier.add_layer(0, bcg.data(), bcu.data(), bcd.data(), Count);
                b8_tier.set_activation_limit(0, 7.5f);
                tier.set_activation_limit(0, 7.5f);
                const int out_slots[RCount] = {0, 1, 2, 3, 4, 5};
                std::vector<float> cpu_nat(size_t(RCount) * F), cpu_b8(size_t(RCount) * F);
                tier.run_rows(0, xin.data(), F, r_exp, r_which, out_slots, RCount, cpu_nat.data(), F);
                b8_tier.run_rows(0, xin.data(), F, r_exp, r_which, out_slots, RCount, cpu_b8.data(), F);
                size_t cpu_diffs = 0;
                for (size_t k = 0; k < cpu_nat.size(); ++k)
                    cpu_diffs += std::memcmp(&cpu_nat[k], &cpu_b8[k], sizeof(float)) != 0;
                require(cpu_diffs == 0, "Band-8 CPU tier differs from Native (" + std::to_string(cpu_diffs) + " values)");
            }
            std::cerr << "Hy4 EXL3 check: Band-8 tile layout on four synthetic K3 experts (grouped multi-row): "
                      << "0 differing bits from Native on device and CPU tier\n";

            // Avx2Swz2 arena layout check: gather_expert and submit_fill unpermute back to exact Native
            // bytes on GPU, and under Isa::Avx2 the CPU tier streams Avx2Swz2 directly with 0 MiB repack cache.
            std::array<Raw, Count> ag = gate, au = up, ad = down;
            std::array<hy4x::TrellisLinear, Count> a_gates, a_ups, a_downs;
            for (int i = 0; i < Count; ++i) {
                strata::exl3_avx2_swz2_permute(gate[size_t(i)].trellis.data(), ag[size_t(i)].trellis.data(), N, N, 3);
                strata::exl3_avx2_swz2_permute(up[size_t(i)].trellis.data(), au[size_t(i)].trellis.data(), N, N, 3);
                strata::exl3_avx2_swz2_permute(down[size_t(i)].trellis.data(), ad[size_t(i)].trellis.data(), N, N, 3);
                a_gates[size_t(i)] = {ag[size_t(i)].trellis.data(), ag[size_t(i)].suh.data(), ag[size_t(i)].svh.data(),
                                      N, N, 3, 2, F, 0, true};
                a_ups[size_t(i)] = {au[size_t(i)].trellis.data(), au[size_t(i)].suh.data(), au[size_t(i)].svh.data(),
                                    N, N, 3, 2, F, 0, true};
                a_downs[size_t(i)] = {ad[size_t(i)].trellis.data(), ad[size_t(i)].suh.data(), ad[size_t(i)].svh.data(),
                                      N, N, 3, 2, F, 0, true};
            }
            std::vector<uint8_t> unperm_bytes(size_t(Count) * one), swz2_arena_bytes(size_t(Count) * one);
            for (int i = 0; i < Count; ++i) {
                hy4x::HipExl3Experts::gather_expert(unperm_bytes.data() + size_t(i) * one,
                                                    a_gates[size_t(i)], a_ups[size_t(i)], a_downs[size_t(i)]);
                auto sg = a_gates[size_t(i)], su_m = a_ups[size_t(i)], sd = a_downs[size_t(i)];
                sg.avx2_swz2 = su_m.avx2_swz2 = sd.avx2_swz2 = false;
                hy4x::HipExl3Experts::gather_expert(swz2_arena_bytes.data() + size_t(i) * one, sg, su_m, sd);
            }
            require(unperm_bytes == bytes, "Avx2Swz2 gather_expert differs from Native bytes");
            hy4x::HipExl3Experts a2_cache(device, 2048u << 20);
            a2_cache.set_arena_avx2_swz2(true);
            a2_cache.reserve_cache(size_t(Count) * one);
            a2_cache.configure_slots(1, Count, one, 3);
            for (int i = 0; i < Count; ++i) a2_cache.submit_fill(0, i, ids[i], swz2_arena_bytes.data() + size_t(i) * one);
            std::vector<std::pair<int, int>> landed_a2;
            a2_cache.drain_fills(landed_a2);
            require(int(landed_a2.size()) == Count && a2_cache.verify_bytes(0, ids[0], bytes.data()),
                    "Avx2Swz2 submit_fill on GPU differs from Native bytes");
        }

        std::cout << "Hy4 EXL3 expert self-test: upload, scalar chain, CPU tier, Band-8 and regrouping checks passed\n";
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Hy4 EXL3 expert self-test: " << e.what() << '\n';
        return false;
    }
}
#endif

// Tag selecting the EXL3 checkpoint constructor of Model.
struct Exl3Checkpoint {};

class Model {
public:
    explicit Model(const std::string& path, const Placement& options) :
        gg(GgufModel::open(path, {std::string(Prefix) + "engram.token_map"})), placement(options) {
        const auto* arch = gg->meta().get("general.architecture");
        require(arch && arch->s == "hy_v4_flash", "expected general.architecture=hy_v4_flash");
        for (const auto& [key, value] : std::initializer_list<std::pair<const char*, int>>{
                 {"block_count", NL}, {"embedding_length", H}, {"vocab_size", Vocab}, {"attention.head_count_kv", 1},
                 {"attention.key_length", Kr+R}, {"attention.value_length", Kr}, {"attention.key_length_mla", NoR+R},
                 {"attention.value_length_mla", V}, {"attention.kv_lora_rank", Kr}, {"attention.q_lora_rank", Qr},
                 {"rope.dimension_count", R}, {"attention.sliding_window", Window}, {"attention.indexer.key_length", I},
                 {"attention.indexer.head_count", IH}, {"attention.indexer.kpool", Group},
                 {"attention.indexer.kpool_select_tail", 1}, {"leading_dense_block_count", 1},
                 {"expert_count", E}, {"expert_used_count", Top}, {"expert_latent_length", F},
                 {"expert_feed_forward_length", F}, {"expert_shared_count", 1}, {"expert_gating_func", 2},
                 {"expert_weights_norm", 1}, {"hyper_connection.count", HC}, {"ple.ngram_size", 3},
                 {"ple.heads_per_ngram", EN/2}, {"embedding_length_per_layer_input", EH}})
            require(val(key) == value, std::string("unsupported ") + key);
        const auto* mrope = gg->meta().get(std::string(Prefix) + "rope.dimension_sections");
        require(!mrope, "only the text RoPE format is supported");
        const float top_k = val("attention.indexer.top_k");
        require(top_k == 2048, "unsupported indexer top-k");
        max_groups = int(top_k) / Group - 1;
        eps = val("attention.layer_norm_rms_epsilon");
        hc_eps = val("hyper_connection.epsilon");
        hc_mag = val("hyper_connection.magnitude");
        freq = val("rope.freq_base");
        freq_swa = val("rope.freq_base_swa");
        route_scale = val("expert_weights_scale");
        require(val("feed_forward_length") == 13824 && val("context_length") == 1048576, "unsupported geometry");
        dense_ff = 13824;
        require(eps > 0 && hc_eps > 0 && freq > 0 && freq_swa > 0 && route_scale > 0 && hc_mag > 0,
                "invalid normalization, RoPE or routing parameters");
        const auto& a = array("attention.head_count", NL);
        const auto& s = array("attention.sliding_window_pattern", NL);
        const auto& idx = array("attention.indexer.types", NL);
        const auto& cl = array("swiglu_clamp_exp", NL);
        const auto& em = array("ple.layers", 4);
        const auto& mp = array("engram.token_map", Vocab);
        for (const auto& v : mp) token_map.push_back(v.u);
        const auto pad_id = meta("engram.pad_token_id").u;
        require(pad_id < Vocab, "invalid Engram pad token");
        pad = token_map[pad_id];
        for (const auto& v : array("ple.layer_multipliers", em.size()*3)) mult.push_back(v.u);
        for (const auto& v : array("ple.head_offsets", em.size()*EN)) offs.push_back(v.u);
        for (const auto& v : array("ple.head_vocab_sizes", em.size()*EN)) primes.push_back(v.u);
        uint64_t erows = 0;
        for (size_t i = 0; i < primes.size(); ++i) {
            require(primes[i] > 1 && primes[i] <= INT32_MAX && offs[i] <= INT32_MAX - primes[i],
                    "invalid Engram bucket");
            erows = std::max(erows, offs[i] + primes[i]);
        }
#ifdef STRATA_HY4_HIP
        if (placement.gpu >= 0) {
            size_t device_bytes = 0;
            for (size_t i = 0; i < gg->size(); ++i)
                for (const auto& t : gg->shard(i).tensors())
                    if (dense_gpu(t)) device_bytes += size_t(tensor_payload_bytes(t));
            hip = std::make_unique<hy4::HipDense>(placement.gpu, device_bytes + cache_bytes(placement.main_slots));
            hip->set_expert_stats(&profiler.experts);
            if (placement.peer >= 0) {
                peer = std::make_unique<hy4::HipDense>(placement.peer, cache_bytes(placement.peer_slots));
                peer->set_expert_stats(&profiler.experts);
            }
        }
#else
        require(placement.gpu < 0, "this build has no HIP support");
#endif
        engram_table = tensor("per_layer_token_embd.weight", {EH, erows}, {20});
        // Engram hashes hit isolated rows; filesystem readahead around each
        // bucket doesn't help and displaces useful expert pages.
#if !defined(_WIN32)
        const size_t page = size_t(sysconf(_SC_PAGESIZE));
        if (page && page != size_t(-1)) {
            const size_t addr = reinterpret_cast<size_t>(engram_table.data);
            const size_t begin = (addr / page + 1) * page;
            const size_t end = (addr + engram_table.stride * size_t(engram_table.rows)) / page * page;
            if (end > begin) (void)madvise(reinterpret_cast<void*>(begin), end-begin, MADV_RANDOM);
        }
#endif
        tok = tensor("token_embd.weight", {H, Vocab}, {8});
        output = tensor("output.weight", {H, Vocab}, {30});
        output_norm = tensor("output_norm.weight", {H}, {0});
        output_mix = mix("output_hc", true);
        if (const auto* eos = gg->meta().get("tokenizer.ggml.eos_token_id"); eos && eos->u < Vocab)
            eos_id = int(eos->u);
        for (size_t i = 0; i < em.size(); ++i) {
            require(em[i].u < NL && (i == 0 || em[i].u > em[i-1].u), "invalid Engram layer order");
            layer[em[i].u].engram = int(i);
        }
        for (int i = 0; i < NL; ++i) {
            auto& l = layer[i];
            require(s[i].u <= 1 && idx[i].u == 1 - s[i].u && a[i].u == (s[i].u ? 64 : 32),
                    "unsupported head/attention pattern at layer " + std::to_string(i));
            l.sliding = s[i].u != 0;
            l.heads = int(a[i].u);
            l.clamp = float(cl[i].num());
            require(l.clamp > 0, "invalid routed SwiGLU clamp");
            load_layer(i);
        }
        // The DFly drafter attaches to the target's sparse indexer at these layers.
        draft_of_.fill(-1);
        for (int i = 0; i < 5; ++i) {
            const int L = hy4dfly::kTargetLayers[i];
            require(L >= 0 && L < NL && !layer[L].sliding,
                    "the DFly drafter needs a sparse indexer at layer " + std::to_string(L));
            draft_of_[L] = i;
        }
#ifdef STRATA_HY4_HIP
        if (placement.main_slots || placement.peer_slots) populate_caches();
#endif
        if (placement.warm_all) warm_arena();
    }

    // The EXL3 checkpoint directory (hy4_exl3.hpp): the same arithmetic over the pack's tensors,
    // decoded where they are.  Opt-in: a FILE keeps selecting the GGUF constructor above.
    explicit Model(const std::string& dir, const Exl3Checkpoint&, const Placement& options) : placement(options) {
#ifdef STRATA_HY4_EXL3
        load_exl3(dir);
#else
        (void)dir;
        require(false, "this build was configured without EXL3 checkpoint support (STRATA_HY4_EXL3)");
#endif
    }

    Vec eval(int token, bool logits) {
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        flush_pending_adapt();
#endif
        WallScope wall(profiler);
        const int pos = int(history.size());
        require(pos < 1048576 && token >= 0 && token < Vocab, "position or token ID out of range");
        history.push_back(token);
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (gpu) return gpu_eval(&token, 1, pos, logits, nullptr);
#endif
        Vec x(H*HC);
        tok.row(size_t(token), x.data());
        for (int i = 1; i < HC; ++i) std::copy_n(x.data(), H, x.data() + i*H);
        for (auto& l : layer) {
            if (l.engram >= 0) { ProfileScope scope(profiler, profiler.phase->engram); engram(l, x, pos); }
            float post[HC];
            auto cur = l.attn_mix.reduce(x, eps, hc_eps, hc_mag, post);
            norm(cur, l.an, eps);
            Vec att;
            { ProfileScope scope(profiler, profiler.phase->attn); att = attention(l, cur, pos); }
            norm(att, l.an_post, eps);
            Mix::add(x, att, post);

            cur = l.ffn_mix.reduce(x, eps, hc_eps, hc_mag, post);
            norm(cur, l.fn, eps);
#ifdef STRATA_HY4_HIP
            auto y = placement.fused_ffn && l.dense.gate.device ? l.dense.run_fused(cur, INFINITY)
                                                                : l.dense.run(cur);
#else
            auto y = l.dense.run(cur);
#endif
            if (l.experts.gate.data) {
                Vec r;
                { ProfileScope scope(profiler, profiler.phase->moe); r = moe(l, cur); }
                for (int j = 0; j < H; ++j) y[j] += r[j];
            }
            norm(y, l.fn_post, eps);
            Mix::add(x, y, post);
        }
        if (!logits) return {};
        Vec result;
        {
            ProfileScope scope(profiler, profiler.phase->head);
            auto y = output_mix.reduce(x, eps, hc_eps, hc_mag, nullptr);
            norm(y, output_norm, eps);
            if (spec_active_) anchor_hidden_ = y;  // the anchor row's final-normed head input
#ifdef STRATA_HY4_HIP
            result = mul(output, y, &profiler.head);
#else
            result = mul(output, y);
#endif
        }
        journal_logits(int(history.size()) - 1, token, result.data(), int(result.size()),
                      context_hash(history, int(history.size()) - 1));
        return result;
    }

    using PrefillProgressFn = std::function<bool(size_t done, size_t total, double elapsed_ms)>;

    Vec prefill(const std::vector<int>& prompt, int width, const PrefillProgressFn* on_chunk = nullptr) {
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        flush_pending_adapt();
        if (can_batched_prefill(prompt.size(), width))
            return gpu_batched_prefill(prompt, std::min(width, hy4p::kMaxChunk), on_chunk);
#endif
        const auto t0 = std::chrono::steady_clock::now();
        const int step_w = std::min(width, MaxBatch);
        Vec result;
        for (size_t i = 0; i < prompt.size(); i += size_t(step_w)) {
            const int n = int(std::min(size_t(step_w), prompt.size() - i));
            const bool last = i + size_t(n) == prompt.size();
            result = n == 1 ? eval(prompt[i], last) : eval_batch(prompt.data() + i, n, last);
            if (on_chunk && *on_chunk) {
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                if (!(*on_chunk)(i + size_t(n), prompt.size(), ms)) return {};
            }
        }
        return result;
    }

    // Clears per-conversation KV / sparse-indexer / DFly2 state while keeping all weights, the
    // 52 GiB Band-8 RAM arena, and GPU expert caches resident across `--serve` requests.
    void reset_session() {
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        flush_pending_adapt();
        if (expert_adapt) {
            for (float& u : adapt.usage) u *= 0.5f;
        }
#endif
        history.clear();
        anchor_hidden_.clear();
        for (auto& p : pick_) p.clear();
        for (auto& rp : row_pick_) rp.clear();
        row_hidden_.clear();
        for (auto& l : layer) {
            l.kv.clear();
            l.pooled.clear();
            l.index_v.fill(0.f);
            l.index_g.fill(0.f);
        }
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (gpu) gpu->reset_kv();
#endif
        spec_ctrl_ = SpecBlockController{};
    }

    // Exact prefix match against the currently resident KV state (only when the entire resident
    // `history` is a strict prefix of `prompt`, preserving causal SWA ring & indexer invariants).
    size_t match_resident_prefix(const std::vector<int>& prompt) const {
        if (history.empty() || history.size() >= prompt.size()) return 0;
        if (std::equal(history.begin(), history.end(), prompt.begin())) return history.size();
        return 0;
    }

    size_t history_len() const { return history.size(); }

    struct ServeStats {
        std::array<uint64_t, 3> routed{};
        uint64_t spec_accepted = 0, spec_proposals = 0;
        int main_slots = 0, peer_slots = 0;
        size_t arena_mib = 0, vram_free_mib = 0;
    };
    ServeStats serve_stats() const {
        ServeStats s{};
        s.routed = routed;
        s.spec_accepted = spec_metrics_.accepted;
        s.spec_proposals = spec_metrics_.proposals;
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        s.main_slots = expert_slots[0];
        s.peer_slots = expert_slots[1];
        if (exl3 && exl3->arena_staged()) s.arena_mib = exl3->arena_bytes() >> 20;
        if (gpu) s.vram_free_mib = gpu->free_bytes() >> 20;
#endif
#ifdef STRATA_HY4_HIP
        if (!s.vram_free_mib && hip) s.vram_free_mib = hip->free_bytes() >> 20;
#endif
        return s;
    }

    int eos_id = -1;
    // --dump-logits: the GPU-resident forward copies every logits row back instead of the argmax.
    void dump_logits_to_file(bool on) {
        want_window_logits_ = on;
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        dump_logits = on;
#endif
    }
    void begin_decode_timing() {
        profiler.next_phase();
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        io_at_prefill = storage_read_bytes();
        if (gpu) gpu->reset_profile();
#endif
    }
    void report_vram() const {
#ifdef STRATA_HY4_HIP
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (!hip && !gpu) return;
        const size_t main_free = gpu ? gpu->free_bytes() : hip->free_bytes();
#else
        if (!hip) return;
        const size_t main_free = hip->free_bytes();
#endif
        std::cerr << "Hy4 VRAM after setup: main " << (main_free >> 20) << " MiB free";
        if (peer) std::cerr << ", peer " << (peer->free_bytes() >> 20) << " MiB free";
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (gpu) std::cerr << " (GPU-resident forward: " << (gpu->device_bytes() >> 20) << " MiB, " << (gpu->free_bytes() >> 20) << " MiB free)";
        if (exl_gpu) std::cerr << " (EXL3 trellis workspace: " << (exl_gpu->free_bytes() >> 20) << " MiB free)";
        for (int d = 0; d < 2; ++d)
            if (expert_dev[d] && expert_slots[size_t(d)] > 0)
                std::cerr << ", expert cache on device " << (d ? placement.peer : placement.gpu) << ' '
                          << (expert_dev[d]->free_bytes() >> 20) << " MiB free";
#endif
        std::cerr << '\n';
#endif
    }

    // ---- speculative decoding (--draft; opt-in) ----
    // Loads the DFly2 drafter from the official BF16 sidecar file or from the EXL3 checkpoint
    // directory that holds the same weights (Drafter::load_auto), and checks the target geometry
    // the drafter assumes (sparse indexer layers 25/29/33/37/41).
    bool load_drafter(const std::string& path, int block, int threads, std::string& err);
    bool spec_ready() const { return (drafter_ && drafter_->loaded()) || gpu_dfly_active_; }
    bool gpu_dfly_active() const { return gpu_dfly_active_; }
    struct SpecMetrics {
        uint64_t rounds = 0, proposals = 0, accepted = 0, bonus = 0, perfect = 0;
        double draft_ms = 0, verify_ms = 0;
    };
    // One anchor-inclusive round (hy4_verify.hpp: Pending, open_round, plan_round).  The pending
    // anchor is window row 0 at position history.size(): emitted, not yet evaluated.  The drafter
    // reads the published row before it; one eval_batch scores [anchor, drafts]; the verdict keeps
    // window rows 0..keep-1, which is what serial decode leaves, and the rows past keep are
    // uncounted; the accepted drafts, then the bonus, are emitted and the bonus is the next
    // anchor, with no serial eval of its own.  Returns the ids the round emits (none when the
    // anchor is the final token); sets stop, and why, when the loop ends.
    using WindowChoiceFn = std::function<void(int n_drafts, const int* draft,
                                              const float* row_logits, int* choice_out)>;
    std::vector<int> spec_round(const hy4v::Pending& pending, int64_t cap, bool& stop, hy4v::Pending& next,
                                hy4v::Stop& why, const WindowChoiceFn* sample_fn = nullptr);
    const SpecMetrics& spec_metrics() const { return spec_metrics_; }
    void report() const {
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (exl3) storage_report();
#endif
        if (spec_block_auto_ && spec_metrics_.rounds > 0) {
            uint64_t weighted = 0;
            for (int w = 2; w <= 6; ++w) weighted += uint64_t(w) * spec_ctrl_.hist[size_t(w)];
            char line[256];
            std::snprintf(line, sizeof line,
                          "Hy4 spec auto-block: mean width %.2f (b2: %llu, b3: %llu, b4: %llu, b5: %llu, b6: %llu)\n",
                          double(weighted) / double(spec_metrics_.rounds),
                          (unsigned long long)spec_ctrl_.hist[2], (unsigned long long)spec_ctrl_.hist[3],
                          (unsigned long long)spec_ctrl_.hist[4], (unsigned long long)spec_ctrl_.hist[5],
                          (unsigned long long)spec_ctrl_.hist[6]);
            std::cerr << line;
        }
        if (verify_dfly_gpu_ && dfly_parity_.rounds > 0) {
            char line[384];
            std::snprintf(line, sizeof line,
                          "Hy4 DFly2 GPU vs CPU check: %llu rounds, step-0 hidden cosine %.6f (max rel L2 %.5f), "
                          "step-0 top-1 draft match %llu/%llu (%.1f%%), all-steps match %llu/%llu (%.1f%%)\n",
                          (unsigned long long)dfly_parity_.rounds,
                          dfly_parity_.cos_sum / double(dfly_parity_.rounds),
                          dfly_parity_.max_rel_l2,
                          (unsigned long long)dfly_parity_.step0_match, (unsigned long long)dfly_parity_.rounds,
                          100.0 * double(dfly_parity_.step0_match) / double(dfly_parity_.rounds),
                          (unsigned long long)dfly_parity_.all_match,
                          (unsigned long long)std::max<uint64_t>(1, dfly_parity_.all_proposals),
                          100.0 * double(dfly_parity_.all_match) / double(std::max<uint64_t>(1, dfly_parity_.all_proposals)));
            std::cerr << line;
        }
        if (routed[0] + routed[1] + routed[2])
            std::cerr << "Hy4 expert routes: host " << routed[0] << ", main " << routed[1]
                      << ", peer " << routed[2] << '\n';
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (exl3 && expert_cache) {
            const double all = double(routed[0] + routed[1] + routed[2]);
            char line[384];
            std::snprintf(line, sizeof line, "Hy4 EXL3 expert routes: %.2f%% of %.0f selections on the CPU tier, %.2f%% on the main GPU, %.2f%% on the peer\n",
                          100.0 * double(routed[0]) / all, all, 100.0 * double(routed[1]) / all, 100.0 * double(routed[2]) / all);
            std::cerr << line;
            if (placement.verify_experts) {
                std::snprintf(line, sizeof line, "Hy4 EXL3 expert parity: %llu GPU routes in %llu layer calls against the CPU tier, worst relative error %.5g (tolerance %.2g); combined outputs stayed within their bounds; %llu CPU-tier rows were the same bits in the split and the all-route jobs\n",
                              (unsigned long long)expert_parity.routes, (unsigned long long)expert_parity.calls, expert_parity.worst, kExpertTierTolerance,
                              (unsigned long long)expert_parity.host);
                std::cerr << line;
            }
        } else
#endif
        if (placement.verify_experts)
            std::cerr << "Hy4 expert parity: maximum absolute GPU/CPU difference " << expert_max_delta << '\n';
        if (!placement.record.empty()) {
            std::ofstream out(placement.record);
            out << "strata-hy4-routes-v1\n";
            for (int l = 1; l < NL; ++l)
                for (int e = 0; e < E; ++e) out << counts[l][e] << (e+1 == E ? '\n' : ' ');
            out.close();
            require(bool(out), "could not save route profile " + placement.record);
        }
    }

    // ---- EXL3 checkpoint directory ----
#ifdef STRATA_HY4_EXL3
    // The CPU reconstruction of real tensors against the hashes an independent audit computed from
    // the same tensors with the numpy specification: bit level, both bitrates, the padded kv_a.
    std::string verify_exl3_reconstruction() const {
        const auto e0 = exl3->expert(1, 0), e511 = exl3->expert(1, 511);
        const TrellisLinear kv_b_trellis = exl3->find_linear("model.layers.0.self_attn.kv_b_proj");
        struct Known { const char* name; const TrellisLinear* linear; const char* hash; };
        const std::vector<Known> known = {
            {"model.layers.0.self_attn.q_a_proj", layer[0].q_a.exl, "771bc6d7bd7a5ef3"},
            {"model.layers.0.self_attn.q_b_proj", layer[0].q_b.exl, "057d13f7e63c0623"},
            {"model.layers.0.self_attn.kv_a_proj_with_mqa", layer[0].kv_a.exl, "73e264fd836bed7a"},
            {"model.layers.0.self_attn.kv_b_proj", &kv_b_trellis, "9e409468510e844c"},
            {"model.layers.0.self_attn.linear_gate", layer[0].gate.exl, "02ca02e44e7419b9"},
            {"model.layers.0.self_attn.o_proj", layer[0].out.exl, "4ad6c0f41126bee2"},
            {"model.layers.0.self_attn.compressed_indexer.query_projection", layer[0].iq.exl, "3fa13e0c3d9566f9"},
            {"model.layers.0.mlp.gate_proj", layer[0].dense.gate.exl, "bf094b443979d0ab"},
            {"model.layers.0.mlp.up_proj", layer[0].dense.up.exl, "e2716ad3bf98ba46"},
            {"model.layers.0.mlp.down_proj", layer[0].dense.down.exl, "b27c2ca52fd3b663"},
            {"model.layers.1.mlp.shared_experts.gate_proj", layer[1].dense.gate.exl, "edd9763f7e8e304c"},
            {"model.layers.1.mlp.shared_experts.up_proj", layer[1].dense.up.exl, "7a1e78806f66f13c"},
            {"model.layers.1.mlp.shared_experts.down_proj", layer[1].dense.down.exl, "b3de6e56df7bce63"},
            {"model.layers.1.mlp.routed_expert_down_proj", layer[1].latent_down.exl, "863a1d62ee239344"},
            {"model.layers.1.mlp.routed_expert_up_proj", layer[1].latent_up.exl, "f8fbc6d43a5f6837"},
            {"model.layers.1.mlp.experts.0.gate_proj", &e0.gate, "8741b3c6a8852a4e"},
            {"model.layers.1.mlp.experts.0.up_proj", &e0.up, "715a28dcf99942d6"},
            {"model.layers.1.mlp.experts.0.down_proj", &e0.down, "f005edbc9cb6be0d"},
            {"model.layers.1.mlp.experts.511.gate_proj", &e511.gate, "39303ad3bc80a352"},
            {"model.layers.1.mlp.experts.511.down_proj", &e511.down, "01d98acc4eea5f35"},
            {"lm_head", output.exl, "0f2243a35ea6a356"},
        };
        std::ostringstream out;
        int bad = 0;
        for (size_t i = 0; i < known.size(); ++i) {
            const std::string got = reconstruction_hash(*known[size_t(i)].linear);
            if (got != known[i].hash) {
                ++bad;
                out << "Hy4 EXL3 check: " << known[i].name << " reconstructs to hash " << got << ", the audit's "
                    << "value is " << known[i].hash << '\n';
            }
        }
        out << "Hy4 EXL3 check: CPU reconstruction of " << known.size() - bad << " of " << known.size()
            << " real tensors hashes to the independent audit's values\n";
        require(bad == 0, "the CPU reconstruction does not match the audit's hashes");
        return out.str();
    }
    // The rows the runner's Engram hash gives for the first six positions of a fixed prompt in
    // every table, against the audit's values (the constants above), then sixteen of those rows
    // decoded from the real file against the audit's decoded values.
    std::string verify_exl3_engram() const {
        require(exl3 && exl3->engram().size() == 4 && mult.size() == 4 * 3 && primes.size() == 4 * EN,
                "the Engram known-answer values are for a pack with four Engram modules");
        require(mult[0] == 81853575799317ull && mult[1] == 39690085502883ull && mult[2] == 24229915018165ull,
                "the Engram known-answer values are for another model's hash multipliers");
        const auto id = [&](int p) { return p >= 0 ? token_map[size_t(kKnownPrompt[p])] : pad; };
        const std::array<const uint64_t*, 4> tables = {kKnownRows1, kKnownRows11, kKnownRows21, kKnownRows31};
        size_t checked = 0;
        for (size_t e = 0; e < tables.size(); ++e)
            for (int pos = 0; pos < kKnownPositions; ++pos) {
                uint64_t h = id(pos) * mult[e*3];
                for (int n = 1; n <= 2; ++n) {
                    h ^= id(pos - n) * mult[e*3 + n];
                    for (int j = (n-1)*EN/2; j < n*EN/2; ++j) {
                        const size_t c = e*EN + j;
                        const uint64_t row = engram_row(h, primes[c], offs[c]);
                        const uint64_t want = tables[e][size_t(pos)*EN + j];
                        require(row == want, "Engram head " + std::to_string(j) + " of position " + std::to_string(pos) +
                                                 " in table " + std::to_string(e) + " is row " + std::to_string(row) +
                                                 ", the audit's value is " + std::to_string(want));
                        ++checked;
                    }
                }
            }
        const Tensor& table = layer[exl3->engram()[0].layer].engram_table;
        float values[EH];
        for (int h = 0; h < EN; ++h) {
            table.row(kKnownDecodedRows[size_t(h)], values);
            for (int j = 0; j < 8; ++j)
                require(values[j] == kKnownDecoded[size_t(h)*8 + j],
                        "Engram row " + std::to_string(kKnownDecodedRows[size_t(h)]) + " decodes to " +
                            std::to_string(values[j]) + " at " + std::to_string(j) + ", the audit's value is " +
                            std::to_string(kKnownDecoded[size_t(h)*8 + j]));
        }
        std::ostringstream out;
        out << "Hy4 EXL3 check: Engram known-answer values: " << checked << " row ids across " << tables.size()
            << " tables and " << EN * 8 << " decoded values of engram.layers.1 match the independent audit\n";
        return out.str();
    }
    // What served the token, for the final report.
    std::string exl3_report() const {
        if (!exl3) return {};
        const auto s = exl3->experts().stats();
        static const char* const isa[] = {"scalar", "avx2", "avx512bw", "avx512vnni", "avx512vbmi"};
        std::ostringstream out;
#ifdef STRATA_HY4_HIP
        out << "Hy4 EXL3: dense projections "
            << (gpu ? "in the GPU-resident forward on HIP device " + std::to_string(placement.gpu) + " (" +
                          std::to_string(exl3->trellis_bytes() >> 20) + " MiB trellis through fdot2; kv_b and the Engram projections planar Q8_0)"
                   : exl_gpu ? "on HIP device " + std::to_string(placement.gpu) + " (" +
                                     (hy4x::HipExl3::multirow() ? "row-tiled fp32" : "scalar fp16") + " GEMV, " +
                                     std::to_string(exl3->trellis_bytes() >> 20) + " MiB trellis and " +
                                     std::to_string(exl3->dense_bytes() >> 20) + " MiB BF16 resident)"
                             : "on the scalar CPU reference")
            << "; ";
#else
        out << "Hy4 EXL3: dense projections on the scalar CPU reference; ";
#endif
        if (exl3->arena_staged())
            out << "Hy4 EXL3: routed experts read from the owned RAM arena (" << (exl3->arena_bytes() >> 30) << " GiB"
                << (s.cache_bytes ? ", " + std::to_string(s.cache_bytes >> 20) + " MiB repack cache beside it" : "")
                << ")\n";
        out << "routed experts on the CPU tier (" << isa[std::clamp(int(s.isa), 0, 4)] << ", " << s.threads
            << " threads): " << s.calls << " layer calls, " << s.rows << " expert selections, " << s.native_reads
            << " native chunks, " << s.repack_fills << " repacks (" << s.repack_evictions << " evictions, cache "
            << (s.cache_bytes >> 20) << " MiB), " << s.ms << " ms service, " << s.trellis_gb << " GB trellis read\n";
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        for (int d = 0; d < 2; ++d) {
            if (!expert_dev[d] || expert_slots[size_t(d)] <= 0) continue;
            const auto& u = expert_use[size_t(d)];
            out << "Hy4 EXL3: " << (d ? "peer" : "main") << " device " << (d ? placement.peer : placement.gpu)
                << " cached " << (expert_dev[d]->cached_bytes() >> 20) << " MiB of experts (" << expert_slots[size_t(d)]
                << " per MoE layer): " << u.chains << " FFN chains, " << u.routes << " routes (" << u.shared
                << " in layer calls the CPU tier shared)\n";
        }
        if (gpu) {
            const auto sp = gpu->step_profile();
            out << "Hy4 GPU: resident forward: " << (gpu->device_bytes() >> 20) << " MiB on device " << placement.gpu
                << "; " << streamed_experts << " cold experts streamed to GPU0 scratch (" << streamed_routes
                << " routes)";
            if (sp.steps > 0) {
                char pbuf[256];
                std::snprintf(pbuf, sizeof pbuf,
                              "; decode forward (%llu calls): GPU0 dense+attn+router %.2f ms/call, MoE host+peer %.2f ms/call, head+sync %.2f ms/call",
                              (unsigned long long)sp.steps,
                              sp.router_wait_ms / double(sp.steps),
                              sp.moe_host_ms / double(sp.steps),
                              sp.tail_sync_ms / double(sp.steps));
                out << pbuf;
            }
            out << '\n';
        }
        if (expert_adapt) {
            const auto& a = adapt;
            char line[640];
            std::snprintf(line, sizeof line,
                          "Hy4 EXL3: runtime placement: %llu layer calls, %llu compulsory fills, %llu replacement rounds "
                          "and %llu replacements, %llu fills published (%zu MiB moved), %.1f ms of host decisions; routes "
                          "prompt CPU %llu / main %llu / peer %llu, decode CPU %llu / main %llu / peer %llu; "
                          "main %llu, peer %llu fills submitted; speculative windows %llu, rows fed %llu, not fed %llu\n",
                          (unsigned long long)std::accumulate(a.windows.begin(), a.windows.end(), uint64_t(0)),
                          (unsigned long long)a.compulsory, (unsigned long long)a.rounds, (unsigned long long)a.swaps,
                          (unsigned long long)a.published,
                          (size_t)((expert_dev[0] ? expert_dev[0]->fill_bytes() : 0) +
                                   (expert_dev[1] ? expert_dev[1]->fill_bytes() : 0)) >> 20,
                          a.submit_ms,
                          (unsigned long long)a.routes[0][0], (unsigned long long)a.routes[0][1], (unsigned long long)a.routes[0][2],
                          (unsigned long long)a.routes[1][0], (unsigned long long)a.routes[1][1], (unsigned long long)a.routes[1][2],
                          (unsigned long long)(expert_dev[0] ? expert_dev[0]->fills_submitted() : 0),
                          (unsigned long long)(expert_dev[1] ? expert_dev[1]->fills_submitted() : 0),
                          (unsigned long long)a.spec_windows, (unsigned long long)a.spec_fed, (unsigned long long)a.spec_unfed);
            out << line;
        }
#endif
        return out.str();
    }
    bool exl3_gpu_loaded() const {
#ifdef STRATA_HY4_HIP
        return exl_gpu != nullptr;
#else
        return false;
#endif
    }
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
    // --verify-experts at the end of a run: land every fill, check ownership and counters, read back.
    void final_slot_check();
    // The end of a run with the runtime placement: land every fill, then the summary line that closes
    // --adapt-log.  Nothing to do without --expert-adapt.
    void settle_placement();
#endif
#endif
    // One line for --check: what the pack holds, as the loader validated it.
    std::string summary() const {
#ifdef STRATA_HY4_EXL3
        if (exl3) {
            int moe = 0;
            for (uint8_t m : exl3->config().moe) moe += m != 0;
            std::ostringstream out;
            out << "Hy4 EXL3: validated " << NL << " text layers and " << exl3->engram().size() << " Engram modules: "
                << "dense trellis " << (exl3->trellis_bytes() >> 20) << " MiB, BF16 matrices "
                << (exl3->dense_bytes() >> 20) << " MiB, host copies " << (exl3->materialized_bytes() >> 20)
                << " MiB, " << moe * E << " routed experts on the CPU tier, token map " << token_map.size();
            return out.str();
        }
#endif
        return {};
    }
#ifdef STRATA_HY4_EXL3
    // --verify-exl3: the pack through what serves it.  First the Engram known-answer values (the
    // rows the hash must give and sixteen of them decoded from the file; an independent audit's
    // numbers, above), then with a GPU the real tensors through the kernels against the scalar CPU
    // reference.  Prints each measurement; throws when one fails.
    bool verify_exl3() {
        // The reconstruction hashes and the Engram values are those of the audited 3.08 bpw pack;
        // another pack is checked through the kernels only.
        if (exl3->audited_pack()) {
            std::cerr << verify_exl3_reconstruction();
            std::cerr << verify_exl3_engram();
        } else {
            std::cerr << "Hy4 EXL3 check: not the audited 3.08 bpw pack (its files differ in name or size), "
                         "so the known-answer checks were skipped\n";
        }
#ifdef STRATA_HY4_HIP
        if (exl_gpu) {
            verify_exl3_gpu();
            // With the expert caches on, the kernels of each device on its own cached experts.
            if (expert_dev[0] || expert_dev[1]) verify_exl3_expert_caches();
            return true;
        }
        std::cerr << "Hy4 EXL3 check: no --gpu, the kernel checks were skipped\n";
        return false;
#else
        std::cerr << "Hy4 EXL3 check: this build has no HIP support, the kernel checks were skipped\n";
        return false;
#endif
    }
#endif
#ifdef STRATA_HY4_HIP
    // The kernel checks: real trellis linears through the device GEMV (eight rows against one at a
    // time, and both against the scalar decode), kv_b's BF16 halves through the per-head GEMV
    // against the host rows, and four routed experts through the CPU tier against the scalar chain.
    void verify_exl3_gpu() {
#ifdef STRATA_HY4_EXL3
        require(exl3_gpu_loaded(), "the EXL3 GPU checks need --gpu");
        struct Spec { const char* name; const Tensor* t; };
        const Layer& l0 = layer[0];
        const Layer& l1 = layer[1];
        const Spec specs[] = {{"layers.0.self_attn.q_a_proj", &l0.q_a},
                              {"layers.0.self_attn.kv_a_proj_with_mqa (576 of 640 outputs)", &l0.kv_a},
                              {"layers.0.compressed_indexer.query_projection", &l0.iq},
                              {"layers.1.shared_experts.gate_proj", &l1.dense.gate},
                              {"layers.1.mlp.routed_expert_up_proj", &l1.latent_up},
                              {"lm_head", &output}};
        uint64_t seed = 0x243F6A8885A308D3ull;
        const auto next = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return int(seed >> 33); };
        for (const auto& spec : specs) {
            const Tensor& t = *spec.t;
            require(t.type == kExl3 && t.exl_device, std::string("not an uploaded trellis linear: ") + spec.name);
            const auto& L = *t.exl;
            const int in = L.in(), out = L.out, stored = L.nj * 16;
            // fp16-exact activations: the scalar reference takes fp16, so both start from the same numbers.
            Vec x(size_t(MaxBatch) * in), one(size_t(MaxBatch) * out), many(size_t(MaxBatch) * out);
            for (float& v : x) v = float(next() % 513 - 256) / 16.f;
            for (int r = 0; r < MaxBatch; ++r)
                exl_gpu->gemv(*t.exl_device, out, x.data() + size_t(r) * in, one.data() + size_t(r) * out, 1);
            exl_gpu->gemv(*t.exl_device, out, x.data(), many.data(), MaxBatch);
            int mismatches = 0;
            for (size_t i = 0; i < one.size(); ++i) mismatches += std::memcmp(&one[i], &many[i], 4) != 0;
            std::vector<uint16_t> x16(x.size());
            for (size_t i = 0; i < x.size(); ++i) x16[i] = kernels::f16_from_f32(x[i]);
            std::vector<float> ref(size_t(MaxBatch) * stored);
            kernels::cpu::exl3_folded_gemv(L.trellis, L.ki, L.nj, L.bits, kernels::cpu::Exl3Codebook(L.cb), L.suh,
                                           L.svh, x16.data(), MaxBatch, ref.data(), L.frac);
            double err = 0, norm = 0, peak = 0;
            bool finite = true;
            for (int r = 0; r < MaxBatch; ++r)
                for (int o = 0; o < out; ++o) {
                    const double a = one[size_t(r) * out + o], b = ref[size_t(r) * stored + o];
                    finite &= std::isfinite(one[size_t(r) * out + o]);
                    err += (a - b) * (a - b);
                    norm += b * b;
                    peak = std::max(peak, std::abs(b));
                }
            const double rel = std::sqrt(err / norm);
            std::cerr << "Hy4 EXL3 check: " << spec.name << " " << in << "x" << out << " K" << L.bits << ": an 8-row "
                         << (hy4x::HipExl3::multirow() ? "row-tiled" : "scalar") << " GPU product against the same "
                         << MaxBatch << " rows one at a time, " << mismatches << " differing outputs of " << one.size()
                         << "; GPU against the scalar CPU decode: relative error " << rel << " (reference peak "
                         << peak << ")\n";
            // Strata's own parity tests hold this kernel class to 1e-2 against the scalar decode; on this
            // pack every tensor measured 2.1e-4, so a tenfold margin is kept.
            require(finite && mismatches == 0 && rel < 1e-3, std::string("EXL3 GPU product failed its check: ") + spec.name);
        }
        {   // kv_b's halves through project_heads: the per-head device GEMV against the host BF16 rows
            const int heads = l0.heads;
            const auto check = [&](const char* name, const Tensor& t, int stride, int out) {
                Tensor host = t;
                host.device = nullptr;
                host.hip = nullptr;
                Vec in(size_t(heads) * stride), gpu(size_t(heads) * out), cpu(size_t(heads) * out);
                for (float& v : in) v = float(next() % 513 - 256) / 16.f;
                project_heads(t, in.data(), stride, gpu.data(), heads);
                project_heads(host, in.data(), stride, cpu.data(), heads);
                double err = 0, norm = 0;
                for (size_t i = 0; i < gpu.size(); ++i) {
                    err += double(gpu[i] - cpu[i]) * (gpu[i] - cpu[i]);
                    norm += double(cpu[i]) * cpu[i];
                }
                const double rel = std::sqrt(err / norm);
                std::cerr << "Hy4 EXL3 check: layers.0." << name << " (BF16, " << heads << " heads of " << out << "x"
                          << t.cols << ", input rows of stride " << stride << "): device per-head GEMV against the host "
                          << "rows, relative error " << rel << '\n';
                require(rel < 1e-5, std::string("the per-head GEMV failed its check: ") + name);
            };
            check("attn_k_b", l0.k_b, NoR + R, Kr);
            check("attn_v_b", l0.v_b, Kr, V);
        }
        {   // Eight routed experts of layer 1 through the CPU tier against the scalar chain.  The
            // activations are scaled so that most gate and up pre-activations leave the SwiGLU
            // clamp's range: the clamped and the unclamped chains then differ widely, and the tier
            // has to follow whichever it is set to.
            constexpr int Count = 8;
            const int ids[Count] = {0, 1, 250, 511, 7, 100, 300, 400}, tokens[Count]{}, rows[Count] = {0, 1, 2, 3, 4, 5, 6, 7};
            Vec x(F);
            for (int j = 0; j < F; ++j) x[j] = float(next() % 513 - 256) / 4.f;
            std::vector<std::array<float,F>> scalar(Count), clamped(Count);
            size_t outside = 0;
            for (int i = 0; i < Count; ++i) {
                const auto e = exl3->expert(1, ids[i]);
                const auto product = [&](const TrellisLinear& L, const std::vector<uint16_t>& activation, float* y) {
                    kernels::cpu::exl3_folded_gemv(L.trellis, L.ki, L.nj, L.bits, kernels::cpu::Exl3Codebook(L.cb),
                                                   L.suh, L.svh, activation.data(), 1, y, L.frac);
                };
                std::vector<uint16_t> act(F);
                for (int j = 0; j < F; ++j) act[j] = kernels::f16_from_f32(x[j]);
                Vec g(F), u(F);
                product(e.gate, act, g.data());
                product(e.up, act, u.data());
                // The unclamped chain, silu(g) * u, and the clamped one, Hy4's swiglu_limit.
                for (int j = 0; j < F; ++j) {
                    outside += g[j] > layer[1].clamp || std::abs(u[j]) > layer[1].clamp;
                    clamped[size_t(i)][size_t(j)] = g[j];
                }
                Ffn::activation(clamped[size_t(i)].data(), u.data(), F, layer[1].clamp);
                for (int j = 0; j < F; ++j) {
                    const float unclamped = g[j] / (1.f + std::exp(-g[j])) * u[j];
                    scalar[size_t(i)][size_t(j)] = unclamped;
                }
            }
            const auto run = [&](float limit) {
                exl3->experts().set_activation_limit(1, limit);
                std::array<std::array<float,F>,Count> got{};
                exl3->experts().run_rows(1, x.data(), F, ids, tokens, rows, Count, got.front().data(), F);
                return got;
            };
            const auto distance = [&](const auto& a, const auto& b) {
                double worst = 0;
                for (int i = 0; i < Count; ++i) {
                    double err = 0, norm = 0;
                    for (int j = 0; j < F; ++j) {
                        require(std::isfinite(a[size_t(i)][size_t(j)]) && std::isfinite(b[size_t(i)][size_t(j)]),
                                "non-finite expert output");
                        err += double(a[size_t(i)][size_t(j)] - b[size_t(i)][size_t(j)]) *
                               (a[size_t(i)][size_t(j)] - b[size_t(i)][size_t(j)]);
                        norm += double(b[size_t(i)][size_t(j)]) * b[size_t(i)][size_t(j)];
                    }
                    worst = std::max(worst, std::sqrt(err / norm));
                }
                return worst;
            };
            const float clamp = layer[1].clamp;
            const auto tier_clamped = run(clamp), tier_plain = run(0.f);
            exl3->experts().set_activation_limit(1, clamp);   // the runner's setting again
            // The two chains' down products: what the clamp is worth after the down projection.
            const auto down = [&](const std::vector<std::array<float,F>>& act) {
                std::vector<std::array<float,F>> out(Count);
                for (int i = 0; i < Count; ++i) {
                    std::vector<uint16_t> half(F);
                    for (int j = 0; j < F; ++j) half[j] = kernels::f16_from_f32(act[size_t(i)][size_t(j)]);
                    const auto e = exl3->expert(1, ids[i]);
                    kernels::cpu::exl3_folded_gemv(e.down.trellis, e.down.ki, e.down.nj, e.down.bits,
                                                   kernels::cpu::Exl3Codebook(e.down.cb), e.down.suh, e.down.svh,
                                                   half.data(), 1, out[size_t(i)].data());
                }
                return out;
            };
            const auto ref_clamped = down(clamped), ref_plain = down(scalar);
            const double tier_vs_clamped = distance(tier_clamped, ref_clamped);
            const double tier_vs_plain = distance(tier_plain, ref_plain);
            const double chains = distance(ref_clamped, ref_plain);
            const double cross = distance(tier_clamped, ref_plain);
            std::cerr << "Hy4 EXL3 check: layers.1.mlp.experts.{0,1,250,511,7,100,300,400} (K3, clamp " << clamp
                      << "; " << (100.0 * double(outside) / double(Count * F)) << "% of gate/up values outside it): CPU tier against"
                         << " the scalar chain, worst relative error " << tier_vs_clamped << " with the clamp and "
                      << tier_vs_plain << " without; the clamped against the unclamped chain " << chains
                      << ", the clamped tier against the unclamped chain " << cross << '\n';
            require(chains > 0.2 && cross > 0.2, "the clamp check does not reach the clamp");
            require(tier_vs_clamped < 0.1 && tier_vs_plain < 0.1, "the CPU expert tier failed its check");
        }
#else
        require(false, "this build was configured without EXL3 checkpoint support (STRATA_HY4_EXL3)");
#endif
    }
#endif

private:
    // One routed selection in rank order: the expert and its router weight.
    struct Route {
        int expert;
        float weight;
    };
    std::optional<GgufModel> gg;   // the split GGUF; empty for an EXL3 checkpoint directory
#ifdef STRATA_HY4_EXL3
    std::unique_ptr<hy4x::Checkpoint> exl3;
#if defined(STRATA_HY4_HIP)
    std::unique_ptr<hy4x::HipExl3> exl_gpu;   // the dense trellis weights on the device (--gpu)
#endif
#endif
    Placement placement;
    Frequencies counts{};
    std::array<uint64_t,3> routed{};
    float expert_max_delta = 0.f;
#ifdef STRATA_HY4_HIP
    std::unique_ptr<hy4::HipDense> hip, peer;
    static size_t cache_bytes(int per_layer) {
        return size_t(per_layer)*(NL-1)*3*F*(F/256)*144;
    }
    static bool dense_gpu(const TensorInfo& t) {
        return (t.type == 8 || t.type == 30) && t.name != "token_embd.weight";
    }
#endif
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
    // ---- the routed-expert caches of the EXL3 checkpoint (opt-in: --expert-cache, --peer-cache) ----
    std::unique_ptr<hy4x::HipExl3Experts> expert_dev[2];    // [0] the main GPU's cache, [1] the peer's
    std::array<int,2> expert_slots{};                       // cached experts per MoE layer on each
    std::array<std::array<uint8_t,E>,NL> expert_tier{};     // per layer and expert: 0 the CPU tier, 1 main, 2 peer
    std::array<std::vector<int>,NL> expert_order;           // per layer: the experts by profile frequency
    bool expert_cache = false;
    // Where one routed selection ran: the CPU tier (device -1), or route `index` of device `device`'s chain.
    struct ExpertSite { int8_t device; int16_t index; };
    struct ExpertUse { uint64_t chains = 0, routes = 0, shared = 0; };
    std::array<ExpertUse,2> expert_use{};
    // --verify-experts while generating: every GPU route against the CPU tier's row for the same
    // expert and activation, and each token's combined output against the all-CPU output.
    // `host` counts the CPU tier's rows in the split jobs that were the same bits as in the all-route
    // job: the tier's result for an expert and an activation may not depend on the job it is in, which
    // is what lets a prompt tile, or a speculative verify window, equal serial decode.
    struct ExpertParity { uint64_t routes = 0, calls = 0, host = 0; double worst = 0, output = 0; };
    ExpertParity expert_parity;
    // ---- the runtime placement (opt-in: --expert-adapt) ----
    std::vector<int> moe_layers;                 // MoE-layer index -> decoder layer
    std::array<int,NL> moe_index{};              // decoder layer -> its index among the MoE layers (-1: dense)
    bool expert_adapt = false;
    // Strata's peer adaptation rule (peer_adapt_plan.hpp; expert_frequency.hpp's aging), per layer:
    // `usage` counts a route of every committed token and ages by `decay` once per adaptation round,
    // every `every` calls of its layer (ExpertFrequency ages once per cadence, not per observation);
    // a routed expert without a slot takes an empty one once it has been routed `min_usage` times;
    // in a round a non-resident with at least `min_usage` counts replaces the coldest resident when
    // it beats it by `margin`.  The decisions
    // are a deterministic function of the routes and of the fills that have landed; when a fill
    // lands is the device's timing, so the placement a run passes through is not reproducible.
    // With --draft a verify window sees one placement and only its committed rows are counted
    // (hy4_adapt.hpp; spec_round).
    struct Adapt {
        struct Victim { float usage; int expert, slot; };
        std::vector<float> usage;                // [MoE index][expert]
        std::vector<uint8_t> incoming;           // [layer][expert]: a fill is on its way
        std::vector<uint64_t> windows;           // [MoE index]: layer calls seen
        std::vector<uint8_t> swap_due;           // [MoE index]: deferred swap/decay pending ring room
        std::vector<std::pair<float, int>> cand_buf;
        std::array<std::vector<Victim>, 2> vic_buf;
        uint64_t rounds = 0, compulsory = 0, swaps = 0, published = 0;
        double submit_ms = 0;
        int every = 8, max_swaps = 1;            // link-friendly replacement cadence across staggered layers
        float decay = 0.80f, margin = 2.5f, min_usage = 3.5f;
        std::array<std::array<uint64_t,3>,2> routes{};   // [0 prefill, 1 decode][tier 0 CPU, 1 main, 2 peer]: selections
        uint64_t spec_windows = 0, spec_fed = 0, spec_unfed = 0;   // --draft: verify windows, their rows fed and not fed
        std::ofstream log;
    } adapt;
    // Bytes fetched from storage at the end of setup and of the prompt, for the arena's report.
    uint64_t io_at_setup = 0, io_at_prefill = 0;
#endif
#ifdef STRATA_HY4_EXL3
    // The EXL3 checkpoint: scalars from config.json, the hash layout and token map from the Engram
    // files, then every layer through hy4_exl3's mapping onto the same weights the GGUF loads.
    void load_exl3(const std::string& dir) {
        const auto opened = std::chrono::steady_clock::now();
        auto pack = std::make_unique<hy4x::Checkpoint>(dir);
        // Every routed expert as one owned record in RAM, before any layer registers its experts with
        // the CPU tier: the tier and every device fill read the arena from here on.
        if (placement.expert_arena) {
            pack->stage_arena(!placement.arena_keep_pages, !placement.verify_exl3 && !placement.no_band8);
            std::cerr << "Hy4 EXL3 expert arena: " << pack->arena_report() << '\n';
        }
        const auto& c = pack->config();
        max_groups = c.index_topk / Group - 1;
        eps = c.eps;
        hc_eps = c.hc_eps;
        hc_mag = c.hc_magnitude;
        freq = c.theta_sparse;
        freq_swa = c.theta_sliding;
        route_scale = c.route_scale;
        dense_ff = c.dense_ff;
        eos_id = c.eos_id;
        token_map = pack->token_map();
        pad = pack->pad();
        require(token_map.size() == Vocab, "invalid Engram token map");
        for (int id : pack->no_ngram()) {
            require(id >= 0 && id < Vocab, "invalid no-ngram token");
            no_ngram[size_t(id)] = 1;
        }
        for (const auto& m : pack->engram()) {
            mult.insert(mult.end(), m.multipliers.begin(), m.multipliers.end());
            for (int h = 0; h < EN; ++h) {
                require(m.vocab_sizes[h] > 1 && m.vocab_sizes[h] <= INT32_MAX &&
                            m.offsets[h] <= INT32_MAX - m.vocab_sizes[h],
                        "invalid Engram bucket");
                primes.push_back(m.vocab_sizes[h]);
                offs.push_back(m.offsets[h]);
            }
        }
        pack->load_head(output_mix, output_norm, output, tok);
        const auto layers_at = std::chrono::steady_clock::now();
        for (int i = 0; i < NL; ++i) pack->load_layer(i, layer[i]);
#ifdef STRATA_HY4_HIP
        moe_layers.clear();
        moe_index.fill(-1);
        for (int i = 0; i < NL; ++i)
            if (c.moe[size_t(i)]) {
                moe_index[size_t(i)] = int(moe_layers.size());
                moe_layers.push_back(i);
            }
        if (placement.gpu >= 0) {
            if (placement.gpu_resident) upload_gpu_engine(*pack);
            else upload_exl3(*pack);
        }
        // The profile-ranked hot experts onto the main and the peer GPU; the rest of every layer
        // stays on the CPU tier below, reading the files (or streaming to GPU0 scratch from the arena).
        if (placement.main_slots || placement.peer_slots) cache_exl3_experts(*pack);
#endif
        pack->experts().set_threads(omp_get_max_threads());
        pack->experts().set_cache_budget(size_t(std::max(0, placement.expert_ram_mib)) << 20);
        int moe = 0;
        size_t expert_trellis_bytes = 0;
        for (int i = 0; i < NL; ++i) {
            if (!c.moe[size_t(i)]) continue;
            ++moe;
            const auto gate = pack->expert(i, 0).gate;
            expert_trellis_bytes += size_t(E) * 3 * gate.ki * gate.nj * gate.words() * sizeof(uint16_t);
        }
        const auto loaded = std::chrono::steady_clock::now();
        std::cerr << "Hy4 EXL3: " << dir << ": " << NL << " layers, " << moe * E
                  << " routed experts (" << double(expert_trellis_bytes) / (1ull << 30)
                  << " GiB of trellis, "
                  << (pack->arena_staged()
                          ? (pack->arena_band8() ? "resident Band-8 RAM arena"
                                                 : (pack->arena_avx2_swz2() ? "resident AVX2-Swz2 RAM arena"
                                                                            : "resident RAM arena"))
                          : "file-backed")
                  << ") on the CPU tier with "
                  << omp_get_max_threads() << " threads and a " << placement.expert_ram_mib
                  << " MiB repack cache; dense trellis " << (pack->trellis_bytes() >> 20) << " MiB and BF16 matrices "
                  << (pack->dense_bytes() >> 20) << " MiB " << (placement.gpu >= 0 ? "uploaded" : "on the host")
                  << "; host copies " << (pack->materialized_bytes() >> 20) << " MiB; startup "
                  << std::chrono::duration<double>(loaded - opened).count() << " s (" << pack->timing() << ", layers "
                  << std::chrono::duration<double>(loaded - layers_at).count() << " s)\n";
        exl3 = std::move(pack);
        if (placement.warm_all) warm_arena();
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        io_at_setup = storage_read_bytes();
#endif
    }

#ifdef STRATA_HY4_HIP
    // What the dense products read when HY4_GPU_RESIDENT=0 (or --verify-exl3): the trellis linears
    // exactly as stored and the BF16 matrices.  Norms, mixers, the router and the embedding stay on
    // the host, as in the GGUF path.
    void upload_exl3(hy4x::Checkpoint& pack) {
        hip = std::make_unique<hy4::HipDense>(placement.gpu, pack.dense_bytes());
        hip->set_expert_stats(&profiler.experts);
        exl_gpu = std::make_unique<hy4x::HipExl3>(placement.gpu, pack.trellis_bytes(), main_reserve_bytes());
        const auto upload = [&](Tensor& t) {
            if (t.type == kExl3) {
                const auto& L = *t.exl;
                t.exl_device = exl_gpu->upload(L.trellis, L.suh, L.svh, L.ki, L.nj, L.bits, L.cb, L.frac);
                t.exl_runtime = exl_gpu.get();
            } else if (t.type == 30 && t.data) {
                t.hip = hip.get();
                t.device = static_cast<const uint8_t*>(hip->upload(t.data, t.stride * size_t(t.rows)));
            }
        };
        for (auto& l : layer)
            for (Tensor* t : {&l.q_a, &l.q_b, &l.kv_a, &l.k_b, &l.v_b, &l.gate, &l.out, &l.iq, &l.ik, &l.iw, &l.ekv,
                              &l.dense.gate, &l.dense.up, &l.dense.down, &l.latent_down, &l.latent_up})
                upload(*t);
        upload(output);
        // A trellis linear left on the host would silently run the scalar reference, minutes a
        // product: nothing dense may stay behind.
        for (auto& l : layer)
            for (const Tensor* t : {&l.q_a, &l.q_b, &l.kv_a, &l.gate, &l.out, &l.iq, &l.dense.gate, &l.dense.up,
                                    &l.dense.down, &l.latent_down, &l.latent_up})
                require(!t->exl || t->exl_device, "a trellis linear was not uploaded");
        require(output.exl_device, "lm_head was not uploaded");
    }

    // The expert caches of the two devices.  With a route profile each layer's first `slots` ranks go
    // up at start (the static placement); with --expert-adapt the caches also fill and replace at
    // run time, from the arena.  Each device's cache is one reserved block of `slots` records per MoE
    // layer; its VRAM reserve (--vram-reserve-mib / --peer-reserve-mib) and a setup allowance are
    // checked before it is reserved, and `auto` (-1) picks the most slots per layer that fit.
    void cache_exl3_experts(hy4x::Checkpoint& pack) {
        const auto started = std::chrono::steady_clock::now();
        Frequencies profile{};
        const bool seed = !placement.profile.empty();   // the static preload needs a ranking
        if (seed) {
            read_route_profile(placement.profile, profile);
            for (int l = 1; l < NL; ++l) rank_experts(profile[size_t(l)], expert_order[size_t(l)]);
        }
        const auto sample = pack.expert(moe_layers.front(), 0);
        const size_t one = hy4x::HipExl3Experts::expert_bytes(sample.gate, sample.up, sample.down);
        const std::array<size_t, 2> reserves = {main_reserve_bytes(), peer_reserve_bytes()};
        const size_t allowance = 32u << 20;   // what setup (fill stream/events) may still take above the reserve
        expert_slots = {placement.main_slots, placement.peer_slots};
        std::array<size_t, 2> free_at_admission{};
        for (int d = 0; d < 2; ++d) {
            if (!expert_slots[size_t(d)]) continue;
            if (!expert_dev[size_t(d)]) {
                expert_dev[size_t(d)] = std::make_unique<hy4x::HipExl3Experts>(
                    d ? placement.peer : placement.gpu, reserves[size_t(d)]);
                expert_dev[size_t(d)]->set_stats(&profiler.experts);
            }
            expert_dev[size_t(d)]->set_band8(pack.arena_band8());
            expert_dev[size_t(d)]->set_arena_avx2_swz2(pack.arena_avx2_swz2());
            free_at_admission[size_t(d)] = expert_dev[size_t(d)]->free_bytes();
        }
        peer_p2p_active_ = false;
        if (gpu && expert_dev[1]) {
            const int p2p_mode = resolve_p2p_mode();
            if (p2p_mode == 0) {
                std::cerr << "Hy4 GPU: P2P disabled (fallback to host): disabled by configuration (--peer-p2p off)\n";
            } else if (placement.verify_experts || sample.gate.bits != 3 || sample.gate.cb != 2 || !expert_dev[1]->is_rdna34()) {
                std::cerr << "Hy4 GPU: P2P disabled (fallback to host): unsupported expert format or --verify-experts mode\n";
            } else {
                peer_p2p_active_ = gpu->enable_peer_p2p(placement.peer, reserves[1], p2p_mode == 2);
                if (peer_p2p_active_) {
                    for (int d = 0; d < 2; ++d)
                        if (expert_dev[size_t(d)]) free_at_admission[size_t(d)] = expert_dev[size_t(d)]->free_bytes();
                }
            }
        }
        for (int d = 0; d < 2; ++d) {
            if (expert_slots[size_t(d)] >= 0) continue;
            const int other = std::max(0, expert_slots[size_t(1 - d)]);
            const size_t free = free_at_admission[size_t(d)], reserve = reserves[size_t(d)];
            const size_t fit = free > reserve + allowance
                                   ? std::min<size_t>(size_t(E - other), (free - reserve - allowance) / (moe_layers.size() * one))
                                   : 0;
            if (fit == 0 && other < E) {
                if (d == 0) {
                    std::cerr << "Hy4 EXL3 experts: device " << placement.gpu << " has " << (free >> 20)
                              << " MiB free (reserve " << (reserve >> 20)
                              << " MiB); 0 cached experts/layer fit in VRAM, serving routed experts on CPU\n";
                } else {
                    throw std::runtime_error(
                        "Hy4 EXL3 experts: device " + std::to_string(placement.peer) + " has " +
                        std::to_string(free >> 20) + " MiB free; no cached experts per MoE layer fit above the " +
                        std::to_string(reserve >> 20) + " MiB reserve");
                }
            }
            expert_slots[size_t(d)] = int(fit);
        }
        placement.main_slots = expert_slots[0];
        placement.peer_slots = expert_slots[1];
        for (int d = 0; d < 2; ++d) {
            if (expert_slots[size_t(d)] <= 0) {
                if (d == 1) {
                    expert_dev[1].reset();
                    peer_p2p_active_ = false;
                }
                continue;
            }
            const size_t need = size_t(expert_slots[size_t(d)]) * moe_layers.size() * one;
            const size_t free = free_at_admission[size_t(d)], reserve = reserves[size_t(d)];
            if (need + reserve + allowance > free) {
                const size_t fit = free > reserve + allowance
                                       ? std::min<size_t>(E, (free - reserve - allowance) / (moe_layers.size() * one)) : 0;
                throw std::runtime_error(
                    "Hy4 EXL3 experts: device " + std::to_string(d ? placement.peer : placement.gpu) + " has " +
                    std::to_string(free >> 20) + " MiB free; " + std::to_string(expert_slots[size_t(d)]) +
                    " cached experts per MoE layer take " + std::to_string(need >> 20) +
                    " MiB and would leave less than the " + std::to_string(reserve >> 20) + " MiB reserve plus " +
                    std::to_string(allowance >> 20) + " MiB for setup (at most " +
                    std::to_string(fit) + " per layer fit)");
            }
            // The whole cache is one device block, reserved here, so the reserve is settled up front.
            expert_dev[size_t(d)]->reserve_cache(need);
            expert_dev[size_t(d)]->configure_slots(int(moe_layers.size()), expert_slots[size_t(d)], one,
                                                  sample.gate.bits, sample.gate.frac);
        }
        size_t cached = 0;
        if (seed) {
            constexpr int Chunk = hy4x::HipExl3Experts::kUploadChunk;
            std::array<int,Chunk> ids{};
            std::vector<hy4x::Checkpoint::Expert> experts(size_t(Chunk), hy4x::Checkpoint::Expert{});
            std::vector<uint8_t> staged(size_t(Chunk) * one);
            const char* env_interleave = std::getenv("HY4_INTERLEAVE_CACHES");
            // With GPU-resident forward, main GPU runs cached hits in-VRAM with zero host round trips,
            // so rank-ordered placement (main gets the hottest ranks) is faster by default.
            const bool default_interleave = !placement.gpu_resident;
            const bool interleave = expert_slots[0] > 0 && expert_slots[1] > 0 &&
                                    (env_interleave ? std::strcmp(env_interleave, "0") != 0 : default_interleave);
            const int total_slots = expert_slots[0] + expert_slots[1];
            std::array<std::vector<int>, 2> rank_picks;
            rank_picks[0].reserve(size_t(expert_slots[0]));
            rank_picks[1].reserve(size_t(expert_slots[1]));
            if (interleave) {
                int acc = 0;
                for (int r = 0; r < total_slots; ++r) {
                    acc += expert_slots[1];
                    if (acc >= total_slots && int(rank_picks[1].size()) < expert_slots[1]) {
                        acc -= total_slots;
                        rank_picks[1].push_back(r);
                    } else if (int(rank_picks[0].size()) < expert_slots[0]) {
                        rank_picks[0].push_back(r);
                    } else {
                        rank_picks[1].push_back(r);
                    }
                }
            } else {
                for (int i = 0; i < expert_slots[0]; ++i) rank_picks[0].push_back(i);
                for (int i = 0; i < expert_slots[1]; ++i) rank_picks[1].push_back(expert_slots[0] + i);
            }
            for (size_t m = 0; m < moe_layers.size(); ++m)
                for (int d = 0; d < 2; ++d) {
                    const int slots = expert_slots[size_t(d)];
                    if (!slots) continue;
                    for (int i = 0; i < slots; i += Chunk) {
                        const int n = std::min(Chunk, slots - i);
                        for (int j = 0; j < n; ++j) {
                            ids[size_t(j)] = expert_order[size_t(moe_layers[m])][size_t(rank_picks[size_t(d)][size_t(i + j)])];
                            const auto& h = experts[size_t(j)] = pack.expert(moe_layers[m], ids[size_t(j)]);
                            require(hy4x::HipExl3Experts::expert_bytes(h.gate, h.up, h.down) == one,
                                    "the routed experts of this pack are not all the same trellis geometry");
                        }
                        // The records are read from the arena, or the files without one, on every thread at once.
                        #pragma omp parallel for schedule(static)
                        for (int j = 0; j < n; ++j)
                            hy4x::HipExl3Experts::gather_expert(staged.data() + size_t(j) * one, experts[size_t(j)].gate,
                                                                experts[size_t(j)].up, experts[size_t(j)].down);
                        expert_dev[d]->upload(int(m), ids.data(), n, staged.data(), sample.gate.bits, sample.gate.frac);
                        for (int j = 0; j < n; ++j) {
                            require(expert_tier[size_t(moe_layers[m])][size_t(ids[size_t(j)])] == 0,
                                    "two devices hold expert " + std::to_string(ids[size_t(j)]) + " of layer " +
                                        std::to_string(moe_layers[m]));
                            expert_tier[size_t(moe_layers[m])][size_t(ids[size_t(j)])] = uint8_t(d + 1);
                        }
                        cached += size_t(n);
                    }
                }
        }
        expert_cache = true;
        expert_adapt = placement.expert_adapt;
        if (expert_adapt && expert_slots[0] <= 0 && expert_slots[1] <= 0 && placement.expert_adapt_mode != 1) {
            expert_adapt = false;
        }
        if (expert_adapt) {
            // (the model's own pointer is set after the caches: the pack is the parameter here)
            require(pack.arena_staged(), "--expert-adapt fills the caches from the arena: pass --expert-arena");
            require(expert_slots[0] > 0 || expert_slots[1] > 0,
                    "--expert-adapt needs at least one cached expert slot in VRAM");
            adapt.usage.assign(moe_layers.size() * E, 0.f);
            adapt.incoming.assign(size_t(NL) * E, 0);
            adapt.windows.assign(moe_layers.size(), 0);
            adapt.swap_due.assign(moe_layers.size(), 0);
            adapt.cand_buf.reserve(E);
            adapt.vic_buf[0].reserve(size_t(std::max(0, expert_slots[0])));
            adapt.vic_buf[1].reserve(size_t(std::max(0, expert_slots[1])));
            // On 1 GPU (~33% of experts fit in VRAM vs ~76% on 2 GPUs), slightly higher hysteresis
            // prevents cold flukes from churning warm residents while adapting sustained hot experts.
            if (expert_slots[1] <= 0) {
                adapt.min_usage = 4.0f;
                adapt.margin = 3.0f;
            }
            if (const char* v = std::getenv("HY4_ADAPT_EVERY"); v && *v)
                adapt.every = std::max(1, std::atoi(v));
            if (const char* v = std::getenv("HY4_ADAPT_MAX_SWAPS"); v && *v)
                adapt.max_swaps = std::max(1, std::atoi(v));
            if (const char* v = std::getenv("HY4_ADAPT_MIN_USAGE"); v && *v)
                adapt.min_usage = std::max(1.0f, std::strtof(v, nullptr));
            if (const char* v = std::getenv("HY4_ADAPT_MARGIN"); v && *v)
                adapt.margin = std::max(0.0f, std::strtof(v, nullptr));
            if (const char* v = std::getenv("HY4_ADAPT_DECAY"); v && *v)
                adapt.decay = std::clamp(std::strtof(v, nullptr), 0.0f, 1.0f);
            if (!placement.adapt_log.empty()) {
                adapt.log.open(placement.adapt_log);
                require(bool(adapt.log), "could not open " + placement.adapt_log);
                adapt.log << "# hy4 adapt log: window phase(P=prompt,D=decode) layer action device in usage out usage\n";
            }
        }
        char line[512];
        const size_t main_free_now = gpu ? gpu->free_bytes() : (hip ? hip->free_bytes() : 0);
        std::snprintf(line, sizeof line,
                      "Hy4 EXL3 expert caches: %zu of %zu routed experts preloaded (%.1f%%), ranked by %s: main device %d %d "
                      "per MoE layer (%zu MiB), peer device %d %d per MoE layer (%zu MiB); uploaded in %.1f s; free VRAM main %zu MiB",
                      cached, size_t(moe_layers.size()) * E, 100.0 * double(cached) / double(moe_layers.size() * E),
                      seed ? placement.profile.c_str() : "nothing (no --expert-profile)",
                      placement.gpu, expert_slots[0], expert_dev[0] ? size_t(expert_dev[0]->slots()) * moe_layers.size() * one >> 20 : size_t(0),
                      placement.peer, expert_slots[1], expert_dev[1] ? size_t(expert_dev[1]->slots()) * moe_layers.size() * one >> 20 : size_t(0),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                      main_free_now >> 20);
        std::cerr << line;
        for (int d = 0; d < 2; ++d)
            if (expert_dev[d] && expert_slots[size_t(d)] > 0) {
                const size_t now = expert_dev[d]->free_bytes();
                std::cerr << ", device " << (d ? placement.peer : placement.gpu) << ' ' << (now >> 20) << " MiB ("
                          << ((free_at_admission[size_t(d)] - now) >> 20) << " MiB taken by the cache and setup)";
                require(now >= reserves[size_t(d)],
                        "the expert cache and setup left a device with less than its " +
                            std::to_string(reserves[size_t(d)] >> 20) + " MiB reserve");
            }
        std::cerr << "; " << (expert_adapt ? "runtime placement on (fills from the arena)"
                                           : "static placement") << '\n';
    }

    // --verify-exl3 with the caches on: one expert per MoE layer and device read back byte for byte,
    // then each device's kernels on its eight top-ranked cached experts of the first MoE layer.
    void verify_exl3_expert_caches() {
        std::vector<uint8_t> bytes;
        for (int d = 0; d < 2; ++d) {
            if (!expert_dev[d] || expert_slots[size_t(d)] <= 0) continue;
            int read = 0;
            for (const int l : moe_layers) {
                const int m = moe_index[size_t(l)];
                for (int e : expert_order[size_t(l)])
                    if (expert_tier[size_t(l)][size_t(e)] == d + 1) {
                        const auto h = exl3->expert(l, e);
                        bytes.resize(hy4x::HipExl3Experts::expert_bytes(h.gate, h.up, h.down));
                        hy4x::HipExl3Experts::gather_expert(bytes.data(), h.gate, h.up, h.down);
                        require(expert_dev[d]->verify_bytes(m, e, bytes.data()),
                                "the device copy of a cached expert differs from the pack's bytes");
                        ++read;
                        break;
                    }
            }
            std::cerr << "Hy4 EXL3 check: device " << (d ? placement.peer : placement.gpu) << ": " << read
                      << " cached experts, one per MoE layer, read back byte for byte\n";
            const int l = moe_layers.front();
            std::vector<hy4x::DeviceExpert> routes;
            std::vector<hy4x::Checkpoint::Expert> host;
            std::vector<int> ids;
            for (int e : expert_order[size_t(l)])
                if (expert_tier[size_t(l)][size_t(e)] == d + 1) {
                    routes.push_back(expert_dev[d]->expert(moe_index[size_t(l)], e));
                    host.push_back(exl3->expert(l, e));
                    ids.push_back(e);
                    if (int(routes.size()) == hy4x::HipExl3Experts::kMaxTokens) break;
                }
            if (routes.size() < 3) {
                std::cerr << "Hy4 EXL3 check: device " << (d ? placement.peer : placement.gpu)
                          << " caches fewer than three experts of layer " << l << "; its kernels were not checked\n";
                continue;
            }
            std::string named;
            for (int e : ids) named += std::to_string(e) + ",";
            named.pop_back();
            check_expert_chain(*expert_dev[d], *layer[size_t(l)].experts_cpu, l, ids, layer[size_t(l)].clamp, routes, host,
                               "device " + std::to_string(d ? placement.peer : placement.gpu) + ", layer " +
                                   std::to_string(l) + " experts {" + named + "} (K" +
                                   std::to_string(host.front().gate.bits) + ", " + (d ? "peer" : "main") + ")", 64.f);
        }
    }

    // The routed selections of `n` tokens (a decode token, or a prompt tile) in one MoE layer of the
    // EXL3 checkpoint with the expert caches on.  `plans[t]` is token t's routes in rank order and
    // its activation the row at x + t * x_stride.  A cached expert runs its whole FFN chain on the
    // device that holds it (both devices' chains are enqueued before either is waited for); the rest
    // run on the CPU tier - from the arena when it is staged, else from the files - in the
    // background while the devices work; the router weights are applied in rank order, exactly as
    // without the caches.  With the runtime placement on, the fills that landed are published first
    // and this call's decisions are taken last, when no chain is in flight.  A verify window
    // (hy4_adapt.hpp) is the exception: its rows are evaluated with the placement frozen and the
    // committed ones are fed to it after the window.
    std::vector<Vec> exl3_experts_multi(Layer& l, const std::array<Route,Top>* plans, int n, const float* x,
                                        size_t x_stride) {
        const size_t il = size_t(&l - layer.data());
        constexpr int MaxRoutes = hy4x::HipExl3Experts::kMaxRoutes, MaxTokens = hy4x::HipExl3Experts::kMaxTokens;
        require(n >= 1 && n <= MaxTokens, "EXL3 expert caches: token tile out of range");
        // With the runtime placement on, a call outside a verify window is one of the placement's
        // layer calls: the fills that landed are published at its start (nothing in flight) and its
        // routes are counted and decided at its end.  Inside a verify window the placement is frozen:
        // nothing is published and nothing moves, so every row of every layer sees one residency.  The
        // journal then holds each row's routes with the tier that serves them here, and spec_round
        // feeds the committed rows to the placement once the window is over (hy4_adapt.hpp).
        const bool live = expert_adapt && !window_;
        if (live) publish_landed();
        std::array<std::array<ExpertSite,Top>,MaxTokens> site{};
        std::array<int,Top * MaxTokens> host_id{}, host_token{}, host_row{};
        std::array<hy4x::DeviceExpert,MaxRoutes> routes[2];
        std::array<int,MaxRoutes> rows[2]{};
        int host_count = 0, gpu[2] = {0, 0};
        std::vector<int> misses;   // this call's routed experts without a slot, first seen first
        std::array<uint8_t,E> seen{};
        const int phase = profiler.phase == &profiler.decode ? 1 : 0;
        for (int t = 0; t < n; ++t)
            for (int i = 0; i < Top; ++i) {
                const int e = plans[t][size_t(i)].expert;
                const uint8_t tier = expert_tier[il][size_t(e)];
                ++routed[tier];
                if (live)
                    hy4a::observe_route(e, tier, seen.data(),
                                        [&](uint8_t served, int) {
                                            adapt.usage[size_t(moe_index[il]) * E + size_t(e)] += 1.f;
                                            ++adapt.routes[size_t(phase)][served];
                                        },
                                        [&](int missed) { misses.push_back(missed); });
                else if (window_)
                    // This layer's rows are the journal's last n entries: rank() ran for all of them.
                    require(route_log_ && route_log_->size() >= size_t(n) &&
                                route_log_->at(route_log_->size() - size_t(n - t)).tiers[size_t(i)] == tier,
                            "the route journal of a verify window names another tier than the one serving a route "
                            "(layer " + std::to_string(il) + ", row " + std::to_string(t) +
                            "): the placement moved inside the window");
                if (!tier) {
                    host_id[size_t(host_count)] = e;
                    host_token[size_t(host_count)] = t;
                    host_row[size_t(host_count)] = host_count;
                    site[size_t(t)][size_t(i)] = {-1, int16_t(host_count++)};
                } else {
                    const int d = tier - 1;
                    routes[size_t(d)][size_t(gpu[d])] = expert_dev[size_t(d)]->expert(moe_index[il], e);
                    rows[size_t(d)][size_t(gpu[d])] = t;
                    site[size_t(t)][size_t(i)] = {int8_t(d), int16_t(gpu[d]++)};
                }
            }
        require(gpu[0] <= MaxRoutes && gpu[1] <= MaxRoutes && host_count <= Top * MaxTokens,
                "EXL3 expert caches: a token tile routes more experts than a chain holds");
        std::vector<float> host_values(size_t(host_count) * F);
        // The CPU tier's workers read this frame's arrays (x, the id tables, host_values) until the
        // join, and a device chain begun here is waited for by finish().  Whatever throws below, the
        // join and the waits happen before the frame goes away, and the exception that started the
        // unwinding is the one that propagates; a failure met while cleaning up is reported, not thrown.
        struct Cleanup {
            kernels::cpu::Exl3CpuMoe* tier;
            bool joined = true;
            std::array<hy4x::HipExl3Experts*,2> pending{};
            ~Cleanup() {
                if (!joined) tier->run_rows_join();
                for (hy4x::HipExl3Experts* d : pending)
                    if (d) {
                        try {
                            (void)d->finish();
                        } catch (const std::exception& e) {
                            std::cerr << "Hy4 EXL3 experts: while unwinding a failed layer call: " << e.what() << '\n';
                        }
                    }
            }
        } cleanup{l.experts_cpu};
        const bool shared = host_count > 0 && (gpu[0] || gpu[1]);   // the tier works while the devices do
        if (host_count > 0 && !shared)
            // No cached expert in this call: the tier alone, as the uncached path runs it.
            l.experts_cpu->run_rows(l.experts_layer, x, x_stride, host_id.data(), host_token.data(), host_row.data(),
                                    host_count, host_values.data(), F);
        else if (shared) {
            // Throws before it dispatches anything, so there is nothing to join until it returns.
            l.experts_cpu->run_rows_bg(l.experts_layer, x, x_stride, host_id.data(), host_token.data(),
                                       host_row.data(), host_count, host_values.data(), F);
            cleanup.joined = false;
        }
        for (int d = 0; d < 2; ++d)
            if (gpu[d]) {
                expert_dev[size_t(d)]->begin(routes[size_t(d)].data(), rows[size_t(d)].data(), x, x_stride,
                                             n, gpu[d], l.clamp);
                cleanup.pending[size_t(d)] = expert_dev[size_t(d)].get();   // a failed begin() leaves nothing in flight
            }
        const float* result[2] = {nullptr, nullptr};
        for (int d = 0; d < 2; ++d)
            if (gpu[d]) {
                result[size_t(d)] = expert_dev[size_t(d)]->finish();
                cleanup.pending[size_t(d)] = nullptr;
            }
        if (shared) {
            l.experts_cpu->run_rows_join();
            cleanup.joined = true;
        }
        for (int d = 0; d < 2; ++d) {
            auto& use = expert_use[size_t(d)];
            use.chains += gpu[d] ? 1 : 0;
            use.routes += size_t(gpu[d]);
            use.shared += gpu[d] && host_count ? 1 : 0;
        }
        // The placement decisions of this call, with nothing in flight: the CPU tier's job is joined
        // and both devices' chains are finished.  Never inside a verify window (see above).
        if (live) adapt_step(int(il), moe_index[il], misses);
        if (placement.verify_experts && (gpu[0] || gpu[1]))
            verify_expert_routes(l, plans, n, x, x_stride, site, result, host_values.data());
        std::vector<Vec> out(size_t(n), Vec(F, 0.f));
        for (int t = 0; t < n; ++t)
            for (int i = 0; i < Top; ++i) {
                const float weight = plans[t][size_t(i)].weight;
                const auto where = site[size_t(t)][size_t(i)];
                const float* row = where.device < 0 ? host_values.data() + size_t(where.index) * F
                                                    : result[where.device] + size_t(where.index) * F;
                for (int j = 0; j < F; ++j) out[size_t(t)][size_t(j)] += weight * row[size_t(j)];
            }
        return out;
    }

    // The fills of `device` that landed: resident from here on.  The tier table names them, their
    // incoming mark goes, and each is counted published once.
    void publish(int device, const std::vector<std::pair<int,int>>& landed) {
        for (const auto& [m, e] : landed) {
            const size_t layer_index = size_t(moe_layers[size_t(m)]);
            // One owner per expert: a fill landing for an expert another device holds would give
            // its routes two different arithmetics.
            require(expert_tier[layer_index][size_t(e)] == 0,
                    "two devices hold expert " + std::to_string(e) + " of layer " +
                        std::to_string(moe_layers[size_t(m)]));
            expert_tier[layer_index][size_t(e)] = uint8_t(device + 1);
            adapt.incoming[layer_index * E + size_t(e)] = 0;
            ++adapt.published;
        }
    }

    // Test hook (HY4_ADAPT_SYNC=1): every safe point waits for the fills in flight instead of
    // publishing what has landed.  The placement is then a function of the committed routes alone -
    // no decision depends on when a copy landed, and the staging ring never fills - which is what
    // lets a speculative run's --adapt-log be compared with serial decode's (docs/HY4_FLASH_EXL3.md).
    static bool adapt_sync_fills() {
        static const bool sync = [] {
            const char* value = getenv("HY4_ADAPT_SYNC");
            return value && *value && std::strcmp(value, "0") != 0;
        }();
        return sync;
    }

    // A safe point of the runtime placement, and the only way a landed fill becomes visible: the
    // fills that landed on either device are published, and nothing is waited for.  A safe point
    // lies outside every verify window with no chain in flight and no CPU-tier job running: the
    // start of a layer call, the start of a round, and every replayed call of a committed row.
    // Inside a window nothing is published, so its rows all see one placement (hy4_adapt.hpp).
    void publish_landed() {
        if (adapt_sync_fills()) {
            land_everything();
            return;
        }
        std::vector<std::pair<int,int>> landed;
        for (int d = 0; d < 2; ++d)
            if (expert_dev[size_t(d)]) {
                // On device 0 (where Engine::forward runs a persistent doorbell wait kernel across
                // multiple streams that may share ROCm's 4 hardware AQL queues), ensure fill_stream
                // is completely quiet before forward() begins (~0.0 ms after propose_dfly on x16).
                if (d == 0 && gpu != nullptr)
                    expert_dev[0]->drain_fills(landed);
                else
                    (void)expert_dev[size_t(d)]->poll_fills(landed);
                publish(d, landed);
                landed.clear();   // the next device's landed fills are checked against the table as it stands now
            }
    }

    // Every fill in flight is waited for and published: the complete, quiet placement the end of a
    // run reports and reads back.
    void land_everything() {
        std::vector<std::pair<int,int>> landed;
        for (int d = 0; d < 2; ++d)
            if (expert_dev[size_t(d)]) {
                expert_dev[size_t(d)]->drain_fills(landed);
                publish(d, landed);
                landed.clear();
            }
    }

    // FNV-1a over bytes, for the summary digests of --adapt-log.
    static uint64_t digest(const void* data, size_t bytes) {
        const auto* p = static_cast<const uint8_t*>(data);
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < bytes; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
        return h;
    }

    // The end of a run with the runtime placement: every fill in flight lands and is published, and
    // --adapt-log closes with one summary line - the counters, and two digests (the usage counts'
    // float bits, the MoE layers' tier table) - so that two runs' logs can be compared whole: every
    // decision, every counter and the final residency.  The line holds placement state only, nothing
    // of how the rows arrived: a serial run and a speculative one that fed it the same rows, and saw
    // the same fills land, close with the same line.
    void placement_summary() {
        if (!expert_adapt) return;
        land_everything();
        if (!adapt.log) return;
        uint64_t calls = 0, residency = 1469598103934665603ull;
        for (uint64_t w : adapt.windows) calls += w;
        for (const int l : moe_layers)
            for (const uint8_t tier : expert_tier[size_t(l)]) {
                residency ^= tier;
                residency *= 1099511628211ull;
            }
        char line[640];
        std::snprintf(line, sizeof line,
                      "# hy4 adapt log end: calls %llu; prompt cpu %llu main %llu peer %llu; decode cpu %llu main %llu "
                      "peer %llu; compulsory fills %llu; replacements %llu in %llu rounds; published %llu; "
                      "usage %016llx; residency %016llx\n",
                      (unsigned long long)calls,
                      (unsigned long long)adapt.routes[0][0], (unsigned long long)adapt.routes[0][1],
                      (unsigned long long)adapt.routes[0][2], (unsigned long long)adapt.routes[1][0],
                      (unsigned long long)adapt.routes[1][1], (unsigned long long)adapt.routes[1][2],
                      (unsigned long long)adapt.compulsory, (unsigned long long)adapt.swaps,
                      (unsigned long long)adapt.rounds, (unsigned long long)adapt.published,
                      (unsigned long long)digest(adapt.usage.data(), adapt.usage.size() * sizeof(float)),
                      (unsigned long long)residency);
        adapt.log << line << std::flush;
    }

    // One layer call's placement decisions.  A routed expert without a slot that has now been routed
    // min_usage times takes the first empty one of this layer, the main GPU's before the peer's - an
    // expert routed once never gets a slot, which keeps one-off routes from churning the caches;
    // every `every` calls of the layer the coldest residents give way to hotter non-residents
    // (plan_swaps) and the layer's usage ages by `decay` once per such round (ExpertFrequency's
    // rule: once per cadence, not per observation).  A fill
    // copies the arena's record into pinned staging and enqueues the device copy: nothing waits, the
    // expert is named once poll_fills() sees it land, and until then its routes stay on the CPU tier.
    // When a fill lands is the device's timing, so the placement a run passes through - and with
    // slightly different expert arithmetics on the two tiers, its exact logits - is not reproducible.
    // `misses` are this call's routed experts the CPU tier served when the row was routed, first seen
    // first; a replayed row's miss may have had its fill land since, and one that is resident now is
    // not admitted a second time.
    void adapt_step(int il, int m, const std::vector<int>& misses) {
        const auto started = std::chrono::steady_clock::now();
        uint8_t* incoming = adapt.incoming.data() + size_t(il) * E;
        const uint8_t* tier = expert_tier[size_t(il)].data();
        const uint64_t window = adapt.windows[size_t(m)];
        const char phase = profiler.phase == &profiler.decode ? 'D' : 'P';
        const float* usage = adapt.usage.data() + size_t(m) * E;
        auto room_of = [&](int d) -> int {
            auto* dev = expert_dev[size_t(d)].get();
            if (!dev || expert_slots[size_t(d)] <= 0) return 0;
            return adapt_sync_fills() ? dev->fill_room() : dev->adapt_room();
        };
        for (const int e : misses) {
            if (tier[size_t(e)] || incoming[size_t(e)] || usage[size_t(e)] < adapt.min_usage) continue;
            for (int d = 0; d < 2; ++d) {
                auto* dev = expert_dev[size_t(d)].get();
                if (!dev || room_of(d) == 0) continue;
                const int slot = dev->free_slot(m, expert_slots[size_t(d)]);
                if (slot < 0) continue;
                dev->submit_fill(m, slot, e, exl3->expert_record(il, e));
                incoming[size_t(e)] = 1;
                ++adapt.compulsory;
                if (adapt.log)
                    adapt.log << window << ' ' << phase << ' ' << il << " fill    dev " << d << " slot " << slot
                              << " expert " << e << '\n';
                break;
            }
        }
        ++adapt.windows[size_t(m)];
        if ((adapt.windows[size_t(m)] + uint64_t(m)) % uint64_t(adapt.every) == 0)
            adapt.swap_due[size_t(m)] = 1;
        if (adapt.swap_due[size_t(m)]) {
            const bool any_room = room_of(0) > 0 || room_of(1) > 0;
            if (any_room || adapt_sync_fills()) {
                adapt.swap_due[size_t(m)] = 0;
                plan_swaps(il, m);
                for (int e = 0; e < E; ++e) const_cast<float*>(usage)[e] *= adapt.decay;
            }
        }
        adapt.submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    }

    // Strata's peer rule (peer_adapt_plan.hpp) over one layer: the hottest non-residents, each with
    // at least min_usage counts, against the coldest resident of either device; a replacement needs
    // the candidate to beat the victim by `margin`.  Deterministic: candidates by usage then id,
    // victims by usage then coldest profile rank (slot descending), the colder device (peer) first on
    // ties so startup profile ranks on Main GPU 0 stay intact until genuinely cold.  The victim is
    // withdrawn now - its routes go to the CPU tier until it is cached again - and its slot receives
    // the candidate.
    void plan_swaps(int il, int m) {
        const float* usage = adapt.usage.data() + size_t(m) * E;
        const uint8_t* incoming = adapt.incoming.data() + size_t(il) * E;
        uint8_t* tier = expert_tier[size_t(il)].data();
        auto& candidates = adapt.cand_buf;
        candidates.clear();
        for (int e = 0; e < E; ++e)
            if (!tier[size_t(e)] && !incoming[size_t(e)] && usage[size_t(e)] >= adapt.min_usage)
                candidates.emplace_back(usage[size_t(e)], e);
        if (candidates.empty()) {
            ++adapt.rounds;
            return;
        }
        const size_t k_cand = std::min<size_t>(size_t(adapt.max_swaps), candidates.size());
        std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(k_cand),
                          candidates.end(), [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        using Victim = Adapt::Victim;
        auto& victims = adapt.vic_buf;
        victims[0].clear();
        victims[1].clear();
        for (int d = 0; d < 2; ++d)
            if (expert_dev[size_t(d)] && expert_slots[size_t(d)] > 0)
                for (int e = 0; e < E; ++e)
                    if (tier[size_t(e)] == d + 1)
                        victims[size_t(d)].push_back({usage[size_t(e)], e, expert_dev[size_t(d)]->slot_of(m, e)});
        for (auto& v : victims) {
            const size_t k_vic = std::min<size_t>(size_t(adapt.max_swaps), v.size());
            if (k_vic > 0)
                std::partial_sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k_vic), v.end(),
                                  [](const Victim& a, const Victim& b) {
                                      if (a.usage != b.usage) return a.usage < b.usage;
                                      return a.slot != b.slot ? a.slot > b.slot : a.expert < b.expert;
                                  });
        }
        std::array<size_t,2> taken{};
        const uint64_t window = adapt.windows[size_t(m)];
        const char phase = profiler.phase == &profiler.decode ? 'D' : 'P';
        int swaps = 0;
        for (size_t ci = 0; ci < k_cand; ++ci) {
            const auto& [heat, e] = candidates[ci];
            if (swaps >= adapt.max_swaps) break;
            int best = -1;
            for (int d = 1; d >= 0; --d) {
                auto* dev = expert_dev[size_t(d)].get();
                const size_t v_cap = std::min<size_t>(size_t(adapt.max_swaps), victims[size_t(d)].size());
                const int room = dev ? (adapt_sync_fills() ? dev->fill_room() : dev->adapt_room()) : 0;
                if (!dev || expert_slots[size_t(d)] <= 0 || taken[size_t(d)] >= v_cap || room == 0) continue;
                if (best < 0 || victims[size_t(d)][taken[size_t(d)]].usage < victims[size_t(best)][taken[size_t(best)]].usage)
                    best = d;
            }
            if (best < 0) break;
            const Victim& victim = victims[size_t(best)][taken[size_t(best)]];
            // Candidates follow in descending order: when the hottest no longer beats the coldest
            // resident by the margin, none does.
            if (heat < victim.usage + adapt.margin) break;
            const int slot = expert_dev[size_t(best)]->withdraw(m, victim.expert);
            require(slot == victim.slot, "a resident expert's slot moved under the placement");
            tier[size_t(victim.expert)] = 0;
            expert_dev[size_t(best)]->submit_fill(m, slot, e, exl3->expert_record(il, e));
            adapt.incoming[size_t(il) * E + size_t(e)] = 1;
            ++taken[size_t(best)];
            ++swaps;
            ++adapt.swaps;
            if (adapt.log)
                adapt.log << window << ' ' << phase << ' ' << il << " replace dev " << best << " slot " << slot
                          << " expert " << e << " (" << heat << ") for " << victim.expert << " (" << victim.usage << ")\n";
        }
        ++adapt.rounds;
    }

    // --verify-experts at the end of a run.  Every fill in flight is landed first, so the cache is
    // quiet; each expert is held by at most one device and exactly when the tier table says so; the
    // placement's counters add up; then every resident slot of both devices is read back and
    // compared with its expert's record, so a wrong slot would not hide behind a plausible row.
    void verify_resident_slots() {
        land_everything();
        size_t held = 0;
        for (size_t m = 0; m < moe_layers.size(); ++m) {
            const size_t layer_index = size_t(moe_layers[m]);
            for (int e = 0; e < E; ++e) {
                const bool main_holds = expert_dev[0] && expert_dev[0]->holds(int(m), e);
                const bool peer_holds = expert_dev[1] && expert_dev[1]->holds(int(m), e);
                require(!(main_holds && peer_holds), "expert " + std::to_string(e) + " of layer " +
                                                        std::to_string(moe_layers[m]) + " is held by both devices");
                require((expert_tier[layer_index][size_t(e)] == 1) == main_holds &&
                            (expert_tier[layer_index][size_t(e)] == 2) == peer_holds,
                        "the tier table and the devices disagree on expert " + std::to_string(e) + " of layer " +
                            std::to_string(moe_layers[m]));
                if (expert_adapt) require(!adapt.incoming[layer_index * E + size_t(e)], "a fill that never landed");
                held += main_holds || peer_holds;
            }
        }
        std::string tally;
        if (expert_adapt) {
            uint64_t submitted = 0;
            for (int d = 0; d < 2; ++d)
                if (expert_dev[size_t(d)]) {
                    submitted += expert_dev[size_t(d)]->fills_submitted();
                    require(expert_dev[size_t(d)]->fills_in_flight() == 0, "a fill is still in flight after the drain");
                }
            // Each decision submitted exactly one fill, and each fill published exactly once.
            require(submitted == adapt.compulsory + adapt.swaps,
                    "fills submitted (" + std::to_string(submitted) + ") do not match the decisions (" +
                        std::to_string(adapt.compulsory) + " compulsory + " + std::to_string(adapt.swaps) + " replacements)");
            require(adapt.published == adapt.compulsory + adapt.swaps,
                    "published fills (" + std::to_string(adapt.published) + ") do not match the decisions (" +
                        std::to_string(adapt.compulsory) + " compulsory + " + std::to_string(adapt.swaps) + " replacements)");
            tally = "; " + std::to_string(adapt.published) + " fills published = " + std::to_string(adapt.compulsory) +
                    " compulsory + " + std::to_string(adapt.swaps) + " replacements, " +
                    std::to_string(adapt.rounds) + " replacement rounds";
        }
        std::vector<uint8_t> bytes;
        size_t checked = 0;
        for (int d = 0; d < 2; ++d) {
            if (!expert_dev[size_t(d)]) continue;
            for (size_t m = 0; m < moe_layers.size(); ++m)
                for (int slot = 0; slot < expert_dev[size_t(d)]->slots(); ++slot) {
                    const int e = expert_dev[size_t(d)]->owner(int(m), slot);
                    if (e < 0) continue;
                    const auto h = exl3->expert(moe_layers[m], e);
                    bytes.resize(hy4x::HipExl3Experts::expert_bytes(h.gate, h.up, h.down));
                    hy4x::HipExl3Experts::gather_expert(bytes.data(), h.gate, h.up, h.down);
                    require(expert_dev[size_t(d)]->verify_slot(int(m), slot, bytes.data()),
                            "a resident slot of device " + std::to_string(d ? placement.peer : placement.gpu) +
                                " does not hold the expert it is named with (layer " +
                                std::to_string(moe_layers[m]) + ", slot " + std::to_string(slot) + ")");
                    ++checked;
                }
        }
        require(checked == held, "the slot tables and the residency check count different experts");
        std::cerr << "Hy4 EXL3 check: " << checked << " resident slots over both devices read back, each byte for byte "
                  << "its expert's record; every expert held by at most one device, the tier table in agreement" << tally
                  << '\n';
    }

    // What the process fetched from storage, and what of the model's files is in the page cache now.
    // read_bytes counts every page the block layer delivered for this process; the Engram rows and
    // the embedding are read from their files at every token, so a decode figure is theirs unless the
    // expert file pages moved too.  The page-cache figures are measured (mincore over the tensors'
    // pages) at report time; the arena's staging line only reports what it advised away.
    void storage_report() const {
#if !defined(_WIN32)
        size_t expert_present = 0, expert_total = 0, engram_present = 0, engram_total = 0;
        for (const auto& span : exl3->expert_file_spans()) {
            expert_total += span.bytes;
            expert_present += resident_bytes(span.data, span.bytes);
        }
        for (const auto& module : exl3->engram()) {
            const size_t bytes = module.table.stride * size_t(module.table.rows);
            engram_total += bytes;
            engram_present += resident_bytes(module.table.data, bytes);
        }
        const uint64_t now = storage_read_bytes();
        char line[768];
        std::snprintf(line, sizeof line,
                      "Hy4 storage: fetched from disk by this process after setup: prompt %llu MiB, decode %llu MiB; "
                      "measured in the page cache now (mincore over the tensors' pages): expert file pages %zu of %zu MiB, "
                      "Engram table pages %zu of %zu MiB; this process has %llu MiB swapped out; memory pressure of the "
                      "whole system since boot (PSI): some %llu ms, full %llu ms\n",
                      (unsigned long long)((io_at_prefill > io_at_setup ? io_at_prefill - io_at_setup : 0) >> 20),
                      (unsigned long long)(now > io_at_prefill ? (now - io_at_prefill) >> 20 : 0),
                      expert_present >> 20, expert_total >> 20, engram_present >> 20, engram_total >> 20,
                      (unsigned long long)(process_swap_bytes() >> 20),
                      (unsigned long long)(memory_pressure_us("some") / 1000),
                      (unsigned long long)(memory_pressure_us("full") / 1000));
        std::cerr << line;
#endif
    }

    // --verify-experts while generating: every selection of the call through the CPU tier again, as
    // one blocking job over all tokens.  Each GPU row is held to kExpertTierTolerance of its CPU
    // row, and each token's combined output to the all-CPU one: within the sum of its routes'
    // weighted deviations from the CPU rows, a bound a swapped row or a wrong router weight exceeds
    // many times over.
    void verify_expert_routes(Layer& l, const std::array<Route,Top>* plans, int n, const float* x, size_t x_stride,
                              const std::array<std::array<ExpertSite,Top>,hy4x::HipExl3Experts::kMaxTokens>& site,
                              const float* const* result, const float* host_values) {
        constexpr int MaxTokens = hy4x::HipExl3Experts::kMaxTokens;
        const size_t il = size_t(&l - layer.data());
        std::array<int,Top * MaxTokens> ids{}, tokens{}, rows{};
        for (int k = 0; k < n * Top; ++k) {
            ids[size_t(k)] = plans[k / Top][size_t(k % Top)].expert;
            tokens[size_t(k)] = k / Top;
            rows[size_t(k)] = k;
        }
        std::vector<float> reference(size_t(n) * Top * F);
        l.experts_cpu->run_rows(l.experts_layer, x, x_stride, ids.data(), tokens.data(), rows.data(), n * Top,
                                reference.data(), F);
        std::vector<Vec> got(size_t(n), Vec(F, 0.f)), want(size_t(n), Vec(F, 0.f));
        std::array<double,MaxTokens> bound{};
        std::ostringstream detail;   // the routes of a failing token, for the diagnosis
        for (int t = 0; t < n; ++t) {
            detail << " token " << t << ':';
            for (int i = 0; i < Top; ++i) {
                const float weight = plans[t][size_t(i)].weight;
                const auto where = site[size_t(t)][size_t(i)];
                const float* row = where.device < 0 ? host_values + size_t(where.index) * F
                                                    : result[where.device] + size_t(where.index) * F;
                const float* cpu = reference.data() + size_t(t * Top + i) * F;
                const double d = l2_distance(row, cpu, F);
                require(std::abs(weight) == weight, "a router weight is negative");
                bound[size_t(t)] += weight * d;
                const double rel = d / std::max(norm2(cpu, F), 1e-30);
                detail << ' ' << ids[size_t(t * Top + i)] << (where.device < 0 ? "@cpu" : where.device ? "@peer" : "@main")
                       << std::setprecision(2) << '(' << rel << ')';
                if (where.device < 0) {
                    // Two CPU-tier computations of one expert and activation: the same bits.
                    ++expert_parity.host;
                    require(std::memcmp(row, cpu, F * sizeof(float)) == 0,
                            "the CPU tier gave two different rows for one expert and activation (layer " +
                                std::to_string(il) + ", expert " + std::to_string(ids[size_t(t * Top + i)]) + ")");
                } else {
                    ++expert_parity.routes;
                    expert_parity.worst = std::max(expert_parity.worst, rel);
                    require(d <= kExpertTierTolerance * norm2(cpu, F) + 1e-6,
                            "a cached expert's device row is further from the CPU tier's row than the tolerance (layer " +
                                std::to_string(il) + ", expert " + std::to_string(ids[size_t(t * Top + i)]) + ")");
                }
                for (int j = 0; j < F; ++j) {
                    got[size_t(t)][size_t(j)] += weight * row[size_t(j)];
                    want[size_t(t)][size_t(j)] += weight * cpu[size_t(j)];
                }
            }
        }
        ++expert_parity.calls;
        for (int t = 0; t < n; ++t) {
            const double d = l2_distance(got[size_t(t)].data(), want[size_t(t)].data(), F);
            const double norm_want = norm2(want[size_t(t)].data(), F);
            expert_parity.output = std::max(expert_parity.output, d / std::max(norm_want, 1e-30));
            // The triangle inequality, plus what rounding the two fp32 sums of Top terms may add
            // (1e-4 of the output's norm: a misplaced row or weight shows as a deviation of the
            // order of the row itself).
            require(d <= bound[size_t(t)] + 1e-4 * norm_want + 1e-7,
                    "a token's combined expert output is outside what its rows' deviations allow (layer " +
                        std::to_string(il) + ", token " + std::to_string(t) + ": deviation " + std::to_string(d) +
                        ", the rows allow " + std::to_string(bound[size_t(t)]) + "); a route's row or weight is misplaced. Routes, tier and each row's relative error from the CPU tier:" +
                        detail.str());
        }
    }
    // ---- the GPU-resident forward (hy4_gpu.hpp): every layer on the device ----
    std::unique_ptr<hy4g::Engine> gpu;
    std::vector<int> gpu_sparse;              // the sparse layers in decoder order: the engine's tap order
    std::array<int, NL> gpu_sparse_index_{};  // a sparse layer's index among them (-1: sliding)
    // One MoE layer's routes while the engine runs: what ran where, for the combine and the checks.
    struct GpuMoe {
        int n = 0, host_count = 0, scratch_count = 0, streamed = 0;
        bool cpu_bg = false;
        std::array<int, 2> count{};
        std::array<int, hy4g::MaxTokens * Top> expert_of{};
        std::array<std::array<hy4x::DeviceExpert, hy4g::MaxTokens * Top>, 2> routes{};
        std::array<std::array<int, hy4g::MaxTokens * Top>, 2> rows{}, dst{};
        std::array<hy4x::DeviceExpert, hy4g::MaxTokens * Top> scratch_routes{};
        std::array<int, hy4g::MaxTokens * Top> scratch_rows{}, scratch_dst{};
        std::array<int, hy4g::MaxTokens * Top> host_id{}, host_token{}, host_row{}, host_slot{};
        std::vector<int> misses;
        std::vector<float> host_values;
        const float* xr = nullptr;
    } gmoe;
    bool dump_logits = false;   // --dump-logits: the forward copies every logits row back
    bool peer_p2p_active_ = false;

    int resolve_p2p_mode() const {
        if (placement.peer_p2p_mode >= 0) return placement.peer_p2p_mode;
        const char* env = std::getenv("HY4_P2P");
        if (!env || !*env || std::strcmp(env, "auto") == 0) return 1; // auto by default
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) return 0;
        if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 || std::strcmp(env, "true") == 0) return 2;
        return 1;
    }

    static bool stream_misses_enabled() {
        static const bool on = [] {
            const char* env = std::getenv("HY4_STREAM_MISSES");
            return env && *env && std::strcmp(env, "0") != 0;
        }();
        return on;
    }

    static bool full_logits_wanted() { return journal_active(); }

    // The free VRAM the main GPU keeps: the reserve, and 512 MiB more under --draft for the drafter
    // that is to move to the device.
    size_t main_reserve_bytes() const {
        return (size_t(std::max(0, placement.vram_reserve_mib)) + (placement.draft.empty() ? 0 : 512)) << 20;
    }
    size_t peer_reserve_bytes() const {
        return size_t(std::max(0, placement.peer_reserve_mib)) << 20;
    }

    // Every matrix of a BF16 tensor [matrices][rows][cols] (rows `row_elems` elements apart) as
    // planar Q8_0 matrices back to back: the codes of all rows, then the fp16 scales, a matrix at
    // a time; a row at a time on the OpenMP threads.
    std::vector<uint8_t> quantize_q8(const uint16_t* src, int matrices, int rows, int cols, size_t row_elems) {
        const size_t one = hy4g::Engine::q8_bytes(rows, cols);
        std::vector<uint8_t> out(size_t(matrices) * one);
        #pragma omp parallel for schedule(dynamic)
        for (int task = 0; task < matrices * rows; ++task) {
            const int m = task / rows, r = task % rows;
            uint8_t* base = out.data() + size_t(m) * one;
            uint16_t* scales = reinterpret_cast<uint16_t*>(base + size_t(rows) * cols) + size_t(r) * (cols / 32);
            float row[F];
            const uint16_t* s = src + (size_t(m) * rows + size_t(r)) * row_elems;
            for (int c = 0; c < cols; ++c) row[c] = kernels::f32_from_bf16(s[c]);
            hy4g::quantize_q8_row(row, cols, base + size_t(r) * cols, scales);
        }
        return out;
    }

    // The GPU-resident engine: uploads every dense trellis linear directly into the engine's own
    // device blocks (avoiding duplicate BF16/workspace allocations in HipDense/HipExl3), kv_b's
    // halves and the Engram projections as planar Q8_0, the routers in FP16, the indexer's key and
    // head projections as their BF16, and every norm, mixer, bias and scale as F32.
    void upload_gpu_engine(hy4x::Checkpoint& pack) {
        hy4g::Engine::Params params;
        params.device = placement.gpu;
        params.reserve_bytes = main_reserve_bytes() + (32u << 20);   // the reserve, plus what setup may still take
        params.eps = eps;
        params.hc_eps = hc_eps;
        params.hc_mag = hc_mag;
        params.route_scale = route_scale;
        params.max_groups = max_groups;
        params.sparse_cap = std::max(16384, placement.sparse_cap);
        params.kv_q8 = placement.kv_q8;
        gpu = std::make_unique<hy4g::Engine>(params);
        const auto lin = [&](const Tensor& t, hy4g::Lin& L) {
            require(t.type == kExl3 && t.exl, "expected an EXL3 trellis linear");
            const auto& h = *t.exl;
            const size_t tb = size_t(h.ki) * h.nj * h.words() * 2;
            const size_t sb = size_t(h.ki) * 16 * 2;
            const size_t vb = size_t(h.nj) * 16 * 2;
            L.trellis = reinterpret_cast<const uint16_t*>(gpu->upload(h.trellis, tb));
            L.suh = reinterpret_cast<const uint16_t*>(gpu->upload(h.suh, sb));
            L.svh = reinterpret_cast<const uint16_t*>(gpu->upload(h.svh, vb));
            L.ki = h.ki;
            L.nj = h.nj;
            L.bits = h.bits;
            L.frac = h.frac;
            L.out = h.out;
        };
        const auto f32 = [&](const Tensor& t) -> const float* {
            require(t.type == 0 && t.data && (size_t(t.rows) == 1 || size_t(t.cols) == 1 || t.stride == size_t(t.cols) * 4),
                    "an F32 weight is not contiguous");
            return reinterpret_cast<const float*>(gpu->upload(t.as_f32(), size_t(t.rows) * size_t(t.cols) * 4));
        };
        const auto bf16 = [&](const Tensor& t) -> const uint16_t* {
            require(t.type == 30 && t.data && t.stride == size_t(t.cols) * 2, "a BF16 weight is not contiguous");
            return reinterpret_cast<const uint16_t*>(gpu->upload(t.data, size_t(t.rows) * size_t(t.cols) * 2));
        };
        const auto q8 = [&](const uint16_t* src, int matrices, int rows, int cols, size_t row_elems) {
            std::vector<uint8_t> bytes = quantize_q8(src, matrices, rows, cols, row_elems);
            return gpu->upload(bytes.data(), bytes.size());
        };
        gpu_sparse.clear();
        gpu_sparse_index_.fill(-1);
        std::vector<hy4g::LayerIn> in(size_t(NL), hy4g::LayerIn{});
        int si = 0, wi = 0;
        for (int il = 0; il < NL; ++il) {
            const Layer& l = layer[size_t(il)];
            hy4g::LayerIn& L = in[size_t(il)];
            lin(l.q_a, L.q_a);
            lin(l.q_b, L.q_b);
            lin(l.kv_a, L.kv_a);
            lin(l.gate, L.gate);
            lin(l.out, L.out);
            lin(l.dense.gate, L.dense_gate);
            lin(l.dense.up, L.dense_up);
            lin(l.dense.down, L.dense_down);
            L.k_b = {q8(reinterpret_cast<const uint16_t*>(l.k_b.data), l.heads, Kr, NoR, NoR), Kr, NoR};
            L.v_b = {q8(reinterpret_cast<const uint16_t*>(l.v_b.data), l.heads, V, Kr, Kr), V, Kr};
            L.an = f32(l.an);
            L.q_n = f32(l.q_n);
            L.kv_n = f32(l.kv_n);
            L.sinks = f32(l.sinks);
            L.an_post = f32(l.an_post);
            L.fn = f32(l.fn);
            L.fn_post = f32(l.fn_post);
            L.attn_fn = f32(l.attn_mix.fn);
            L.attn_base = f32(l.attn_mix.base);
            L.attn_scale = f32(l.attn_mix.scale);
            L.ffn_fn = f32(l.ffn_mix.fn);
            L.ffn_base = f32(l.ffn_mix.base);
            L.ffn_scale = f32(l.ffn_mix.scale);
            L.heads = l.heads;
            L.sliding = l.sliding;
            L.clamp = l.clamp;
            if (l.sliding) {
                L.swa_index = wi++;
            } else {
                lin(l.iq, L.iq);
                L.ik = bf16(l.ik);
                L.iw = bf16(l.iw);
                L.ikn = f32(l.ikn);
                L.iv = f32(l.iv);
                L.ig = f32(l.ig);
                L.iape = f32(l.iape);
                L.ipn = f32(l.ipn);
                L.sparse_index = si;
                gpu_sparse.push_back(il);
                gpu_sparse_index_[size_t(il)] = si++;
            }
            if (l.engram >= 0) {
                L.ekv = {q8(reinterpret_cast<const uint16_t*>(l.ekv.data), 1, (HC + 1) * H, F, F), (HC + 1) * H, F};
                L.ekvb = f32(l.ekvb);
                L.eln = f32(l.eln);
                L.epg = f32(l.epg);
                L.eg = f32(l.eg);
                L.ehs = f32(l.ehs);
                L.engram = l.engram;
            }
            L.moe = l.experts.gate.data != nullptr;
            if (L.moe) {
                lin(l.latent_down, L.latent_down);
                lin(l.latent_up, L.latent_up);
                // the router in FP16, the precision the pack keeps it in (the loader widened it)
                std::vector<uint16_t> f16(size_t(E) * H);
                const float* src = l.router.as_f32();
                #pragma omp parallel for schedule(static)
                for (int e = 0; e < E; ++e)
                    for (int c = 0; c < H; ++c) f16[size_t(e) * H + size_t(c)] = kernels::f16_from_f32(src[size_t(e) * H + size_t(c)]);
                L.router = reinterpret_cast<const uint16_t*>(gpu->upload(f16.data(), f16.size() * 2));
                L.bias = f32(l.bias);
            }
        }
        hy4g::HeadIn head_in;
        lin(output, head_in.lm_head);
        head_in.mix_fn = f32(output_mix.fn);
        head_in.mix_base = f32(output_mix.base);
        head_in.mix_scale = f32(output_mix.scale);
        head_in.norm = f32(output_norm);
        gpu->set_layers(in, head_in);
        // the scratch experts on GPU0: opt-in (HY4_STREAM_MISSES=1) cold-expert streaming from the arena
        if (stream_misses_enabled() && pack.arena_staged() && !moe_layers.empty()) {
            const int moe_layer = moe_layers.front();
            const auto sample = pack.expert(moe_layer, 0);
            const auto layout = hy4x::expert_record_layout(sample.gate, sample.up, sample.down);
            gpu->set_record_layout({layout.bytes,
                                    {layout.trellis[0], layout.trellis[1], layout.trellis[2]},
                                    {layout.suh[0], layout.suh[1], layout.suh[2]},
                                    {layout.svh[0], layout.svh[1], layout.svh[2]},
                                    sample.gate.bits, sample.gate.frac, pack.arena_avx2_swz2()});
        }
        // Main GPU's expert runner (for cached experts and/or scratch-streamed cold misses).
        expert_dev[0] = std::make_unique<hy4x::HipExl3Experts>(placement.gpu, main_reserve_bytes());
        expert_dev[0]->set_stats(&profiler.experts);
        expert_dev[0]->set_band8(pack.arena_band8());
        expert_dev[0]->set_arena_avx2_swz2(pack.arena_avx2_swz2());
        std::cerr << "Hy4 GPU: resident forward on device " << placement.gpu << ": " << (gpu->device_bytes() >> 20)
                  << " MiB of weights and scratch (kv_b and the Engram projections planar Q8_0, routers FP16, KV "
                  << (placement.kv_q8 ? "q8_0 + Hadamard, FP16 RoPE" : "fp16") << "), "
                  << gpu_sparse.size() << " sparse layers, " << gpu->scratch_room() << " scratch experts, reserve "
                  << (main_reserve_bytes() >> 20) << " MiB, free VRAM " << (gpu->free_bytes() >> 20) << " MiB\n";
    }

    // The Engram lookup of one token for the pre-gather: false when the token owns no n-gram.
    bool gpu_engram(const Layer& l, int e, int token, int pos, float* out) const {
        if (no_ngram[size_t(token)]) return false;
        const auto id = [&](int p) { return p >= 0 ? token_map[history[size_t(p)]] : pad; };
        if (id(pos) == UINT64_MAX) return false;
        uint64_t h = id(pos) * mult[size_t(e) * 3];
        for (int n = 1; n <= 2; ++n) {
            const uint64_t prev = id(pos - n);
            h ^= (prev == UINT64_MAX ? pad : prev) * mult[size_t(e) * 3 + n];
            for (int j = (n - 1) * EN / 2; j < n * EN / 2; ++j) {
                const size_t c = size_t(e * EN + j);
                l.engram_table.row(engram_row(h, primes[c], offs[c]), out + j * EH);
                norm(out + j * EH, EH, std::numeric_limits<float>::epsilon(), l.eln.as_f32() + j * EH);
            }
        }
        return true;
    }

    // The sparse selection of row t at position p in the sparse layer of index si: every position
    // while the indexer's window covers the context, else what the device selected.
    std::vector<int> gpu_pick(int si, int t, int p, const hy4g::Results& r) const {
        if (p / Group <= max_groups) {
            std::vector<int> sel(size_t(p) + 1);
            std::iota(sel.begin(), sel.end(), 0);
            return sel;
        }
        const size_t at = size_t(si) * MaxBatch + size_t(t);
        const int count = r.n_sel[at];
        require(count > 0 && count <= hy4g::kMaxSelected, "the GPU indexer selected " + std::to_string(count) + " rows");
        return std::vector<int>(r.sel + at * hy4g::kMaxSelected, r.sel + (at + 1) * hy4g::kMaxSelected);
    }

    // After a verify window on the GPU-resident forward: history and the sparse layers' host mirrors
    // keep rows [0, pos0 + keep).  The device needs nothing rolled back: every cache is addressed by position.
    void gpu_window_commit(int pos0, int keep) {
        if (!gpu || !spec_active_) return;
        history.resize(size_t(pos0 + keep));
        if (host_spec_taps_)
            for (const int il : gpu_sparse) layer[size_t(il)].kv.resize(size_t(pos0 + keep) * (Kr + R));
    }

    // One step on the device: the pre-gather (embeddings, RoPE tables, Engram lookups) into one
    // pinned buffer, the forward, the readback.  The result is the greedy pick as a 1-hot row
    // (4 bytes cross the PCIe bus for it), or the full logits when a dump or the journal wants them.
    Vec gpu_eval(const int* tokens, int n, int pos, bool logits, int* row_argmax) {
        hy4g::Engine& engine = *gpu;
        hy4g::Input& in = engine.input();
        {
            ProfileScope scope(profiler, profiler.phase->engram);
            for (int t = 0; t < n; ++t) {
                tok.row(size_t(tokens[t]), in.tok_rows[t]);
                for (int theta = 0; theta < 2; ++theta) {
                    const Rope rope(pos + t, theta ? freq_swa : freq);
                    for (int j = 0; j < R / 2; ++j) {
                        in.rope[t][theta][j][0] = rope.cs[j];
                        in.rope[t][theta][j][1] = rope.sn[j];
                    }
                }
                const Rope pooled(((pos + t) / Group) * Group, freq);
                for (int j = 0; j < R / 2; ++j) {
                    in.rope_pooled[t][j][0] = pooled.cs[j];
                    in.rope_pooled[t][j][1] = pooled.sn[j];
                }
            }
            const int n_eng = int(exl3->engram().size());
            #pragma omp parallel for collapse(2) schedule(static) if (n > 1)
            for (int t = 0; t < n; ++t)
                for (int e = 0; e < n_eng; ++e) {
                    const Layer& l = layer[size_t(exl3->engram()[size_t(e)].layer)];
                    in.active[e][t] = gpu_engram(l, e, tokens[t], pos + t, in.engram[e][t]) ? 1 : 0;
                }
        }
        const auto started = std::chrono::steady_clock::now();
        const auto gpu_snap0 = profiler.gpu_snapshot();
        const int64_t moe_ns0 = profiler.phase->moe.load(std::memory_order_relaxed);
        hy4g::Request req;
        req.n = n;
        req.pos0 = pos;
        req.head_last = logits && !row_argmax;
        req.head_all = row_argmax != nullptr;
        req.full_logits = dump_logits || full_logits_wanted();
        req.want_hidden = host_spec_taps_;
        req.capture_taps = host_spec_taps_;
        req.allow_doorbell = !placement.verify_experts && !adapt_sync_fills();
        const bool defer_step_adapt = expert_adapt && !window_ && req.allow_doorbell;
        if (defer_step_adapt) publish_landed();
        std::vector<RouteEntry> step_log;
        struct StepAdaptHooks {
            Model& m;
            bool active;
            ~StepAdaptHooks() {
                if (active) {
                    m.route_log_ = nullptr;
                    m.defer_step_adapt_ = false;
                }
            }
        } step_hooks{*this, defer_step_adapt};
        if (defer_step_adapt) {
            step_log.reserve(moe_layers.size() * size_t(n));
            route_log_ = &step_log;
            defer_step_adapt_ = true;
        }
        hy4g::MoEHost host{this, &Model::gpu_moe_dispatch, &Model::gpu_moe_collect};
        engine.forward(req, host);
        if (defer_step_adapt) {
            step_hooks.active = false;
            route_log_ = nullptr;
            defer_step_adapt_ = false;
            if (peer_p2p_active_ && expert_dev[1]) expert_dev[1]->order_fills_after(nullptr);
            const int phase = profiler.phase == &profiler.decode ? 1 : 0;
            const auto journal = hy4a::layer_rows(step_log, n);
            hy4a::replay_committed(journal, n, n, [&](int, const RouteEntry& entry) { replay_call(entry, phase); });
        }
        if (gpu_dfly_active_ && !window_ && logits)
            engine.commit_draft_source(pos, n - 1);
        const hy4g::Results& r = engine.results();
        const int rows = req.head_all ? n : req.head_last ? 1 : 0;
        for (int t = 0; t < rows; ++t) require(r.finite[t], "non-finite logits");
        if (req.full_logits)
            for (int t = 0; t < rows; ++t)
                journal_logits(pos + (req.head_all ? t : n - 1), tokens[req.head_all ? t : n - 1],
                               r.logits + size_t(t) * Vocab, Vocab, context_hash(history, pos + (req.head_all ? t : n - 1)));
        Vec result;
        if (req.head_last) {
            const int best = r.last_argmax[req.head_all ? n - 1 : 0];
            require(best >= 0 && best < Vocab, "the head picked no token");
            if (req.full_logits)
                result.assign(r.logits + size_t(rows - 1) * Vocab, r.logits + size_t(rows) * Vocab);
            else {
                result.assign(size_t(Vocab), 0.f);
                result[size_t(best)] = 1.f;
            }
        }
        if (req.head_all)
            for (int t = 0; t < n; ++t) row_argmax[t] = r.row_argmax[t];
        if (host_spec_taps_) {
            // the drafter's captures: the final-normed hidden and the sparse selections of every row
            const auto pick_of = [&](int i, int t) {
                const int target = hy4dfly::kTargetLayers[i];
                return gpu_pick(gpu_sparse_index_[size_t(target)], t, pos + t, r);
            };
            if (!window_) {
                anchor_hidden_.assign(r.hidden + size_t(n - 1) * H, r.hidden + size_t(n) * H);
                for (int i = 0; i < 5; ++i) pick_[i] = pick_of(i, n - 1);
            } else {
                row_hidden_.assign(size_t(n), Vec());
                for (int t = 0; t < n; ++t) row_hidden_[size_t(t)].assign(r.hidden + size_t(t) * H, r.hidden + size_t(t + 1) * H);
                for (int i = 0; i < 5; ++i) {
                    row_pick_[i].clear();
                    for (int t = 0; t < n; ++t) row_pick_[i].push_back(pick_of(i, t));
                }
            }
            // the sparse layers' KV rows of this step, as the drafter gathers them
            for (size_t si = 0; si < gpu_sparse.size(); ++si) {
                auto& kv = layer[size_t(gpu_sparse[si])].kv;
                kv.resize(size_t(pos + n) * (Kr + R));
                for (int k = 0; k < n * (Kr + R); ++k)
                    kv[size_t(pos) * (Kr + R) + size_t(k)] =
                        kernels::f32_from_f16(r.kv_rows[size_t(si) * size_t(n) * (Kr + R) + size_t(k)]);
            }
        }
        const int64_t elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count();
        const int64_t sub_ns = Profiler::gpu_span(gpu_snap0, profiler.gpu_snapshot()) +
                               (profiler.phase->moe.load(std::memory_order_relaxed) - moe_ns0);
        profiler.resident[size_t(profiler.phase == &profiler.decode ? 1 : 0)].fetch_add(
            std::max<int64_t>(0, elapsed_ns - sub_ns), std::memory_order_relaxed);
        return result;
    }

    static bool fast_prefill_env_enabled() {
        static const bool on = [] {
            const char* env = std::getenv("HY4_FAST_PREFILL");
            return !(env && *env && std::strcmp(env, "0") == 0);
        }();
        return on;
    }

    bool can_batched_prefill(size_t prompt_len, int width) const {
        if (!gpu || prompt_len <= 64 || width <= MaxBatch) return false;
        // Stage 5's routed-expert kernels accept homogeneous K3 or K3.5.
        if (!moe_layers.empty()) {
            const auto gate = exl3->expert(moe_layers.front(), 0).gate;
            if (gate.bits != 3) return false;
        }
        if (placement.verify_experts || host_spec_taps_ || !fast_prefill_env_enabled()) return false;
        if (!hy4p::supported(placement.gpu)) return false;
        if (expert_dev[1] && expert_slots[1] > 0 && !hy4p::supported(placement.peer)) return false;
        return true;
    }

    Vec gpu_batched_prefill(const std::vector<int>& prompt, int chunk_cap,
                            const PrefillProgressFn* on_chunk = nullptr) {
        WallScope wall(profiler);
        const int max_c = int(std::min<size_t>({size_t(chunk_cap), size_t(hy4p::kMaxChunk), prompt.size()}));
        require(history.size() + prompt.size() <= 1048576, "position out of range");
        if (expert_adapt) land_everything();

        const size_t sparse_rows_need = std::max<size_t>(size_t(placement.sparse_cap),
                                                         history.size() + prompt.size() + 64);
        const bool frac = !moe_layers.empty() && exl3->expert(moe_layers.front(), 0).gate.frac;
        const size_t ws_need = hy4p::PrefillEngine::workspace_bytes(max_c, sparse_rows_need, frac);
        const size_t reserve0 = size_t(std::max(0, placement.vram_reserve_mib)) << 20;
        const size_t free_before = gpu->free_bytes();

        uint8_t* lent_ptr = nullptr;
        size_t lent_bytes = 0;
        int lent_ranks = 0;
        std::vector<hy4x::HipExl3Experts::LentEntry> lent_evicted;

        if (expert_dev[0] && expert_slots[0] > 0 && free_before < ws_need + reserve0 + (64u << 20)) {
            const size_t rank_bytes = moe_layers.size() * expert_dev[0]->record_bytes();
            const int want_ranks = std::min({12, expert_slots[0], int((ws_need + rank_bytes - 1) / rank_bytes)});
            if (want_ranks > 0) {
                lent_ptr = expert_dev[0]->lend_tail(want_ranks, &lent_bytes, lent_evicted);
                lent_ranks = want_ranks;
                for (const auto& ent : lent_evicted)
                    expert_tier[size_t(moe_layers[size_t(ent.layer)])][size_t(ent.expert)] = 0;
            }
        }

        std::vector<uint8_t> scratch_rec;
        if (lent_ptr && !exl3->arena_staged() && !moe_layers.empty()) {
            const auto sample = exl3->expert(moe_layers.front(), 0);
            scratch_rec.resize(hy4x::HipExl3Experts::expert_bytes(sample.gate, sample.up, sample.down));
        }

        struct RestoreCtx {
            Model* self;
            std::vector<uint8_t>* scratch;
        } rctx{this, &scratch_rec};

        auto get_rec_fn = [](void* c, int moe_l, int exp) -> const uint8_t* {
            auto& rc = *static_cast<RestoreCtx*>(c);
            const int il = rc.self->moe_layers[size_t(moe_l)];
            if (rc.self->exl3->arena_staged()) return rc.self->exl3->expert_record(il, exp);
            const auto h = rc.self->exl3->expert(il, exp);
            hy4x::HipExl3Experts::gather_expert(rc.scratch->data(), h.gate, h.up, h.down);
            return rc.scratch->data();
        };

        struct LoanGuard {
            Model& m;
            std::vector<hy4x::HipExl3Experts::LentEntry>& ev;
            const uint8_t* (*fn)(void*, int, int);
            void* ctx;
            bool active;
            double restore() {
                if (!active) return 0.0;
                active = false;
                const double ms = m.expert_dev[0]->restore_tail(ev, fn, ctx);
                for (const auto& ent : ev) {
                    if (m.expert_dev[0]->owner(ent.layer, ent.slot) == ent.expert)
                        m.expert_tier[size_t(m.moe_layers[size_t(ent.layer)])][size_t(ent.expert)] = 1;
                }
                return ms;
            }
            ~LoanGuard() {
                if (!active) return;
                try { (void)restore(); } catch (...) {}
            }
        } loan_guard{*this, lent_evicted, get_rec_fn, &rctx, lent_ranks > 0};

        const int peer_ord = (expert_dev[1] && expert_slots[1] > 0) ? placement.peer : -1;
        auto pf = std::make_unique<hy4p::PrefillEngine>(
            *gpu, max_c, history.size() + prompt.size() + 64,
            lent_ptr, lent_bytes, reserve0, peer_ord, peer_reserve_bytes(),
            exl3->arena_band8(), frac, exl3->arena_avx2_swz2());

        const size_t main_free_pf = gpu->free_bytes();
        const size_t peer_free_pf = (peer_ord >= 0 && expert_dev[1]) ? expert_dev[1]->free_bytes() : 0;

        std::vector<float> tok_rows(size_t(max_c) * H);
        std::array<std::vector<float>, 4> eng_rows;
        std::array<std::vector<uint8_t>, 4> eng_act;
        for (int e = 0; e < 4; ++e) {
            eng_rows[size_t(e)].resize(size_t(max_c) * F, 0.f);
            eng_act[size_t(e)].resize(size_t(max_c), 0);
        }
        std::vector<float> rope_buf(size_t(max_c) * 2 * R);
        std::vector<float> rope_pl_buf(size_t(max_c) * R);

        hy4p::PrefillCallbacks cb{};
        cb.ctx = this;
        cb.tier_of = [](void* c, int il, int exp) -> uint8_t {
            return static_cast<const Model*>(c)->expert_tier[size_t(il)][size_t(exp)];
        };
        cb.main_expert = [](void* c, int il, int exp) -> const hy4x::DeviceExpert* {
            const auto& m = *static_cast<const Model*>(c);
            return m.expert_dev[0] ? m.expert_dev[0]->expert_if_held(m.moe_index[size_t(il)], exp) : nullptr;
        };
        cb.peer_expert = [](void* c, int il, int exp) -> const hy4x::DeviceExpert* {
            const auto& m = *static_cast<const Model*>(c);
            return m.expert_dev[1] ? m.expert_dev[1]->expert_if_held(m.moe_index[size_t(il)], exp) : nullptr;
        };
        if (exl3->arena_staged()) {
            cb.cold_record = [](void* c, int il, int exp) -> const uint8_t* {
                return static_cast<const Model*>(c)->exl3->expert_record(il, exp);
            };
            if (!moe_layers.empty()) {
                cb.arena_base = exl3->expert_record(moe_layers.front(), 0);
                cb.arena_bytes = exl3->arena_bytes();
            }
        }
        cb.cpu_moe_bg = [](void* c, int il, const float* xr_h, int, const int* ids,
                           const int* t_rows, const int* o_rows, int cnt, float* out_h) {
            auto& l = static_cast<Model*>(c)->layer[size_t(il)];
            l.experts_cpu->run_rows_bg(l.experts_layer, xr_h, F, ids, t_rows, o_rows, cnt, out_h, F);
        };
        cb.cpu_moe_join = [](void* c, int il) {
            auto& l = static_cast<Model*>(c)->layer[size_t(il)];
            l.experts_cpu->run_rows_join();
        };
        cb.observe_routes = [](void* c, int il, int m_tok, const int32_t* ids_h) {
            auto& m = *static_cast<Model*>(c);
            const size_t im = size_t(m.moe_index[size_t(il)]);
            float* usage = m.expert_adapt ? (m.adapt.usage.data() + im * E) : nullptr;
            for (int t = 0; t < m_tok; ++t) {
                std::array<uint8_t, E> seen{};
                for (int i = 0; i < Top; ++i) {
                    const int e = ids_h[size_t(t) * Top + size_t(i)];
                    require(e >= 0 && e < E, "the router picked expert " + std::to_string(e));
                    const uint8_t tier = m.expert_tier[size_t(il)][size_t(e)];
                    if (!m.placement.record.empty()) ++m.counts[size_t(il)][size_t(e)];
                    ++m.routed[tier];
                    if (m.expert_adapt) {
                        hy4a::observe_route(
                            e, tier, seen.data(),
                            [&](uint8_t served, int) {
                                usage[size_t(e)] += 1.f;
                                ++m.adapt.routes[0][served];
                            },
                            [&](int) {});
                    }
                }
                if (m.expert_adapt) {
                    ++m.adapt.windows[im];
                    if ((m.adapt.windows[im] + im) % uint64_t(m.adapt.every) == 0) {
                        for (int e = 0; e < E; ++e) usage[size_t(e)] *= m.adapt.decay;
                    }
                }
            }
        };

        const bool want_full = dump_logits || full_logits_wanted();
        Vec full_logits_out(want_full ? size_t(Vocab) : 0, 0.f);
        int best_tok = -1;
        int n_chunks = 0;
        const auto t_chunks0 = std::chrono::steady_clock::now();

        for (size_t off = 0; off < prompt.size(); off += size_t(max_c)) {
            const int m = int(std::min<size_t>(size_t(max_c), prompt.size() - off));
            const int pos0 = int(history.size());
            const bool is_last = (off + size_t(m) == prompt.size());
            history.insert(history.end(), prompt.begin() + static_cast<std::ptrdiff_t>(off),
                           prompt.begin() + static_cast<std::ptrdiff_t>(off + size_t(m)));

            {
                ProfileScope scope(profiler, profiler.phase->engram);
                const int n_eng = int(exl3->engram().size());
                #pragma omp parallel for schedule(static) if (m > 1)
                for (int t = 0; t < m; ++t) {
                    const int tok_id = prompt[off + size_t(t)];
                    tok.row(size_t(tok_id), tok_rows.data() + size_t(t) * H);
                    for (int theta = 0; theta < 2; ++theta) {
                        const Rope rp(pos0 + t, theta ? freq_swa : freq);
                        float* dst = rope_buf.data() + (size_t(t) * 2 + size_t(theta)) * R;
                        for (int j = 0; j < R / 2; ++j) {
                            dst[2 * j] = rp.cs[j];
                            dst[2 * j + 1] = rp.sn[j];
                        }
                    }
                    const Rope rpl(((pos0 + t) / Group) * Group, freq);
                    float* dst_pl = rope_pl_buf.data() + size_t(t) * R;
                    for (int j = 0; j < R / 2; ++j) {
                        dst_pl[2 * j] = rpl.cs[j];
                        dst_pl[2 * j + 1] = rpl.sn[j];
                    }
                    for (int e = 0; e < n_eng; ++e) {
                        const Layer& l = layer[size_t(exl3->engram()[size_t(e)].layer)];
                        eng_act[size_t(e)][size_t(t)] =
                            gpu_engram(l, e, tok_id, pos0 + t, eng_rows[size_t(e)].data() + size_t(t) * F) ? 1 : 0;
                    }
                }
            }

            hy4p::ChunkInput cin{};
            cin.m = m;
            cin.pos0 = pos0;
            cin.tok_rows = tok_rows.data();
            for (int e = 0; e < 4; ++e) {
                cin.engram_rows[e] = eng_rows[size_t(e)].data();
                cin.engram_active[e] = eng_act[size_t(e)].data();
            }
            cin.rope = rope_buf.data();
            cin.rope_pooled = rope_pl_buf.data();
            cin.final_chunk = is_last;
            cin.want_full_logits = is_last && want_full;

            const auto tc0 = std::chrono::steady_clock::now();
            pf->run_chunk(cin, cb, is_last ? &best_tok : nullptr,
                          (is_last && want_full) ? full_logits_out.data() : nullptr);
            const int64_t dt_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - tc0)
                                      .count();
            profiler.resident[0].fetch_add(dt_ns, std::memory_order_relaxed);
            ++n_chunks;
            if (on_chunk && *on_chunk) {
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_chunks0).count();
                if (!(*on_chunk)(off + size_t(m), prompt.size(), elapsed_ms)) {
                    pf.reset();
                    (void)loan_guard.restore();
                    reset_session();
                    return {};
                }
            }
        }

        const double chunks_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_chunks0).count();
        const size_t main_extra = pf->main_extra_bytes();
        const size_t peer_ws = pf->peer_bytes();
        pf.reset(); // synchronize & release prefill workspaces BEFORE restoring lent ranks!
        const double restore_ms = loan_guard.restore();
        if (expert_adapt) {
            const auto t_ad0 = std::chrono::steady_clock::now();
            for (size_t m = 0; m < moe_layers.size(); ++m) {
                const int il = moe_layers[m];
                uint8_t* incoming = adapt.incoming.data() + size_t(il) * E;
                const uint8_t* tier = expert_tier[size_t(il)].data();
                const float* usage = adapt.usage.data() + m * E;
                const uint64_t window = adapt.windows[m];
                // Fill any empty slots first (e.g. when started with --no-expert-profile)
                for (int d = 0; d < 2; ++d) {
                    auto* dev = expert_dev[size_t(d)].get();
                    if (!dev || expert_slots[size_t(d)] <= 0) continue;
                    while (dev->fill_room() > 0) {
                        const int slot = dev->free_slot(int(m), expert_slots[size_t(d)]);
                        if (slot < 0) break;
                        int best_e = -1;
                        float best_u = adapt.min_usage;
                        for (int e = 0; e < E; ++e) {
                            if (!tier[size_t(e)] && !incoming[size_t(e)] && usage[size_t(e)] >= best_u) {
                                best_u = usage[size_t(e)];
                                best_e = e;
                            }
                        }
                        if (best_e < 0) break;
                        dev->submit_fill(int(m), slot, best_e, exl3->expert_record(il, best_e));
                        incoming[size_t(best_e)] = 1;
                        ++adapt.compulsory;
                        if (adapt.log)
                            adapt.log << window << " P " << il << " fill    dev " << d << " slot " << slot
                                      << " expert " << best_e << '\n';
                    }
                }
                const bool any_room = (expert_dev[0] && expert_slots[0] > 0 && expert_dev[0]->adapt_room() > 0) ||
                                      (expert_dev[1] && expert_slots[1] > 0 && expert_dev[1]->adapt_room() > 0);
                if (any_room || adapt_sync_fills()) {
                    if (adapt_sync_fills()) publish_landed();
                    plan_swaps(il, int(m));
                } else {
                    adapt.swap_due[m] = 1;
                }
            }
            if (adapt_sync_fills()) land_everything();
            adapt.submit_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_ad0).count();
        }

        {
            char line[384];
            if (peer_ord >= 0) {
                std::snprintf(line, sizeof line,
                              "Hy4 prefill: %zu tokens in %d chunk%s (M <= %d), chunks %.1f ms, lent %d ranks "
                              "(%zu MiB, +%zu MiB main / %zu MiB peer ws), restore_tail %.1f ms (%zu experts); "
                              "free VRAM during prefill main %zu MiB, peer %zu MiB\n",
                              prompt.size(), n_chunks, n_chunks == 1 ? "" : "s", max_c, chunks_ms,
                              lent_ranks, lent_bytes >> 20, main_extra >> 20, peer_ws >> 20,
                              restore_ms, lent_evicted.size(), main_free_pf >> 20, peer_free_pf >> 20);
            } else {
                std::snprintf(line, sizeof line,
                              "Hy4 prefill: %zu tokens in %d chunk%s (M <= %d), chunks %.1f ms, lent %d ranks "
                              "(%zu MiB, +%zu MiB main ws), restore_tail %.1f ms (%zu experts); "
                              "free VRAM during prefill main %zu MiB\n",
                              prompt.size(), n_chunks, n_chunks == 1 ? "" : "s", max_c, chunks_ms,
                              lent_ranks, lent_bytes >> 20, main_extra >> 20,
                              restore_ms, lent_evicted.size(), main_free_pf >> 20);
            }
            std::cerr << line;
        }

        require(best_tok >= 0 && best_tok < Vocab, "the head picked no token");
        if (want_full) {
            const int last_p = int(history.size()) - 1;
            journal_logits(last_p, prompt.back(), full_logits_out.data(), Vocab, context_hash(history, last_p));
            return full_logits_out;
        }
        Vec result(size_t(Vocab), 0.f);
        result[size_t(best_tok)] = 1.f;
        return result;
    }

    // The engine's call once the router's picks `ids` [n][Top] and the latent rows `xr` [n][F] of
    // MoE layer `il` are on the host: the route accounting of exl3_experts_multi (the counters, the
    // route profile, the verify window's journal, the runtime placement's observation), then the
    // dispatch.  The main GPU's cached experts run from VRAM on the engine's stream; the peer's
    // through its own chain; the CPU tier's rows either stream to GPU0's scratch experts - with
    // --expert-arena, a slot a distinct miss, when they all fit, and never under --verify-experts -
    // or run on the CPU tier in the background.  Nothing waits here.
    static void gpu_moe_dispatch(void* ctx, int il, int n, const int32_t* ids, const float* xr) {
        static_cast<Model*>(ctx)->gpu_moe_dispatch_(il, n, ids, xr);
    }
    void gpu_moe_dispatch_(int il, int n, const int32_t* ids, const float* xr) {
        ProfileScope scope(profiler, profiler.phase->moe);
        const Layer& l = layer[size_t(il)];
        const size_t im = size_t(moe_index[il]);
        const int phase = profiler.phase == &profiler.decode ? 1 : 0;
        gmoe = GpuMoe{};
        gmoe.n = n;
        gmoe.xr = xr;
        const bool live = expert_adapt && !window_ && !defer_step_adapt_;
        if (live) publish_landed();
        std::array<uint8_t, E> seen{}, listed{};
        std::array<int, hy4g::MaxTokens * Top> unique{};
        int unique_count = 0;
        for (int t = 0; t < n; ++t) {
            RouteEntry entry;
            entry.layer = il;
            for (int i = 0; i < Top; ++i) {
                const int e = ids[size_t(t) * Top + size_t(i)];
                require(e >= 0 && e < E, "the router picked expert " + std::to_string(e));
                const uint8_t tier = expert_tier[size_t(il)][size_t(e)];
                entry.experts[size_t(i)] = e;
                entry.tiers[size_t(i)] = tier;
                gmoe.expert_of[size_t(t * Top + i)] = e;
                if (!placement.record.empty()) ++counts[size_t(il)][size_t(e)];
                ++routed[tier];
                if (live)
                    hy4a::observe_route(e, tier, seen.data(),
                                        [&](uint8_t served, int) {
                                            adapt.usage[im * E + size_t(e)] += 1.f;
                                            ++adapt.routes[size_t(phase)][served];
                                        },
                                        [&](int missed) { gmoe.misses.push_back(missed); });
                if (tier) {
                    const size_t d = size_t(tier - 1);
                    const size_t j = size_t(gmoe.count[d]++);
                    gmoe.routes[d][j] = expert_dev[d]->expert(int(im), e);
                    gmoe.rows[d][j] = t;
                    gmoe.dst[d][j] = t * Top + i;
                } else {
                    const size_t j = size_t(gmoe.host_count++);
                    gmoe.host_id[j] = e;
                    gmoe.host_token[j] = t;
                    gmoe.host_row[j] = int(j);
                    gmoe.host_slot[j] = t * Top + i;
                    if (!listed[size_t(e)]) {
                        listed[size_t(e)] = 1;
                        unique[size_t(unique_count++)] = e;
                    }
                }
            }
            if (route_log_) route_log_->push_back(entry);
        }
        require(gmoe.count[0] <= hy4g::MaxTokens * Top && gmoe.count[1] <= hy4g::MaxTokens * Top && gmoe.host_count <= hy4g::MaxTokens * Top,
                "EXL3 expert caches: a token tile routes more experts than a chain holds");
        gmoe.host_values.assign(size_t(gmoe.host_count) * F, 0.f);
        const int room = gpu->scratch_room();
        const bool stream = stream_misses_enabled() && expert_dev[0] != nullptr && unique_count > 0 &&
                            unique_count <= room && exl3->arena_staged() && !placement.verify_experts;
        if (gmoe.host_count > 0 && !stream) {
            l.experts_cpu->run_rows_bg(l.experts_layer, xr, F, gmoe.host_id.data(), gmoe.host_token.data(),
                                       gmoe.host_row.data(), gmoe.host_count, gmoe.host_values.data(), F);
            gmoe.cpu_bg = true;
        }
        if (gmoe.count[1]) {
            if (peer_p2p_active_) {
                gpu->dispatch_peer_p2p(il, *expert_dev[1], gmoe.routes[1].data(), gmoe.rows[1].data(),
                                       gmoe.dst[1].data(), n, gmoe.count[1], l.clamp);
            } else {
                expert_dev[1]->begin(gmoe.routes[1].data(), gmoe.rows[1].data(), xr, F, n, gmoe.count[1], l.clamp);
            }
        }
        if (stream) {
            std::array<const void*, hy4g::kScratchExperts> records{};
            for (int u = 0; u < unique_count; ++u) records[size_t(u)] = exl3->expert_record(il, unique[size_t(u)]);
            (void)gpu->stage_scratch(records.data(), unique_count);
            const hy4x::DeviceExpert* staged = gpu->scratch_experts();
            for (int j = 0; j < gmoe.host_count; ++j) {
                int u = 0;
                while (unique[size_t(u)] != gmoe.host_id[size_t(j)]) ++u;
                const size_t at = size_t(gmoe.count[0]++);
                gmoe.routes[0][at] = staged[size_t(u)];
                gmoe.rows[0][at] = gmoe.host_token[size_t(j)];
                gmoe.dst[0][at] = gmoe.host_slot[size_t(j)];
                ++gmoe.scratch_count;
            }
        }
        if (gmoe.count[0])
            expert_dev[0]->enqueue_device(gmoe.routes[0].data(), gmoe.rows[0].data(), gmoe.dst[0].data(), gpu->latent_dev(),
                                          F, n, gmoe.count[0], l.clamp, gpu->parts_dev(), gpu->stream());
        for (int d = 0; d < 2; ++d) {
            auto& use = expert_use[size_t(d)];
            use.chains += gmoe.count[size_t(d)] ? 1 : 0;
            use.routes += size_t(gmoe.count[size_t(d)]);
            use.shared += gmoe.count[size_t(d)] && gmoe.host_count ? 1 : 0;
        }
        gmoe.streamed = stream ? unique_count : 0;
        streamed_experts += size_t(gmoe.streamed);
        streamed_routes += stream ? size_t(gmoe.host_count) : 0;
    }

    // The engine's call for the rows its own stream will not produce: the peer's chain is finished
    // and the CPU tier's job joined, their rows go to the engine as they are.  The runtime
    // placement's decisions of the call are taken here, its fills ordered behind the main GPU's
    // chains; under --verify-experts every route is checked against the CPU tier.
    static int gpu_moe_collect(void* ctx, int il, float* ext_rows, int32_t* ext_slots) {
        return static_cast<Model*>(ctx)->gpu_moe_collect_(il, ext_rows, ext_slots);
    }
    int gpu_moe_collect_(int il, float* ext_rows, int32_t* ext_slots) {
        ProfileScope scope(profiler, profiler.phase->moe);
        int count = 0;
        if (gmoe.count[1] && !peer_p2p_active_) {
            expert_dev[1]->finish_into(ext_rows + size_t(count) * F);
            for (int j = 0; j < gmoe.count[1]; ++j, ++count)
                ext_slots[count] = gmoe.dst[1][size_t(j)];
        }
        if (gmoe.cpu_bg) {
            layer[size_t(il)].experts_cpu->run_rows_join();
            gmoe.cpu_bg = false;
            for (int j = 0; j < gmoe.host_count; ++j, ++count) {
                std::memcpy(ext_rows + size_t(count) * F, gmoe.host_values.data() + size_t(j) * F, F * sizeof(float));
                ext_slots[count] = gmoe.host_slot[size_t(j)];
            }
        }
        if (expert_adapt && !window_ && !defer_step_adapt_) {
            if (expert_dev[0]) expert_dev[0]->order_fills_after(gpu->stream());
            if (peer_p2p_active_ && expert_dev[1]) expert_dev[1]->order_fills_after(nullptr);
            adapt_step(il, moe_index[il], gmoe.misses);
        }
        if (placement.verify_experts && (gmoe.count[0] || gmoe.count[1]))
            verify_expert_routes_gpu(layer[size_t(il)], il, ext_rows, ext_slots, count);
        return count;
    }

    // --verify-experts on the GPU-resident forward: every route of the call through the CPU tier
    // again, as one job; each GPU row against its CPU row, and each token's combine against the
    // all-CPU one (the bounds are verify_expert_routes').
    void verify_expert_routes_gpu(Layer& l, int il, const float* ext_rows, const int32_t* ext_slots, int ext_count) {
        const int n = gmoe.n, routes = n * Top;
        std::vector<int> ids(size_t(routes), 0), tokens(size_t(routes), 0), rows(size_t(routes), 0);
        for (int s = 0; s < routes; ++s) {
            ids[size_t(s)] = gmoe.expert_of[size_t(s)];
            tokens[size_t(s)] = s / Top;
            rows[size_t(s)] = s;
        }
        gpu->sync();
        std::vector<float> parts(size_t(routes) * F), reference(size_t(routes) * F), w(size_t(routes), 0.f);
        gpu->download_parts(parts.data(), routes);
        gpu->download_weights(w.data(), n);
        l.experts_cpu->run_rows(l.experts_layer, gmoe.xr, F, ids.data(), tokens.data(), rows.data(), routes, reference.data(), F);
        const auto row_of = [&](int slot) -> const float* {
            for (int j = 0; j < ext_count; ++j)
                if (ext_slots[j] == slot) return ext_rows + size_t(j) * F;
            return parts.data() + size_t(slot) * F;
        };
        std::vector<Vec> got(size_t(n), Vec(size_t(F), 0.f)), want(size_t(n), Vec(size_t(F), 0.f));
        std::array<double, MaxBatch> bound{};
        std::ostringstream detail;
        for (int t = 0; t < n; ++t) {
            detail << " token " << t << ':';
            for (int i = 0; i < Top; ++i) {
                const int s = t * Top + i, e = gmoe.expert_of[size_t(s)];
                const uint8_t tier = expert_tier[size_t(il)][size_t(e)];
                const float* row = row_of(s);
                const float* cpu = reference.data() + size_t(s) * F;
                const double d = l2_distance(row, cpu, F);
                require(w[size_t(s)] >= 0, "a router weight is negative");
                bound[size_t(t)] += w[size_t(s)] * d;
                const double rel = d / std::max(norm2(cpu, F), 1e-30);
                detail << ' ' << e << (tier == 1 ? "@main" : tier == 2 ? "@peer" : "@cpu") << std::setprecision(2) << '(' << rel << ')';
                if (tier == 0) {
                    ++expert_parity.host;
                    require(std::memcmp(row, cpu, F * sizeof(float)) == 0,
                            "the CPU tier gave two different rows for one expert and activation (layer " + std::to_string(il) +
                                ", expert " + std::to_string(e) + ")");
                } else {
                    ++expert_parity.routes;
                    expert_parity.worst = std::max(expert_parity.worst, rel);
                    require(d <= kExpertTierTolerance * norm2(cpu, F) + 1e-6,
                            "a cached expert's device row is further from the CPU tier's row than the tolerance (layer " +
                                std::to_string(il) + ", expert " + std::to_string(e) + ")");
                }
                for (int j = 0; j < F; ++j) {
                    got[size_t(t)][size_t(j)] += w[size_t(s)] * row[j];
                    want[size_t(t)][size_t(j)] += w[size_t(s)] * cpu[j];
                }
            }
        }
        ++expert_parity.calls;
        for (int t = 0; t < n; ++t) {
            const double d = l2_distance(got[size_t(t)].data(), want[size_t(t)].data(), F);
            const double norm_want = norm2(want[size_t(t)].data(), F);
            expert_parity.output = std::max(expert_parity.output, d / std::max(norm_want, 1e-30));
            require(d <= bound[size_t(t)] + 1e-4 * norm_want + 1e-7,
                    "a token's combined expert output is outside what its rows' deviations allow (layer " +
                        std::to_string(il) + ", token " + std::to_string(t) + ": deviation " + std::to_string(d) + ", the rows allow " +
                        std::to_string(bound[size_t(t)]) + "); routes, tier and each row's relative error from the CPU tier:" +
                        detail.str());
        }
    }
    uint64_t streamed_experts = 0, streamed_routes = 0;
#endif
#endif
    std::array<Layer, NL> layer{};
    std::vector<uint64_t> mult, primes, offs, token_map;
    std::vector<uint8_t> no_ngram = std::vector<uint8_t>(Vocab);   // EXL3: tokens that own no n-gram
    uint64_t pad = 0;
    std::vector<int> history;
    Tensor engram_table, tok, output, output_norm;
    Mix output_mix;
    float eps = 0, hc_eps = 0, hc_mag = 0, freq = 0, freq_swa = 0, route_scale = 0;
    int dense_ff = 0, max_groups = 0;

    // ---- speculative decoding state ----
    std::unique_ptr<hy4dfly::Drafter> drafter_;
    SpecMetrics spec_metrics_;
    std::array<int, NL> draft_of_{};      // target layer -> draft layer index, or -1
    int spec_block_ = 0;
    bool spec_block_auto_ = false;
    struct SpecBlockController {
        int cur_block = 4;
        bool calibrated = false;
        // Hardware-calibrated RDNA3 cost ratios: b2..b4 share MAX_ROWS=4 weight reads (tiny marginal cost),
        // while b5..b6 cross into MAX_ROWS=8 (+18%..32% round cost).
        std::array<double, 5> p_cond{0.75, 0.65, 0.55, 0.45, 0.38};
        std::array<double, 7> round_ms{0.0, 0.0, 41.5, 44.2, 47.0, 55.5, 62.0};
        std::array<uint64_t, 7> hist{};
        void observe(int rows, int n, int correct, double elapsed_ms) {
            if (rows >= 2 && rows <= 6) {
                ++hist[size_t(rows)];
                if (!calibrated && elapsed_ms > 1.0) {
                    const double scale = elapsed_ms / round_ms[size_t(rows)];
                    for (int w = 2; w <= 6; ++w) round_ms[size_t(w)] *= scale;
                    calibrated = true;
                } else if (elapsed_ms > 1.0) {
                    round_ms[size_t(rows)] = 0.80 * round_ms[size_t(rows)] + 0.20 * elapsed_ms;
                }
            }
            const int eval_steps = std::min(correct + 1, n);
            for (int j = 0; j < eval_steps && j < 5; ++j) {
                const double y = (j < correct) ? 1.0 : 0.0;
                p_cond[size_t(j)] = 0.85 * p_cond[size_t(j)] + 0.15 * y;
            }
            if (correct < n && correct < 5) {
                for (int j = correct + 1; j < 5; ++j)
                    if (p_cond[size_t(j)] > p_cond[size_t(correct)])
                        p_cond[size_t(j)] = 0.92 * p_cond[size_t(j)] + 0.08 * p_cond[size_t(correct)];
            } else if (correct == n && n > 0 && n < 5) {
                p_cond[size_t(n)] = std::max(p_cond[size_t(n)], 0.88 * p_cond[size_t(n - 1)]);
            }
            int best_w = 4;
            double best_score = -1.0;
            for (int w = 3; w <= 6; ++w) {
                double expected = 1.0, pref = 1.0;
                for (int j = 0; j < w - 1; ++j) {
                    pref *= p_cond[size_t(j)];
                    expected += pref;
                }
                const double sc = expected / std::max(1.0, round_ms[size_t(w)]);
                if (sc > best_score) {
                    best_score = sc;
                    best_w = w;
                }
            }
            cur_block = std::clamp(best_w, std::max(3, cur_block - 1), std::min(6, cur_block + 1));
        }
    } spec_ctrl_{};
    bool spec_active_ = false;            // speculative mode enabled
    bool gpu_dfly_active_ = false;        // GPU-resident DFly2 drafter active in Engine
    bool host_spec_taps_ = false;         // host hidden/KV tap readback active (CPU drafter or parity check)
    bool verify_dfly_gpu_ = false;        // HY4_VERIFY_DFLY_GPU=1 side-by-side GPU vs CPU DFly2 check
    Vec cpu_step0_hidden_;
    struct DflyParityStats {
        uint64_t rounds = 0, step0_match = 0, all_proposals = 0, all_match = 0;
        double cos_sum = 0.0, max_rel_l2 = 0.0;
    } dfly_parity_{};
    bool window_ = false;                 // a verify window is being evaluated
    std::array<std::vector<int>, 5> pick_;     // anchor row's selected sparse indices per draft layer
    Vec anchor_hidden_;                        // anchor row's final-normed head input
    std::vector<Vec> row_hidden_;              // per verify row: same quantity
    bool want_window_logits_ = false;
    Vec cpu_window_logits_;                    // flat [rows * Vocab] logits on CPU verify windows when dump_logits is set
    std::array<std::vector<std::vector<int>>, 5> row_pick_;  // per draft layer, per verify row
    hy4v::WindowRollback<Layer>* window_guard_ = nullptr;
    struct RouteEntry {                       // one rank() call's expert picks (one window row)
        int layer;
        std::array<int, Top> experts;
        std::array<uint8_t, Top> tiers;
    };
    std::vector<RouteEntry>* route_log_ = nullptr;  // active inside a verify window or deferred step
    bool defer_step_adapt_ = false;                 // defers non-window forward() adapt past doorbell completion

#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
    struct PendingAdapt {
        std::vector<RouteEntry> log;
        int rows = 0, keep = 0;
        bool active = false;
    } pending_adapt_;

    static void flush_pending_adapt_cb(void* ctx) {
        static_cast<Model*>(ctx)->flush_pending_adapt();
    }

    void flush_pending_adapt() {
        if (!pending_adapt_.active) return;
        pending_adapt_.active = false;
        if (!expert_adapt) {
            pending_adapt_.log.clear();
            return;
        }
        if (peer_p2p_active_ && expert_dev[1]) expert_dev[1]->order_fills_after(nullptr);
        const std::vector<hy4a::LayerRows<RouteEntry>> journal =
            hy4a::layer_rows(pending_adapt_.log, pending_adapt_.rows);
        hy4a::replay_committed(journal, pending_adapt_.rows, pending_adapt_.keep,
                               [&](int, const RouteEntry& entry) { replay_call(entry); });
        ++adapt.spec_windows;
        adapt.spec_fed += size_t(pending_adapt_.keep);
        adapt.spec_unfed += size_t(pending_adapt_.rows - pending_adapt_.keep);
        pending_adapt_.log.clear();
    }

    // One committed row's call of one MoE layer of a verify window, fed to the runtime placement
    // after the window and its rollback, in the place the serial layer call it stands for has
    // (spec_round; hy4_adapt.hpp).  The row's routes count under the tiers that served them in the
    // window - the journal's - and the experts the CPU tier served then are this call's misses; one
    // that has become resident since is left alone by adapt_step.  Nothing of the window is in
    // flight here.
    void replay_call(const RouteEntry& entry, int phase = 1) {
        const size_t il = size_t(entry.layer);
        const int m = moe_index[il];
        require(m >= 0, "the route journal of a verify window names a layer without routed experts");
        publish_landed();
        float* usage = adapt.usage.data() + size_t(m) * E;
        uint64_t* served = adapt.routes[size_t(phase)].data();
        std::array<uint8_t,E> seen{};
        std::vector<int> misses;
        hy4a::observe_row(entry, Top, seen.data(),
                          [&](uint8_t tier, int e) { usage[size_t(e)] += 1.f; ++served[tier]; },
                          [&](int e) { misses.push_back(e); });
        adapt_step(int(il), m, misses);
    }
#endif

    static void spec_embed(void* ctx, int64_t token, float* out) {
        static_cast<Model*>(ctx)->tok.row(size_t(token), out);
    }
    // The GPU-resident forward serves this model (an EXL3 checkpoint on a HIP device, unless
    // HY4_GPU_RESIDENT=0 or --verify-exl3); else the CPU path and its rollback journal.
    bool resident() const {
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        return gpu != nullptr;
#else
        return false;
#endif
    }
    static int64_t spec_greedy(void* ctx, const float* hidden) {
        auto& m = *static_cast<Model*>(ctx);
        if (m.verify_dfly_gpu_ && m.cpu_step0_hidden_.empty())
            m.cpu_step0_hidden_.assign(hidden, hidden + H);
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        // The head in VRAM: the 120,832 logits never leave the device, 4 bytes come back.
        if (m.gpu) return m.gpu->head_argmax(hidden);
#endif
        Vec y(hidden, hidden + H), logits(m.output.rows);
        mul(m.output, y.data(), logits.data(), true
#ifdef STRATA_HY4_HIP
            , &profiler.head
#endif
        );
        return hy4v::argmax(logits.data(), int(logits.size()));
    }

    Vec eval_batch(const int* tokens, int n, bool logits, int* row_argmax = nullptr) {
        WallScope wall(profiler);
        const int pos = int(history.size());
        history.insert(history.end(),tokens,tokens+n);
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (gpu) return gpu_eval(tokens, n, pos, logits, row_argmax);
#endif
        Batch x(n,Vec(H*HC)), cur(n);
        std::vector<std::array<float,HC>> post(n);
        for (int t = 0; t < n; ++t) {
            tok.row(tokens[t],x[t].data());
            for (int k = 1; k < HC; ++k) std::copy_n(x[t].data(),H,x[t].data()+k*H);
        }
        for (auto& l : layer) {
            for (int t = 0; t < n; ++t) {
                if (l.engram >= 0) { ProfileScope scope(profiler, profiler.phase->engram); engram(l,x[t],pos+t); }
                cur[t] = l.attn_mix.reduce(x[t],eps,hc_eps,hc_mag,post[t].data());
                norm(cur[t],l.an,eps);
            }
            Batch sum;
            { ProfileScope scope(profiler, profiler.phase->attn); sum = attention_batch(l,cur,pos); }
            for (int t = 0; t < n; ++t) {
                norm(sum[t],l.an_post,eps);
                Mix::add(x[t],sum[t],post[t].data());
                cur[t] = l.ffn_mix.reduce(x[t],eps,hc_eps,hc_mag,post[t].data());
                norm(cur[t],l.fn,eps);
            }
            sum = l.dense.run_batch(cur);
            if (l.experts.gate.data) {
                Batch r;
                { ProfileScope scope(profiler, profiler.phase->moe); r = moe_batch(l,cur); }
                for (int t = 0; t < n; ++t)
                    for (int j = 0; j < H; ++j) sum[t][j] += r[t][j];
            }
            for (int t = 0; t < n; ++t) {
                norm(sum[t],l.fn_post,eps);
                Mix::add(x[t],sum[t],post[t].data());
            }
        }
        if (!logits) return {};
        Vec result;
        {
            ProfileScope scope(profiler, profiler.phase->head);
            if (row_argmax) {
                // Verify window: every row's greedy pick from one batched head
                // pass, plus each row's final-normed hidden for diagnosis.
                Batch ys(n);
                for (int t = 0; t < n; ++t) {
                    auto y = output_mix.reduce(x[t],eps,hc_eps,hc_mag,nullptr);
                    norm(y,output_norm,eps);
                    ys[t] = std::move(y);
                }
                const auto all = mul_batch(output,ys);
                for (int t = 0; t < n; ++t) {
                    require(std::all_of(all[t].begin(),all[t].end(),
                                        [](float v) { return std::isfinite(v); }),
                            "non-finite logits");
                    row_argmax[t] = hy4v::argmax(all[t].data(),int(all[t].size()));
                    journal_logits(pos + t, tokens[t], all[t].data(), int(all[t].size()),
                                   context_hash(history, pos + t));
                }
                row_hidden_.assign(ys.begin(),ys.end());
                if (want_window_logits_) {
                    cpu_window_logits_.resize(size_t(n) * Vocab);
                    for (int t = 0; t < n; ++t)
                        std::copy_n(all[t].data(), Vocab, cpu_window_logits_.data() + size_t(t) * Vocab);
                }
                result = all.back();
            } else {
                auto y = output_mix.reduce(x.back(),eps,hc_eps,hc_mag,nullptr);
                norm(y,output_norm,eps);
                if (spec_active_) anchor_hidden_ = y;  // last prompt row / serial rows
#ifdef STRATA_HY4_HIP
                result = mul(output,y,&profiler.head);
#else
                result = mul(output,y);
#endif
            }
        }
        return result;
    }

    void warm_arena() const {
#ifdef STRATA_HY4_EXL3
        if (exl3 && exl3->arena_staged()) {
            std::cerr << "Hy4 expert arena: every routed expert is already in owned RAM ("
                      << (exl3->arena_bytes() >> 30) << " GiB); nothing is warmed from the files\n";
            return;
        }
#endif
#if defined(_WIN32)
        require(!placement.require_warm, "verified file-backed expert residency is unavailable on Windows");
#endif
        const auto page_size = hy4_platform::page_size();
        require(page_size > 0, "cannot determine page size");
        const size_t page = size_t(page_size);
        struct Range { const uint8_t* data; size_t pages; };
        std::vector<Range> spans;
#ifdef STRATA_HY4_EXL3
        if (exl3) {
            // The pack keeps every expert's trellis and scales in tensors of their own.
            for (const auto& s : exl3->expert_spans()) {
                if (!s.bytes) continue;
                const auto a = reinterpret_cast<uintptr_t>(s.data);
                const auto start = a - a%page;
                const auto end = a + s.bytes;
                spans.push_back({reinterpret_cast<const uint8_t*>(start), (end-start+page-1)/page});
            }
        } else
#endif
        for (const auto& l : layer) {
            for (const auto& w : {l.experts.gate, l.experts.up, l.experts.down}) {
                if (!w.data) continue;
                const auto a = reinterpret_cast<uintptr_t>(w.data);
                const auto start = a - a%page;
                const auto end = a + w.stride*size_t(w.rows);
                spans.push_back({reinterpret_cast<const uint8_t*>(start), (end-start+page-1)/page});
            }
        }
        std::sort(spans.begin(), spans.end(), [](const Range& a, const Range& b) {
            return uintptr_t(a.data) < uintptr_t(b.data);
        });
        // Merge shared boundary pages, but never bridge a gap between tensors.
        size_t merged = 0;
        for (const auto s : spans) {
            if (merged && uintptr_t(s.data) < uintptr_t(spans[merged-1].data)+spans[merged-1].pages*page) {
                auto& prev = spans[merged-1];
                const size_t end = (uintptr_t(s.data)-uintptr_t(prev.data))/page+s.pages;
                prev.pages = std::max(prev.pages, end);
            } else spans[merged++] = s;
        }
        spans.resize(merged);
        // The arena is the actual GGUF file-backed mapping: do not copy the
        // same pages into a second anonymous allocation or lock out reclaim.
        // Populate in bounded chunks; the kernel may trim these pages later.
        constexpr size_t Chunk = 64u << 20;
        std::cerr << "Hy4 expert arena: warming all routed matrices from the GGUF into system RAM\n";
        const auto started = std::chrono::steady_clock::now();
        const auto populate = [&](uint8_t* base, size_t bytes) {
            for (size_t off = 0; off < bytes; off += Chunk) {
                const size_t len = std::min(Chunk, bytes-off);
#ifdef MADV_POPULATE_READ
                if (madvise(base+off, len, MADV_POPULATE_READ) == 0) continue;
                require(errno == EINVAL || errno == ENOSYS, "expert arena warmup failed");
#endif
                const volatile uint8_t* p = base+off;
                for (size_t i = 0; i < len; i += page) (void)p[i];
            }
        };
        for (const auto& s : spans) {
            populate(const_cast<uint8_t*>(s.data), s.pages*page);
        }
#if !defined(_WIN32)
        size_t resident = 0;
        const size_t pages = std::accumulate(spans.begin(), spans.end(), size_t(0),
            [](size_t n, const Range& s) { return n+s.pages; });
        std::vector<unsigned char> state;
        const auto scan = [&](bool retry) {
            size_t present = 0;
            for (const auto& s : spans) {
                auto* base = const_cast<uint8_t*>(s.data);
                state.resize(s.pages);
                require(mincore(base, s.pages*page, state.data()) == 0, "cannot check expert arena residency");
                for (size_t j = 0; j < s.pages;) {
                    if (state[j] & 1u) { ++present; ++j; continue; }
                    const size_t start = j++;
                    while (j < s.pages && !(state[j] & 1u)) ++j;
                    if (retry) populate(base+start*page, (j-start)*page);
                }
            }
            return present;
        };
        resident = scan(false);
        // If only a small tail was reclaimed during the first pass, try it
        // once. Don't repeatedly thrash a machine too small for the arena.
        if (resident != pages && (pages-resident)*page <= (512u << 20)) {
            scan(true);
            resident = scan(false);
        }
        std::cerr << "Hy4 expert arena: " << (resident*page >> 20) << " / " << (pages*page >> 20)
                  << " MiB in RAM after " << std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()
                  << " s (file-backed and reclaimable)\n";
        if (resident != pages)
            std::cerr << "Hy4 expert arena: warning: not all weights remained resident; colder experts may fault from disk\n";
        require(!placement.require_warm || resident == pages, "full expert arena residency was not reached");
#else
        std::cerr << "Hy4 expert arena: warmed file-backed weights in "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
                  << " s (reclaimable)\n";
#endif
    }

#ifdef STRATA_HY4_HIP
    void populate_caches() {
        Frequencies profile{};
        std::ifstream in(placement.profile);
        std::string header;
        require(bool(std::getline(in, header)) && header == "strata-hy4-routes-v1", "invalid Hy4 route profile");
        std::array<std::array<int,E>,NL> ids{};
        for (int l = 1; l < NL; ++l) {
            for (auto& count : profile[l]) {
                std::string text;
                require(bool(in >> text), "truncated route profile");
                const auto r = std::from_chars(text.data(), text.data()+text.size(), count);
                require(r.ec == std::errc{} && r.ptr == text.data()+text.size(), "invalid expert frequency");
            }
            require(std::any_of(profile[l].begin(), profile[l].end(), [](uint64_t n) { return n > 0; }),
                    "route profile has a layer with no observations");
            auto& order = ids[l];
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return profile[l][a] > profile[l][b]; });
        }
        std::string extra;
        require(!(in >> extra), "unexpected data at end of route profile");
        // Pack per-layer, per-projection into one bulk allocation/upload; do
        // not ask the driver for thousands of 1.27 MiB hipMalloc allocations.
        constexpr size_t ExpertMatrix = F*(F/256)*144;
        const auto upload = [&](Layer& l, const auto& order, int first, int count, hy4::HipDense& device,
                                uint8_t tier) {
            std::vector<uint8_t> staging(size_t(count)*3*ExpertMatrix);
            const std::array<Tensor,3> weights{l.experts.gate,l.experts.up,l.experts.down};
            for (size_t w = 0; w < weights.size(); ++w) {
                for (int i = 0; i < count; ++i)
                    std::memcpy(staging.data()+(size_t(i)*3+w)*ExpertMatrix,
                                weights[w].slice(order[first+i]*F,F).data, ExpertMatrix);
            }
            const auto* base = static_cast<const uint8_t*>(device.upload(staging.data(), staging.size()));
            for (int i = 0; i < count; ++i) {
                const auto* blob = base+size_t(i)*3*ExpertMatrix;
                l.cache[order[first+i]] = {{blob,blob+ExpertMatrix,blob+2*ExpertMatrix},tier};
            }
        };
        for (int l = 1; l < NL; ++l) {
            if (placement.main_slots) upload(layer[l], ids[l], 0, placement.main_slots, *hip, 1);
            if (placement.peer_slots) upload(layer[l], ids[l], placement.main_slots, placement.peer_slots, *peer, 2);
        }
        std::cerr << "Hy4 hot cache: " << placement.main_slots << " main + " << placement.peer_slots
                  << " peer experts per MoE layer; peer output via host, P2P off\n";
    }
#endif

    const MetaValue& meta(const char* key) const {
        const auto* v = gg->meta().get(std::string(Prefix) + key);
        require(v != nullptr, std::string("missing ") + key);
        return *v;
    }
    float val(const char* key) const {
        const auto& v = meta(key);
        const float f = float(v.num());
        require(v.is_num() && std::isfinite(f), std::string("invalid ") + key);
        return f;
    }
    const std::vector<MetaValue>& array(const char* key, size_t count) const {
        const auto& v = meta(key);
        require(v.type == MetaType::ARRAY && v.count == count && v.items.size() == count,
                std::string("invalid ") + key);
        return v.items;
    }
    Tensor tensor(const std::string& name, const std::vector<uint64_t>& shape,
                  std::initializer_list<uint32_t> types) const {
        size_t shard = 0;
        const auto* t = gg->find(name, &shard);
        require(t && t->shape == shape && std::find(types.begin(), types.end(), t->type) != types.end() &&
                    gg->in_bounds(*t, shard), "missing or incompatible tensor " + name);
        int block = 0, bytes = 0;
        require(block_geometry(t->type, block, bytes) && shape[0] % uint64_t(block) == 0, "invalid row: " + name);
        Tensor result{gg->shard(shard).tensor_data(*t), int(shape[0]), int(t->elements() / shape[0]), int(t->type),
                      size_t(shape[0] / uint64_t(block) * uint64_t(bytes))};
#ifdef STRATA_HY4_HIP
        // --bundle-moe also moves the F32 router rows onto the GPU.
        const bool to_device = hip && (dense_gpu(*t) || (placement.bundle_moe && t->type == 0 &&
                                                          t->name.size() >= 19 &&
                                                          t->name.compare(t->name.size() - 19, 19,
                                                                          "ffn_gate_inp.weight") == 0));
        if (to_device) {
            result.hip = hip.get();
            const size_t bytes = result.stride*result.rows;
            if (t->type == 8) {
                std::vector<uint8_t> packed(bytes);
                kernels::pack_q8_0_planes(result.data,packed.data(),result.cols,result.rows);
                result.device = static_cast<const uint8_t*>(hip->upload(packed.data(),bytes));
            } else result.device = static_cast<const uint8_t*>(hip->upload(result.data,bytes));
        }
#endif
        return result;
    }
    Mix mix(const std::string& prefix, bool head = false) const {
        const uint64_t n = head ? HC : 2*HC;
        return {tensor(prefix + "_fn.weight", {HC*H, n}, {0}),
                tensor(prefix + "_base.weight", {n}, {0}),
                tensor(prefix + "_scale.weight", {head ? 1u : 2u}, {0})};
    }
    void load_layer(int il) {
        const auto p = "blk." + std::to_string(il) + ".";
        const auto w = [&](const char* name, const std::vector<uint64_t>& shape, uint32_t type) {
            return tensor(p + name + ".weight", shape, {type});
        };
        auto& l = layer[il];
        const uint64_t h = uint64_t(l.heads);
        l.attn_mix = mix(p + "hc_attn");
        l.ffn_mix = mix(p + "hc_ffn");
        l.an = w("attn_norm", {H}, 0);
        l.q_a = w("attn_q_a", {H, Qr}, 8);
        l.q_n = w("attn_q_a_norm", {Qr}, 0);
        l.q_b = w("attn_q_b", {Qr, h*(NoR+R)}, 8);
        l.kv_a = w("attn_kv_a_mqa", {H, Kr+R}, 8);
        l.kv_n = w("attn_kv_a_norm", {Kr}, 0);
        l.k_b = w("attn_k_b", {NoR, Kr, h}, 8);
        l.v_b = w("attn_v_b", {Kr, V, h}, 8);
        l.gate = w("attn_gate", {H, h*V}, 8);
        l.out = w("attn_output", {h*V, H}, 8);
        l.sinks = w("attn_sinks", {h}, 0);
        l.an_post = w("post_attention_norm", {H}, 0);
        l.fn = w("ffn_norm", {H}, 0);
        l.fn_post = w("post_ffw_norm", {H}, 0);
        if (l.sliding) l.kv.resize(Window * (Kr+R));
        else {
            l.ik = w("indexer.attn_k", {H, I}, 8);
            l.ikn = w("indexer.k_norm", {I}, 0);
            l.iq = w("indexer.attn_q_b", {Qr, IH*I}, 8);
            l.iw = w("indexer.proj", {H, IH}, 0);
            l.iv = w("indexer_compressor_value", {I, I}, 0);
            l.ig = w("indexer_compressor_gate", {I, I}, 0);
            l.iape = w("indexer_compressor_ape", {I, Group}, 0);
            l.ipn = w("indexer_compressor_norm", {I}, 0);
        }
        if (l.engram >= 0) {
            l.ekv = w("engram_kv", {EN*EH, (HC+1)*H}, 8);
            l.ekvb = w("engram_kv_b", {H, HC+1}, 0);
            l.eg = w("engram_gate", {H, HC}, 0);
            l.eln = w("engram_lookup_norm", {EH, EN}, 0);
            l.epg = w("engram_pre_gamma", {H}, 0);
            l.ehs = w("engram_hc_scale", {H, HC}, 0);
        }
        if (il == 0) {
            const uint64_t f = uint64_t(dense_ff);
            l.dense = {w("ffn_gate", {H, f}, 8), w("ffn_up", {H, f}, 8), w("ffn_down", {f, H}, 8)};
        } else {
            l.dense = {w("ffn_gate_shexp", {H,F}, 8), w("ffn_up_shexp", {H,F}, 8), w("ffn_down_shexp", {F,H}, 8)};
            l.router = w("ffn_gate_inp", {H,E}, 0);
            l.bias = tensor(p + "exp_probs_b.bias", {E}, {0});
            l.latent_down = w("ffn_routed_down", {H,F}, 8);
            l.latent_up = w("ffn_routed_up", {F,H}, 8);
            l.experts = {w("ffn_gate_exps", {F,F,E}, 12), w("ffn_up_exps", {F,F,E}, 12),
                         w("ffn_down_exps", {F,F,E}, 12)};
        }
    }

    void engram(const Layer& l, Vec& x, int pos) const {
        constexpr float e_eps = std::numeric_limits<float>::epsilon();
        const int e = l.engram;
        // The GGUF keeps one IQ4_NL table for the four modules; the EXL3 checkpoint one ring table each.
        const Tensor& table = l.engram_table.ring ? l.engram_table : engram_table;
        const auto id = [&](int p) { return p >= 0 ? token_map[history[p]] : pad; };
#ifdef STRATA_HY4_EXL3
        // The pack's reference gives the pad, image and video tokens no n-gram of their own; they
        // still count as context under their own vocabulary ids.
        if (no_ngram[history[pos]]) return;
#endif
        if (id(pos) == UINT64_MAX) return;
        uint64_t h = id(pos) * mult[e*3];
        Vec input(EN*EH);
        for (int n = 1; n <= 2; ++n) {
            const uint64_t prev = id(pos - n);
            h ^= (prev == UINT64_MAX ? pad : prev) * mult[e*3 + n];
            for (int j = (n-1)*EN/2; j < n*EN/2; ++j) {
                const size_t c = size_t(e*EN + j);
                table.row(engram_row(h, primes[c], offs[c]), input.data() + j*EH);
                norm(input.data() + j*EH, EH, e_eps, l.eln.as_f32() + j*EH);
            }
        }
        auto kv = mul(l.ekv, input);
        for (int j = 0; j < (HC+1)*H; ++j) kv[j] += l.ekvb.as_f32()[j];
        float* value = kv.data() + HC*H;
        norm(value, H, e_eps, l.epg.as_f32());
        for (int k = 0; k < HC; ++k) {
            const float* key = kv.data() + k*H;
            float* stream = x.data() + k*H;
            const float d = inv_rms(key, H, e_eps) * inv_rms(stream, H, e_eps) / std::sqrt(float(H));
            float sum = 0;
            for (int j = 0; j < H; ++j) sum += key[j] * stream[j] * l.eg.as_f32()[k*H + j];
            const float score = sum * d;
            const float gate = sigmoid(std::copysign(std::sqrt(std::max(1.e-6f, std::abs(score))), score));
            for (int j = 0; j < H; ++j) stream[j] += value[j] * (gate + l.ehs.as_f32()[k*H + j]);
        }
    }

    // Journal the selection the drafter will gather: the anchor row's pick
    // (last call per layer wins) or, inside a verify window, every row's pick.
    void note_pick(Layer& l, const std::vector<int>& selected) {
        if (!spec_active_) return;
        const int i = draft_of_[&l - layer.data()];
        if (i < 0) return;
        if (window_) row_pick_[i].push_back(selected);
        else pick_[i] = selected;
    }

    std::vector<int> select(Layer& l, const Vec& x, const Vec& qr, int pos, const Rope& rope) {
        const int g = pos / Group, j = pos % Group;
        auto ik = mul(l.ik, x);
        norm(ik, l.ikn, eps);
        mul(l.iv, ik.data(), l.index_v.data() + j*I);
        mul(l.ig, ik.data(), l.index_g.data() + j*I);
        if (j == Group - 1) {
            const size_t first = l.pooled.size();
            l.pooled.resize(first + I);
            auto* pooled = l.pooled.data() + first;
            for (int k = 0; k < I; ++k) {
                float hi = -INFINITY, sum = 0, val = 0;
                for (int c = 0; c < Group; ++c) hi = std::max(hi, l.index_g[c*I+k] + l.iape.as_f32()[c*I+k]);
                for (int c = 0; c < Group; ++c) {
                    const float a = std::exp(l.index_g[c*I+k] + l.iape.as_f32()[c*I+k] - hi);
                    sum += a;
                    val += a * l.index_v[c*I+k];
                }
                pooled[k] = val / sum;
            }
            norm(pooled, I, eps, l.ipn.as_f32());
            Rope(g*Group, freq).apply(pooled + I - R);
        }
        if (g <= max_groups) {
            auto warm = select_tokens({}, pos, max_groups);
            note_pick(l, warm);
            return warm;
        }
        auto q = mul(l.iq, qr);
        auto w = mul(l.iw, x);
        for (auto& v : w) v *= 1.f / std::sqrt(float(I*IH));
        for (int h = 0; h < IH; ++h) rope.apply(q.data() + h*I + I - R);
        Vec scores(g);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < g; ++i) {
            const auto* k = l.pooled.data() + i*I;
            float score = 0;
            for (int h = 0; h < IH; ++h) score += std::max(0.f, dot(k, q.data() + h*I, I)) * w[h];
            scores[i] = score;
        }
        auto ranked = select_tokens(scores, pos, max_groups);
        note_pick(l, ranked);
        return ranked;
    }

    Vec attend(Layer& l, const Vec& x, const Vec& qr, const Vec& q, Vec& kv, const Vec& qa, int pos) {
        norm(kv.data(), Kr, eps, l.kv_n.as_f32());
        const Rope rope(pos, l.sliding ? freq_swa : freq);
        rope.apply(kv.data() + Kr);
        const auto offs = [&](int i) { return size_t(l.sliding ? i % Window : i) * (Kr+R); };
        if (!l.sliding) l.kv.resize(offs(pos + 1));
        std::copy(kv.begin(), kv.end(), l.kv.begin() + offs(pos));
        std::vector<int> selected;
        if (l.sliding) {
            const int n = std::min(Window, pos + 1);
            selected.resize(n);
            std::iota(selected.begin(), selected.end(), pos + 1 - n);
        } else selected = select(l, x, qr, pos, rope);
        Vec accum(l.heads * Kr);
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < l.heads; ++h) {
            const float* qh = q.data() + h*(NoR+R);
            // First write the unrotated projection packed at stride Kr; the
            // rotary tail is scored separately against the latent KV row.
            const float* q_nope = qa.data() + h*Kr;
            std::array<float, R> q_rope{};
            std::copy_n(qh + NoR, R, q_rope.data());
            rope.apply(q_rope.data());
            Vec score(selected.size());
            const float sink = l.sinks.as_f32()[h];
            float hi = sink;
            for (size_t i = 0; i < selected.size(); ++i) {
                const auto* k = l.kv.data() + offs(selected[i]);
                score[i] = (dot(k, q_nope, Kr) + dot(k + Kr, q_rope.data(), R)) / std::sqrt(float(NoR+R));
                hi = std::max(hi, score[i]);
            }
            float* acc = accum.data() + h*Kr;
            float sum = std::exp(sink - hi);
            for (size_t i = 0; i < selected.size(); ++i) {
                const float a = std::exp(score[i] - hi);
                sum += a;
                const auto* c = l.kv.data() + offs(selected[i]);
                for (int k = 0; k < Kr; ++k) acc[k] += a * c[k];
            }
            for (int k = 0; k < Kr; ++k) acc[k] /= sum;
        }
        return accum;
    }

    Vec attention(Layer& l, const Vec& x, int pos) {
        Vec qr, kv, gate;
#ifdef STRATA_HY4_HIP
        // q_a, kv_a and gate all read x: one H2D, one launch per matrix and a
        // single sync instead of three round trips.
        if (placement.bundle_attn && l.q_a.device) {
            const int n = H / 32;
            std::vector<block_q8_0> q(n);
            Quant<block_q8_0, 32>::run(x.data(), H, q.data());
            Vec out(size_t(Qr) + (Kr+R) + size_t(l.heads)*V);
            const hy4::GemvReq reqs[3] = {
                {l.q_a.device, 8, H, Qr, 1, q.data(), out.data(), 1},
                {l.kv_a.device, 8, H, Kr+R, 1, q.data(), out.data()+Qr, 1},
                {l.gate.device, 8, H, l.heads*V, 1, q.data(), out.data()+Qr+Kr+R, 1},
            };
            l.q_a.hip->gemv_multi(reqs, 3, &profiler.dense);
            qr.assign(out.begin(), out.begin()+Qr);
            kv.assign(out.begin()+Qr, out.begin()+Qr+Kr+R);
            gate.assign(out.begin()+Qr+Kr+R, out.end());
        } else
#endif
        {
            qr = mul(l.q_a, x);
            kv = mul(l.kv_a, x);
        }
        norm(qr, l.q_n, eps);
        const auto q = mul(l.q_b, qr);
        Vec qa(l.heads * Kr), v(l.heads * V);
        project_heads(l.k_b, q.data(), NoR+R, qa.data(), l.heads);
        const auto accum = attend(l,x,qr,q,kv,qa,pos);
        project_heads(l.v_b, accum.data(), Kr, v.data(), l.heads);
        if (gate.empty()) gate = mul(l.gate, x);
        for (size_t i = 0; i < v.size(); ++i) v[i] *= sigmoid(gate[i]);
        return mul(l.out, v);
    }

    Batch attention_batch(Layer& l, const Batch& x, int pos) {
        auto qr = mul_batch(l.q_a,x);
        for (auto& row : qr) norm(row,l.q_n,eps);
        const auto q = mul_batch(l.q_b,qr);
        auto kv = mul_batch(l.kv_a,x);
        const auto qa = mul_batch(l.k_b,q,l.heads,NoR+R);
        Batch accum(x.size());
        for (size_t t = 0; t < x.size(); ++t) {
            accum[t] = attend(l,x[t],qr[t],q[t],kv[t],qa[t],pos+int(t));
            // Layer-major rollback tap: this layer's row for window token t is
            // complete; journal its partial-group slot before token t+Group
            // rewrites it.
            if (window_guard_) window_guard_->tap_layer(&l - layer.data(), int(t));
        }
        auto v = mul_batch(l.v_b,accum,l.heads);
        const auto gate = mul_batch(l.gate,x);
        for (size_t t = 0; t < x.size(); ++t)
            for (size_t j = 0; j < v[t].size(); ++j) v[t][j] *= sigmoid(gate[t][j]);
        return mul_batch(l.out,v);
    }

    Batch moe_batch(Layer& l, const Batch& x) {
        const auto xr = mul_batch(l.latent_down,x);
        auto p = mul_batch(l.router,x);
#ifdef STRATA_HY4_HIP
        if (placement.fast_experts || placement.fast_prefill)
            return mul_batch(l.latent_up,grouped_experts(l,xr,std::move(p)));
#endif
        Batch y(x.size());
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (expert_cache && l.experts.gate.type == kExl3) {
            // The prompt tile's routes together: one chain per device and one CPU-tier job.  The
            // routes are ranked token by token, in the order the loop below would rank them.
            std::vector<std::array<Route,Top>> plans(x.size());
            Vec flat(size_t(x.size()) * F);
            for (size_t t = 0; t < x.size(); ++t) {
                plans[t] = rank(l, std::move(p[t]));
                std::copy_n(xr[t].data(), F, flat.data() + size_t(t) * F);
            }
            return mul_batch(l.latent_up, exl3_experts_multi(l, plans.data(), int(x.size()), flat.data(), F));
        }
#endif
        for (size_t t = 0; t < x.size(); ++t) y[t] = routed_experts(l,xr[t],p[t]);
        return mul_batch(l.latent_up,y);
    }

    Vec moe(Layer& l, const Vec& x) {
#ifdef STRATA_HY4_HIP
        // latent_down and the router share cur; the F32 router rows run on
        // the GPU for this path, so its dot order (and with it the last bits
        // of the routing scores) can differ from the host reference.
        if (placement.bundle_moe && l.latent_down.device) {
            std::vector<block_q8_0> q(H/32);
            Quant<block_q8_0,32>::run(x.data(), H, q.data());
            Vec xr(F), p(E);
            const hy4::GemvReq reqs[2] = {
                {l.latent_down.device, 8, H, F, 1, q.data(), xr.data(), 1},
                {l.router.device, 0, H, E, 1, x.data(), p.data(), 1},
            };
            l.latent_down.hip->gemv_multi(reqs, 2, &profiler.dense);
            if (placement.fast_experts)
                return mul(l.latent_up,grouped_experts(l,{std::move(xr)},{std::move(p)})[0]);
            return mul(l.latent_up,routed_experts(l,xr,std::move(p)));
        }
#endif
        auto xr = mul(l.latent_down,x), p = mul(l.router,x);
#ifdef STRATA_HY4_HIP
        if (placement.fast_experts) return mul(l.latent_up,grouped_experts(l,{std::move(xr)},{std::move(p)})[0]);
#endif
        return mul(l.latent_up,routed_experts(l,xr,std::move(p)));
    }

    std::array<Route,Top> rank(Layer& l, Vec p) {
        Vec ranks(E);
        for (int i = 0; i < E; ++i) {
            p[i] = sigmoid(p[i]);
            ranks[i] = p[i] + l.bias.as_f32()[i];
        }
        std::array<int,E> ids;
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + Top, ids.end(), [&](int a, int b) {
            return ranks[a] == ranks[b] ? a < b : ranks[a] > ranks[b];
        });
        float sum = 0;
        for (int i = 0; i < Top; ++i) {
            sum += p[ids[i]];
            if (!placement.record.empty()) ++counts[size_t(&l-layer.data())][ids[i]];
        }
        if (route_log_) {
            // Speculative windows advance the route counters for every
            // evaluated row; the journal lets the rejected tail be subtracted
            // after commit so profiles count committed tokens only.
            RouteEntry e;
            e.layer = int(&l-layer.data());
            for (int i = 0; i < Top; ++i) {
                e.experts[i] = ids[i];
                // The tier that serves the route: the rollback after a verify window decrements routed[]
                // by it.  On the EXL3 checkpoint that is its expert cache's tier (or the CPU tier's
                // without caches); on the GGUF it is the GGUF cache's, as before.
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
                e.tiers[i] = exl3 ? (expert_cache ? expert_tier[size_t(&l - layer.data())][size_t(ids[i])] : uint8_t(0))
                                  : l.cache[ids[i]].tier;
#elif defined(STRATA_HY4_HIP)
                e.tiers[i] = l.cache[ids[i]].tier;
#else
                e.tiers[i] = 0;
#endif
            }
            route_log_->push_back(e);
        }
        std::array<Route,Top> result;
        for (int i = 0; i < Top; ++i)
            result[i] = {ids[i],p[ids[i]]*(route_scale/std::max(sum,6.103515625e-5f))};
        return result;
    }

#ifdef STRATA_HY4_HIP
    Batch grouped_experts(Layer& l, const Batch& x, Batch p) {
        constexpr int NB = F/256;
        const int n = int(x.size());
        const std::array<hy4::HipDense*,2> devices{hip.get(),peer.get()};
        std::array<std::vector<hy4::ExpertRoute>,2> jobs;
        std::array<std::vector<int>,2> dst;
        std::array<std::vector<int>,E> by_expert;
        std::vector<int> cpu;
        std::array<std::array<Route,Top>,MaxBatch> plan;
        std::array<std::array<block_q8_K,NB>,MaxBatch> quant{};
        std::vector<float> flat(size_t(n)*F);
        auto values = std::make_unique<float[]>(size_t(n)*Top*F);
        for (int t = 0; t < n; ++t) {
            std::copy_n(x[t].data(),F,flat.data()+size_t(t)*F);
            Quant<block_q8_K,256>::run(x[t].data(),F,quant[t].data());
            plan[t] = rank(l,std::move(p[t]));
            for (int i = 0; i < Top; ++i) {
                const int e = plan[t][i].expert;
                const auto& entry = l.cache[e];
                ++routed[entry.tier];
                if (entry.tier) {
                    jobs[entry.tier-1].push_back({entry.weights.gate,t});
                    dst[entry.tier-1].push_back(t*Top+i);
                } else {
                    if (by_expert[e].empty()) cpu.push_back(e);
                    by_expert[e].push_back(t*Top+i);
                }
            }
        }
        for (int g = 0; g < 2; ++g) if (!jobs[g].empty())
            devices[g]->fast_experts_begin(jobs[g].data(),int(jobs[g].size()),flat.data(),n,l.clamp);
        // Same row kernels as Strata's native CPU tier. Group all prompt
        // columns that hit an expert so the Q4_K decode is shared.
        #pragma omp parallel for schedule(dynamic,1) if(cpu.size() > 1)
        for (size_t j = 0; j < cpu.size(); ++j) {
            const auto e = cpu[j];
            const auto& entries = by_expert[e];
            const int cols = int(entries.size());
            const auto& w = l.experts;
            const auto gu = w.gate.slice(e*F,F);
            const auto up = w.up.slice(e*F,F);
            const auto dw = w.down.slice(e*F,F);
            std::array<std::array<float,F>,MaxBatch> a, b;
            std::array<std::array<block_q8_K,NB>,MaxBatch> mid;
            std::array<const void*,MaxBatch> aq;
            std::array<float*,MaxBatch> ap,bp,yp;
            for (int t = 0; t < cols; ++t) {
                aq[t] = quant[entries[t]/Top].data();
                ap[t] = a[t].data();
                bp[t] = b[t].data();
                yp[t] = values.get()+size_t(entries[t])*F;
            }
            kernels::cpu::kq256_rows(12,gu.data,gu.stride,F,aq.data(),cols,ap.data(),0,F);
            kernels::cpu::kq256_rows(12,up.data,up.stride,F,aq.data(),cols,bp.data(),0,F);
            for (int t = 0; t < cols; ++t) {
                Ffn::activation(ap[t],bp[t],F,l.clamp);
                Quant<block_q8_K,256>::run(ap[t],F,mid[t].data());
                aq[t] = mid[t].data();
            }
            kernels::cpu::kq256_rows(12,dw.data,dw.stride,F,aq.data(),cols,yp.data(),0,F);
        }
        for (int g = 0; g < 2; ++g) if (!jobs[g].empty()) {
            const auto* y = devices[g]->fast_experts_finish();
            for (size_t j = 0; j < dst[g].size(); ++j) std::copy_n(y+j*F,F,values.get()+size_t(dst[g][j])*F);
        }
        Batch y(n,Vec(F));
        for (int t = 0; t < n; ++t)
            for (int i = 0; i < Top; ++i)
                for (int j = 0; j < F; ++j)
                    y[t][j] += plan[t][i].weight*values[size_t(t*Top+i)*F+j];
        return y;
    }
#endif

#ifdef STRATA_HY4_EXL3
    // Every routed selection of one token through the EXL3 CPU tier: unweighted rows, then the
    // router weights in the GGUF path's order.  The tier applies the layer's SwiGLU clamp itself.
    Vec exl3_experts(Layer& l, const std::array<Route,Top>& plan, const Vec& xr) {
        std::array<int,Top> ids, tokens{}, rows;
        for (int i = 0; i < Top; ++i) {
            ids[i] = plan[i].expert;
            rows[i] = i;
        }
        routed[0] += Top;
        std::array<std::array<float,F>,Top> values{};
        l.experts_cpu->run_rows(l.experts_layer, xr.data(), F, ids.data(), tokens.data(), rows.data(), Top,
                                values.front().data(), F);
        Vec out(F);
        for (int i = 0; i < Top; ++i) {
            const float weight = plan[i].weight;
            for (int j = 0; j < F; ++j) out[j] += weight * values[i][j];
        }
        return out;
    }
#endif
    Vec routed_experts(Layer& l, const Vec& xr, Vec p) {        const auto plan = rank(l,std::move(p));
#ifdef STRATA_HY4_EXL3
#if defined(STRATA_HY4_HIP)
        if (l.experts.gate.type == kExl3) {
            // With the expert caches on, the token's routes split over the devices and the CPU tier.
            if (expert_cache) return exl3_experts_multi(l, &plan, 1, xr.data(), F).front();
            return exl3_experts(l, plan, xr);
        }
#else
        if (l.experts.gate.type == kExl3) return exl3_experts(l, plan, xr);
#endif
#endif
        std::array<block_q8_K, F/256> act{};
        Quant<block_q8_K, 256>::run(xr.data(), F, act.data());
        std::array<std::array<float,F>, Top> result;
        std::array<int,Top> host_ids;
        int host_count = 0;
#ifdef STRATA_HY4_HIP
        std::array<std::array<int,Top>,2> route_index;
        std::array<std::array<hy4::ExpertWeights,Top>,2> jobs;
        std::array<int,2> num{};
        const std::array<hy4::HipDense*,2> devices{hip.get(),peer.get()};
#endif
        for (int i = 0; i < Top; ++i) {
#ifdef STRATA_HY4_HIP
            const auto& entry = l.cache[plan[i].expert];
            if (entry.tier) {
                const int loc = entry.tier-1, j = num[loc]++;
                jobs[loc][j] = entry.weights;
                route_index[loc][j] = i;
                continue;
            }
#endif
            host_ids[host_count++] = i;
        }
        routed[0] += host_count;
#ifdef STRATA_HY4_HIP
        for (int loc = 0; loc < 2; ++loc) {
            routed[loc+1] += num[loc];
            if (num[loc]) devices[loc]->experts_begin(jobs[loc].data(),num[loc],act.data());
        }
#endif
        const auto run_host = [&](int i, float* dest) {
            std::array<float,F> a,b;
            const int offset = plan[i].expert*F;
            const auto& w = l.experts;
            rows(w.gate.slice(offset, F), nullptr, a.data(), 0, F, act.data());
            rows(w.up.slice(offset, F), nullptr, b.data(), 0, F, act.data());
            Ffn::activation(a.data(), b.data(), F, l.clamp);
            std::array<block_q8_K, F/256> mid{};
            Quant<block_q8_K, 256>::run(a.data(), F, mid.data());
            rows(w.down.slice(offset, F), nullptr, dest, 0, F, mid.data());
        };
        if (placement.split_host && host_count > 0 && host_count < omp_get_max_threads()) {
            // As in the GGUF expert pool's row phases, use more cores than
            // there are CPU routes. Hy4's clamp sits between those phases.
            constexpr int Tiles = 8, TileRows = F/Tiles;
            std::array<std::array<float,F>,Top> a, b;
            std::array<std::array<block_q8_K,F/256>,Top> middle{};
            #pragma omp parallel
            {
                #pragma omp for schedule(static)
                for (int task = 0; task < host_count*Tiles; ++task) {
                    const int i = host_ids[task/Tiles], r = (task%Tiles)*TileRows;
                    const int base = plan[i].expert*F;
                    rows(l.experts.gate.slice(base,F),nullptr,a[i].data(),r,r+TileRows,act.data());
                    rows(l.experts.up.slice(base,F),nullptr,b[i].data(),r,r+TileRows,act.data());
                    Ffn::activation(a[i].data()+r,b[i].data()+r,TileRows,l.clamp);
                }
                #pragma omp for schedule(static)
                for (int j = 0; j < host_count; ++j) {
                    const int i = host_ids[j];
                    Quant<block_q8_K,256>::run(a[i].data(),F,middle[i].data());
                }
                #pragma omp for schedule(static)
                for (int task = 0; task < host_count*Tiles; ++task) {
                    const int i = host_ids[task/Tiles], r = (task%Tiles)*TileRows;
                    rows(l.experts.down.slice(plan[i].expert*F,F),nullptr,result[i].data(),r,r+TileRows,
                         middle[i].data());
                }
            }
        } else {
            #pragma omp parallel for schedule(static) if(host_count > 1)
            for (int j = 0; j < host_count; ++j) {
                const int i = host_ids[j];
                run_host(i, result[i].data());
            }
        }
#ifdef STRATA_HY4_HIP
        // Using one host SwiGLU and quantizer for every tier preserves its
        // rounding at Q8_K thresholds. All three weight projections for a
        // resident expert still execute on the owning GPU.
        for (int loc = 0; loc < 2; ++loc) if (num[loc]) {
            const auto* gu = devices[loc]->experts_gate_up();
            std::array<block_q8_K,Top*(F/256)> middle;
            for (int j = 0; j < num[loc]; ++j) {
                std::array<float,F> a;
                std::copy_n(gu+j*2*F,F,a.data());
                Ffn::activation(a.data(),gu+j*2*F+F,F,l.clamp);
                Quant<block_q8_K,256>::run(a.data(),F,middle.data()+j*(F/256));
            }
            devices[loc]->experts_down(middle.data(),num[loc]);
        }
        for (int loc = 0; loc < 2; ++loc) if (num[loc]) {
            const auto* out = devices[loc]->experts_finish();
            for (int j = 0; j < num[loc]; ++j) {
                const int i = route_index[loc][j];
                if (placement.verify_experts) {
                    std::array<float,F> reference;
                    run_host(i, reference.data());
                    float delta = 0.f, ref = 0.f;
                    int at = 0;
                    for (int k = 0; k < F; ++k) {
                        const float d = std::abs(reference[k] - out[j*F+k]);
                        require(std::isfinite(d), "non-finite GPU expert output");
                        if (d > delta) { delta = d; at = k; }
                        ref = std::max(ref, std::abs(reference[k]));
                    }
                    if (delta > expert_max_delta && delta > 0.f)
                        std::cerr << "Hy4 expert parity max delta " << delta << " (ref peak " << ref
                                  << "), layer " << (&l-layer.data()) << " expert " << plan[i].expert
                                  << " element " << at << ": CPU " << reference[at] << ", GPU " << out[j*F+at] << '\n';
                    expert_max_delta = std::max(expert_max_delta, delta);
                    require(delta == 0.f, "GPU expert parity failed");
                }
                std::copy_n(out+j*F,F,result[i].data());
            }
        }
#endif
        Vec routed(F);
        for (int i = 0; i < Top; ++i) {
            const float w = plan[i].weight;
            for (int j = 0; j < F; ++j) routed[j] += w * result[i][j];
        }
        return routed;
    }
};

#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
void Model::final_slot_check() { flush_pending_adapt(); verify_resident_slots(); }
void Model::settle_placement() { flush_pending_adapt(); placement_summary(); }
#endif

bool Model::load_drafter(const std::string& path, int block, int threads, std::string& err) {
    // The drafter attaches to the target's sparse indexer at these layers, and the capture hooks
    // (note_pick) read this table: it is set here for the GGUF and the EXL3 checkpoint alike,
    // whichever constructor built the layers.
    draft_of_.fill(-1);
    for (int i = 0; i < 5; ++i) {
        const int L = hy4dfly::kTargetLayers[i];
        require(L >= 0 && L < NL && !layer[size_t(L)].sliding,
                "the DFly drafter needs a sparse indexer at layer " + std::to_string(L));
        draft_of_[size_t(L)] = i;
    }
    const char* wide_env = std::getenv("HY4_SPEC_BLOCK_AUTO_WIDE");
    const bool single_gpu_cap = (block == -1) && (placement.peer < 0) &&
                                !(wide_env && *wide_env && std::strcmp(wide_env, "0") != 0);
    spec_block_auto_ = (block == -1) && !single_gpu_cap;
    const int max_block = single_gpu_cap ? 3 : (spec_block_auto_ ? 6 : block);
    if (max_block < 2 || max_block > MaxBatch) {
        err = "block size " + std::to_string(block) + " outside 2.." + std::to_string(MaxBatch);
        return false;
    }
    spec_block_ = max_block;
    spec_ctrl_ = SpecBlockController{};
    const auto env_on = [](const char* name) {
        const char* v = std::getenv(name);
        return v && *v && std::strcmp(v, "0") != 0;
    };
    const bool force_cpu = env_on("HY4_DFLY_CPU") || env_on("HY4_SPEC_DUMP");
    verify_dfly_gpu_ = env_on("HY4_VERIFY_DFLY_GPU");

#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
    const bool is_dir = hy4_platform::is_directory(path.c_str());
    if (resident() && is_dir && !force_cpu) {
        try {
            const auto t0 = std::chrono::steady_clock::now();
            struct StagedLin {
                std::string name;
                size_t tr_off = 0, su_off = 0, sv_off = 0;
                int ki = 0, nj = 0, bits = 0, out = 0;
            };
            std::vector<uint8_t> host_blob;
            host_blob.reserve(412u << 20);
            auto push_blob = [&](const void* src, size_t bytes) -> size_t {
                const size_t off = (host_blob.size() + 255u) & ~size_t(255u);
                host_blob.resize(off + ((bytes + 255u) & ~size_t(255u)), 0);
                std::memcpy(host_blob.data() + off, src, bytes);
                return off;
            };
            std::vector<StagedLin> staged_lins;
            hy4dfly::exl3::NativeWeights nw;
            if (!hy4dfly::exl3::read_native(
                    path, threads, nw,
                    [&](const std::string& name, const uint16_t* tr, const uint16_t* su, const uint16_t* sv,
                        int ki, int nj, int bits, int out) {
                        const size_t tb = size_t(ki) * nj * 16 * bits * 2;
                        const size_t sb_bytes = size_t(ki) * 16 * 2;
                        const size_t vb_bytes = size_t(nj) * 16 * 2;
                        staged_lins.push_back(
                            {name, push_blob(tr, tb), push_blob(su, sb_bytes), push_blob(sv, vb_bytes), ki, nj, bits, out});
                    },
                    err)) {
                return false;
            }
            const size_t one_kb = hy4g::Engine::q8_bytes(Kr, NoR);
            const size_t one_vb = hy4g::Engine::q8_bytes(V, Kr);
            std::array<size_t, 5> kb_off{}, vb_off{};
            std::vector<uint8_t> kb_buf(size_t(hy4dfly::kHeads) * one_kb);
            std::vector<uint8_t> vb_buf(size_t(hy4dfly::kHeads) * one_vb);
            for (int il = 0; il < 5; ++il) {
                const uint16_t* kv_b = nw.kv_b[size_t(il)];
                #pragma omp parallel for schedule(static)
                for (int task = 0; task < hy4dfly::kHeads * Kr; ++task) {
                    const int h = task / Kr, c = task % Kr;
                    const uint16_t* wk = kv_b + size_t(h) * (NoR + V) * Kr;
                    float row[NoR];
                    for (int r = 0; r < NoR; ++r) row[r] = kernels::f32_from_f16(wk[size_t(r) * Kr + size_t(c)]);
                    uint8_t* base = kb_buf.data() + size_t(h) * one_kb;
                    uint16_t* scales = reinterpret_cast<uint16_t*>(base + size_t(Kr) * NoR) + size_t(c) * (NoR / 32);
                    hy4g::quantize_q8_row(row, NoR, base + size_t(c) * NoR, scales);
                }
                #pragma omp parallel for schedule(static)
                for (int task = 0; task < hy4dfly::kHeads * V; ++task) {
                    const int h = task / V, r = task % V;
                    const uint16_t* wv = kv_b + (size_t(h) * (NoR + V) + NoR + size_t(r)) * Kr;
                    float row[Kr];
                    for (int c = 0; c < Kr; ++c) row[c] = kernels::f32_from_f16(wv[c]);
                    uint8_t* base = vb_buf.data() + size_t(h) * one_vb;
                    uint16_t* scales = reinterpret_cast<uint16_t*>(base + size_t(V) * Kr) + size_t(r) * (Kr / 32);
                    hy4g::quantize_q8_row(row, Kr, base + size_t(r) * Kr, scales);
                }
                kb_off[size_t(il)] = push_blob(kb_buf.data(), kb_buf.size());
                vb_off[size_t(il)] = push_blob(vb_buf.data(), vb_buf.size());
            }
            nw.kv_b_arena.reset(); // free 70 MiB temporary kv_b FP16 buffer immediately

            auto push_f32 = [&](const std::vector<float>& v) { return push_blob(v.data(), v.size() * sizeof(float)); };
            std::array<std::array<size_t, 6>, 5> lvec_off{};
            for (int il = 0; il < 5; ++il) {
                const auto& lv = nw.layer[size_t(il)];
                lvec_off[size_t(il)] = {push_f32(lv.input_ln), push_f32(lv.post_ln), push_f32(lv.q_ln),
                                        push_f32(lv.kv_ln), push_f32(lv.post_proj_norm), push_f32(lv.sinks)};
            }
            const size_t fn_off = push_f32(nw.final_norm);
            const size_t en_off = push_f32(nw.enorm);
            const size_t hn_off = push_f32(nw.hnorm);
            const size_t mg_off = push_f32(nw.mtp_gate);
            const size_t hhn_off = push_f32(nw.hc_hidden_norm);
            const size_t hen_off = push_f32(nw.hc_embed_norm);

            const size_t min_free = size_t(std::max(0, placement.vram_reserve_mib)) << 20;
            uint8_t* dev_base = gpu->alloc_dfly_block(host_blob.size(), min_free + (8u << 20));
            size_t left = host_blob.size();
            uint8_t* cursor = dev_base;
            (void)gpu->upload_dfly_slice(cursor, left, host_blob.data(), host_blob.size());
            host_blob.clear();
            host_blob.shrink_to_fit();

            auto find_lin = [&](const std::string& want) -> hy4g::Lin {
                for (const auto& s : staged_lins)
                    if (s.name == want) {
                        hy4g::Lin L;
                        L.trellis = reinterpret_cast<const uint16_t*>(dev_base + s.tr_off);
                        L.suh = reinterpret_cast<const uint16_t*>(dev_base + s.su_off);
                        L.svh = reinterpret_cast<const uint16_t*>(dev_base + s.sv_off);
                        L.ki = s.ki;
                        L.nj = s.nj;
                        L.bits = s.bits;
                        L.out = s.out;
                        return L;
                    }
                throw std::runtime_error("missing staged DFly2 linear " + want);
            };
            hy4g::DflyIn din;
            din.mask_token = nw.mask_token;
            din.eps = hy4dfly::kEps;
            for (int il = 0; il < 5; ++il) {
                auto& dl = din.layers[size_t(il)];
                dl.q_a = find_lin(hy4dfly::exl3::spec_name("{n}.self_attn.q_a_proj", il));
                dl.q_b = find_lin(hy4dfly::exl3::spec_name("{n}.self_attn.q_b_proj", il));
                dl.kv_a = find_lin(hy4dfly::exl3::spec_name("{n}.self_attn.kv_a_proj_with_mqa", il));
                dl.out = find_lin(hy4dfly::exl3::spec_name("{n}.self_attn.o_proj", il));
                dl.gate = find_lin(hy4dfly::exl3::spec_name("{n}.self_attn.linear_gate", il));
                dl.mlp_gate = find_lin(hy4dfly::exl3::spec_name("{n}.mlp.gate_proj", il));
                dl.mlp_up = find_lin(hy4dfly::exl3::spec_name("{n}.mlp.up_proj", il));
                dl.mlp_down = find_lin(hy4dfly::exl3::spec_name("{n}.mlp.down_proj", il));
                dl.k_b = {dev_base + kb_off[size_t(il)], Kr, NoR};
                dl.v_b = {dev_base + vb_off[size_t(il)], V, Kr};
                dl.input_ln = reinterpret_cast<const float*>(dev_base + lvec_off[size_t(il)][0]);
                dl.post_ln = reinterpret_cast<const float*>(dev_base + lvec_off[size_t(il)][1]);
                dl.q_ln = reinterpret_cast<const float*>(dev_base + lvec_off[size_t(il)][2]);
                dl.kv_ln = reinterpret_cast<const float*>(dev_base + lvec_off[size_t(il)][3]);
                dl.post_proj_norm = reinterpret_cast<const float*>(dev_base + lvec_off[size_t(il)][4]);
                dl.sinks = reinterpret_cast<const float*>(dev_base + lvec_off[size_t(il)][5]);
                dl.target_sparse_index = gpu_sparse_index_[size_t(hy4dfly::kTargetLayers[il])];
            }
            din.eh_proj = find_lin("model.dfly_layers.mtp_fusion.eh_proj");
            din.hc_gate = find_lin("model.dfly_layers.hidden_correction.gate_proj");
            din.hc_up = find_lin("model.dfly_layers.hidden_correction.up_proj");
            din.hc_down = find_lin("model.dfly_layers.hidden_correction.down_proj");
            din.final_norm = reinterpret_cast<const float*>(dev_base + fn_off);
            din.enorm = reinterpret_cast<const float*>(dev_base + en_off);
            din.hnorm = reinterpret_cast<const float*>(dev_base + hn_off);
            din.mtp_gate = reinterpret_cast<const float*>(dev_base + mg_off);
            din.hc_hidden_norm = reinterpret_cast<const float*>(dev_base + hhn_off);
            din.hc_embed_norm = reinterpret_cast<const float*>(dev_base + hen_off);

            const uint8_t* tok_bf16 = (tok.type == 30 && tok.data && tok.stride == size_t(H) * 2) ? tok.data : nullptr;
            const size_t tok_bytes = tok_bf16 ? size_t(Vocab) * H * 2 : 0;
            gpu->set_dfly(din, tok_bf16, tok_bytes, &Model::spec_embed, this, min_free);
            gpu_dfly_active_ = true;
            spec_active_ = true;
            host_spec_taps_ = verify_dfly_gpu_;
            const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cerr << "Hy4 DFly2: GPU-resident EXL3 drafter on device " << placement.gpu
                      << ": 44 mul1 trellis linears (attention K" << nw.head_bits << ", MLPs K" << nw.mtp_bits
                      << ") + 5 planar Q8_0 kv_b, " << (gpu->dfly_device_bytes() >> 20) << " MiB VRAM, embeddings "
                      << gpu->dfly_embed_mode() << ", loaded in " << std::fixed << std::setprecision(2) << load_s
                      << " s (free VRAM " << (gpu->free_bytes() >> 20) << " MiB); block "
                      << (spec_block_auto_ ? std::string("auto (2..6)") : std::to_string(max_block) + " (" + std::to_string(max_block - 1) + " drafts per round)")
                      << '\n' << std::defaultfloat << std::setprecision(6);
            if (!verify_dfly_gpu_) {
                pick_.fill({});
                anchor_hidden_.clear();
                row_hidden_.clear();
                for (auto& rows : row_pick_) rows.clear();
                return true;
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    } else {
        verify_dfly_gpu_ = false;
    }
#else
    (void)force_cpu;
    verify_dfly_gpu_ = false;
#endif

    hy4dfly::Drafter::Options options;
    options.block = max_block;
    options.threads = threads;
    auto drafter = std::make_unique<hy4dfly::Drafter>(options);
    if (!drafter->load_auto(path, err)) return false;
    drafter_ = std::move(drafter);
    spec_active_ = true;
    host_spec_taps_ = true;
    pick_.fill({});
    anchor_hidden_.clear();
    row_hidden_.clear();
    for (auto& rows : row_pick_) rows.clear();
    std::cerr << "Hy4 DFly2: " << drafter_->describe() << "; block "
              << (spec_block_auto_ ? std::string("auto (2..6)")
                                   : std::to_string(drafter_->block()) + " (" + std::to_string(drafter_->block() - 1) + " drafts per round)")
              << '\n';
    return true;
}

std::vector<int> Model::spec_round(const hy4v::Pending& pending, int64_t cap, bool& stop, hy4v::Pending& next,
                                   hy4v::Stop& why, const WindowChoiceFn* sample_fn) {
    using Clock = std::chrono::steady_clock;
    WallScope round_wall(profiler);  // the whole round is decode wall; nested evals do not double count
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double,std::milli>(b-a).count();
    };
    next = {-1, 0};
    stop = false;
    why = hy4v::Stop::none;
    // No round when the anchor is the final token: eos, or the output budget is full.
    const int req_block = spec_block_auto_ ? spec_ctrl_.cur_block : spec_block_;
    const hy4v::RoundStart start = hy4v::open_round(pending, req_block, eos_id, cap);
    if (!start.drafts) {
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        flush_pending_adapt();
#endif
        stop = true;
        why = start.halt;
        return {};
    }
    const int n = start.drafts, rows = start.rows;
    const int pos0 = int(history.size());   // the anchor's own position: nothing after it is committed
    std::array<int64_t,MaxBatch> proposed{};

    // ---- draft: the block starts at the anchor and reads row pos0-1, the row whose pick became it
    const auto g0 = Clock::now();
    {
        ProfileScope scope(profiler, profiler.phase->draft);
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (gpu_dfly_active_ && !verify_dfly_gpu_) {
            gpu->propose_dfly(pending.token, pos0, rows, proposed.data(), nullptr,
                              pending_adapt_.active ? &Model::flush_pending_adapt_cb : nullptr, this);
        } else if (gpu_dfly_active_ && verify_dfly_gpu_) {
            flush_pending_adapt();
            std::array<int64_t, MaxBatch> cpu_prop{};
            cpu_step0_hidden_.clear();
            hy4dfly::DraftInputs in;
            in.anchor_token = pending.token;
            in.pos0 = pos0;
            in.target_hidden = anchor_hidden_.data();
            std::array<std::vector<float>, 5> gathered;
            for (int i = 0; i < 5; ++i) {
                const auto& l = layer[hy4dfly::kTargetLayers[i]];
                const auto& sel = pick_[i];
                gathered[i].resize(sel.size() * (Kr + R));
                for (size_t j = 0; j < sel.size(); ++j)
                    std::copy_n(l.kv.begin() + size_t(sel[j]) * (Kr + R), Kr + R,
                                gathered[i].begin() + size_t(j) * (Kr + R));
                in.kv[i] = {gathered[i].data(), int(sel.size())};
            }
            std::string err;
            if (!drafter_->propose_width(in, hy4dfly::TargetIO{this, spec_embed, spec_greedy}, rows, cpu_prop.data(), err))
                throw std::runtime_error("Hy4 spec: CPU drafter failed during parity check: " + err);
            Vec gpu_h0(size_t(H), 0.f);
            gpu->propose_dfly(pending.token, pos0, rows, proposed.data(), gpu_h0.data());
            if (cpu_step0_hidden_.size() == size_t(H)) {
                double dot = 0.0, ng = 0.0, nc = 0.0, diff2 = 0.0;
                for (int j = 0; j < H; ++j) {
                    const double gv = gpu_h0[size_t(j)], cv = cpu_step0_hidden_[size_t(j)];
                    dot += gv * cv;
                    ng += gv * gv;
                    nc += cv * cv;
                    diff2 += (gv - cv) * (gv - cv);
                }
                const double cos_sim = dot / std::max(1e-30, std::sqrt(ng) * std::sqrt(nc));
                const double rel_l2 = std::sqrt(diff2 / std::max(1e-30, nc));
                ++dfly_parity_.rounds;
                dfly_parity_.cos_sum += cos_sim;
                dfly_parity_.max_rel_l2 = std::max(dfly_parity_.max_rel_l2, rel_l2);
                if (proposed[0] == cpu_prop[0]) ++dfly_parity_.step0_match;
                for (int t = 0; t < n; ++t) {
                    ++dfly_parity_.all_proposals;
                    if (proposed[size_t(t)] == cpu_prop[size_t(t)]) ++dfly_parity_.all_match;
                }
            }
        } else
#endif
        {
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
            flush_pending_adapt();
#endif
            hy4dfly::DraftInputs in;
            in.anchor_token = pending.token;
            in.pos0 = pos0;
            in.target_hidden = anchor_hidden_.data();
            std::array<std::vector<float>,5> gathered;
            for (int i = 0; i < 5; ++i) {
                const auto& l = layer[hy4dfly::kTargetLayers[i]];
                const auto& sel = pick_[i];
                require(anchor_hidden_.size() == size_t(H) && sel.size() <= size_t(hy4dfly::kTargetTopk) &&
                             (sel.empty() || sel.back() < pos0),
                        "the anchor's hidden or sparse-selection capture is stale");
                gathered[i].resize(sel.size()*(Kr+R));
                for (size_t j = 0; j < sel.size(); ++j)
                    std::copy_n(l.kv.begin()+size_t(sel[j])*(Kr+R), Kr+R,
                                gathered[i].begin()+size_t(j)*(Kr+R));
                in.kv[i] = {gathered[i].data(), int(sel.size())};
            }
            std::string err;
            if (!drafter_->propose_width(in, hy4dfly::TargetIO{this,spec_embed,spec_greedy}, rows, proposed.data(), err))
                throw std::runtime_error("Hy4 spec: drafter failed: " + err);
            if (const char* dump = getenv("HY4_SPEC_DUMP"); dump && *dump != '0') {
                std::ofstream out(dump, std::ios::binary | std::ios::app);
                const int64_t header[4] = {pending.token, pos0, n, int64_t(drafter_->block())};
                out.write(reinterpret_cast<const char*>(header), sizeof header);
                out.write(reinterpret_cast<const char*>(anchor_hidden_.data()), std::streamsize(H*sizeof(float)));
                for (int i = 0; i < 5; ++i) {
                    const int64_t count = int64_t(pick_[i].size());
                    out.write(reinterpret_cast<const char*>(&count), sizeof count);
                    out.write(reinterpret_cast<const char*>(gathered[i].data()),
                              std::streamsize(gathered[i].size()*sizeof(float)));
                }
                for (int t = 0; t < n; ++t) {
                    const int64_t d = proposed[size_t(t)];
                    out.write(reinterpret_cast<const char*>(&d), sizeof d);
                }
            }
        }
    }
    const auto d1 = Clock::now();
    spec_metrics_.draft_ms += ms(g0,d1);
    std::array<int,MaxBatch> draft{};
    for (int t = 0; t < n; ++t) {
        require(proposed[size_t(t)] >= 0 && proposed[size_t(t)] < Vocab, "drafter proposed an out-of-range token");
        draft[size_t(t)] = int(proposed[size_t(t)]);
    }
    // Test hook (HY4_SPEC_DRAFT_TOKEN=ID): every draft becomes ID, so the window's drafts are all
    // but rejected and a round commits its anchor alone: the rollback path, end to end.
    if (const char* forced = getenv("HY4_SPEC_DRAFT_TOKEN"); forced && *forced) {
        const std::string text(forced);
        int id = -1;
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), id);
        require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && id >= 0 && id < Vocab,
                "HY4_SPEC_DRAFT_TOKEN is not a token id");
        draft.fill(id);
    }
    std::array<int,MaxBatch + 1> window{};
    hy4v::window_tokens(window.data(), pending.token, draft.data(), n);

    // ---- verify: one eval_batch window [anchor, drafts], layer-major rollback taps, every row scored
    const auto v0 = Clock::now();
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
    // The runtime placement's safe point before a window: what landed is resident for all of its rows
    // alike, and nothing is published again until the window is over (hy4_adapt.hpp).
    if (expert_adapt) publish_landed();
#endif
    std::array<int,MaxBatch + 1> choice{};
    // The CPU path journals every layer's mutable state per row (the KV rings, the indexer's slots)
    // and writes the rejected tail back at commit.  The GPU-resident forward needs none of it: its
    // sliding rings hold 2560 rows (512 + 2048: kSwaRing in hy4_gpu.hpp) and its indexer slots 16, a window never overwrites a live row,
    // and the sparse KV block is addressed by position, so a commit only trims the host's mirrors.
    std::optional<hy4v::WindowRollback<Layer>> guard;
    if (!resident()) guard.emplace(layer.data(), int(layer.size()), &history, hy4v::kModel, pos0, rows);

    std::vector<RouteEntry> log;
    {
        // The window's hooks live exactly as long as eval_batch does, whatever it does.
        struct Hooks {
            Model& m;
            ~Hooks() { m.window_ = false; m.route_log_ = nullptr; m.window_guard_ = nullptr; }
        } hooks{*this};
        window_guard_ = guard ? &*guard : nullptr;
        route_log_ = &log;
        window_ = true;
        for (auto& r : row_pick_) r.clear();
        (void)eval_batch(window.data(), rows, true, choice.data());
    }
    if (sample_fn && *sample_fn) {
        const float* all_logits = nullptr;
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (gpu) all_logits = gpu->results().logits;
#endif
        if (!all_logits && cpu_window_logits_.size() >= size_t(rows) * Vocab)
            all_logits = cpu_window_logits_.data();
        require(all_logits != nullptr, "Hy4 spec: stochastic speculative verification requires full window logits");
        (*sample_fn)(n, draft.data(), all_logits, choice.data());
    }
    const hy4v::RoundPlan plan = hy4v::plan_round(draft.data(), n, choice.data(), eos_id, pending.emitted, cap);
    if (const char* dbg = getenv("HY4_SPEC_DEBUG"); dbg && *dbg != '0') {
        std::cerr << "Hy4 spec debug: pos0 " << pos0 << " anchor " << pending.token << " drafts";
        for (int t = 0; t < n; ++t) std::cerr << ' ' << draft[size_t(t)];
        std::cerr << " ; target choice";
        for (int t = 0; t <= n; ++t) std::cerr << ' ' << choice[size_t(t)];
        std::cerr << " ; accepted " << plan.correct << " bonus " << plan.bonus << " keep " << plan.keep << '\n';
    }
    // The accepted rows are the target's own work and stay; the rest of the window is rolled back.
    if (guard)
        guard->commit(plan.keep);
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
    else
        gpu_window_commit(pos0, plan.keep);   // the GPU-resident forward's mirrors
#endif
    // The journal holds `rows` entries per MoE layer, row 0 first.  Window rows keep..rows-1 were
    // evaluated and do not count, in a route profile nor in the tier counters.  (The final row of a
    // full-cap win or of an accepted eos draft is among them: plan.keep stops short of it.)
    const std::vector<hy4a::LayerRows<RouteEntry>> journal = hy4a::layer_rows(log, rows);
    for (const hy4a::LayerRows<RouteEntry>& layer : journal)
        for (int t = plan.keep; t < rows; ++t) {
            const RouteEntry& entry = layer.first[size_t(t)];
            for (int i = 0; i < Top; ++i) {
                if (!placement.record.empty()) --counts[size_t(entry.layer)][size_t(entry.experts[size_t(i)])];
                --routed[entry.tiers[size_t(i)]];
            }
        }
    stop = plan.stop != hy4v::Stop::none;
    why = plan.stop;
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
    // With the runtime placement on, the committed rows - the anchor and the accepted drafts, row 0
    // to keep - 1 - become the layer calls they stand for: fed row by row, each row's MoE layers in
    // decoder order, every call with its journaled tiers.  The rows past keep are never fed
    // (hy4_adapt.hpp).  When another GPU DFly2 round follows immediately, defer the host replay into
    // `propose_dfly` so it overlaps GPU0 drafting with zero critical-path verify latency.
    if (expert_adapt) {
        pending_adapt_ = {std::move(log), rows, plan.keep, true};
        if (stop || !gpu_dfly_active_ || verify_dfly_gpu_ || adapt_sync_fills()) {
            flush_pending_adapt();
        }
    }
#endif
    const auto v1 = Clock::now();
    spec_metrics_.rounds += 1;
    spec_metrics_.proposals += size_t(n);
    spec_metrics_.accepted += size_t(plan.correct);
    spec_metrics_.bonus += plan.bonus >= 0 ? 1 : 0;
    spec_metrics_.perfect += plan.correct == n ? 1 : 0;
    spec_metrics_.verify_ms += ms(v0,v1);
    if (spec_block_auto_) spec_ctrl_.observe(rows, n, plan.correct, ms(g0, v1));
    std::array<int,MaxBatch> out{};
    const int emitted = hy4v::emitted_tokens(plan, draft.data(), out.data());
    if (!stop) {
        next = hy4v::advance(pending, plan);
        // The next block drafts from the row whose pick became the bonus: its final-normed hidden
        // and its sparse selection, latched directly in VRAM on GPU DFly2 and/or on host.
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
        if (gpu_dfly_active_) gpu->commit_draft_source(pos0, plan.source_row);
#endif
        if (host_spec_taps_) {
            anchor_hidden_ = row_hidden_[size_t(plan.source_row)];
            for (int i = 0; i < 5; ++i) pick_[i] = row_pick_[size_t(i)][size_t(plan.source_row)];
        }
    }
    return std::vector<int>(out.begin(), out.begin() + emitted);
}

int number(const std::string& s) {
    int n = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    require(r.ec == std::errc{} && r.ptr == s.data() + s.size(), "expected integer, got " + s);
    return n;
}

void report_buckets(size_t prefill_tokens, size_t decode_steps, bool gpu_drafter) {
    auto bank = [&](const char* name, const Profiler::Bank& b, size_t steps, const char* unit,
                    int64_t gpu_dense, int64_t gpu_head, int64_t gpu_experts) {
        if (!steps || !b.wall.load()) return;
        const double wall = double(b.wall.load()) / 1e6, per = wall / double(steps);
        char line[160];
        std::snprintf(line, sizeof line, "Hy4 buckets %s: %zu %s%s, %.1f ms wall, %.3f ms/%s", name, steps, unit,
                      steps == 1 ? "" : "s", wall, per, unit);
        std::cerr << line << '\n';
        const auto row = [&](const char* what, int64_t ns) {
            if (ns <= 0) return;
            std::snprintf(line, sizeof line, "  %-28s %9.3f ms/%-5s %6.2f%%", what, double(ns) / 1e6 / double(steps),
                          unit, 100.0 * double(ns) / double(b.wall.load()));
            std::cerr << line << '\n';
        };
        row("gpu dense round trips", gpu_dense);
        row("gpu head round trips", gpu_head);
        row("gpu expert round trips", gpu_experts);
        row("gpu resident forward", profiler.resident[size_t(&b == &profiler.decode)].load());
        row("cpu attention/indexer", b.attn.load());
        row("cpu engram", b.engram.load());
        row("cpu moe host path", b.moe.load());
        row(gpu_drafter ? "gpu drafter" : "cpu drafter", b.draft.load());
        row("cpu head", b.head.load());
        const int64_t known = gpu_dense + gpu_head + gpu_experts + profiler.resident[size_t(&b == &profiler.decode)].load() +
                               b.attn.load() + b.engram.load() +
                              b.moe.load() + b.draft.load() + b.head.load();
        row("cpu other", b.wall.load() - known);
    };
    const auto round_trips = [&](const char* what, int64_t dispatch, int64_t wait, uint64_t calls,
                                 double steps) {
        if (!calls || !steps) return;
        char line[176];
        std::snprintf(line, sizeof line,
                      "Hy4 decode %s round trips: %llu calls (%.1f/step), enqueue %.1f ms, sync wait %.1f ms",
                      what, (unsigned long long)calls, double(calls) / steps, double(dispatch) / 1e6,
                      double(wait) / 1e6);
        std::cerr << line << '\n';
    };
    (void)round_trips;
#ifdef STRATA_HY4_HIP
    const auto now = profiler.gpu_snapshot();
    const auto& was = profiler.switch_gpu;
    bank("prefill", profiler.prefill, prefill_tokens, "token", was.dense, was.head, was.experts);
    bank("decode", profiler.decode, decode_steps, "step", now.dense - was.dense, now.head - was.head,
         now.experts - was.experts);
    if (decode_steps) {
        round_trips("dense", now.dense_dispatch - was.dense_dispatch, now.dense_wait - was.dense_wait,
                    now.dense_calls - was.dense_calls, double(decode_steps));
        round_trips("head", now.head_dispatch - was.head_dispatch, now.head_wait - was.head_wait,
                    now.head_calls - was.head_calls, double(decode_steps));
        round_trips("expert", now.expert_dispatch - was.expert_dispatch, now.expert_wait - was.expert_wait,
                    now.expert_calls - was.expert_calls, double(decode_steps));
    }
#else
    bank("prefill", profiler.prefill, prefill_tokens, "token", 0, 0, 0);
    bank("decode", profiler.decode, decode_steps, "step", 0, 0, 0);
#endif
}

void self_test() {
    require(select_tokens({}, 6, 2) == std::vector<int>({0,1,2,3,4,5,6}), "indexer warmup test failed");
    require(select_tokens({0.5f,-2.f,0.9f,0.5f}, 17, 2) ==
            std::vector<int>({0,1,2,3,8,9,10,11,16,17}), "indexer ranked groups and causal tail test failed");
    require(engram_row(UINT64_MAX, 10312277, 82500000) == 91055842, "Engram unsigned modulo test failed");
    std::array<uint8_t,4*34> q8, packed;
    std::iota(q8.begin(),q8.end(),uint8_t(0));
    kernels::pack_q8_0_planes(q8.data(),packed.data(),64,2);
    for (int b = 0; b < 4; ++b) {
        require(std::equal(q8.data()+34*b+2,q8.data()+34*b+34,packed.data()+32*b),
                "Q8_0 packed code plane mismatch");
        require(std::equal(q8.data()+34*b,q8.data()+34*b+2,packed.data()+128+2*b),
                "Q8_0 packed scale plane mismatch");
    }
    std::array<float,96> x{};
    for (int j = 32; j < 96; ++j) x[j] = float(j-64)/17.f;
    x[32] = 127.f;
    x[33] = .5f; x[34] = -.5f;
    x[35] = std::nextafter(.5f,0.f); x[36] = -x[35];
    std::array<block_q8_0,3> quant;
    Quant<block_q8_0,32>::run(x.data(),int(x.size()),quant.data());
    for (int b = 0; b < 3; ++b) {
        float max = 0.f;
        for (int j = 0; j < 32; ++j) max = std::max(max,std::abs(x[32*b+j]));
        const float scale = max/127.f, inv = scale ? 1.f/scale : 0.f;
        for (int j = 0; j < 32; ++j)
            require(quant[b].qs[j] == int8_t(std::round(x[32*b+j]*inv)),"Q8_0 rounding mismatch");
    }
#ifdef STRATA_HY4_EXL3
    require(hy4x::self_test(), "EXL3 loader self-test failed");
#endif
    std::cout << "Hy4 Flash: sparse selection, Engram row and Q8_0 pack tests passed\n";
}

} // namespace

// ---- members of the weight containers that use the helpers above ----

// One row as F32: the embedding (Q8_0 or BF16), the GGUF Engram table (IQ4_NL), or an EXL3 ring.
void Tensor::row(size_t r, float* out) const {
#ifdef STRATA_HY4_EXL3
    if (type == kExl3Ring) return hy4x::decode_ring(*ring, r, out);
#endif
    const auto* p = data + r * stride;
    if (type == 0) dequantize_f32(p, out, cols);
    else if (type == 30) dequantize_bf16(p, out, cols);
    else if (type == 20 || type == 8) {
        for (int k = 0; k < cols / 32; ++k) {
            if (type == 20) dequantize_iq4_nl(p + k * 18, out + k * 32);
            else dequantize_q8_0(p + k * 34, out + k * 32);
        }
    } else {
        throw std::logic_error("Hy4 Flash: unsupported row gather");
    }
}

Vec Mix::reduce(const Vec& x, float eps, float hc_eps, float magnitude, float* post) const {
    auto v = mul(fn, x);
    const float d = inv_rms(x.data(), HC*H, eps);
    Vec out(H);
    for (int k = 0; k < HC; ++k) {
        const float pre = sigmoid(v[k] * d * scale.as_f32()[0] + base.as_f32()[k]) + hc_eps;
        if (post)
            post[k] = magnitude * sigmoid(v[k+HC] * d * scale.as_f32()[1] + base.as_f32()[k+HC]) + hc_eps;
        for (int j = 0; j < H; ++j) out[j] += pre * x[k*H + j];
    }
    return out;
}

Vec Ffn::run(const Vec& x) const {
    auto a = mul(gate, x);
    const auto b = mul(up, x);
    activation(a.data(), b.data(), int(a.size()), INFINITY);
    return mul(down, a);
}

Batch Ffn::run_batch(const Batch& x) const {
    auto a = mul_batch(gate,x);
    const auto b = mul_batch(up,x);
    for (size_t t = 0; t < a.size(); ++t) activation(a[t].data(),b[t].data(),int(a[t].size()),INFINITY);
    return mul_batch(down,a);
}

#ifdef STRATA_HY4_HIP
// gate|up in one launch, SwiGLU and the Q8_0 quantizer on device, then
// down reading the device-resident codes: one H2D and one D2H.
Vec Ffn::run_fused(const Vec& x, float clamp) const {
    std::vector<block_q8_0> q(gate.cols/32);
    Quant<block_q8_0,32>::run(x.data(), gate.cols, q.data());
    Vec y(down.rows);
    gate.hip->ffn_chain(gate.device, up.device, down.device, gate.cols, gate.rows, q.data(), y.data(),
                        clamp, &profiler.dense);
    return y;
}
#endif

} // namespace strata::hy4

using namespace strata::hy4;

namespace {

struct ServeSampling {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int penalty_last_n = 64;
    uint64_t seed = 0;
    bool has_seed = false;
};

// Fast normalized target distribution builder over `n_vocab` logits (~15 us/row in L2 cache).
void build_target_dist(const float* logits_row, int n_vocab, const std::vector<int>& recent,
                       const ServeSampling& sp, std::vector<int>& cand_ids, std::vector<double>& cand_probs) {
    cand_ids.clear();
    cand_probs.clear();

    thread_local std::vector<float> work;
    thread_local std::vector<int> counts;
    if (work.size() != size_t(n_vocab)) work.resize(size_t(n_vocab));
    std::memcpy(work.data(), logits_row, size_t(n_vocab) * sizeof(float));

    if ((sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f) &&
        sp.penalty_last_n > 0 && !recent.empty()) {
        if (counts.size() != size_t(n_vocab)) counts.assign(size_t(n_vocab), 0);
        const size_t win = std::min<size_t>(recent.size(), size_t(sp.penalty_last_n));
        std::vector<int> touched;
        touched.reserve(win);
        for (size_t i = recent.size() - win; i < recent.size(); ++i) {
            const int id = recent[i];
            if (id >= 0 && id < n_vocab) {
                if (counts[size_t(id)]++ == 0) touched.push_back(id);
            }
        }
        for (int id : touched) {
            float& v = work[size_t(id)];
            if (sp.penalty_repeat != 1.0f)
                v = v < 0.0f ? (v * sp.penalty_repeat) : (v / sp.penalty_repeat);
            v -= float(counts[size_t(id)]) * sp.penalty_freq + sp.penalty_present;
            counts[size_t(id)] = 0;
        }
    }

    if (!(sp.temperature > 0.0f)) {
        const int best = int(std::max_element(work.begin(), work.end()) - work.begin());
        cand_ids.push_back(best);
        cand_probs.push_back(1.0);
        return;
    }

    float max_l = work[0];
    int best_id = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (work[size_t(i)] > max_l) {
            max_l = work[size_t(i)];
            best_id = i;
        }
    }

    const float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
    const float min_logit = max_l - (20.0f / inv_t); // exp(-20) ~ 2e-9: negligible mass
    for (int i = 0; i < n_vocab; ++i) {
        if (work[size_t(i)] >= min_logit) cand_ids.push_back(i);
    }
    if (cand_ids.empty()) {
        cand_ids.push_back(best_id);
        cand_probs.push_back(1.0);
        return;
    }

    const int k_cap = (sp.top_k > 0 && sp.top_k < n_vocab) ? sp.top_k : 512;
    if (int(cand_ids.size()) > k_cap) {
        std::partial_sort(cand_ids.begin(), cand_ids.begin() + k_cap, cand_ids.end(),
                          [&](int a, int b) { return work[size_t(a)] > work[size_t(b)]; });
        cand_ids.resize(size_t(k_cap));
    } else {
        std::sort(cand_ids.begin(), cand_ids.end(),
                  [&](int a, int b) { return work[size_t(a)] > work[size_t(b)]; });
    }

    cand_probs.resize(cand_ids.size());
    double sum = 0.0;
    for (size_t i = 0; i < cand_ids.size(); ++i) {
        const double p = std::exp(double((work[size_t(cand_ids[i])] - max_l) * inv_t));
        cand_probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        cand_ids.assign(1, best_id);
        cand_probs.assign(1, 1.0);
        return;
    }

    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        const double cutoff = sum * double(sp.top_p);
        double csum = 0.0;
        size_t keep = 0;
        for (; keep < cand_probs.size(); ++keep) {
            csum += cand_probs[keep];
            if (csum >= cutoff) {
                ++keep;
                break;
            }
        }
        keep = std::max<size_t>(1, std::min(keep, cand_probs.size()));
        cand_ids.resize(keep);
        cand_probs.resize(keep);
        sum = csum;
    }

    const double inv_sum = 1.0 / sum;
    for (double& p : cand_probs) p *= inv_sum;
}

int draw_from_dist(const std::vector<int>& cand_ids, const std::vector<double>& cand_probs,
                   std::mt19937_64& rng) {
    if (cand_ids.size() <= 1) return cand_ids.empty() ? 0 : cand_ids[0];
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(rng);
    for (size_t i = 0; i < cand_probs.size(); ++i) {
        r -= cand_probs[i];
        if (r <= 0.0) return cand_ids[i];
    }
    return cand_ids.back();
}

int sample_logits_token(const Vec& logits, const std::vector<int>& recent,
                        const ServeSampling& sp, std::mt19937_64& rng) {
    require(!logits.empty(), "empty logits");
    if (!(sp.temperature > 0.0f) && sp.penalty_repeat == 1.0f &&
        sp.penalty_freq == 0.0f && sp.penalty_present == 0.0f) {
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    std::vector<int> cand_ids;
    std::vector<double> cand_probs;
    build_target_dist(logits.data(), int(logits.size()), recent, sp, cand_ids, cand_probs);
    return draw_from_dist(cand_ids, cand_probs, rng);
}

int run_serve_loop(Model& model, int max_context, int width, const std::unordered_set<int>& extra_eos) {
    std::unordered_set<int> stop_set = extra_eos;
    if (model.eos_id >= 0) stop_set.insert(model.eos_id);

    const auto st0 = model.serve_stats();
    std::cout << "INFO engine=0.1.44.1 kv=" << max_context
              << " expert_slots=" << st0.main_slots
              << " peer_slots=" << st0.peer_slots
              << " arena_mib=" << st0.arena_mib
              << " vram_free_mib=" << st0.vram_free_mib << '\n'
              << "READY " << max_context << " stop\n"
              << std::flush;

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::queue<std::string> cmd_q;
    std::atomic<bool> cancel_req{false};
    std::atomic<bool> in_req{false};
    bool stdin_eof = false;

    std::thread reader([&] {
        std::string line;
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
                line.pop_back();
            if (line.empty()) continue;
            if (line == "STOP") {
                if (in_req.load(std::memory_order_acquire))
                    cancel_req.store(true, std::memory_order_release);
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(q_mu);
                cmd_q.push(std::move(line));
            }
            q_cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(q_mu);
            stdin_eof = true;
        }
        q_cv.notify_all();
    });

    std::random_device rd;
    std::mt19937_64 rng((uint64_t(rd()) << 32) ^ uint64_t(rd()));

    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q_mu);
            q_cv.wait(lk, [&] { return stdin_eof || !cmd_q.empty(); });
            if (cmd_q.empty()) break;
            line = std::move(cmd_q.front());
            cmd_q.pop();
        }

        if (line == "QUIT" || line == "EXIT") break;
        if (line == "VRAM" || line.rfind("VRAM ", 0) == 0) {
            const auto s = model.serve_stats();
            std::cout << "VRAM expert_slots=" << s.main_slots
                      << " vram_free_mib=" << s.vram_free_mib << '\n'
                      << std::flush;
            continue;
        }
        if (line.rfind("GEN ", 0) != 0) {
            std::cout << "ERR unsupported command\n" << std::flush;
            continue;
        }

        try {
            std::istringstream iss(line.substr(4));
            int max_new = 0;
            if (!(iss >> max_new) || max_new < 0) {
                std::cout << "ERR invalid max_new in GEN\n" << std::flush;
                continue;
            }

            ServeSampling sp{};
            std::string ids_csv;
            for (std::string tok_s; iss >> tok_s;) {
                const auto eq = tok_s.find('=');
                if (eq != std::string::npos) {
                    const std::string k = tok_s.substr(0, eq);
                    const std::string v = tok_s.substr(eq + 1);
                    if (k == "temperature") sp.temperature = std::strtof(v.c_str(), nullptr);
                    else if (k == "top_p") sp.top_p = std::strtof(v.c_str(), nullptr);
                    else if (k == "top_k") sp.top_k = std::atoi(v.c_str());
                    else if (k == "penalty_repeat") sp.penalty_repeat = std::strtof(v.c_str(), nullptr);
                    else if (k == "penalty_freq") sp.penalty_freq = std::strtof(v.c_str(), nullptr);
                    else if (k == "penalty_present") sp.penalty_present = std::strtof(v.c_str(), nullptr);
                    else if (k == "penalty_last_n") sp.penalty_last_n = std::atoi(v.c_str());
                    else if (k == "seed") {
                        sp.seed = std::strtoull(v.c_str(), nullptr, 10);
                        sp.has_seed = true;
                    }
                } else {
                    ids_csv = std::move(tok_s);
                    break;
                }
            }

            std::vector<int> req_prompt;
            req_prompt.reserve(4096);
            {
                std::stringstream css(ids_csv);
                std::string item;
                while (std::getline(css, item, ',')) {
                    if (item.empty()) continue;
                    const int id = std::atoi(item.c_str());
                    if (id < 0 || id >= Vocab)
                        throw std::runtime_error("token ID out of range: " + item);
                    req_prompt.push_back(id);
                }
            }
            if (req_prompt.empty()) {
                std::cout << "ERR empty prompt\n" << std::flush;
                continue;
            }
            if (req_prompt.size() + size_t(max_new) + 8 > size_t(max_context)) {
                std::cout << "ERR prompt (" << req_prompt.size() << ") + max_tokens (" << max_new
                          << ") exceeds max_context (" << max_context << ")\n" << std::flush;
                continue;
            }

            if (sp.has_seed) rng.seed(sp.seed);
            const bool pure_greedy = !(sp.temperature > 0.0f) &&
                                     sp.penalty_repeat == 1.0f &&
                                     sp.penalty_freq == 0.0f &&
                                     sp.penalty_present == 0.0f;
            model.dump_logits_to_file(!pure_greedy);

            cancel_req.store(false, std::memory_order_relaxed);
            in_req.store(true, std::memory_order_release);

            const auto pre_st = model.serve_stats();
            const size_t reused = model.match_resident_prefix(req_prompt);
            std::vector<int> to_eval;
            if (reused > 0) {
                std::cout << "RESUME " << reused << '\n' << std::flush;
                to_eval.assign(req_prompt.begin() + static_cast<std::ptrdiff_t>(reused), req_prompt.end());
            } else {
                model.reset_session();
                to_eval = req_prompt;
            }

            using Clock = std::chrono::steady_clock;
            const auto t_pf0 = Clock::now();
            Model::PrefillProgressFn on_chunk = [&](size_t done, size_t total, double elapsed_ms) -> bool {
                const double rate = elapsed_ms > 0.0 ? (1000.0 * double(done) / elapsed_ms) : 0.0;
                std::cout << "PP " << done << ' ' << total << ' '
                          << std::fixed << std::setprecision(1) << elapsed_ms << ' ' << rate << '\n'
                          << std::flush;
                return !cancel_req.load(std::memory_order_acquire);
            };

            Vec logits = model.prefill(to_eval, width, &on_chunk);
            const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_pf0).count();

            if (cancel_req.load(std::memory_order_acquire) || logits.empty()) {
                in_req.store(false, std::memory_order_release);
                std::cout << "DONE 0 " << req_prompt.size() << ' '
                          << std::fixed << std::setprecision(2) << prompt_ms
                          << " 0.00 cancel 0 0 " << reused << " 0 0 0 0 0.0 "
                          << to_eval.size() << " 0\n" << std::flush;
                continue;
            }

            model.begin_decode_timing();
            const auto t_dec0 = Clock::now();
            int64_t emitted = 0;
            std::string finish = "length";
            std::vector<int> seq = req_prompt;
            seq.reserve(req_prompt.size() + size_t(max_new) + 8);

            if (max_new == 0) {
                finish = "length";
            } else if (model.spec_ready()) {
                if (!std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); })) {
                    model.reset_session();
                    in_req.store(false, std::memory_order_release);
                    std::cout << "DONE 0 " << req_prompt.size() << ' ' << prompt_ms << " 0.00 nonfinite\n" << std::flush;
                    continue;
                }
                const int first_id = pure_greedy
                                         ? int(std::max_element(logits.begin(), logits.end()) - logits.begin())
                                         : sample_logits_token(logits, seq, sp, rng);
                std::cout << "T " << first_id << '\n' << std::flush;
                seq.push_back(first_id);
                emitted = 1;
                if (stop_set.count(first_id)) {
                    finish = "stop";
                } else if (emitted >= max_new) {
                    finish = "length";
                } else {
                    std::vector<int> cand_ids;
                    std::vector<double> cand_probs;
                    std::vector<int> seq_win;
                    std::uniform_real_distribution<double> u01(0.0, 1.0);

                    Model::WindowChoiceFn sample_window_fn;
                    if (!pure_greedy) {
                        sample_window_fn = [&](int n_drafts, const int* draft,
                                               const float* row_logits, int* choice_out) {
                            seq_win = seq; // ends with current anchor (`cur.token`)
                            for (int t = 0; t < n_drafts; ++t) {
                                build_target_dist(row_logits + size_t(t) * Vocab, Vocab,
                                                  seq_win, sp, cand_ids, cand_probs);
                                double p_draft = 0.0;
                                for (size_t k = 0; k < cand_ids.size(); ++k) {
                                    if (cand_ids[k] == draft[t]) {
                                        p_draft = cand_probs[k];
                                        break;
                                    }
                                }
                                if (u01(rng) < p_draft) {
                                    choice_out[t] = draft[t];
                                    seq_win.push_back(draft[t]);
                                } else {
                                    // Exact Leviathan/Chen residual distribution: p'(x) = p(x) / (1 - p(draft)) for x != draft
                                    double rem_sum = 0.0;
                                    for (size_t k = 0; k < cand_ids.size(); ++k) {
                                        if (cand_ids[k] == draft[t]) cand_probs[k] = 0.0;
                                        else rem_sum += cand_probs[k];
                                    }
                                    int x_rep = draft[t];
                                    if (rem_sum > 0.0) {
                                        std::uniform_real_distribution<double> rdist(0.0, rem_sum);
                                        double r = rdist(rng);
                                        for (size_t k = 0; k < cand_ids.size(); ++k) {
                                            if (cand_probs[k] <= 0.0) continue;
                                            r -= cand_probs[k];
                                            x_rep = cand_ids[k];
                                            if (r <= 0.0) break;
                                        }
                                    } else {
                                        for (int cid : cand_ids) {
                                            if (cid != draft[t]) {
                                                x_rep = cid;
                                                break;
                                            }
                                        }
                                    }
                                    choice_out[t] = x_rep;
                                    return;
                                }
                            }
                            // All `n_drafts` accepted: draw bonus token from row `n_drafts`'s target distribution
                            build_target_dist(row_logits + size_t(n_drafts) * Vocab, Vocab,
                                              seq_win, sp, cand_ids, cand_probs);
                            choice_out[n_drafts] = draw_from_dist(cand_ids, cand_probs, rng);
                        };
                    }

                    hy4v::Pending cur{first_id, 1};
                    hy4v::Stop why = hy4v::Stop::none;
                    for (int64_t round = 0; round <= int64_t(max_new) + 64; ++round) {
                        if (cancel_req.load(std::memory_order_acquire)) {
                            finish = "cancel";
                            break;
                        }
                        hy4v::Pending next{-1, 0};
                        bool stop = false;
                        const auto out_toks = model.spec_round(
                            cur, max_new, stop, next, why,
                            pure_greedy ? nullptr : &sample_window_fn);
                        bool hit_extra_stop = false;
                        for (size_t ti = 0; ti < out_toks.size(); ++ti) {
                            const int id = out_toks[ti];
                            std::cout << "T " << id << '\n' << std::flush;
                            seq.push_back(id);
                            ++emitted;
                            if (stop_set.count(id)) {
                                finish = "stop";
                                if (ti + 1 < out_toks.size()) {
                                    model.reset_session();
                                }
                                hit_extra_stop = true;
                                break;
                            }
                        }
                        if (hit_extra_stop) break;
                        if (stop) {
                            finish = (why == hy4v::Stop::eos) ? "stop" : "length";
                            break;
                        }
                        cur = next;
                    }
                }
            } else {
                for (int i = 0; i < max_new; ++i) {
                    if (cancel_req.load(std::memory_order_acquire)) {
                        finish = "cancel";
                        break;
                    }
                    if (!std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); })) {
                        model.reset_session();
                        finish = "nonfinite";
                        break;
                    }
                    const int next_id = sample_logits_token(logits, seq, sp, rng);
                    std::cout << "T " << next_id << '\n' << std::flush;
                    seq.push_back(next_id);
                    ++emitted;
                    if (stop_set.count(next_id)) {
                        finish = "stop";
                        break;
                    }
                    if (i + 1 >= max_new) {
                        finish = "length";
                        break;
                    }
                    logits = model.eval(next_id, true);
                }
            }

            const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_dec0).count();
            in_req.store(false, std::memory_order_release);

            const auto post_st = model.serve_stats();
            const uint64_t d_acc = post_st.spec_accepted - pre_st.spec_accepted;
            const uint64_t d_prop = post_st.spec_proposals - pre_st.spec_proposals;
            const uint64_t d_host = post_st.routed[0] - pre_st.routed[0];
            const uint64_t d_main = post_st.routed[1] - pre_st.routed[1];
            const uint64_t d_peer = post_st.routed[2] - pre_st.routed[2];
            const uint64_t vram_hits = d_main + d_peer;
            const uint64_t lookups = d_host + vram_hits;

            std::cout << "DONE " << emitted << ' ' << req_prompt.size() << ' '
                      << std::fixed << std::setprecision(2) << prompt_ms << ' ' << decode_ms << ' '
                      << finish << ' ' << d_acc << ' ' << d_prop << ' ' << reused << ' '
                      << vram_hits << ' ' << lookups << ' ' << d_host << " 0 0.0 "
                      << to_eval.size() << ' ' << d_peer << '\n'
                      << std::flush;

            const double pf_tps = prompt_ms > 0.0 ? (1000.0 * double(to_eval.size()) / prompt_ms) : 0.0;
            const double dec_tps = decode_ms > 0.0 ? (1000.0 * double(emitted) / decode_ms) : 0.0;
            const double acc_pct = d_prop > 0 ? (100.0 * double(d_acc) / double(d_prop)) : 0.0;
            const double vram_pct = lookups > 0 ? (100.0 * double(vram_hits) / double(lookups)) : 0.0;
            char summary[384];
            std::snprintf(summary, sizeof summary,
                          "[hy4-serve] prompt: %zu tok (reused %zu, read %zu) in %.1f ms (%.1f tok/s) | "
                          "decode: %lld tok in %.1f ms (%.1f tok/s%s, temp=%.2g, DFly2 %.1f%% [%llu/%llu], VRAM hit %.1f%%) [%s]\n",
                          req_prompt.size(), reused, to_eval.size(), prompt_ms, pf_tps,
                          (long long)emitted, decode_ms, dec_tps,
                          model.spec_ready() ? " spec" : "",
                          double(sp.temperature),
                          acc_pct, (unsigned long long)d_acc, (unsigned long long)d_prop,
                          vram_pct, finish.c_str());
            std::cerr << summary << std::flush;
        } catch (const std::exception& e) {
            in_req.store(false, std::memory_order_release);
            model.reset_session();
            std::cerr << "[hy4-serve] error: " << e.what() << '\n' << std::flush;
            std::cout << "ERR " << e.what() << '\n' << std::flush;
        }
    }

    if (reader.joinable()) reader.join();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        if (argc == 2 && std::string(argv[1]) == "--self-test-hip") {
#ifdef STRATA_HY4_HIP
#if defined(STRATA_HY4_EXL3)
            // The dense kernels, then the EXL3 expert cache's kernels on synthetic experts, then the
            // GPU-resident forward's own kernels against scalar references.
            if (!hy4::hip_self_test(0)) return 1;
            if (!exl3_expert_self_test(0)) return 1;
            if (!hy4g::self_test(0)) return 1;
            if (!hy4p::self_test(0)) return 1;
            self_test();
            return 0;
#else
            return hy4::hip_self_test(0) ? (self_test(), 0) : 1;
#endif
#else
            std::cerr << "Hy4 Flash: this build has no HIP support\n";
            return 2;
#endif
        }
        if (argc < 2 || std::string(argv[1]) == "--help") {
            std::cout << "Usage: strata-hy4 MODEL.gguf [--check | --tokens 'ID ID ...'|'-' [--generate N] "
                         "[--threads N] [--gpu N] [--prefill-batch N] [--dump-logits FILE]]\n"
                         "Pass --tokens - to read token IDs from stdin.\n"
#ifdef STRATA_HY4_EXL3
                         "MODEL may instead be the hy_v4_flash EXL3 checkpoint DIRECTORY (opt-in): the same\n"
                         "              arithmetic over the pack, dense projections decoded on the GPU with --gpu,\n"
                         "              routed experts on the CPU tier, or the hottest ones (by --expert-profile) on the\n"
                         "              GPUs with --expert-cache N and --peer P --peer-cache M; the rest stay on the CPU\n"
                         "              tier. --exl3-cpu accepts the slow scalar CPU\n"
                         "              reference without a GPU; --expert-ram-mib N keeps a banded copy of hot experts\n"
                         "              in host RAM (0, the default, reads the files as stored); --verify-exl3 checks\n"
                         "              the pack through the kernels that serve it. --expert-arena (on by default on\n"
                         "              EXL3 GPU runs; pass --no-expert-arena to stay file-backed) stages every\n"
                         "              routed expert in owned RAM (about 52 GiB; refused without the headroom);\n"
                         "              --expert-adapt (on by default with --expert-arena and GPU caches; pass\n"
                         "              --no-expert-adapt for static placement) lets the GPU expert caches fill and\n"
                         "              replace from it at run time (--adapt-log FILE journals each);\n"
                         "              --expert-arena-keep-pages keeps the staged tensors' file pages cached as well.\n"
                         "GPU-resident forward (an EXL3 checkpoint with --gpu, the default; HY4_GPU_RESIDENT=0 keeps the\n"
                         "              older per-product round trips): every layer, the attention and the head run in\n"
                         "              VRAM.  --vram-reserve-mib N is the free VRAM the main GPU keeps (default 512),\n"
                         "              --peer-reserve-mib N the peer's (default 1792); --expert-cache auto and\n"
                         "              --peer-cache auto take every expert per MoE layer that fits above them.\n"
                         "              --kv q8_0 stores rotated INT8 latents with FP16 RoPE (default: --kv fp16).\n"
#endif
                         "Expert tiers: --warm-experts, --record-routes FILE, --expert-profile FILE,\n"
                         "              --expert-cache N, --peer N --peer-cache N (slots per MoE layer).\n"
                         "              --fast-prefill uses Strata Q8_1 grouped GPU experts for prompt tiles;\n"
                         "              --fast-experts also uses them for decode.\n"
                         "GPU decode fusion (opt-in, needs --gpu): --bundle-attn (Q/KV/gate in one round trip),\n"
                         "              --bundle-moe (latent+router in one round trip; router moves to the GPU),\n"
                         "              --fused-ffn (gate|up, device SwiGLU+Q8_0 quantizer, down, one round trip).\n"
                         "Diagnostics: --profile-buckets prints non-overlapping wall buckets per phase,\n"
                         "              --self-test-hip checks the decode kernels on GPU 0.\n"
                         "Speculative decoding (opt-in): --draft PATH runs the DFly2 drafter from the official\n"
                         "              BF16 sidecar file (model-00148-of-00148.safetensors) or from the EXL3\n"
                         "              checkpoint directory, with --spec-block N (2..8); anchor-inclusive rounds,\n"
                         "              the emitted tokens are plain greedy decode's with a static expert placement;\n"
                         "              needs the exact expert arithmetic (no --fast-experts/--fast-prefill).\n"
                         "              With --expert-adapt a verify window sees one placement and only its\n"
                         "              committed rows are fed to the runtime placement.\n";
            return argc < 2 ? 2 : 0;
        }
        constexpr int MaxPrefillBatch = 2048;
        bool check = false, serve_mode = false;
        int threads = std::min(omp_get_max_threads(), 16), generate = 1, width = MaxPrefillBatch;
        int max_context = 32768;
        std::unordered_set<int> extra_eos;
        Placement placement;
        std::string dump;
        std::vector<int> prompt;
        std::string model_arg = argv[1];
        int first_opt = 2;
        if (model_arg == "--serve") {
            require(argc >= 3, "Hy4 Flash: --serve requires a model path");
            serve_mode = true;
            model_arg = argv[2];
            first_opt = 3;
        }
        for (int i = first_opt; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--serve") { serve_mode = true; continue; }
            if (arg == "--check") { check = true; continue; }
            if (arg == "--warm-experts") { placement.warm_all = true; continue; }
            if (arg == "--require-warm-experts") { placement.warm_all = placement.require_warm = true; continue; }
            if (arg == "--verify-experts") { placement.verify_experts = true; continue; }
            if (arg == "--fast-experts") { placement.fast_experts = true; continue; }
            if (arg == "--fast-prefill") { placement.fast_prefill = true; continue; }
            if (arg == "--split-host") { placement.split_host = true; continue; }
            if (arg == "--bundle-attn") { placement.bundle_attn = true; continue; }
            if (arg == "--bundle-moe") { placement.bundle_moe = true; continue; }
            if (arg == "--fused-ffn") { placement.fused_ffn = true; continue; }
            if (arg == "--profile-buckets") { placement.bucket_report = true; continue; }
#ifdef STRATA_HY4_EXL3
            if (arg == "--exl3-cpu") { placement.exl3_cpu = true; continue; }
            if (arg == "--verify-exl3") { placement.verify_exl3 = true; continue; }
            if (arg == "--expert-arena") { placement.expert_arena = true; placement.expert_arena_mode = 1; continue; }
            if (arg == "--no-expert-arena") { placement.expert_arena = false; placement.expert_arena_mode = 0; continue; }
            if (arg == "--expert-arena-keep-pages") { placement.arena_keep_pages = true; continue; }
            if (arg == "--no-band8") { placement.no_band8 = true; continue; }
            if (arg == "--expert-adapt") { placement.expert_adapt = true; placement.expert_adapt_mode = 1; continue; }
            if (arg == "--no-expert-adapt") { placement.expert_adapt = false; placement.expert_adapt_mode = 0; continue; }
#else
            if (arg == "--exl3-cpu" || arg == "--verify-exl3" || arg == "--expert-ram-mib" || arg == "--expert-arena" ||
                arg == "--no-expert-arena" || arg == "--expert-arena-keep-pages" || arg == "--no-band8" ||
                arg == "--expert-adapt" || arg == "--no-expert-adapt" || arg == "--adapt-log")
                throw std::runtime_error("Hy4 Flash: " + arg + " needs a build with EXL3 checkpoint support "
                                         "(STRATA_HY4_EXL3)");
#endif
            require(i + 1 < argc, "missing value for " + arg);
            if (arg == "--threads") threads = number(argv[++i]);
            else if (arg == "--generate") generate = number(argv[++i]);
            else if (arg == "--prefill-batch") width = number(argv[++i]);
            else if (arg == "--draft") placement.draft = argv[++i];
            else if (arg == "--spec-block")
                placement.spec_block = std::strcmp(argv[++i], "auto") == 0 ? -1 : number(argv[i]);
            else if (arg == "--spec-threads") placement.spec_threads = number(argv[++i]);
            else if (arg == "--gpu" || arg == "--peer") {
                int& id = arg == "--gpu" ? placement.gpu : placement.peer;
                id = number(argv[++i]);
                require(id >= 0, "invalid GPU ordinal");
            }
            else if (arg == "--expert-cache")
                placement.main_slots = std::strcmp(argv[++i], "auto") == 0 ? -1 : number(argv[i]);
            else if (arg == "--peer-cache")
                placement.peer_slots = std::strcmp(argv[++i], "auto") == 0 ? -1 : number(argv[i]);
            else if (arg == "--enable-p2p")
                placement.peer_p2p_mode = 1;
            else if (arg == "--peer-p2p") {
                require(i + 1 < argc, "--peer-p2p needs off, auto, or on");
                const std::string pm = argv[++i];
                if (pm == "off" || pm == "0" || pm == "false") placement.peer_p2p_mode = 0;
                else if (pm == "auto") placement.peer_p2p_mode = 1;
                else if (pm == "on" || pm == "1" || pm == "true") placement.peer_p2p_mode = 2;
                else throw std::runtime_error("Hy4 Flash: --peer-p2p needs off, auto, or on");
            }
#ifdef STRATA_HY4_EXL3
            else if (arg == "--vram-reserve-mib") placement.vram_reserve_mib = number(argv[++i]);
            else if (arg == "--peer-reserve-mib") placement.peer_reserve_mib = number(argv[++i]);
            else if (arg == "--kv") {
                require(i + 1 < argc, "--kv needs fp16 or q8_0");
                const std::string mode = argv[++i];
                require(mode == "fp16" || mode == "q8_0", "--kv needs fp16 or q8_0");
                placement.kv_q8 = mode == "q8_0";
            }
#endif
            else if (arg == "--expert-profile") placement.profile = argv[++i];
            else if (arg == "--record-routes") placement.record = argv[++i];
#ifdef STRATA_HY4_EXL3
            else if (arg == "--expert-ram-mib") placement.expert_ram_mib = number(argv[++i]);
            else if (arg == "--adapt-log") placement.adapt_log = argv[++i];
#endif
            else if (arg == "--dump-logits") dump = argv[++i];
            else if (arg == "--max-context") {
                max_context = number(argv[++i]);
                require(max_context >= 256 && max_context <= 1048576, "--max-context must be 256..1048576");
            }
            else if (arg == "--eos-ids") {
                std::stringstream es(argv[++i]);
                std::string item;
                while (std::getline(es, item, ',')) {
                    if (!item.empty()) extra_eos.insert(number(item));
                }
            }
            else if (arg == "--tokens") {
                const std::string arg_value = argv[++i];
                std::istringstream inline_ids(arg_value);
                std::istream& in = arg_value == "-" ? std::cin : inline_ids;
                for (std::string s; in >> s;) {
                    require(prompt.size() < 1048576, "context length exceeded");
                    prompt.push_back(number(s));
                }
            } else throw std::runtime_error("Hy4 Flash: unknown option " + arg);
        }
        require(threads > 0 && threads <= 256 && generate > 0, "invalid thread count or generation length");
        require(width > 0 && width <= MaxPrefillBatch, "--prefill-batch must be 1..2048");
        // -1 is `auto`: the most experts per MoE layer that fit above the VRAM reserves.
        require(placement.main_slots >= -1 && placement.main_slots <= E && placement.peer_slots >= -1 &&
                    placement.peer_slots <= E &&
                    (placement.main_slots < 0 || placement.peer_slots < 0 || placement.peer_slots <= E-placement.main_slots),
                "invalid expert cache counts");
        require(!placement.main_slots || placement.gpu >= 0, "--expert-cache requires --gpu");
        require(placement.peer_slots >= 0 || placement.peer >= 0, "--peer-cache auto needs --peer");
        require((placement.peer_slots != 0) == (placement.peer >= 0), "--peer and --peer-cache must be used together");
#ifdef STRATA_HY4_EXL3
        require(placement.vram_reserve_mib >= 0 && placement.peer_reserve_mib >= 0, "the VRAM reserves must be >= 0 MiB");
        if (const char* resident = getenv("HY4_GPU_RESIDENT"); resident && *resident && std::strcmp(resident, "0") == 0)
            placement.gpu_resident = false;
        // --verify-exl3 checks the pack through the older path's kernels (HipExl3::gemv, the per-head
        // BF16 GEMV); the GPU-resident forward has its own kernel checks in --self-test-hip.
        if (placement.verify_exl3) placement.gpu_resident = false;
        if (placement.expert_arena_mode < 0) {
            const char* env_ar = std::getenv("HY4_EXPERT_ARAPT_ARENA");
            (void)env_ar;
            const char* env_arena = std::getenv("HY4_EXPERT_ARENA");
            const bool allow_arena = !(env_arena && *env_arena && std::strcmp(env_arena, "0") == 0);
            if (allow_arena && hy4x::is_checkpoint(model_arg) && !check && !placement.verify_exl3 &&
                placement.gpu >= 0 && placement.expert_ram_mib == 0) {
                placement.expert_arena = true;
            }
        }
        if (placement.expert_adapt_mode < 0) {
            const char* env_ad = std::getenv("HY4_EXPERT_ADAPT");
            const bool allow_auto = !(env_ad && *env_ad && std::strcmp(env_ad, "0") == 0);
            if (allow_auto && hy4x::is_checkpoint(model_arg) && !check && !placement.verify_exl3 &&
                placement.expert_arena && (placement.main_slots != 0 || placement.peer_slots != 0)) {
                placement.expert_adapt = true;
            }
        }
#else
        require(placement.main_slots >= 0 && placement.peer_slots >= 0,
                "--expert-cache auto needs a build with EXL3 checkpoint support (STRATA_HY4_EXL3)");
#endif
        require(!(placement.main_slots || placement.peer_slots) || !placement.profile.empty() || placement.expert_adapt,
                "GPU expert caches require --expert-profile (collect one with --record-routes) or --expert-adapt");
        require(!(placement.fast_experts || placement.fast_prefill) ||
                ((placement.main_slots || placement.peer_slots) && !placement.verify_experts),
                "fast expert modes need GPU-cached experts and cannot be combined with --verify-experts");
        require(!placement.fast_prefill || width > 1, "--fast-prefill requires --prefill-batch > 1");
        require(!(placement.bundle_attn || placement.bundle_moe || placement.fused_ffn) || placement.gpu >= 0,
                "GPU fusion flags require --gpu");
        require(placement.spec_block == -1 || (placement.spec_block >= 2 && placement.spec_block <= 8),
                "--spec-block must be 2..8 or 'auto' (the verify window is one eval_batch tile)");
        require(placement.spec_threads >= 0, "--spec-threads must be >= 0");
        require(placement.draft.empty() || (!placement.fast_experts && !placement.fast_prefill),
                "--draft verifies with the exact target decode arithmetic; --fast-experts and "
                "--fast-prefill use the grouped Q8_1 experts instead");
        require(check || serve_mode || !prompt.empty()
#ifdef STRATA_HY4_EXL3
                    || placement.verify_exl3
#endif
                , "pass --check, --serve or a nonempty --tokens prompt");
        require(prompt.size() + size_t(generate) <= 1048576, "context length exceeded");
        for (int id : prompt) require(id >= 0 && id < Vocab, "invalid token ID");
        const size_t want_ctx = serve_mode ? size_t(max_context) : (prompt.size() + size_t(generate) + 64);
        placement.sparse_cap = int(std::max<size_t>(16384, (want_ctx + 255) & ~size_t(255)));
#ifdef STRATA_HY4_EXL3
        // A directory selects the EXL3 checkpoint path; a file stays the GGUF.
        const bool checkpoint = hy4x::is_checkpoint(model_arg);
        require(!placement.kv_q8 || (checkpoint && placement.gpu >= 0 && placement.gpu_resident && !check),
                "--kv q8_0 requires a GPU-resident Hy4 EXL3 run");
        if (!checkpoint) {
            // `auto` sizes the caches from the free VRAM after the EXL3 checkpoint's upload.
            require(placement.main_slots >= 0 && placement.peer_slots >= 0,
                    "--expert-cache auto is for the EXL3 checkpoint; a GGUF shard takes explicit counts");
            require(placement.expert_adapt_mode != 1, "--expert-adapt is for the EXL3 checkpoint directory");
        }
        if (checkpoint && !check) {
            // --draft takes the official BF16 sidecar file or this checkpoint directory itself
            // (Drafter::load_auto); the rounds run the same target arithmetic as serial decode.
            require(!placement.fast_experts && !placement.fast_prefill && !placement.split_host &&
                        !placement.bundle_attn && !placement.bundle_moe && !placement.fused_ffn,
                    "--fast-experts/--fast-prefill, --split-host and the Q8_0 fusion flags are GGUF-path options");
            // The expert caches: --expert-profile with --expert-cache and --peer/--peer-cache.  Each
            // cached expert runs its FFN chain on its device, the tier serves the rest from the files.
            require(placement.peer < 0 || placement.gpu >= 0, "--peer on the EXL3 checkpoint needs --gpu");
            require(!(placement.peer_slots > 0) || placement.peer >= 0, "--peer-cache needs --peer");
            require(!placement.verify_experts || placement.main_slots || placement.peer_slots,
                    "--verify-experts on the EXL3 checkpoint needs a GPU expert cache");
            require(placement.expert_ram_mib >= 0, "--expert-ram-mib must be >= 0");
            // The arena is the host copy of every expert; the tier's repack cache would be a second.
            require(!placement.expert_arena || placement.expert_ram_mib == 0,
                    "--expert-arena holds every expert in RAM: --expert-ram-mib would add a second host copy (drop it)");
            require(!placement.expert_adapt || placement.main_slots || placement.peer_slots,
                    "--expert-adapt needs GPU expert cache slots: --expert-cache N and/or --peer P --peer-cache M");
            require(!placement.expert_adapt || placement.expert_arena,
                    "--expert-adapt fills the caches from the arena: pass --expert-arena");
            // --draft and --expert-adapt combine: a verify window sees one placement, and only its
            // committed rows are fed to the runtime placement (hy4_adapt.hpp).  What that does not
            // give is the placement adaptive serial decode would pass through - see
            // docs/HY4_FLASH_EXL3.md.
#ifndef STRATA_HY4_HIP
            require(placement.gpu < 0, "--gpu needs a HIP build");
#endif
            require(placement.gpu >= 0 || placement.exl3_cpu,
                    "without --gpu the EXL3 checkpoint runs the scalar CPU reference, which decodes every dense "
                    "matrix per product (minutes a token); pass --exl3-cpu to accept that");
        }
#else
        // A build without the EXL3 loader says so for a directory instead of failing as a GGUF read.
        const bool checkpoint = false;
        {
            if (hy4_platform::is_directory(model_arg.c_str()))
                require(false, "this build was configured without EXL3 checkpoint support "
                               "(STRATA_HY4_EXL3); a model directory cannot be opened");
        }
#endif
        omp_set_num_threads(threads);
        std::unique_ptr<Model> model;
        if (checkpoint) model = std::make_unique<Model>(model_arg, Exl3Checkpoint{}, check ? Placement{} : placement);
        else model = std::make_unique<Model>(model_arg, check ? Placement{} : placement);
        if (check) {
            if (checkpoint) std::cout << model->summary() << '\n';
            else std::cout << "Hy4 Flash: validated 42 text layers and four Engram modules\n";
            return 0;
        }
#ifdef STRATA_HY4_EXL3
        if (placement.verify_exl3) { model->verify_exl3(); return 0; }
        model->dump_logits_to_file(!dump.empty());
#endif
        if (!placement.draft.empty()) {
            std::string err;
            require(model->load_drafter(placement.draft, placement.spec_block, placement.spec_threads, err),
                    "Hy4 DFly2: " + err);
        }
        if (placement.bucket_report || serve_mode) model->report_vram();
        if (serve_mode) {
            return run_serve_loop(*model, max_context, width, extra_eos);
        }
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        Vec logits = model->prefill(prompt,width);
        const auto prefill = Clock::now();
        model->begin_decode_timing();
        if (!dump.empty()) {
            std::ofstream out(dump, std::ios::binary);
            out.write(reinterpret_cast<const char*>(logits.data()), std::streamsize(logits.size()*sizeof(float)));
            require(bool(out), "could not write " + dump);
        }
        int n_eval = 0;
        int64_t emitted = 0;
        hy4v::Stop why = hy4v::Stop::none;
        if (model->spec_ready()) {
            // Anchor-inclusive rounds (hy4_verify.hpp): the target's first pick is emitted, not
            // evaluated; every later token comes out of a round, each one the target's own greedy
            // pick, so the emitted sequence is plain decode's.
            require(std::all_of(logits.begin(), logits.end(),
                                [](float v) { return std::isfinite(v); }),
                    "non-finite logits");
            hy4v::Pending cur{int(std::max_element(logits.begin(), logits.end()) - logits.begin()), 1};
            std::cout << cur.token << '\n' << std::flush;
            emitted = 1;
            // A round that does not stop emits at least one token (hy4v::advance checks it), so the
            // loop cannot outlive the budget; the bound only turns a bug into an error.
            for (int64_t round = 0; round <= int64_t(generate) + 64; ++round) {
                hy4v::Pending next{-1, 0};
                bool stop = false;
                for (int id : model->spec_round(cur, generate, stop, next, why)) {
                    require(id >= 0 && id < Vocab, "invalid emitted token");
                    std::cout << id << '\n' << std::flush;
                    ++emitted;
                }
                if (stop) break;
                cur = next;
                require(round < int64_t(generate) + 64, "speculative decoding did not finish within its budget");
            }
            require(emitted <= int64_t(generate), "speculative decoding emitted more than the budget");
        } else {
            for (int i = 0; i < generate; ++i) {
                require(std::all_of(logits.begin(), logits.end(),
                                    [](float v) { return std::isfinite(v); }),
                        "non-finite logits");
                const int next = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
                std::cout << next << '\n' << std::flush;
                ++emitted;
                if (next == model->eos_id || i + 1 == generate) break;
                logits = model->eval(next, true);
                ++n_eval;
            }
        }
        const auto end = Clock::now();
        std::cerr << "Hy4 Flash: prompt " << prompt.size() << " tokens in "
                  << std::chrono::duration<double>(prefill-start).count() << " s; decode "
                  << (model->spec_ready() ? std::to_string(emitted) + " tokens ("
                                              + std::to_string(model->spec_metrics().rounds) + " rounds)"
                                        : std::to_string(n_eval) + " steps")
                  << " in " << std::chrono::duration<double>(end-prefill).count() << " s\n";
#ifdef STRATA_HY4_EXL3
        if (checkpoint) {
#if defined(STRATA_HY4_EXL3) && defined(STRATA_HY4_HIP)
            // The runtime placement lands its last fills and closes --adapt-log; then the readback.
            model->settle_placement();
            if (placement.verify_experts) model->final_slot_check();
#endif
            std::cerr << model->exl3_report();
        }
#endif
        if (model->spec_ready()) {
            const auto& m = model->spec_metrics();
            char line[256];
            std::snprintf(line, sizeof line,
                          "Hy4 spec: %llu rounds, %llu proposals, %llu accepted (%.1f%%, %llu perfect "
                          "rounds), %llu bonus tokens; drafter %.1f ms/round, verify %.1f; ended by %s",
                          (unsigned long long)m.rounds, (unsigned long long)m.proposals,
                          (unsigned long long)m.accepted,
                          m.proposals ? 100.0*double(m.accepted)/double(m.proposals) : 0.0,
                          (unsigned long long)m.perfect, (unsigned long long)m.bonus,
                          m.rounds ? m.draft_ms/double(m.rounds) : 0.0,
                          m.rounds ? m.verify_ms/double(m.rounds) : 0.0,
                          why == hy4v::Stop::eos ? "eos" : why == hy4v::Stop::budget ? "the output budget" : "eos or the output budget");
            std::cerr << line << '\n';
        }
        if (placement.bucket_report)
            report_buckets(prompt.size(), model->spec_ready() ? int(emitted) : n_eval, model->gpu_dfly_active());
        model->report();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
