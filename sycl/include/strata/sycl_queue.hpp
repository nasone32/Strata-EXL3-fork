#pragma once
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdlib>

namespace strata {
inline sycl::queue* q_of(const void* stream) {
    return stream ? (sycl::queue*) stream : &dpct::get_in_order_queue();
}
}

namespace strata {
inline void big_fill_zero(sycl::queue& q, void* p, size_t bytes, size_t chunk = (size_t)256 << 20) {
    static const bool plain = [] { const char* v = std::getenv("STRATA_CHUNKED_FILL"); return v && v[0] == '0'; }();
    if (plain) { q.memset(p, 0, bytes); q.wait(); return; }
    uint8_t* b = (uint8_t*)p;
    size_t off = 0;
    while (off < bytes) {
        size_t n = bytes - off < chunk ? bytes - off : chunk;
        if (n >= (1u << 20) && ((uintptr_t)(b + off) & 7) == 0) {
            size_t w = n / 8;
            uint64_t* d = (uint64_t*)(b + off);
            q.parallel_for(sycl::range<1>(w), [=](sycl::id<1> i) { d[i] = 0; });
            if (n & 7) q.memset(b + off + w * 8, 0, n & 7);
        } else {
            q.memset(b + off, 0, n);
        }
        q.wait();
        off += n;
    }
}
}

#if defined(__has_include)
#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define STRATA_HAVE_ZE 1
#endif
#endif
#include <cstdlib>
#include <mutex>
#include <unordered_set>
namespace strata {
namespace detail {
inline std::unordered_set<void*>& uncached_set() { static std::unordered_set<void*> s; return s; }
inline std::mutex& uncached_mu() { static std::mutex m; return m; }
}
inline void* host_malloc_polled(size_t bytes, sycl::queue& q) {
#ifdef STRATA_HAVE_ZE
    static const bool on = [] { const char* v = std::getenv("STRATA_HOST_UNCACHED"); return !(v && v[0] == '0'); }();
    if (on && q.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        ze_host_mem_alloc_desc_t d{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED};
        void* p = nullptr;
        if (zeMemAllocHost(ctx, &d, bytes, 64, &p) == ZE_RESULT_SUCCESS && p != nullptr) {
            std::lock_guard<std::mutex> lk(detail::uncached_mu());
            detail::uncached_set().insert(p);
            return p;
        }
    }
#endif
    return sycl::malloc_host(bytes, q);
}
inline void host_free_polled(void* p, sycl::queue& q) {
    if (p == nullptr) return;
#ifdef STRATA_HAVE_ZE
    {
        std::lock_guard<std::mutex> lk(detail::uncached_mu());
        if (detail::uncached_set().erase(p)) {
            zeMemFree(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context()), p);
            return;
        }
    }
#endif
    sycl::free(p, q);
}
}

#include <filesystem>
#include <fstream>
#include <string>
namespace strata {
inline const std::string& intel_gpu_driver() {
    static const std::string drv = [] {
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator("/sys/class/drm", ec)) {
            const std::string n = e.path().filename().string();
            if (n.rfind("card", 0) != 0 || n.find('-') != std::string::npos) continue;
            std::ifstream vf(e.path() / "device" / "vendor");
            std::string vendor;
            if (!(vf >> vendor) || vendor != "0x8086") continue;
            const auto d = std::filesystem::read_symlink(e.path() / "device" / "driver", ec);
            if (!ec) return d.filename().string();
        }
        return std::string();
    }();
    return drv;
}
}

namespace strata {
enum class IntelGpuGen { Unknown, Alchemist, Battlemage };
inline IntelGpuGen intel_gpu_gen(const sycl::device& d) {
    if (!d.is_gpu()) return IntelGpuGen::Unknown;
    try {
        {
            namespace exp = sycl::ext::oneapi::experimental;
            const auto a = d.get_info<exp::info::device::architecture>();
            if (a == exp::architecture::intel_gpu_bmg_g21 || a == exp::architecture::intel_gpu_bmg_g31)
                return IntelGpuGen::Battlemage;
            if (a == exp::architecture::intel_gpu_acm_g10 || a == exp::architecture::intel_gpu_acm_g11 ||
                a == exp::architecture::intel_gpu_acm_g12)
                return IntelGpuGen::Alchemist;
        }
    } catch (...) {
    }
    std::string n;
    try { n = d.get_info<sycl::info::device::name>(); } catch (...) { return IntelGpuGen::Unknown; }
    if (n.find("Intel") == std::string::npos) return IntelGpuGen::Unknown;
    if (const size_t b = n.find("[0x"); b != std::string::npos) {
        const unsigned long id = std::strtoul(n.c_str() + b + 1, nullptr, 16);
        if (id >= 0xE200 && id <= 0xE2FF) return IntelGpuGen::Battlemage;
        if ((id >= 0x5690 && id <= 0x56BF) || id == 0x56C0 || id == 0x56C1) return IntelGpuGen::Alchemist;
    }
    if (n.find("Battlemage") != std::string::npos) return IntelGpuGen::Battlemage;
    if (n.find("Alchemist") != std::string::npos) return IntelGpuGen::Alchemist;
    for (size_t i = 0; i + 2 < n.size(); ++i) {
        if ((i > 0 && n[i - 1] != ' ') || (n[i] != 'A' && n[i] != 'B')) continue;
        size_t j = i + 1;
        while (j < n.size() && n[j] >= '0' && n[j] <= '9') ++j;
        if (j - i - 1 < 2 || j - i - 1 > 3 || (j < n.size() && n[j] != ' ' && n[j] != '(')) continue;
        return n[i] == 'B' ? IntelGpuGen::Battlemage : IntelGpuGen::Alchemist;
    }
    return IntelGpuGen::Unknown;
}
}

#include <cstdint>
namespace strata {
inline uint64_t arena_alias_check(sycl::queue& q, void* base, size_t bytes, size_t* first_bad = nullptr) {
    constexpr size_t kBlock = 64 << 10;
    const size_t n = bytes / kBlock;
    if (n == 0) return 0;
    uint8_t* b = (uint8_t*) base;
    uint64_t* res = sycl::malloc_device<uint64_t>(2, q);
    uint64_t init[2] = {0, ~0ull};
    q.memcpy(res, init, sizeof init).wait();
    const size_t chunk = (size_t) 1 << 20;
    for (size_t c0 = 0; c0 < n; c0 += chunk) {
        const size_t cn = n - c0 < chunk ? n - c0 : chunk;
        q.parallel_for(sycl::range<1>(cn), [=](sycl::id<1> i) {
            const size_t blk = c0 + i[0];
            *(volatile uint64_t*) (b + blk * kBlock) = (blk + 1) * 0x9E3779B97F4A7C15ull;
        });
        q.wait();
    }
    for (size_t c0 = 0; c0 < n; c0 += chunk) {
        const size_t cn = n - c0 < chunk ? n - c0 : chunk;
        q.parallel_for(sycl::range<1>(cn), [=](sycl::id<1> i) {
            const size_t blk = c0 + i[0];
            if (*(volatile uint64_t*) (b + blk * kBlock) != (blk + 1) * 0x9E3779B97F4A7C15ull) {
                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device> bad(res[0]);
                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device> lo(res[1]);
                bad.fetch_add(1);
                lo.fetch_min((uint64_t) blk * kBlock);
            }
        });
        q.wait();
    }
    uint64_t out[2] = {0, 0};
    q.memcpy(out, res, sizeof out).wait();
    sycl::free(res, q);
    if (first_bad) *first_bad = (size_t) out[1];
    return out[0];
}
}

namespace strata {
inline bool arena_alias_guard_enabled() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ARENA_ALIAS_CHECK"); return v == nullptr || v[0] != '0'; }();
    return on;
}
}

#include <vector>
#include <map>
#include <mutex>
namespace strata {
inline std::map<const void*, size_t>& device_alloc_map() {
    static std::map<const void*, size_t> m;
    return m;
}
inline std::mutex& device_alloc_mutex() {
    static std::mutex m;
    return m;
}
inline void device_alloc_register(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    std::lock_guard<std::mutex> lk(device_alloc_mutex());
    device_alloc_map()[p] = bytes;
}
inline void device_alloc_unregister(const void* p) {
    if (p == nullptr) return;
    std::lock_guard<std::mutex> lk(device_alloc_mutex());
    device_alloc_map().erase(p);
}
inline size_t device_offset_end(const void* p, size_t bytes) {
    if (p == nullptr) return 0;
    std::lock_guard<std::mutex> lk(device_alloc_mutex());
    auto& m = device_alloc_map();
    auto it = m.upper_bound(p);
    if (it == m.begin()) return 0;
    --it;
    const uint8_t* base = (const uint8_t*) it->first;
    const uint8_t* end = (const uint8_t*) p + bytes;
    if (end > base + it->second) return 0;
    return (size_t) (end - base);
}
inline void* malloc_device_guarded(size_t bytes, sycl::queue& q, const char* what = "device buffer") {
    void* p = sycl::malloc_device(bytes, q);
    if (p == nullptr || bytes < ((size_t) 32 << 20) || !arena_alias_guard_enabled()) {
        device_alloc_register(p, bytes);
        return p;
    }
    std::vector<void*> spacers;
    bool clean = false;
    for (int attempt = 0; attempt < 8 && p != nullptr; ++attempt) {
        size_t first = 0;
        const uint64_t bad = arena_alias_check(q, p, bytes, &first);
        if (bad == 0) {
            clean = true;
            if (attempt > 0)
                std::fprintf(stderr, "strata: %s (%.2f GiB) is clean after %d move(s)\n", what, (double) bytes / 1073741824.0, attempt);
            break;
        }
        std::fprintf(stderr,
                     "strata: WARNING: %llu 64-KiB blocks of the %s (%.2f GiB) do not keep their own bytes (first at +%zu MiB): the GPU's "
                     "page table maps them onto other pages; allocating it again behind a %d MiB spacer\n",
                     (unsigned long long) bad, what, (double) bytes / 1073741824.0, first >> 20, 2 * (attempt + 1));
        sycl::free(p, q);
        spacers.push_back(sycl::malloc_device((size_t) (2 * (attempt + 1)) << 20, q));
        p = sycl::malloc_device(bytes, q);
    }
    for (void* sp : spacers) if (sp != nullptr) sycl::free(sp, q);
    if (p != nullptr && !clean)
        std::fprintf(stderr, "strata: WARNING: the %s still has aliased pages after 8 tries (STRATA_ARENA_ALIAS_CHECK=0 skips the check)\n", what);
    device_alloc_register(p, bytes);
    return p;
}
}
