#define DPCT_COMPAT_RT_VERSION 12080
#pragma once
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace strata::core {

inline int dma_batch_mode(int default_mode = 0) {
    static const int mode = [default_mode] {
        const char* e = std::getenv("STRATA_DMA_BATCH");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : default_mode;
    }();
    return mode;
}

namespace detail {

inline dpct::err0 host_alias(const void *p, const void **out) try {
    static std::mutex mu;
    static std::unordered_map<const void*, const void*> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        const auto it = cache.find(p);
        if (it != cache.end()) { *out = it->second; return 0; }
    }
    void* alias = nullptr;
    const dpct::err0 e =
        DPCT_CHECK_ERROR(alias = (void *)const_cast<void *>(p));
    if (e != 0) return e;
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(p, alias);
    *out = alias;
    return 0;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}

inline dpct::err0 copy_blobs(void *const *dst, const void *const *src,
                             const size_t *bytes, size_t n,
                             dpct::queue_ptr stream, int batch_mode) try {
    if (n == 0) return 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) &&                 \
    defined(DPCT_COMPAT_RT_VERSION) && DPCT_COMPAT_RT_VERSION >= 13000
    constexpr size_t cap = 128;
    if (batch_mode != 0 && n > 1 && n <= cap) {
        std::array<const void*, cap> srcs{};
        bool aliased = true;
        for (size_t i = 0; i < n; ++i)
            if (detail::host_alias(src[i], &srcs[i]) != cudaSuccess) { aliased = false; break; }
        if (aliased) {
            cudaMemcpyAttributes attr{};
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#if CUDART_VERSION >= 13040
            if (batch_mode == 2) attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
#endif
            size_t first = 0;
            std::array<void*, cap> dsts{};
            std::array<size_t, cap> sizes{};
            for (size_t i = 0; i < n; ++i) { dsts[i] = dst[i]; sizes[i] = bytes[i]; }
            const cudaError_t e = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), n, &attr, &first, 1, stream);
            if (e == cudaSuccess) return cudaSuccess;
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "strata: cudaMemcpyBatchAsync failed (%s); the uploads go one copy at a time\n",
                             cudaGetErrorString(e));
            }
            (void) cudaGetLastError();
        }
    }
#else
    (void) batch_mode;
#endif
    for (size_t i = 0; i < n; ++i) {
        const dpct::err0 e =
            DPCT_CHECK_ERROR(stream->memcpy(dst[i], src[i], bytes[i]));
        if (e != 0) return e;
    }
    return 0;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

inline dpct::err0 copy_expert_blobs(uint8_t *dst, const uint8_t *const *src,
                                    int n, size_t bytes, dpct::queue_ptr stream,
                                    int batch_mode) try {
    if (n <= 0) return 0;
    constexpr size_t cap = 128;
    if (batch_mode == 0 || (size_t) n > cap) {
        for (int i = 0; i < n; ++i) {
            const dpct::err0 e = DPCT_CHECK_ERROR(
                stream->memcpy(dst + (size_t)i * bytes, src[i], bytes));
            if (e != 0) return e;
        }
        return 0;
    }
    void* d[cap] = {};
    const void* s[cap] = {};
    size_t b[cap] = {};
    for (int i = 0; i < n; ++i) { d[i] = dst + (size_t) i * bytes; s[i] = src[i]; b[i] = bytes; }
    return copy_blobs(d, s, b, (size_t) n, stream, batch_mode);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}
