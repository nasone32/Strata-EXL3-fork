#pragma once

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdint>
#include <cstring>

#if defined(SYCL_LANGUAGE_VERSION) || defined(__HIPCC__)
#define STRATA_BF16_HD 
#else
#define STRATA_BF16_HD
#endif

namespace strata::kernels {

STRATA_BF16_HD inline uint16_t bf16_from_f32(float f) {
    uint32_t i;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&i, &f, 4);
#else
    std::memcpy(&i, &f, 4);
#endif
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t) (i >> 16);
}

STRATA_BF16_HD inline float f32_from_bf16(uint16_t h) {
    const uint32_t i = (uint32_t) h << 16;
    float f;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&f, &i, 4);
#else
    std::memcpy(&f, &i, 4);
#endif
    return f;
}

}
