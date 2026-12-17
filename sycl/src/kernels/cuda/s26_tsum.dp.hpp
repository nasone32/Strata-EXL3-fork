#pragma once

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

namespace strata::kernels::s26ts {

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
__device__ __forceinline__ float xmov16(float v) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u,
                                                       false, false));
}
template <int O>
__device__ __forceinline__ float xmov(float v) {
    if constexpr (O == 16) return xmov16(v);
    else return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 + O, 0xf, 0xf, false));
}
#else
template <int O>
__dpct_inline__ float xmov(float v) {
    return dpct::experimental::permute_sub_group_by_xor(
               0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
               v, O);
}
#endif

constexpr int pow2_ceil(int t) { return t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : t <= 8 ? 8 : t <= 16 ? 16 : 32; }
constexpr int log2c(int p) { return p <= 1 ? 0 : p == 2 ? 1 : p == 4 ? 2 : p == 8 ? 3 : p == 16 ? 4 : 5; }

template <int O> __dpct_inline__ float tplain(float x) {
    if constexpr (O >= 1) { x += xmov<O>(x); return tplain<O / 2>(x); }
    else return x;
}
template <int CNT, int O = 16> __dpct_inline__ float tsum(float *v, int lane) {
    if constexpr (CNT > 1) {
        constexpr int H = CNT / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float send = hi ? v[j] : v[j + H];
            const float keep = hi ? v[j + H] : v[j];
            v[j] = keep + xmov<O>(send);
        }
        return tsum<H, O / 2>(v, lane);
    } else {
        return tplain<O>(v[0]);
    }
}
template <int P> __dpct_inline__ int tsum_token(int lane) {
    constexpr int L = log2c(P);
    int k = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) k = (k << 1) | ((lane >> (4 - b)) & 1);
    return k;
}
template <int P> __dpct_inline__ int tsum_lane(int k) {
    constexpr int L = log2c(P);
    int lane = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) lane |= ((k >> (L - 1 - b)) & 1) << (4 - b);
    return lane;
}

}
