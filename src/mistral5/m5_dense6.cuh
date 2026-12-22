#pragma once

__device__ __forceinline__ int m5_decode_mul24_state(uint32_t state) {
    state &= 0xffffu;
#if defined(__GFX11__) || defined(__GFX12__)
    uint32_t p_hi, x;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(p_hi) : "v"(state), "s"(0x00DC0000u));
    asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(x) : "v"(state), "s"(0xD12Du), "v"(p_hi));
    const int b = (int)__builtin_amdgcn_sad_u8(x, 0u, 0u);
#else
    const uint32_t x = state * 0xDCD12Du;
    const int b = (int)((x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + ((x >> 24) & 255u));
#endif
    return (b - 509) >> 2;
}
__device__ __forceinline__ float m5_xor_f32_16(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    const int x = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
#else
    return __shfl_xor_sync(0xffffffffu, v, 16);
#endif
}
__device__ __forceinline__ uint32_t m5_load_nt_u32(const uint32_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

template<bool Native>
__device__ __forceinline__ int m5_dense6_weight(uint32_t state) {
#if defined(__GFX11__) || defined(__GFX12__)
    if constexpr (Native) {
        const uint32_t x = __umul24(state & 0xffffu, 0xDCD12Du);
        return int(__builtin_amdgcn_sad_u8(x, 0u, 0u - 509u)) >> 2;
    }
#endif
    return m5_decode_mul24_state(state);
}

template<int R, int Parts, bool Native>
__device__ __forceinline__ void m5_dense6_tile(
    const uint32_t* __restrict__ tr, const float* __restrict__ x,
    float* __restrict__ partial, int ki, int nj, int nt) {
    static_assert(R >= 1 && R <= 8 && (Parts == 4 || Parts == 8));

    constexpr int Depth = R == 1 || (Native && R == 3) ? 4 : R <= 4 ? 2 : 1;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int stride = nj * 48;
    const int start = wave * (ki / Parts);
    const int i = lane ? (48 * lane - 10) >> 5 : 47;
    const int j = lane ? i + 1 : 0;
    const bool odd = lane & 1;
    float acc[R] = {};

    for (int k = start; k < start + ki / Parts; k += Depth) {
        uint32_t a[Depth], b[Depth], c[Depth];
        float4 lo[Depth][R], hi[Depth][R];
#pragma unroll
        for (int u = 0; u < Depth; ++u) {
            const auto* tile = tr + (k + u) * stride + nt * 48;
            a[u] = m5_load_nt_u32(tile + i);
            b[u] = m5_load_nt_u32(tile + j);

            c[u] = m5_load_nt_u32(tile + j + !odd);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const auto* xp = reinterpret_cast<const float4*>(x + (r * ki + k + u) * 16);
                lo[u][r] = __ldg(xp + (lane >> 4) * 2);
                hi[u][r] = __ldg(xp + (lane >> 4) * 2 + 1);
            }
        }
#pragma unroll
        for (int u = 0; u < Depth; ++u) {

            const uint32_t p = __builtin_amdgcn_alignbit(a[u], b[u], odd ? 26 : 10);
            const uint32_t q = __builtin_amdgcn_alignbit(odd ? a[u] : b[u], odd ? b[u] : c[u], odd ? 8 : 24);
            const uint32_t t = __builtin_amdgcn_alignbit(b[u], c[u], odd ? 22 : 6);
            const float v[8] = {float(m5_dense6_weight<Native>(p >> 16)), float(m5_dense6_weight<Native>(p >> 10)),
                                float(m5_dense6_weight<Native>(p >> 4)), float(m5_dense6_weight<Native>(q >> 16)),
                                float(m5_dense6_weight<Native>(q >> 10)), float(m5_dense6_weight<Native>(q >> 4)),
                                float(m5_dense6_weight<Native>(t >> 16)), float(m5_dense6_weight<Native>(t >> 10))};
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float4 l = lo[u][r], h = hi[u][r];
                acc[r] = fmaf(l.x, v[0], acc[r]); acc[r] = fmaf(l.y, v[1], acc[r]);
                acc[r] = fmaf(l.z, v[2], acc[r]); acc[r] = fmaf(l.w, v[3], acc[r]);
                acc[r] = fmaf(h.x, v[4], acc[r]); acc[r] = fmaf(h.y, v[5], acc[r]);
                acc[r] = fmaf(h.z, v[6], acc[r]); acc[r] = fmaf(h.w, v[7], acc[r]);
            }
        }
    }
    __shared__ float sm[R][Parts][16];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float sum = acc[r] + m5_xor_f32_16(acc[r]);
        if (lane < 16) sm[r][wave][lane] = sum;
    }
    __syncthreads();
    if (threadIdx.x < R * 16) {
        const int row = threadIdx.x >> 4, col = threadIdx.x & 15;
        float sum = sm[row][0][col];
#pragma unroll
        for (int z = 1; z < Parts; ++z) sum += sm[row][z][col];
        partial[(row * nj + nt) * 16 + col] = sum;
    }
}

template<int R, int Parts, bool Native = false>
__global__ __launch_bounds__(Parts * 32) void k_m5_dense6(
    const uint32_t* __restrict__ tr, const float* __restrict__ x,
    float* __restrict__ partial, int ki, int nj) {
    m5_dense6_tile<R, Parts, Native>(tr, x, partial, ki, nj, (int)blockIdx.x);
}

template<int R, int Parts = 4, bool Native = false>
__global__ __launch_bounds__(Parts * 32) void k_m5_dense6_multi4(
    const uint32_t* __restrict__ tr0, const float* __restrict__ x0, float* __restrict__ p0, int nj0,
    const uint32_t* __restrict__ tr1, const float* __restrict__ x1, float* __restrict__ p1, int nj1,
    const uint32_t* __restrict__ tr2, const float* __restrict__ x2, float* __restrict__ p2, int nj2,
    const uint32_t* __restrict__ tr3, const float* __restrict__ x3, float* __restrict__ p3, int nj3,
    int ki) {
    const int bid = (int)blockIdx.x;
    if (bid < nj0) {
        m5_dense6_tile<R, Parts, Native>(tr0, x0, p0, ki, nj0, bid);
    } else if (bid < nj0 + nj1) {
        m5_dense6_tile<R, Parts, Native>(tr1, x1, p1, ki, nj1, bid - nj0);
    } else if (bid < nj0 + nj1 + nj2) {
        m5_dense6_tile<R, Parts, Native>(tr2, x2, p2, ki, nj2, bid - nj0 - nj1);
    } else {
        m5_dense6_tile<R, Parts, Native>(tr3, x3, p3, ki, nj3, bid - nj0 - nj1 - nj2);
    }
}

template<int R, int Parts = 4, bool Native = false>
__global__ __launch_bounds__(Parts * 32) void k_m5_dense6_multi3(
    const uint32_t* __restrict__ tr0, const float* __restrict__ x0, float* __restrict__ p0, int nj0,
    const uint32_t* __restrict__ tr1, const float* __restrict__ x1, float* __restrict__ p1, int nj1,
    const uint32_t* __restrict__ tr2, const float* __restrict__ x2, float* __restrict__ p2, int nj2,
    int ki) {
    const int bid = (int)blockIdx.x;
    if (bid < nj0) {
        m5_dense6_tile<R, Parts, Native>(tr0, x0, p0, ki, nj0, bid);
    } else if (bid < nj0 + nj1) {
        m5_dense6_tile<R, Parts, Native>(tr1, x1, p1, ki, nj1, bid - nj0);
    } else {
        m5_dense6_tile<R, Parts, Native>(tr2, x2, p2, ki, nj2, bid - nj0 - nj1);
    }
}
