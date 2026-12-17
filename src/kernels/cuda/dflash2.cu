#include "strata/kernels/dflash2.hpp"

#include "strata/kernels/gfx_arch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int HD = kDf2Hd;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2 kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2 kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__global__ void conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                            const float* __restrict__ resid, float* __restrict__ out, int rows, int H, int group) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H, c = i % H;
    const int groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
    }
    out[i] = resid ? resid[i] + acc : acc;
}

__global__ void rope_inv_kernel(float theta, double* __restrict__ inv) {
    const int i = threadIdx.x;
    inv[i] = pow((double) theta, -(double) (2 * i) / (double) HD);
}

__global__ void rope_table_inv_kernel(const int32_t* __restrict__ pos, int rows, const double* __restrict__ inv_tab, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;
    if (r >= rows) return;
    const double inv = inv_tab[i];
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

__global__ void rope_table_inv_range_kernel(int32_t pos0, int rows, const double* __restrict__ inv_tab, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;
    if (r >= rows) return;
    const double inv = inv_tab[i];
    double ang = (double) (pos0 + r) * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

__global__ void norm_rope_qk_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ gq, const float* __restrict__ gk,
                                    const float* __restrict__ table, float* __restrict__ qo, float* __restrict__ ko, int q_heads, int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* in = isq ? q : k;
    const float* gamma = isq ? gq : gk;
    float* out = isq ? qo : ko;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = in[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gamma[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    out[((size_t) r * heads + h) * HD + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
}

template <typename RingT>
__device__ __forceinline__ void df2_ring_store(RingT* dst, size_t at, float v) {
    if constexpr (std::is_same_v<RingT, uint16_t>)
        dst[at] = __half_as_ushort(__float2half_rn(v));
    else
        dst[at] = v;
}

template <typename RingT>
__device__ __forceinline__ float4 df2_ring_load4(const RingT* src, size_t at) {
    if constexpr (std::is_same_v<RingT, uint16_t>) {
        const uint2 u = *reinterpret_cast<const uint2*>(src + at);
        return make_float4(__half2float(__ushort_as_half((uint16_t) u.x)),
                           __half2float(__ushort_as_half((uint16_t) (u.x >> 16))),
                           __half2float(__ushort_as_half((uint16_t) u.y)),
                           __half2float(__ushort_as_half((uint16_t) (u.y >> 16))));
    } else {
        return *reinterpret_cast<const float4*>(src + at);
    }
}

template <typename RingT>
__global__ void kv_ring_kernel(const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk, const int32_t* __restrict__ pos,
                               const float* __restrict__ table, RingT* __restrict__ kring, RingT* __restrict__ vring, int slots, int heads, float eps,
                               int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gk[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    df2_ring_store(kring, at, d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn);
    df2_ring_store(vring, at, vin[((size_t) r * heads + h) * HD + d]);
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

template <typename RingT>
__global__ void kv_ring_range_kernel(const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk, int32_t pos0,
                                     const float* __restrict__ table, RingT* __restrict__ kring, RingT* __restrict__ vring, int slots, int heads, float eps,
                                     int64_t* __restrict__ tag, int32_t epoch_val) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gk[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int32_t pr = pos0 + r;
    const int slot = (int) (pr % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    df2_ring_store(kring, at, d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn);
    df2_ring_store(vring, at, vin[((size_t) r * heads + h) * HD + d]);
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) epoch_val << 32) | (int64_t) pr;
}

constexpr int AS = 132;
constexpr int PS = 36;
template <typename RingT, bool SKIP_EMPTY = true>
__global__ void __launch_bounds__(128) attn_part_kernel(const float* __restrict__ q, const RingT* __restrict__ kring, const RingT* __restrict__ vring,
                                                        const float* __restrict__ kblk, const float* __restrict__ vblk,
                                                        const int32_t* __restrict__ anchor_pos, int ring_slots, int window, float* __restrict__ part,
                                                        const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr,
                                                        int q_heads, int kv_heads) {
    __shared__ __align__(16) float Qs[32 * AS];
    __shared__ __align__(16) float Ks[32 * AS];
    __shared__ __align__(16) float Ps[32 * PS];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];
    const int qgrp = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int total_qgroups = q_heads >> 2;
    const int gqa = q_heads / kv_heads;
    const int qgroups_per_kv = gqa >> 2;
    const int kvh = qgrp / qgroups_per_kv;
    const int h0 = qgrp * 4;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * total_qgroups + qgrp) * 32) * 130;
    if (k_begin >= nkeys) {
        if constexpr (!SKIP_EMPTY) {
            for (int i = tid; i < 32 * 130; i += 128) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
        }
        return;
    }
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * q_heads + h0 + g) * HD + d4 * 4);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *reinterpret_cast<float4*>(&Qs[a * AS + d4 * 4]) = v;
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;
    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    auto fetch = [&](int k0, float4 (&reg)[8], const RingT* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = df2_ring_load4(ring, ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            reg[u] = v;
        }
    };
    auto put = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            *reinterpret_cast<float4*>(&Ks[t * AS + d4 * 4]) = reg[u];
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();
        if (tid < 64) {
            const int qg = tid >> 3, kg = tid & 7;
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < HD; d += 4) {
                float4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS + d]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = qi >> 2;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS + qi] = p;
                psum += p;
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
            for (int t = 0; t < 32; ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * PS + qg_pv * 4]);
                const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8]);
                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8 + 4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o) = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}

__global__ void attn_merge_f32_kernel(const float* __restrict__ part, float* __restrict__ out, int q_heads,
                                      const int32_t* __restrict__ anchor_pos, int window) {
    const int a = blockIdx.x;
    const int total_qgroups = q_heads >> 2;
    const int qgrp = a >> 5, qi = a & 31, d = threadIdx.x;
    int active_chunks = kDf2MaxChunks;
    if (anchor_pos != nullptr) {
        const int s = *anchor_pos;
        const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
        const int nkeys = (s - lo) + kDf2Rows;
        active_chunks = min(kDf2MaxChunks, (nkeys + kDf2Chunk - 1) / kDf2Chunk);
    }
    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c) M = fmaxf(M, part[(((size_t) c * total_qgroups + qgrp) * 32 + qi) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        const float* p = part + (((size_t) c * total_qgroups + qgrp) * 32 + qi) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = qi >> 2, g = qi & 3;
    out[(size_t) row * (q_heads * HD) + (qgrp * 4 + g) * HD + d] = L > 0.0f ? o / L : 0.0f;
}

#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_DF2_WMMA_BUILD 1
#define STRATA_DF2_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
#define STRATA_DF2_WMMA_BUILD 1
#define STRATA_DF2_GFX11 1
#else
#define STRATA_DF2_WMMA_BUILD 0
#define STRATA_DF2_GFX11 0
#endif

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#if STRATA_DF2_GFX11
constexpr int DF2_WMMA_KL = 16;
#else
constexpr int DF2_WMMA_KL = 8;
#endif
typedef _Float16 df2_wh8 __attribute__((ext_vector_type(DF2_WMMA_KL)));
typedef float df2_wf8 __attribute__((ext_vector_type(8)));

__device__ unsigned int g_df2_attn_done[64];

__device__ __forceinline__ df2_wh8 df2_frag16(const uint16_t* p, int half) {
#if STRATA_DF2_GFX11
    (void) half;
    const uint4 v0 = *reinterpret_cast<const uint4*>(p);
    const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    return __builtin_bit_cast(df2_wh8, raw);
#else
    const uint4 v0 = *reinterpret_cast<const uint4*>(p + half * 8);
    const uint32_t raw[4] = {v0.x, v0.y, v0.z, v0.w};
    return __builtin_bit_cast(df2_wh8, raw);
#endif
}

__device__ __forceinline__ df2_wf8 df2_wmma_f16(df2_wh8 a, df2_wh8 b, df2_wf8 c) {
#if STRATA_DF2_WMMA_BUILD && STRATA_DF2_GFX11
    __builtin_amdgcn_sched_barrier(0);
    __builtin_amdgcn_s_setprio(1);
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    __builtin_amdgcn_s_setprio(0);
    __builtin_amdgcn_sched_barrier(0);
    return c;
#elif STRATA_DF2_WMMA_BUILD
    __builtin_amdgcn_sched_barrier(0);
    __builtin_amdgcn_s_setprio(1);
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    __builtin_amdgcn_s_setprio(0);
    __builtin_amdgcn_sched_barrier(0);
    return c;
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

struct alignas(16) Df2AttnWmmaLds {
    uint16_t Qs[32][136];
    union {
        uint16_t Ks[32][136];
        uint16_t Vt[128][40];
    } KV;
    float Sc[32][33];
    uint16_t Ps[32][40];
    float m_s[32], l_s[32], corr_s[32];
    unsigned char kvalid[32];
    int is_last;
};

__device__ __forceinline__ uint32_t df2_pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void __launch_bounds__(128) attn_part_wmma_kernel(
        const float* __restrict__ q, const uint16_t* __restrict__ kring, const uint16_t* __restrict__ vring,
        const float* __restrict__ kblk, const float* __restrict__ vblk,
        const int32_t* __restrict__ anchor_pos, int ring_slots, int window, float* __restrict__ part,
        float* __restrict__ out, const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr,
        int q_heads, int kv_heads) {
#if STRATA_DF2_WMMA_BUILD
    __shared__ Df2AttnWmmaLds L;
    const int qgrp = (int) blockIdx.x, chunk = (int) blockIdx.y, tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    const int total_qgroups = q_heads >> 2;
    const int gqa = q_heads / kv_heads;
    const int qgroups_per_kv = gqa >> 2;
    const int kvh = qgrp / qgroups_per_kv;
    const int h0 = qgrp * 4;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int active_chunks = min(kDf2MaxChunks, (nkeys + kDf2Chunk - 1) / kDf2Chunk);
    const int k_begin = chunk * kDf2Chunk;
    if (chunk >= active_chunks || k_begin >= nkeys) return;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * total_qgroups + qgrp) * 32) * 130;

    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * (HD / 4); i += 128) {
        const int a = i / (HD / 4), d4 = (i % (HD / 4)) * 4;
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * q_heads + h0 + g) * HD + d4);
        *reinterpret_cast<uint2*>(&L.Qs[a][d4]) = make_uint2(
            df2_pack_h2(v.x * scale, v.y * scale),
            df2_pack_h2(v.z * scale, v.w * scale));
    }
    if (tid < 32) { L.m_s[tid] = -INFINITY; L.l_s[tid] = 0.0f; }

    const int qm_o = warp >> 1;
    const int dn_base = (warp & 1) * 4;
    df2_wf8 O_acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) O_acc[j] = df2_wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    auto fetch8 = [&](int k0, uint4 (&reg)[4], const uint16_t* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 128, t_k = idx >> 4, d8 = (idx & 15) * 8, k = k0 + t_k;
            uint4 r8 = make_uint4(0u, 0u, 0u, 0u);
            if (k < nctx) {
                r8 = *reinterpret_cast<const uint4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d8);
            } else if (k < nkeys) {
                const float* bp = blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d8;
                const float4 f0 = *reinterpret_cast<const float4*>(bp);
                const float4 f1 = *reinterpret_cast<const float4*>(bp + 4);
                r8 = make_uint4(df2_pack_h2(f0.x, f0.y), df2_pack_h2(f0.z, f0.w),
                                df2_pack_h2(f1.x, f1.y), df2_pack_h2(f1.z, f1.w));
            }
            reg[u] = r8;
        }
    };

    uint4 kreg[4], vreg[4];
    fetch8(k_begin, kreg, kring, kblk);
    const int qm_s = warp >> 1, kn_s = warp & 1;

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 128, t_k = idx >> 4, d8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&L.KV.Ks[t_k][d8]) = kreg[u];
        }
        if (tid < 32) {
            const int k = k0 + tid;
            L.kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch8(k0, vreg, vring, vblk);
        __syncthreads();

        df2_wf8 s_acc = df2_wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            s_acc = df2_wmma_f16(df2_frag16(&L.Qs[qm_s * 16 + col][kk * 16], half),
                                 df2_frag16(&L.KV.Ks[kn_s * 16 + col][kk * 16], half),
                                 s_acc);
        }
        {
            const int t_key = kn_s * 16 + col;
            const int k = k0 + t_key;
            const bool kv_ok = (k < nkeys) && (k >= nctx || L.kvalid[t_key] != 0);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qi = qm_s * 16 + rdna_wmma_row(i, half);
                const int row = qi >> 2;
                bool ok = kv_ok;
                if (ok && k < nctx) ok = (lo + k) > (s + row - window);
                L.Sc[qi][t_key] = ok ? s_acc[i] : -INFINITY;
            }
        }
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = L.Sc[qi][sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = L.m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f, p[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                p[u] = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                psum += p[u];
            }
            *reinterpret_cast<uint4*>(&L.Ps[qi][sub * 8]) = make_uint4(
                df2_pack_h2(p[0], p[1]), df2_pack_h2(p[2], p[3]),
                df2_pack_h2(p[4], p[5]), df2_pack_h2(p[6], p[7]));
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { L.l_s[qi] = L.l_s[qi] * corr + psum; L.m_s[qi] = mn; L.corr_s[qi] = corr; }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = tid + u * 128, t_v = idx >> 4, d8 = (idx & 15) * 8;
            const uint16_t h[8] = {
                (uint16_t) vreg[u].x, (uint16_t) (vreg[u].x >> 16),
                (uint16_t) vreg[u].y, (uint16_t) (vreg[u].y >> 16),
                (uint16_t) vreg[u].z, (uint16_t) (vreg[u].z >> 16),
                (uint16_t) vreg[u].w, (uint16_t) (vreg[u].w >> 16)
            };
#pragma unroll
            for (int e = 0; e < 8; ++e) L.KV.Vt[d8 + e][t_v] = h[e];
        }
        if (k0 + 32 < k_end) fetch8(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        {
            float cr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) cr[i] = L.corr_s[qm_o * 16 + rdna_wmma_row(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) O_acc[j][i] *= cr[i];
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const df2_wh8 p_frag = df2_frag16(&L.Ps[qm_o * 16 + col][kt * 16], half);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const df2_wh8 v_frag = df2_frag16(&L.KV.Vt[(dn_base + j) * 16 + col][kt * 16], half);
                    O_acc[j] = df2_wmma_f16(p_frag, v_frag, O_acc[j]);
                }
            }
        }
    }

    if (active_chunks == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = qm_o * 16 + rdna_wmma_row(i, half);
            const float Lsum = L.l_s[qi];
            const float invL = Lsum > 0.0f ? (1.0f / Lsum) : 0.0f;
            const int row = qi >> 2, g = qi & 3;
            float* out_q = out + ((size_t) row * q_heads + (h0 + g)) * HD;
#pragma unroll
            for (int j = 0; j < 4; ++j) out_q[(dn_base + j) * 16 + col] = O_acc[j][i] * invL;
        }
        return;
    }

    if (tid < 32) { pbase[tid * 130] = L.m_s[tid]; pbase[tid * 130 + 1] = L.l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qi = qm_o * 16 + rdna_wmma_row(i, half);
        float* dst_o = pbase + (size_t) qi * 130 + 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst_o[(dn_base + j) * 16 + col] = O_acc[j][i];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&g_df2_attn_done[qgrp & 63], 1u);
        L.is_last = (prev == (unsigned int) (active_chunks - 1)) ? 1 : 0;
        if (L.is_last) atomicExch(&g_df2_attn_done[qgrp & 63], 0u);
    }
    __syncthreads();
    if (!L.is_last) return;
    __threadfence();

    const int d = tid;
    for (int qi = 0; qi < 32; ++qi) {
        float M = -INFINITY;
        for (int c = 0; c < active_chunks; ++c) {
            const float mc = *reinterpret_cast<const volatile float*>(
                part + (((size_t) c * total_qgroups + qgrp) * 32 + qi) * 130);
            M = fmaxf(M, mc);
        }
        float Lsum = 0.0f, o = 0.0f;
        for (int c = 0; c < active_chunks; ++c) {
            const volatile float* p = part + (((size_t) c * total_qgroups + qgrp) * 32 + qi) * 130;
            const float mc = p[0];
            const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
            Lsum += p[1] * w;
            o = fmaf(p[2 + d], w, o);
        }
        const int row = qi >> 2, g = qi & 3;
        out[(size_t) row * (q_heads * HD) + (h0 + g) * HD + d] = Lsum > 0.0f ? o / Lsum : 0.0f;
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) part; (void) out; (void) tag; (void) epoch_ptr;
    (void) q_heads; (void) kv_heads;
    __builtin_trap();
#endif
}

static bool df2_wmma_usable() {
#if STRATA_DF2_WMMA_BUILD
    static const int env = [] {
        const char* e = std::getenv("STRATA_DF2_WMMA");
        return (e && e[0]) ? (std::atoi(e) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
    static int arch[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (arch[dev] == 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        arch[dev] = strata::kernels::gfx_arch_is_rdna34_wmma(prop.gcnArchName) ? 1 : 2;
    }
    return arch[dev] == 1;
#else
    return false;
#endif
}
#endif

template <bool IS_BF16>
__global__ void __launch_bounds__(256) embed_rms_kernel(
        const uint16_t* __restrict__ embd, int N, long long vocab,
        const int32_t* __restrict__ toks, float* __restrict__ h,
        const float* __restrict__ gamma, float* __restrict__ xn, float eps) {
    const int r = (int) blockIdx.x, tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const long long tok = (long long) toks[r];
    const bool valid = tok >= 0 && tok < vocab;
    const uint16_t* row = valid ? (embd + (size_t) tok * (size_t) N) : nullptr;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        float v = 0.0f;
        if (valid) {
            const uint16_t w = row[i];
            if constexpr (IS_BF16) v = __uint_as_float((uint32_t) w << 16);
            else v = __half2float(__ushort_as_half(w));
        }
        h[(size_t) r * N + i] = v;
        ss += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int i = tid; i < N; i += 256) xn[(size_t) r * N + i] = h[(size_t) r * N + i] * scale * gamma[i];
}

__global__ void __launch_bounds__(1024) conv_rms_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
                                                        const float* __restrict__ base, float* __restrict__ h, const float* __restrict__ gamma,
                                                        float* __restrict__ xn, int H, int group, float eps) {
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groups = H / group, nb = H / 32;
    __shared__ float red[32];
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            v[j] = h[(size_t) b * H + c] + acc;
            h[(size_t) b * H + c] = v[j];
            ss += v[j] * v[j];
        }
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) H + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
        }
    }
}

__global__ void rms_kernel(const float* __restrict__ h, const float* __restrict__ gamma, float* __restrict__ xn, int N, float eps) {
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int i = tid; i < N; i += 256) xn[(size_t) col * N + i] = h[(size_t) col * N + i] * scale * gamma[i];
}

__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int I) {
    const int b = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I) return;
    const size_t at = (size_t) b * I + i;
    const float g = gate[at];
    out[at] = g / (1.0f + __expf(-g)) * up[at];
}

__global__ void __launch_bounds__(256) f16_gemv_multirow_kernel(
        const float* __restrict__ x, long x_stride, const uint16_t* __restrict__ w, float* __restrict__ y,
        long y_stride, long n_in, long n_out, int rows) {
    __shared__ float sx[8][256];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const long o = (long) blockIdx.x * 8 + warp;
    const bool active = o < n_out;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint16_t* wrow = active ? (w + o * n_in) : nullptr;
    const bool vec_ok = (n_in & 255L) == 0 && (((uintptr_t) w & 15u) == 0);

    if (vec_ok) {
        for (long base = 0; base < n_in; base += 256) {
            for (int r = 0; r < rows; ++r) sx[r][tid] = x[(long) r * x_stride + base + tid];
            __syncthreads();
            if (active) {
                const uint4 w8 = *reinterpret_cast<const uint4*>(wrow + base + lane * 8);
                const uint16_t hw[8] = {
                    (uint16_t) w8.x, (uint16_t) (w8.x >> 16),
                    (uint16_t) w8.y, (uint16_t) (w8.y >> 16),
                    (uint16_t) w8.z, (uint16_t) (w8.z >> 16),
                    (uint16_t) w8.w, (uint16_t) (w8.w >> 16)
                };
                float wf[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) wf[e] = __half2float(__ushort_as_half(hw[e]));
                const int c0 = lane * 8;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r >= rows) break;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[r] = fmaf(wf[e], sx[r][c0 + e], acc[r]);
                }
            }
            __syncthreads();
        }
    } else if (active) {
        const __half* row = reinterpret_cast<const __half*>(wrow);
        for (int r = 0; r < rows; ++r) {
            const float* xv = x + (long) r * x_stride;
            for (long i = lane; i < n_in; i += 32) acc[r] = fmaf(__half2float(row[i]), xv[i], acc[r]);
        }
    }

    if (active) {
        for (int r = 0; r < rows; ++r) {
            float v = acc[r];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) y[(long) r * y_stride + o] = v;
        }
    }
}

constexpr int TK_CHUNK_MAX = 4096;
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

__device__ unsigned int g_df2_topk_done[64];

template <int M>
__device__ __forceinline__ void df2_xor_pair(float& bv, int& bi) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    const int v_in = __float_as_int(bv);
    float ov;
    int oi;
    if constexpr (M == 16) {
        ov = __int_as_float(__builtin_amdgcn_permlanex16(v_in, v_in, 0x76543210u, 0xfedcba98u, false, false));
        oi = __builtin_amdgcn_permlanex16(bi, bi, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        ov = __int_as_float(__builtin_amdgcn_mov_dpp(v_in, 0x160 | M, 0xf, 0xf, false));
        oi = __builtin_amdgcn_mov_dpp(bi, 0x160 | M, 0xf, 0xf, false);
    }
#else
    const float ov = __shfl_xor_sync(0xffffffffu, bv, M);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, M);
#endif
    if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
}

__device__ __forceinline__ void df2_warp_best32(float& bv, int& bi) {
    df2_xor_pair<16>(bv, bi);
    df2_xor_pair<8>(bv, bi);
    df2_xor_pair<4>(bv, bi);
    df2_xor_pair<2>(bv, bi);
    df2_xor_pair<1>(bv, bi);
}

__device__ __forceinline__ void df2_best8(float& bv, int& bi) {
    df2_xor_pair<4>(bv, bi);
    df2_xor_pair<2>(bv, bi);
    df2_xor_pair<1>(bv, bi);
}

__global__ void __launch_bounds__(256) topk_fused_fast_kernel(
        const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx,
        const int32_t* __restrict__ idx_map, float* __restrict__ val, int32_t* __restrict__ tok) {
    constexpr int NC = kDf2TopBlocks * kDf2TopK;
    __shared__ float wl_v[8][kDf2TopK];
    __shared__ int32_t wl_i[8][kDf2TopK];
    __shared__ int is_last;
    __shared__ float sv[NC];
    __shared__ int si[NC];

    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int cs = (((n + kDf2TopBlocks - 1) / kDf2TopBlocks) + 3) & ~3;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    const float* row_ptr = logits + (size_t) row * n;
    const bool vec_ok = ((n & 3) == 0) && ((((uintptr_t) row_ptr) & 15u) == 0);
    const int w_base = c0 + warp * 512 + lane * 4;

    float rv[16];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int idx0 = w_base + g * 128;
        if (vec_ok && idx0 + 4 <= c1) {
            const float4 v4 = __ldg(reinterpret_cast<const float4*>(row_ptr + idx0));
            rv[g * 4 + 0] = v4.x; rv[g * 4 + 1] = v4.y;
            rv[g * 4 + 2] = v4.z; rv[g * 4 + 3] = v4.w;
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int idx = idx0 + e;
                rv[g * 4 + e] = (idx < c1) ? row_ptr[idx] : -INFINITY;
            }
        }
    }

    float prev_v = INFINITY;
    int prev_i = -1;
    int k_found = 0;
    for (; k_found < kDf2TopK; ++k_found) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int gidx = w_base + (u >> 2) * 128 + (u & 3);
            const float x = rv[u];
            if (x > -INFINITY && (x < prev_v || (x == prev_v && gidx > prev_i)) && better(x, gidx, bv, bi)) {
                bv = x;
                bi = gidx;
            }
        }
        df2_warp_best32(bv, bi);
        if (bi == 0x7fffffff) break;
        if (lane == 0) { wl_v[warp][k_found] = bv; wl_i[warp][k_found] = bi; }
        prev_v = bv;
        prev_i = bi;
    }
    for (int r = k_found + lane; r < kDf2TopK; r += 32) {
        wl_v[warp][r] = -INFINITY;
        wl_i[warp][r] = 0x7fffffff;
    }
    __syncthreads();

    if (warp == 0) {
        int pos = 0;
        float hv = lane < 8 ? wl_v[lane][0] : -INFINITY;
        int hi = lane < 8 ? wl_i[lane][0] : 0x7fffffff;
        const size_t base_out = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK;
#pragma unroll
        for (int k = 0; k < kDf2TopK; ++k) {
            float bv = hv;
            int bi = hi;
            df2_best8(bv, bi);
            if (lane == 0) {
                cval[base_out + k] = bv;
                cidx[base_out + k] = (bi == 0x7fffffff) ? -1 : bi;
            }
            if (bi < 0x7fffffff && lane < 8 && hi == bi) {
                if (++pos < kDf2TopK) { hv = wl_v[lane][pos]; hi = wl_i[lane][pos]; }
                else { hv = -INFINITY; hi = 0x7fffffff; }
            }
        }
    }

    __threadfence();
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&g_df2_topk_done[row & 63], 1u);
        is_last = (prev == (unsigned int) (kDf2TopBlocks - 1)) ? 1 : 0;
        if (is_last) atomicExch(&g_df2_topk_done[row & 63], 0u);
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    const volatile float* vcval = cval + (size_t) row * NC;
    const volatile int32_t* vcidx = cidx + (size_t) row * NC;
    for (int i = tid; i < NC; i += 256) {
        sv[i] = vcval[i];
        const int ix = vcidx[i];
        si[i] = ix >= 0 ? ix : 0x7fffffff;
    }
    __syncthreads();
    if (warp == 0) {
        int pos[2] = {0, 0};
        float hv[2];
        int hi[2];
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int L = lane + 32 * m;
            hv[m] = sv[L * kDf2TopK];
            hi[m] = si[L * kDf2TopK];
        }
        for (int k = 0; k < kDf2TopK; ++k) {
            float bv = hv[0];
            int bi = hi[0];
            if (better(hv[1], hi[1], bv, bi)) { bv = hv[1]; bi = hi[1]; }
            df2_warp_best32(bv, bi);
            if (lane == 0) {
                val[row * kDf2TopK + k] = bv;
                tok[row * kDf2TopK + k] = (bi < 0x7fffffff) ? (idx_map ? idx_map[bi] : bi) : 0;
            }
            if (bi < 0x7fffffff) {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    if (hi[m] == bi) {
                        const int L = lane + 32 * m;
                        if (++pos[m] < kDf2TopK) {
                            hv[m] = sv[L * kDf2TopK + pos[m]];
                            hi[m] = si[L * kDf2TopK + pos[m]];
                        } else {
                            hv[m] = -INFINITY;
                            hi[m] = 0x7fffffff;
                        }
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) topk_fused_kernel(
        const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx,
        const int32_t* __restrict__ idx_map, float* __restrict__ val, int32_t* __restrict__ tok) {
    constexpr int NC = kDf2TopBlocks * kDf2TopK;
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    __shared__ int win;
    __shared__ int is_last;
    __shared__ float sv[NC];
    __shared__ int si[NC];
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    float rv[16];
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        const int idx = tid + u * 256;
        rv[u] = (idx < cs && c0 + idx < c1) ? logits[(size_t) row * n + c0 + idx] : -INFINITY;
    }
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            const int idx = tid + u * 256;
            if (idx < cs && better(rv[u], idx, bv, bi)) { bv = rv[u]; bi = idx; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid < 32) {
            float v = tid < 8 ? wv[tid] : -INFINITY;
            int ix = tid < 8 ? wi[tid] : 0x7fffffff;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, o);
                const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
                if (better(ov, oi, v, ix)) { v = ov; ix = oi; }
            }
            if (tid == 0) {
                const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + k;
                cval[o] = v;
                cidx[o] = v == -INFINITY ? -1 : c0 + ix;
                win = (v == -INFINITY) ? -1 : ix;
            }
        }
        __syncthreads();
        const int w_ix = win;
        if (w_ix >= 0 && (w_ix & 255) == tid) {
            const int slot = w_ix >> 8;
#pragma unroll
            for (int u = 0; u < 16; ++u)
                if (u == slot) rv[u] = -INFINITY;
        }
    }
    __threadfence();
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&g_df2_topk_done[row & 63], 1u);
        is_last = (prev == (unsigned int) (kDf2TopBlocks - 1)) ? 1 : 0;
        if (is_last) atomicExch(&g_df2_topk_done[row & 63], 0u);
    }
    __syncthreads();
    if (!is_last) return;
    for (int i = tid; i < NC; i += 256) { sv[i] = cval[(size_t) row * NC + i]; si[i] = cidx[(size_t) row * NC + i]; }
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < NC; i += 256)
            if (si[i] >= 0 && better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int op = __shfl_xor_sync(0xffffffffu, bp, o);
            if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bp = op; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            if (p >= 0) { si[p] = -1; }
            val[row * kDf2TopK + k] = v;
            tok[row * kDf2TopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ double df2_gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = ((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(u);
}

__global__ void select_kernel(const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                              const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows,
                              const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, float* __restrict__ out_prob,
                              const int32_t* __restrict__ gumbel_meta) {
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = *anchor_tok;
    __syncthreads();
    const float inv_temp = gumbel_meta != nullptr ? __int_as_float(gumbel_meta[4]) : 0.0f;
    const uint64_t seed = gumbel_meta != nullptr
        ? ((uint64_t) (uint32_t) gumbel_meta[2] | ((uint64_t) (uint32_t) gumbel_meta[3] << 32))
        : 0ull;
    const int64_t anchor_pos = gumbel_meta != nullptr ? (int64_t) gumbel_meta[0] : 0ll;
    for (int i = 0; i < rows; ++i) {
        vp[tid] = __half2float(*(const __half*) (pred_cb + (size_t) prev * rank + tid)) * hp[(size_t) i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * kDf2TopK + j];
            const __half* row = (const __half*) (succ_cb + (size_t) t * rank);
            float acc = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(__half2float(row[lane * 8 + e]), vp[lane * 8 + e], acc);
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0) sc[j] = unary[i * kDf2TopK + j] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            if (inv_temp > 0.0f) {
                double z = 0.0;
                double best_r = -1.0;
                double best_p = 1.0;
                const uint64_t ctr = (uint64_t) (anchor_pos + i);
                for (int j = 0; j < kDf2TopK; ++j) {
                    const double p = (double) __expf((sc[j] - bv) * inv_temp);
                    z += p;
                    const double r = p / df2_gumbel_exp(seed, ctr, (uint32_t) tok[i * kDf2TopK + j]);
                    if (r > best_r) { best_r = r; bj = j; best_p = p; }
                }
                out_tok[i] = tok[i * kDf2TopK + bj];
                out_prob[i] = (float) (best_p / z);
            } else {
                float z = 0.0f;
                for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
                out_tok[i] = tok[i * kDf2TopK + bj];
                out_prob[i] = 1.0f / z;
            }
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

__global__ void tap_rows_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void tap_rows_bf16_kernel(const uint16_t* __restrict__ src, float* __restrict__ out, int64_t out_stride, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    const uint32_t u = (uint32_t) src[(size_t) r * n + i] << 16;
    out[(size_t) r * out_stride + i] = __uint_as_float(u);
}

__global__ void tap_gr_kernel(const float* __restrict__ R, int64_t R_stride, const float* __restrict__ bo, int64_t bo_stride,
                              const float* __restrict__ inject, int64_t inj_stride, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float wsum = 0.0f, rs = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float x = inject[(size_t) r * inj_stride + c] / (float) hc;
        wsum += 2.0f / (1.0f + expf(-x));
        rs += R[(size_t) r * R_stride + (size_t) c * n + i];
    }
    out[(size_t) r * out_stride + i] = (rs + bo[(size_t) r * bo_stride + i] * wsum) / (float) hc;
}

}

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out,
                int64_t out_stride, int rows, int64_t n_embd, int hc, void* stream) {
    tap_gr_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, R_stride, bo, bo_stride,
                                                                                                      inject, inj_stride, out, out_stride, n_embd, hc);
    check("tap_gr");
}

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    tap_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, out, out_stride, n_embd, hc);
    check("tap_rows");
}

void df2_tap_rows_bf16(const uint16_t* src, float* out, int64_t out_stride, int64_t n_embd, int rows, void* stream) {
    tap_rows_bf16_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(src, out, out_stride, n_embd);
    check("tap_rows_bf16");
}

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group,
              void* stream) {
    const int n = rows * H;
    conv_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, resid, out, rows, H, group);
    check("conv");
}

void df2_rope_inv(float theta, double* inv, void* stream) {
    rope_inv_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(theta, inv);
    check("rope_inv");
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream) {
    rope_table_inv_kernel<<<rows, 64, 0, (cudaStream_t) stream>>>(pos, rows, inv, table);
    check("rope_table_inv");
}

void df2_rope_table_inv_range(int32_t pos0, int rows, const double* inv, float* table, void* stream) {
    rope_table_inv_range_kernel<<<rows, 64, 0, (cudaStream_t) stream>>>(pos0, rows, inv, table);
    check("rope_table_inv_range");
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows,
                      int q_heads, int k_heads, float eps, void* stream) {
    norm_rope_qk_kernel<<<dim3(rows, q_heads + k_heads), HD, 0, (cudaStream_t) stream>>>(q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring,
                 int slots, int rows, int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    kv_ring_kernel<float><<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring,
                 int slots, int rows, int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    kv_ring_kernel<uint16_t><<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring_f16");
}

void df2_kv_ring_range(const float* kin, const float* vin, const float* gk, int32_t pos0, const float* table, float* kring, float* vring,
                       int slots, int rows, int heads, float eps, void* stream, int64_t* tag, int32_t epoch_val) {
    kv_ring_range_kernel<float><<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(kin, vin, gk, pos0, table, kring, vring, slots, heads, eps, tag, epoch_val);
    check("kv_ring_range");
}

void df2_kv_ring_range(const float* kin, const float* vin, const float* gk, int32_t pos0, const float* table, uint16_t* kring, uint16_t* vring,
                       int slots, int rows, int heads, float eps, void* stream, int64_t* tag, int32_t epoch_val) {
    kv_ring_range_kernel<uint16_t><<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(kin, vin, gk, pos0, table, kring, vring, slots, heads, eps, tag, epoch_val);
    check("kv_ring_range_f16");
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, float* out, void* stream, const int64_t* tag, const int32_t* epoch,
                   int q_heads, int kv_heads) {
    static const bool active_only = [] {
        const char* e = std::getenv("STRATA_DF2_ACTIVE_CHUNKS");
        return !e || !*e || std::atoi(e) != 0;
    }();
    const int total_qgroups = q_heads >> 2;
    if (active_only) {
        attn_part_kernel<float, true><<<dim3((unsigned) total_qgroups, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(
            q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, tag, epoch, q_heads, kv_heads);
        check("attn_part");
        attn_merge_f32_kernel<<<(unsigned) (total_qgroups * 32), HD, 0, (cudaStream_t) stream>>>(part, out, q_heads, anchor_pos, window);
    } else {
        attn_part_kernel<float, false><<<dim3((unsigned) total_qgroups, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(
            q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, tag, epoch, q_heads, kv_heads);
        check("attn_part");
        attn_merge_f32_kernel<<<(unsigned) (total_qgroups * 32), HD, 0, (cudaStream_t) stream>>>(part, out, q_heads, nullptr, window);
    }
    check("attn_merge");
}

void df2_attention(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, float* out, void* stream, const int64_t* tag, const int32_t* epoch,
                   int q_heads, int kv_heads) {
    const int total_qgroups = q_heads >> 2;
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if (df2_wmma_usable() && total_qgroups <= 64) {
        attn_part_wmma_kernel<<<dim3((unsigned) total_qgroups, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(
            q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, out, tag, epoch, q_heads, kv_heads);
        check("attn_part_wmma");
        return;
    }
#endif
    static const bool active_only = [] {
        const char* e = std::getenv("STRATA_DF2_ACTIVE_CHUNKS");
        return !e || !*e || std::atoi(e) != 0;
    }();
    if (active_only) {
        attn_part_kernel<uint16_t, true><<<dim3((unsigned) total_qgroups, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(
            q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, tag, epoch, q_heads, kv_heads);
        check("attn_part_f16");
        attn_merge_f32_kernel<<<(unsigned) (total_qgroups * 32), HD, 0, (cudaStream_t) stream>>>(part, out, q_heads, anchor_pos, window);
    } else {
        attn_part_kernel<uint16_t, false><<<dim3((unsigned) total_qgroups, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(
            q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, tag, epoch, q_heads, kv_heads);
        check("attn_part_f16");
        attn_merge_f32_kernel<<<(unsigned) (total_qgroups * 32), HD, 0, (cudaStream_t) stream>>>(part, out, q_heads, nullptr, window);
    }
    check("attn_merge_f16");
}

void df2_embed_rms(const uint16_t* embd, int N, int64_t vocab, bool is_bf16, const int32_t* toks, int rows,
                   float* h, const float* gamma, float* xn, float eps, void* stream) {
    if (rows <= 0) return;
    if (is_bf16)
        embed_rms_kernel<true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(embd, N, (long long) vocab, toks, h, gamma, xn, eps);
    else
        embed_rms_kernel<false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(embd, N, (long long) vocab, toks, h, gamma, xn, eps);
    check("embed_rms");
}

void df2_conv_rms(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H,
                  int group, float eps, void* stream) {
    if (H > 3 * 1024) throw std::invalid_argument("df2_conv_rms: H too large");
    conv_rms_kernel<<<rows, 1024, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps);
    check("conv_rms");
}

void df2_rms(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* stream) {
    rms_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(h, gamma, xn, N, eps);
    check("rms");
}

void df2_swiglu(const float* gate, const float* up, float* out, int rows, int I, void* stream) {
    swiglu_kernel<<<dim3((I + 255) / 256, rows), 256, 0, (cudaStream_t) stream>>>(gate, up, out, I);
    check("swiglu");
}

void df2_f16_gemv(const float* x, int64_t x_stride, const uint16_t* w, float* y, int64_t y_stride, int n_in, int n_out, int rows, void* stream) {
    if (rows < 1 || rows > 8 || n_in <= 0 || n_out <= 0) throw std::invalid_argument("df2_f16_gemv: bad shape");
    f16_gemv_multirow_kernel<<<dim3((unsigned) ((n_out + 7) / 8), 1u), 256, 0, (cudaStream_t) stream>>>(x, x_stride, w, y, y_stride, n_in, n_out, rows);
    check("f16_gemv");
}

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    if (n > TK_CHUNK_MAX * kDf2TopBlocks) throw std::invalid_argument("df2_topk: too many logits");
    static const bool fast_topk = [] {
        const char* e = std::getenv("STRATA_DF2_FAST_TOPK");
        return !e || !*e || std::atoi(e) != 0;
    }();
    float* cval = (float*) scratch;
    int32_t* cidx = (int32_t*) (scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    if (fast_topk)
        topk_fused_fast_kernel<<<dim3(rows, kDf2TopBlocks), 256, 0, (cudaStream_t) stream>>>(
            logits, n, cval, cidx, idx_map, val, tok);
    else
        topk_fused_kernel<<<dim3(rows, kDf2TopBlocks), 256, 0, (cudaStream_t) stream>>>(
            logits, n, cval, cidx, idx_map, val, tok);
    check("topk_fused");
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, const int32_t* gumbel_meta) {
    select_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, gumbel_meta);
    check("select");
}

}
