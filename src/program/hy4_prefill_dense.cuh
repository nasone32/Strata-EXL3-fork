// src/program/hy4_prefill_dense.cuh - Dense EXL3 K5/K3 tile reconstruction, BK=64 WMMA GEMM,
// batched per-head planar Q8_0 64x64 WMMA, and layer norm / hyper-connection / Engram kernels.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "hy4_gpu.hpp"

namespace strata::hy4p::detail {

using hy4::E;
using hy4::F;
using hy4::Group;
using hy4::H;
using hy4::HC;
using hy4::I;
using hy4::IH;
using hy4::Kr;
using hy4::NL;
using hy4::NoR;
using hy4::Qr;
using hy4::R;
using hy4::Top;
using hy4::V;
using hy4::Vocab;
using hy4::Window;

constexpr int kHad = 128;
constexpr float kUnit = 0.08838834764831845f; // 1 / sqrt(128)

using h16_vec = _Float16 __attribute__((ext_vector_type(16)));
using bf16_vec = __bf16 __attribute__((ext_vector_type(16)));
using f8_vec = float __attribute__((ext_vector_type(8)));
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dh2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float dbf2f(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ __forceinline__ uint16_t f16b(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ uint16_t bf16b(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

__device__ __forceinline__ float fast_exp(float x) {
#if defined(__GFX11__)
    return __builtin_amdgcn_exp2f(1.4426950408889634f * x);
#else
    return expf(x);
#endif
}

__device__ __forceinline__ float d_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}

template <int N>
__device__ __forceinline__ void block_sum_256(float (&v)[N], float* red) {
#pragma unroll
    for (int k = 0; k < N; ++k) v[k] = warp_sum(v[k]);
    const int w = int(threadIdx.x) >> 5;
    if ((threadIdx.x & 31) == 0) {
#pragma unroll
        for (int k = 0; k < N; ++k) red[w * N + k] = v[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < N; ++k) {
        v[k] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[k] += red[i * N + k];
    }
    __syncthreads();
}

__device__ __forceinline__ int wmma_row(int e, int hi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return 8 * hi + e;
#else
    return 2 * e + hi;
#endif
}

__device__ __forceinline__ f8_vec wmma_f16(h16_vec a, h16_vec b, f8_vec c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using h8_vec = _Float16 __attribute__((ext_vector_type(8)));
    const int hi = (int(threadIdx.x) >> 4) & 1;
    uint32_t au[8], bu[8];
    __builtin_memcpy(au, &a, sizeof(au));
    __builtin_memcpy(bu, &b, sizeof(bu));
    const uint32_t a4[4] = {hi ? au[4] : au[0], hi ? au[5] : au[1], hi ? au[6] : au[2], hi ? au[7] : au[3]};
    const uint32_t b4[4] = {hi ? bu[4] : bu[0], hi ? bu[5] : bu[1], hi ? bu[6] : bu[2], hi ? bu[7] : bu[3]};
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
        __builtin_bit_cast(h8_vec, a4), __builtin_bit_cast(h8_vec, b4), c);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ f8_vec wmma_bf16(bf16_vec a, bf16_vec b, f8_vec c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using bf8_vec = __bf16 __attribute__((ext_vector_type(8)));
    const int hi = (int(threadIdx.x) >> 4) & 1;
    uint32_t au[8], bu[8];
    __builtin_memcpy(au, &a, sizeof(au));
    __builtin_memcpy(bu, &b, sizeof(bu));
    const uint32_t a4[4] = {hi ? au[4] : au[0], hi ? au[5] : au[1], hi ? au[6] : au[2], hi ? au[7] : au[3]};
    const uint32_t b4[4] = {hi ? bu[4] : bu[0], hi ? bu[5] : bu[1], hi ? bu[6] : bu[2], hi ? bu[7] : bu[3]};
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(bf8_vec, a4), __builtin_bit_cast(bf8_vec, b4), c);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ h16_vec load_frag_f16(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(h16_vec, w);
}

__device__ __forceinline__ bf16_vec load_frag_bf16(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(bf16_vec, w);
}

inline int padded_ld(int k) { return (k % 2048 == 0) ? (k + 64) : k; }

// =====================================================================================================
//  Activation & residual / hyper-connection / Engram kernels
// =====================================================================================================

__global__ void pf_embed_init_kernel(const float* __restrict__ tok_rows, float* __restrict__ x, int m) {
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int row = int(blockIdx.y);
    if (row >= m || j >= H) return;
    const float v = tok_rows[size_t(row) * H + j];
    float* xt = x + size_t(row) * HC * H;
#pragma unroll
    for (int k = 0; k < HC; ++k) xt[size_t(k) * H + j] = v;
}

template <bool BF16>
__global__ void pf_f32_to_16_pad_kernel(const float* __restrict__ src, int src_stride,
                                        uint16_t* __restrict__ dst, int dst_ld, int m, int k) {
    const int col4 = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int row = int(blockIdx.y);
    if (row >= m || col4 * 4 >= k) return;
    const float4 v = *reinterpret_cast<const float4*>(src + size_t(row) * src_stride + col4 * 4);
    uint16_t o0, o1, o2, o3;
    if constexpr (BF16) {
        o0 = bf16b(v.x);
        o1 = bf16b(v.y);
        o2 = bf16b(v.z);
        o3 = bf16b(v.w);
    } else {
        o0 = f16b(v.x);
        o1 = f16b(v.y);
        o2 = f16b(v.z);
        o3 = f16b(v.w);
    }
    const uint2 packed = make_uint2(uint32_t(o0) | (uint32_t(o1) << 16),
                                    uint32_t(o2) | (uint32_t(o3) << 16));
    *reinterpret_cast<uint2*>(dst + size_t(row) * dst_ld + col4 * 4) = packed;
}

__global__ void __launch_bounds__(256) pf_ihc_reduce_norm_kernel(
        const float* __restrict__ x, const float* __restrict__ fn, const float* __restrict__ base,
        const float* __restrict__ scale, float eps, float hc_eps, float mag,
        const float* __restrict__ an, float* __restrict__ cur, float* __restrict__ post) {
    constexpr int K = 2 * HC;
    __shared__ float red[8][K + 1], sh[5];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    const float* xrow = x + size_t(row) * HC * H;
    float v[K + 1]{};
    for (int i = tid; i < HC * H; i += 256) {
        const float xv = xrow[i];
        v[K] = fmaf(xv, xv, v[K]);
#pragma unroll
        for (int k = 0; k < K; ++k) v[k] = fmaf(fn[size_t(k) * HC * H + i], xv, v[k]);
    }
    block_sum_256<K + 1>(v, &red[0][0]);
    if (tid == 0) {
        const float d = rsqrtf(v[K] / float(HC * H) + eps);
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            sh[k] = d_sigmoid(v[k] * d * scale[0] + base[k]) + hc_eps;
            post[size_t(row) * HC + k] = mag * d_sigmoid(v[HC + k] * d * scale[1] + base[HC + k]) + hc_eps;
        }
    }
    __syncthreads();
    float craw[12], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        float c = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) c = fmaf(sh[k], xrow[size_t(k) * H + j], c);
        craw[i] = c;
        ss = fmaf(c, c, ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[0][tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[0][w];
        sh[0] = rsqrtf(s / float(H) + eps);
    }
    __syncthreads();
    const float d2 = sh[0];
    float* out = cur + size_t(row) * H;
#pragma unroll
    for (int i = 0; i < 12; ++i) out[tid + 256 * i] = craw[i] * d2 * an[tid + 256 * i];
}

__global__ void __launch_bounds__(256) pf_norm_qr_to_f16_kernel(
        float* __restrict__ qr, const float* __restrict__ w, float eps,
        uint16_t* __restrict__ qr16, int ld_qr16) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x);
    float* row = qr + size_t(blockIdx.x) * Qr;
    uint16_t* row16 = qr16 + size_t(blockIdx.x) * ld_qr16;
    float vals[4], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = row[tid + 256 * i];
        ss = fmaf(vals[i], vals[i], ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(Qr) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float nv = vals[i] * d * w[tid + 256 * i];
        row[tid + 256 * i] = nv;
        row16[tid + 256 * i] = f16b(nv);
    }
}

__global__ void __launch_bounds__(256) pf_norm_ihc_add_kernel(
        const float* __restrict__ att, const float* __restrict__ an_post, float eps,
        float* __restrict__ x, const float* __restrict__ post) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    const float* a = att + size_t(row) * H;
    float an[12], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        an[i] = a[tid + 256 * i];
        ss = fmaf(an[i], an[i], ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) an[i] *= d * an_post[tid + 256 * i];
    float* xt = x + size_t(row) * HC * H;
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        const float pk = post[size_t(row) * HC + k];
#pragma unroll
        for (int i = 0; i < 12; ++i)
            xt[size_t(k) * H + tid + 256 * i] = fmaf(pk, an[i], xt[size_t(k) * H + tid + 256 * i]);
    }
}

__global__ void __launch_bounds__(256) pf_post_ffn_kernel(
        const float* __restrict__ y, const float* __restrict__ sh, const float* __restrict__ fn_post,
        float eps, float* __restrict__ x, const float* __restrict__ post) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    const float* yr = y + size_t(row) * H;
    const float* shr = sh ? (sh + size_t(row) * H) : nullptr;
    float yn[12], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        const float v = shr ? (yr[j] + shr[j]) : yr[j];
        yn[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) yn[i] *= d * fn_post[tid + 256 * i];
    float* xt = x + size_t(row) * HC * H;
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        const float pk = post[size_t(row) * HC + k];
#pragma unroll
        for (int i = 0; i < 12; ++i)
            xt[size_t(k) * H + tid + 256 * i] = fmaf(pk, yn[i], xt[size_t(k) * H + tid + 256 * i]);
    }
}

__global__ void pf_swiglu_f16_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                     uint16_t* __restrict__ out16, int ld_out, int m, int n) {
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int row = int(blockIdx.y);
    if (row >= m || j >= n) return;
    const float gv = g[size_t(row) * n + j];
    const float val = gv * d_sigmoid(gv) * u[size_t(row) * n + j];
    out16[size_t(row) * ld_out + j] = f16b(val);
}

__global__ void __launch_bounds__(256) pf_engram_gate_add_kernel(
        const float* __restrict__ kv, const float* __restrict__ ekvb,
        const float* __restrict__ epg, const float* __restrict__ eg, const float* __restrict__ ehs,
        const uint8_t* __restrict__ active, float* __restrict__ x) {
    constexpr float e_eps = FLT_EPSILON;
    __shared__ float red[8][3];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    if (!active[row]) return;
    const float* kvt = kv + size_t(row) * (HC + 1) * H;
    float* xt = x + size_t(row) * HC * H;
    float v[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int idx = HC * H + tid + 256 * i;
        const float v0 = kvt[idx] + (ekvb ? ekvb[idx] : 0.0f);
        v[0] = fmaf(v0, v0, v[0]);
    }
    block_sum_256<3>(v, &red[0][0]);
    const float dv = rsqrtf(v[0] / float(H) + e_eps);
    float val[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int idx = HC * H + tid + 256 * i;
        val[i] = (kvt[idx] + (ekvb ? ekvb[idx] : 0.0f)) * dv * epg[tid + 256 * i];
    }
    for (int k = 0; k < HC; ++k) {
        const float* key = kvt + size_t(k) * H;
        const float* kb = ekvb ? (ekvb + size_t(k) * H) : nullptr;
        float* stream = xt + size_t(k) * H;
        v[0] = v[1] = v[2] = 0.0f;
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int j = tid + 256 * i;
            const float kj = key[j] + (kb ? kb[j] : 0.0f);
            const float sj = stream[j];
            v[0] = fmaf(kj, kj, v[0]);
            v[1] = fmaf(sj, sj, v[1]);
            v[2] = fmaf(kj * sj, eg[size_t(k) * H + j], v[2]);
        }
        block_sum_256<3>(v, &red[0][0]);
        const float d = rsqrtf(v[0] / float(H) + e_eps) * rsqrtf(v[1] / float(H) + e_eps) / sqrtf(float(H));
        const float score = v[2] * d;
        const float gate = d_sigmoid(copysignf(sqrtf(fmaxf(1.0e-6f, fabsf(score))), score));
#pragma unroll
        for (int i = 0; i < 12; ++i)
            stream[tid + 256 * i] = fmaf(val[i], gate + ehs[size_t(k) * H + tid + 256 * i], stream[tid + 256 * i]);
    }
}

// =====================================================================================================
//  Dense EXL3 K5 / K3 mul1 128x128 tile reconstruction into [N_stored, ldw] FP16 slab
// =====================================================================================================

__device__ __forceinline__ uint16_t pf_read_window(const uint16_t* __restrict__ tw, int pos, int bits, int frac = 0) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(tw);
    const int nw = 8 * bits + 4 * frac;
    const int b0 = (pos + 1) * bits + frac * ((pos + 1) / 2) - 16 + nw * 32;
    const int b2 = b0 + 16;
    const int i0r = b0 >> 5, i1r = (b2 - 1) >> 5;
    const int s1 = (i1r + 1) * 32 - b2;
    const uint32_t a = p32[i0r % nw], b = p32[i1r % nw];
    const uint64_t both = (uint64_t(a) << 32) | uint64_t(b);
    return uint16_t((both >> s1) & 0xFFFFu);
}

__device__ __forceinline__ float pf_decode_mul1_f32(uint16_t w) {
    const uint32_t x = uint32_t(w) * 0x83DCD12Du;
    const uint32_t s = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24) + 0x6400u;
    const float h = dh2f(uint16_t(s));
    return dh2f(f16b(__fmaf_rn(h, dh2f(0x1EEEu), dh2f(0xC931u))));
}

// Reconstructs a [ki*16, nj*16] mul1 trellis linear (including suh, svh, and both 128-point Hadamards)
// into row-major W [nj*16, ldw] FP16 so kernel_bk64 consumes W directly.
// Uses XOR column swizzling `c ^ (r & 31)` inside `float tile[128][128]` (64 KiB exact) so both H128
// butterflies AND the transposed coalesced global store run with zero LDS bank conflicts.
__global__ void __launch_bounds__(512) hy4_recon_tile_kernel(
        const uint16_t* __restrict__ trellis, const uint16_t* __restrict__ suh,
        const uint16_t* __restrict__ svh, int ki, int nj, int bits, int frac,
        uint16_t* __restrict__ slab, int ldw) {
    (void)ki;
    __shared__ float tile[kHad][kHad];
    const int words = 16 * bits + 8 * frac;
    const int t = int(threadIdx.x);

    for (int base = 0; base < 64; base += 2) {
        const int sub = base + (t >> 8);
        const int pos = t & 255;
        const int i = int(blockIdx.y) * 8 + (sub >> 3);
        const int j = int(blockIdx.x) * 8 + (sub & 7);
        const uint16_t* tw = trellis + size_t(i * nj + j) * words;
        const int g = pos >> 3, s = pos & 7;
        const int r0_sub = (g & 3) * 2, c0_sub = g >> 2;
        const int r = (sub >> 3) * 16 + r0_sub + ((s & 3) >= 2 ? 8 : 0) + (s & 1);
        const int c = (sub & 7) * 16 + c0_sub + (s >= 4 ? 8 : 0);
        tile[r][c ^ (r & 31)] = pf_decode_mul1_f32(pf_read_window(tw, pos, bits, frac));
    }
    __syncthreads();

    // Input-axis 128-point Hadamard butterfly
    for (int step = 1; step < kHad; step <<= 1) {
        for (int idx = t; idx < kHad * kHad; idx += 512) {
            const int r = idx >> 7, c = idx & 127;
            if ((r & step) == 0) {
                const int r2 = r | step;
                const float a = tile[r][c ^ (r & 31)];
                const float b = tile[r2][c ^ (r2 & 31)];
                tile[r][c ^ (r & 31)] = a + b;
                tile[r2][c ^ (r2 & 31)] = a - b;
            }
        }
        __syncthreads();
    }
    for (int idx = t; idx < kHad * kHad; idx += 512) {
        const int r = idx >> 7, c = idx & 127;
        tile[r][c ^ (r & 31)] *= kUnit;
    }
    __syncthreads();

    // Output-axis 128-point Hadamard butterfly
    for (int step = 1; step < kHad; step <<= 1) {
        for (int idx = t; idx < kHad * kHad; idx += 512) {
            const int r = idx >> 7, c = idx & 127;
            if ((c & step) == 0) {
                const int c2 = c | step;
                const float a = tile[r][c ^ (r & 31)];
                const float b = tile[r][c2 ^ (r & 31)];
                tile[r][c ^ (r & 31)] = a + b;
                tile[r][c2 ^ (r & 31)] = a - b;
            }
        }
        __syncthreads();
    }

    // Coalesced transposed write to slab[(c0 + c) * ldw + (r0 + r)]
    const int r0 = int(blockIdx.y) * kHad;
    const int c0 = int(blockIdx.x) * kHad;
    for (int idx = t; idx < kHad * kHad; idx += 512) {
        const int c = idx >> 7;   // output row within 128-tile (uniform across 32-lane wave)
        const int r = idx & 127;  // input col within 128-tile (contiguous across 32-lane wave)
        const float val = ((tile[r][c ^ (r & 31)] * kUnit) * dh2f(suh[r0 + r])) * dh2f(svh[c0 + c]);
        slab[size_t(c0 + c) * ldw + (r0 + r)] = f16b(val);
    }
}

// Dequantizes Planar Q8_0 [rows, cols] into FP16 slab [rows, ldw] (for Engram ekv [15360, 1536]).
__global__ void dequant_q8_planar_f16_kernel(const uint8_t* __restrict__ q8_base, int rows, int cols,
                                             uint16_t* __restrict__ slab, int ldw) {
    const int col8 = int(blockIdx.x) * 64 + (int(threadIdx.x) & 63);
    const int row = int(blockIdx.y) * 4 + (int(threadIdx.x) >> 6);
    if (row >= rows || col8 * 8 >= cols) return;
    const int c = col8 * 8;
    const int nb = cols >> 5;
    const int8_t* codes = reinterpret_cast<const int8_t*>(q8_base + size_t(row) * cols + c);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(q8_base + size_t(rows) * cols) + size_t(row) * nb;
    const float sc = dh2f(scales[c >> 5]);
    const int2 qv = *reinterpret_cast<const int2*>(codes);
    const int8_t b[8] = {
        int8_t(qv.x & 0xFF), int8_t((qv.x >> 8) & 0xFF), int8_t((qv.x >> 16) & 0xFF), int8_t((qv.x >> 24) & 0xFF),
        int8_t(qv.y & 0xFF), int8_t((qv.y >> 8) & 0xFF), int8_t((qv.y >> 16) & 0xFF), int8_t((qv.y >> 24) & 0xFF),
    };
    uint16_t h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = f16b(float(b[i]) * sc);
    *reinterpret_cast<uint4*>(slab + size_t(row) * ldw + c) = *reinterpret_cast<const uint4*>(h);
}

// =====================================================================================================
//  RDNA3 BK=64 Grouped WMMA GEMM: Y[m, n] = scale * sum_k X[m, k] * W[n, k]
//  BM = 128, BN = 256, BK = 64, LDK = 72 (54 KiB LDS, 12 named prefetch VGPR uint4s, GM = 8 L2 group)
// =====================================================================================================

template <bool BF16, bool HAS_SCALE, typename OutT = float>
__global__ void __launch_bounds__(256) hy4_kernel_bk64(
        const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, OutT* __restrict__ Y,
        int M, int N, int K, int ldy, int ldx, int ldw, float scale) {
    constexpr int BM = 128, BN = 256, WN = 64, BK64 = 64, LDK64 = BK64 + 8, GM = 8;
    __shared__ __align__(16) uint16_t sA[BM][LDK64];
    __shared__ __align__(16) uint16_t sB[BN][LDK64];

    const int tid = int(threadIdx.x), lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN, b = int(blockIdx.x);
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM;
    const int n0 = ((b % (GM * num_n)) / gsize) * BN;
    const int sr = tid >> 3, sq = tid & 7; // 32 rows per pass, 8 x 8 halves per row

    auto ldA = [&](int k0, int r) -> uint4 {
        const int mr = min(m0 + r, M - 1);
        return *reinterpret_cast<const uint4*>(X + size_t(mr) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int nr = min(n0 + r, N - 1);
        return *reinterpret_cast<const uint4*>(W + size_t(nr) * ldw + k0 + 8 * sq);
    };

    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr);       ra1 = ldA(k0, sr + 32);  ra2 = ldA(k0, sr + 64);  ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr);       rb1 = ldB(k0, sr + 32);  rb2 = ldB(k0, sr + 64);  rb3 = ldB(k0, sr + 96);
        rb4 = ldB(k0, sr + 128); rb5 = ldB(k0, sr + 160); rb6 = ldB(k0, sr + 192); rb7 = ldB(k0, sr + 224);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0;
        *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2;
        *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
        *reinterpret_cast<uint4*>(&sB[sr + 128][8 * sq]) = rb4;
        *reinterpret_cast<uint4*>(&sB[sr + 160][8 * sq]) = rb5;
        *reinterpret_cast<uint4*>(&sB[sr + 192][8 * sq]) = rb6;
        *reinterpret_cast<uint4*>(&sB[sr + 224][8 * sq]) = rb7;
    };

    f8_vec acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8_vec{0, 0, 0, 0, 0, 0, 0, 0};

    load(0);
    store();
    __syncthreads();

    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            if constexpr (BF16) {
                const bf16_vec a0 = load_frag_bf16(&sA[ar][ks]);
                const bf16_vec a1 = load_frag_bf16(&sA[ar + 16][ks]);
                const bf16_vec a2 = load_frag_bf16(&sA[ar + 32][ks]);
                const bf16_vec a3 = load_frag_bf16(&sA[ar + 48][ks]);
                const bf16_vec b0 = load_frag_bf16(&sB[br][ks]);
                const bf16_vec b1 = load_frag_bf16(&sB[br + 16][ks]);
                const bf16_vec b2 = load_frag_bf16(&sB[br + 32][ks]);
                const bf16_vec b3 = load_frag_bf16(&sB[br + 48][ks]);
                acc[0][0] = wmma_bf16(a0, b0, acc[0][0]); acc[0][1] = wmma_bf16(a0, b1, acc[0][1]);
                acc[0][2] = wmma_bf16(a0, b2, acc[0][2]); acc[0][3] = wmma_bf16(a0, b3, acc[0][3]);
                acc[1][0] = wmma_bf16(a1, b0, acc[1][0]); acc[1][1] = wmma_bf16(a1, b1, acc[1][1]);
                acc[1][2] = wmma_bf16(a1, b2, acc[1][2]); acc[1][3] = wmma_bf16(a1, b3, acc[1][3]);
                acc[2][0] = wmma_bf16(a2, b0, acc[2][0]); acc[2][1] = wmma_bf16(a2, b1, acc[2][1]);
                acc[2][2] = wmma_bf16(a2, b2, acc[2][2]); acc[2][3] = wmma_bf16(a2, b3, acc[2][3]);
                acc[3][0] = wmma_bf16(a3, b0, acc[3][0]); acc[3][1] = wmma_bf16(a3, b1, acc[3][1]);
                acc[3][2] = wmma_bf16(a3, b2, acc[3][2]); acc[3][3] = wmma_bf16(a3, b3, acc[3][3]);
            } else {
                const h16_vec a0 = load_frag_f16(&sA[ar][ks]);
                const h16_vec a1 = load_frag_f16(&sA[ar + 16][ks]);
                const h16_vec a2 = load_frag_f16(&sA[ar + 32][ks]);
                const h16_vec a3 = load_frag_f16(&sA[ar + 48][ks]);
                const h16_vec b0 = load_frag_f16(&sB[br][ks]);
                const h16_vec b1 = load_frag_f16(&sB[br + 16][ks]);
                const h16_vec b2 = load_frag_f16(&sB[br + 32][ks]);
                const h16_vec b3 = load_frag_f16(&sB[br + 48][ks]);
                acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[0][1] = wmma_f16(a0, b1, acc[0][1]);
                acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[0][3] = wmma_f16(a0, b3, acc[0][3]);
                acc[1][0] = wmma_f16(a1, b0, acc[1][0]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
                acc[1][2] = wmma_f16(a1, b2, acc[1][2]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
                acc[2][0] = wmma_f16(a2, b0, acc[2][0]); acc[2][1] = wmma_f16(a2, b1, acc[2][1]);
                acc[2][2] = wmma_f16(a2, b2, acc[2][2]); acc[2][3] = wmma_f16(a2, b3, acc[2][3]);
                acc[3][0] = wmma_f16(a3, b0, acc[3][0]); acc[3][1] = wmma_f16(a3, b1, acc[3][1]);
                acc[3][2] = wmma_f16(a3, b2, acc[3][2]); acc[3][3] = wmma_f16(a3, b3, acc[3][3]);
            }
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + wmma_row(e, hi);
                if (m < M) {
                    const float val = HAS_SCALE ? (acc[i][j][e] * scale) : acc[i][j][e];
                    if constexpr (std::is_same_v<OutT, uint16_t>)
                        Y[size_t(m) * ldy + n] = bf16b(val);
                    else
                        Y[size_t(m) * ldy + n] = val;
                }
            }
        }
}

inline void launch_gemm_bk64_f16(const uint16_t* X, int ldx, const uint16_t* W, int ldw,
                                 float* Y, int ldy, int M, int N, int K, hipStream_t st) {
    const unsigned blocks = unsigned(((M + 127) / 128) * ((N + 255) / 256));
    hy4_kernel_bk64<false, false><<<blocks, 256, 0, st>>>(X, W, Y, M, N, K, ldy, ldx, ldw, 1.0f);
}

inline void launch_gemm_bk64_bf16(const uint16_t* X, int ldx, const uint16_t* W, int ldw,
                                  float* Y, int ldy, int M, int N, int K, float scale, hipStream_t st) {
    const unsigned blocks = unsigned(((M + 127) / 128) * ((N + 255) / 256));
    if (scale == 1.0f)
        hy4_kernel_bk64<true, false><<<blocks, 256, 0, st>>>(X, W, Y, M, N, K, ldy, ldx, ldw, 1.0f);
    else
        hy4_kernel_bk64<true, true><<<blocks, 256, 0, st>>>(X, W, Y, M, N, K, ldy, ldx, ldw, scale);
}

inline void launch_trellis_bk64(const hy4g::Lin& L, const uint16_t* X16, int ldx,
                                uint16_t* w_slab, float* Y, int ldy, int M, hipStream_t st) {
    const int K = L.ki * 16;
    const int N_stored = L.nj * 16;
    const int ldw = padded_ld(K);
    hy4_recon_tile_kernel<<<dim3(unsigned(L.nj / 8), unsigned(L.ki / 8), 1), 512, 0, st>>>(
        L.trellis, L.suh, L.svh, L.ki, L.nj, L.bits, L.frac, w_slab, ldw);
    (void)N_stored;
    launch_gemm_bk64_f16(X16, ldx, w_slab, ldw, Y, ldy, M, L.out, K, st);
}

inline void launch_trellis_bk64_bf16_out(const hy4g::Lin& L, const uint16_t* X16, int ldx,
                                         uint16_t* w_slab, uint16_t* Y_bf16, int ldy, int M, hipStream_t st) {
    const int K = L.ki * 16;
    const int ldw = padded_ld(K);
    hy4_recon_tile_kernel<<<dim3(unsigned(L.nj / 8), unsigned(L.ki / 8), 1), 512, 0, st>>>(
        L.trellis, L.suh, L.svh, L.ki, L.nj, L.bits, L.frac, w_slab, ldw);
    const unsigned blocks = unsigned(((M + 127) / 128) * ((L.out + 255) / 256));
    hy4_kernel_bk64<false, false, uint16_t><<<blocks, 256, 0, st>>>(
        X16, w_slab, Y_bf16, M, L.out, K, ldy, ldx, ldw, 1.0f);
}

// =====================================================================================================
//  Batched Strided Per-Head Planar Q8_0 64x64 4-Wave WMMA (k_b [heads, 512, 192], v_b [heads, 256, 512])
//  Grid: (N / 64, (M + 63) / 64, heads), Block: 128 threads (4 waves), BK = 32 (1 Q8_0 scale block)
// =====================================================================================================

template <bool WRITE_F16, bool FUSE_GATE, typename GateT = float>
__global__ void __launch_bounds__(128) q8_batched_wmma_64x64_4w(
        const uint8_t* __restrict__ q8_base, int N, int K,
        const float* __restrict__ X, int x_tok_stride, int x_head_stride,
        const GateT* __restrict__ gate, int gate_tok_stride,
        float* __restrict__ Y_f32, uint16_t* __restrict__ Y_f16, int ldy, int M) {
    constexpr int BK = 32, LDK = BK + 8; // 40 halves = 80 bytes (16-byte aligned, bank-conflict-free)
    __shared__ __align__(16) uint16_t sA[64][LDK];
    __shared__ __align__(16) uint16_t sB[64][LDK];

    const int n0 = int(blockIdx.x) * 64;
    const int m0 = int(blockIdx.y) * 64;
    const int h = int(blockIdx.z);
    if (m0 >= M || n0 >= N) return;

    const int tid = int(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;

    const int nb = K >> 5;
    const size_t head_bytes = size_t(N) * K + size_t(N) * nb * sizeof(uint16_t);
    const uint8_t* wm = q8_base + size_t(h) * head_bytes;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(wm + size_t(N) * K);

    f8_vec acc0{0, 0, 0, 0, 0, 0, 0, 0};
    f8_vec acc1{0, 0, 0, 0, 0, 0, 0, 0};
    f8_vec acc2{0, 0, 0, 0, 0, 0, 0, 0};
    f8_vec acc3{0, 0, 0, 0, 0, 0, 0, 0};

    const int b_row = tid >> 1;          // 0..63
    const int b_col = (tid & 1) << 4;    // 0 or 16
    const int actual_n = n0 + b_row;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load A [64, 32] from strided float X -> FP16 sA (128 threads x 4 passes x float4 = 2048 floats)
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + 128 * p; // 0..511
            const int r = idx >> 3;        // 0..63
            const int c4 = (idx & 7) << 2; // 0..28
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m0 + r < M) {
                xv = *reinterpret_cast<const float4*>(
                    X + size_t(m0 + r) * x_tok_stride + size_t(h) * x_head_stride + k0 + c4);
            }
            const uint2 pk = make_uint2(uint32_t(f16b(xv.x)) | (uint32_t(f16b(xv.y)) << 16),
                                        uint32_t(f16b(xv.z)) | (uint32_t(f16b(xv.w)) << 16));
            *reinterpret_cast<uint2*>(&sA[r][c4]) = pk;
        }

        // Dequantize B [64, 32] from Planar Q8_0 -> FP16 sB (16 int8 codes + 1 fp16 scale per thread)
        uint4 q16 = make_uint4(0, 0, 0, 0);
        float sc = 0.0f;
        if (actual_n < N) {
            q16 = *reinterpret_cast<const uint4*>(wm + size_t(actual_n) * K + k0 + b_col);
            sc = dh2f(scales[size_t(actual_n) * nb + (k0 >> 5)]);
        }
        const uint32_t qw[4] = {q16.x, q16.y, q16.z, q16.w};
        uint16_t hw[16];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int byte_i = 0; byte_i < 4; ++byte_i) {
                const int8_t code = int8_t((qw[w] >> (8 * byte_i)) & 0xFFu);
                hw[4 * w + byte_i] = f16b(float(code) * sc);
            }
        }
        *reinterpret_cast<uint4*>(&sB[b_row][b_col]) = *reinterpret_cast<const uint4*>(&hw[0]);
        *reinterpret_cast<uint4*>(&sB[b_row][b_col + 8]) = *reinterpret_cast<const uint4*>(&hw[8]);

        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16_vec a = load_frag_f16(&sA[wave * 16 + l16][ks]);
            const h16_vec b0 = load_frag_f16(&sB[0 + l16][ks]);
            const h16_vec b1 = load_frag_f16(&sB[16 + l16][ks]);
            const h16_vec b2 = load_frag_f16(&sB[32 + l16][ks]);
            const h16_vec b3 = load_frag_f16(&sB[48 + l16][ks]);
            acc0 = wmma_f16(a, b0, acc0);
            acc1 = wmma_f16(a, b1, acc1);
            acc2 = wmma_f16(a, b2, acc2);
            acc3 = wmma_f16(a, b3, acc3);
        }
        __syncthreads();
    }

    auto store_sub = [&](const f8_vec& acc, int n_sub) {
        const int out_n = n_sub + l16;
        if (out_n >= N) return;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_m = m0 + wave * 16 + wmma_row(e, hi);
            if (out_m < M) {
                float val = acc[e];
                if constexpr (FUSE_GATE) {
                    const auto gv = gate[size_t(out_m) * gate_tok_stride + size_t(h) * N + out_n];
                    const float gf = std::is_same_v<GateT, uint16_t> ? dbf2f(uint16_t(gv)) : float(gv);
                    val *= d_sigmoid(gf);
                }
                if constexpr (WRITE_F16) {
                    Y_f16[size_t(out_m) * ldy + size_t(h) * N + out_n] = f16b(val);
                } else {
                    Y_f32[size_t(out_m) * ldy + size_t(h) * N + out_n] = val;
                }
            }
        }
    };
    store_sub(acc0, n0 + 0);
    store_sub(acc1, n0 + 16);
    store_sub(acc2, n0 + 32);
    store_sub(acc3, n0 + 48);
}

} // namespace strata::hy4p::detail
