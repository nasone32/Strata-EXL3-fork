#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "strata/kernels/gfx_arch.hpp"

namespace strata::m5_pf {

using m5_f8  = float __attribute__((ext_vector_type(8)));
using m5_h16 = _Float16 __attribute__((ext_vector_type(16)));
using m5_h8  = _Float16 __attribute__((ext_vector_type(8)));
using m5_bf16 = __bf16;
using m5_bf16x16 = __bf16 __attribute__((ext_vector_type(16)));
using m5_bf16x8  = __bf16 __attribute__((ext_vector_type(8)));

struct M5ExpertMatDev {
    const uint32_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    int ki;
    int nj;
    int words;
};

__device__ __forceinline__ float m5_shfl_xor_f32(float v, int lane_mask, int width = 32) {
    return __shfl_xor_sync(0xffffffffu, v, lane_mask, width);
}
__device__ __forceinline__ float m5_shfl_down_f32(float v, int delta, int width = 32) {
    return __shfl_down_sync(0xffffffffu, v, delta, width);
}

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

__device__ __forceinline__ uint32_t m5_extract_u32_msb(uint32_t w0, uint32_t w1, uint32_t w2, int d) {
    if (d == 0) return w0;
    if (d < 32) {
        return __builtin_amdgcn_alignbit(w0, w1, 32 - d);
    }
    if (d == 32) return w1;
    return __builtin_amdgcn_alignbit(w1, w2, 64 - d);
}

template <int WORDS>
__device__ __forceinline__ void m5_prep_lane8(int lane, int& i0, int& i1, int& i2, int& d_base) {
    static_assert(WORDS == 48 || WORDS == 56 || WORDS == 64 || WORDS == 80 || WORDS == 96 || WORDS == 112 || WORDS == 128, "unsupported rate");
    constexpr int nwu = WORDS >> 1;
    constexpr int nbits = WORDS << 4;
    constexpr int rate_x2 = WORDS >> 3;
    const uint32_t t0 = (uint32_t)(lane << 3);
    uint32_t p0 = (((t0 + 1u) * (uint32_t)rate_x2) >> 1) + (uint32_t)nbits - 16u;
    if (p0 >= (uint32_t)nbits) p0 -= (uint32_t)nbits;
    i0 = (int)(p0 >> 5);
    i1 = (i0 + 1 == nwu) ? 0 : i0 + 1;
    i2 = (i1 + 1 == nwu) ? 0 : i1 + 1;
    d_base = (int)(p0 & 31u);
}

template <int WORDS>
__device__ __forceinline__ void m5_decode_lane8_f16(
    uint32_t w0, uint32_t w1, uint32_t w2, int d_base, _Float16 out[8]) {
    if constexpr (WORDS == 48) {
        const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
        const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 12);
        out[0] = (_Float16)m5_decode_mul24_state(r0 >> 16);
        out[1] = (_Float16)m5_decode_mul24_state(r0 >> 13);
        out[2] = (_Float16)m5_decode_mul24_state(r0 >> 10);
        out[3] = (_Float16)m5_decode_mul24_state(r0 >> 7);
        out[4] = (_Float16)m5_decode_mul24_state(r1 >> 16);
        out[5] = (_Float16)m5_decode_mul24_state(r1 >> 13);
        out[6] = (_Float16)m5_decode_mul24_state(r1 >> 10);
        out[7] = (_Float16)m5_decode_mul24_state(r1 >> 7);
    } else if constexpr (WORDS == 56) {
        const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
        const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 14);
        out[0] = (_Float16)m5_decode_mul24_state(r0 >> 16);
        out[1] = (_Float16)m5_decode_mul24_state(r0 >> 12);
        out[2] = (_Float16)m5_decode_mul24_state(r0 >> 9);
        out[3] = (_Float16)m5_decode_mul24_state(r0 >> 5);
        out[4] = (_Float16)m5_decode_mul24_state(r1 >> 16);
        out[5] = (_Float16)m5_decode_mul24_state(r1 >> 12);
        out[6] = (_Float16)m5_decode_mul24_state(r1 >> 9);
        out[7] = (_Float16)m5_decode_mul24_state(r1 >> 5);
    } else {
        const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
        const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 18);
        const uint32_t r2 = m5_extract_u32_msb(w0, w1, w2, d_base + 36);
        out[0] = (_Float16)m5_decode_mul24_state(r0 >> 16);
        out[1] = (_Float16)m5_decode_mul24_state(r0 >> 10);
        out[2] = (_Float16)m5_decode_mul24_state(r0 >> 4);
        out[3] = (_Float16)m5_decode_mul24_state(r1 >> 16);
        out[4] = (_Float16)m5_decode_mul24_state(r1 >> 10);
        out[5] = (_Float16)m5_decode_mul24_state(r1 >> 4);
        out[6] = (_Float16)m5_decode_mul24_state(r2 >> 16);
        out[7] = (_Float16)m5_decode_mul24_state(r2 >> 10);
    }
}

__device__ __forceinline__ m5_f8 m5_wmma_f16(m5_h16 a, m5_h16 b, m5_f8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int hi = (threadIdx.x >> 4) & 1;
    uint32_t au[8], bu[8];
    __builtin_memcpy(au, &a, sizeof(au));
    __builtin_memcpy(bu, &b, sizeof(bu));
    const uint32_t a4[4] = {hi ? au[4] : au[0], hi ? au[5] : au[1], hi ? au[6] : au[2], hi ? au[7] : au[3]};
    const uint32_t b4[4] = {hi ? bu[4] : bu[0], hi ? bu[5] : bu[1], hi ? bu[6] : bu[2], hi ? bu[7] : bu[3]};
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
        __builtin_bit_cast(m5_h8, a4), __builtin_bit_cast(m5_h8, b4), c);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ m5_f8 m5_wmma_bf16(m5_bf16x16 a, m5_bf16x16 b, m5_f8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int hi = (threadIdx.x >> 4) & 1;
    uint32_t au[8], bu[8];
    __builtin_memcpy(au, &a, sizeof(au));
    __builtin_memcpy(bu, &b, sizeof(bu));
    const uint32_t a4[4] = {hi ? au[4] : au[0], hi ? au[5] : au[1], hi ? au[6] : au[2], hi ? au[7] : au[3]};
    const uint32_t b4[4] = {hi ? bu[4] : bu[0], hi ? bu[5] : bu[1], hi ? bu[6] : bu[2], hi ? bu[7] : bu[3]};
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(m5_bf16x8, a4), __builtin_bit_cast(m5_bf16x8, b4), c);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ m5_h16 m5_frag_h16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(m5_h16, w);
}

__device__ __forceinline__ m5_bf16x16 m5_frag_bf16(const m5_bf16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(m5_bf16x16, w);
}

__device__ __forceinline__ uint16_t m5_f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float m5_bf16_round(float f) {
    return __uint_as_float((uint32_t)m5_f32_to_bf16_rn(f) << 16);
}

template <int WORDS, int BM = 64>
__global__ void __launch_bounds__(128) k_m5_exl3_wmma_direct(
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ x16,
    float* __restrict__ partial,
    int rows, int Kpad, int Npad, int nj) {
    static_assert(BM == 64 || BM == 32, "supported BM");
    constexpr int nwu = WORDS >> 1;
    constexpr int LDK = 16 + 8;
    alignas(16) __shared__ _Float16 sB[2][64][LDK];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int nt_base = blockIdx.x * 4;
    const int row0 = blockIdx.y * BM;
    const int ki = Kpad >> 4;

    int i0, i1, i2, d_base;
    m5_prep_lane8<WORDS>(lane, i0, i1, i2, d_base);
    [[maybe_unused]] const int col = l16;
    [[maybe_unused]] const int ri0 = hi << 3;

    const int m_wave = (BM == 64) ? (wid * 16) : ((wid & 1) * 16);
    const int n_off  = (BM == 64) ? 0 : ((wid >> 1) * 32);
    constexpr int N_SUB = (BM == 64) ? 4 : 2;

    m5_f8 acc[N_SUB];
#pragma unroll
    for (int j = 0; j < N_SUB; ++j) acc[j] = m5_f8{0, 0, 0, 0, 0, 0, 0, 0};

    const uint32_t* t_ptr = trellis + (size_t)(nt_base + wid) * nwu;
    const int stride_kt = nj * nwu;
    uint32_t nw0 = __builtin_nontemporal_load(t_ptr + i0);
    uint32_t nw1 = __builtin_nontemporal_load(t_ptr + i1);
    uint32_t nw2 = __builtin_nontemporal_load(t_ptr + i2);

#ifdef STRATA_M5_TURBO
    m5_mul1::store_tile<WORDS>(&sB[0][wid*16],lane,nw0,nw1,nw2,d_base);
#else
    _Float16 q[8];
    m5_decode_lane8_f16<WORDS>(nw0, nw1, nw2, d_base, q);
    *reinterpret_cast<uint4*>(&sB[0][wid * 16 + col][ri0]) = *reinterpret_cast<const uint4*>(q);
#endif
    __syncthreads();

    int buf = 0;
    const int m_row = row0 + m_wave + l16;
    const bool valid_m = (m_row < rows);
    const uint16_t* xp = x16 + (size_t)(valid_m ? m_row : 0) * Kpad;

    for (int kt = 0; kt < ki; ++kt) {
        const bool more = (kt + 1 < ki);
        if (more) {
            const uint32_t* nt_ptr = t_ptr + stride_kt;
            nw0 = __builtin_nontemporal_load(nt_ptr + i0);
            nw1 = __builtin_nontemporal_load(nt_ptr + i1);
            nw2 = __builtin_nontemporal_load(nt_ptr + i2);
        }
        m5_h16 a_frag = valid_m ? m5_frag_h16(reinterpret_cast<const _Float16*>(xp + kt * 16))
                                : m5_h16{0};
        m5_h16 b_frag[N_SUB];
#pragma unroll
        for (int j = 0; j < N_SUB; ++j)
            b_frag[j] = m5_frag_h16(&sB[buf][n_off + j * 16 + l16][0]);
#if defined(__HIP_PLATFORM_AMD__)
        __builtin_amdgcn_s_setprio(1);
#endif
#pragma unroll
        for (int j = 0; j < N_SUB; ++j)
            acc[j] = m5_wmma_f16(a_frag, b_frag[j], acc[j]);
#if defined(__HIP_PLATFORM_AMD__)
        __builtin_amdgcn_s_setprio(0);
#endif
        if (more) {
            const int nb = buf ^ 1;
#ifdef STRATA_M5_TURBO
            m5_mul1::store_tile<WORDS>(&sB[nb][wid*16],lane,nw0,nw1,nw2,d_base);
#else
            m5_decode_lane8_f16<WORDS>(nw0, nw1, nw2, d_base, q);
            *reinterpret_cast<uint4*>(&sB[nb][wid * 16 + col][ri0]) = *reinterpret_cast<const uint4*>(q);
#endif
            __syncthreads();
            buf = nb;
            t_ptr += stride_kt;
        }
    }

#pragma unroll
    for (int j = 0; j < N_SUB; ++j) {
        const int out_n = nt_base * 16 + n_off + j * 16 + l16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_m = row0 + m_wave + strata::kernels::rdna_wmma_row(e, hi);
            if (out_m < rows) {
                partial[(size_t)out_m * Npad + out_n] = acc[j][e];
            }
        }
    }
}

template <int WORDS, int BM = 32>
__global__ void __launch_bounds__(128) k_m5_exl3_grouped_wmma_direct(
    const M5ExpertMatDev* __restrict__ mats,
    const int32_t* __restrict__ sb_expert,
    const int32_t* __restrict__ sb_start,
    const int32_t* __restrict__ sb_rows,
    const int32_t* __restrict__ sb_count,
    const uint16_t* __restrict__ x16,
    float* __restrict__ partial,
    int Kpad, int Npad, int nj) {
    static_assert(BM == 16 || BM == 32 || BM == 64, "supported grouped BM");
    constexpr int nwu = WORDS >> 1;
    constexpr int LDK = 16 + 8;
    alignas(16) __shared__ _Float16 sB[2][64][LDK];

    const int sb = blockIdx.y;
    if (sb >= *sb_count) return;
    const int e = sb_expert[sb];
    const int group_start = sb_start[sb];
    const int nrows = sb_rows[sb];
    const M5ExpertMatDev* mp = &mats[e];
    const uint32_t* tr = mp->trellis;
    const int ki = mp->ki;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int nt_base = blockIdx.x * 4;
    [[maybe_unused]] const int col = l16;
    [[maybe_unused]] const int ri0 = hi << 3;

    int i0, i1, i2, d_base;
    m5_prep_lane8<WORDS>(lane, i0, i1, i2, d_base);

    const int m_wave = (BM == 16) ? 0 : ((BM == 32) ? ((wid >> 1) * 16) : (wid * 16));
    const int n_off  = (BM == 16) ? (wid * 16) : ((BM == 32) ? ((wid & 1) * 32) : 0);
    constexpr int N_SUB = (BM == 16) ? 1 : ((BM == 32) ? 2 : 4);

    const int stride_kt = nj * nwu;

    for (int tile_row = 0; tile_row < nrows; tile_row += BM) {
        const int row0 = group_start + tile_row;
        const int valid = min(BM, nrows - tile_row);
        m5_f8 acc[N_SUB];
#pragma unroll
        for (int j = 0; j < N_SUB; ++j) acc[j] = m5_f8{0, 0, 0, 0, 0, 0, 0, 0};

        const uint32_t* t_ptr = tr + (size_t)(nt_base + wid) * nwu;
        uint32_t nw0 = __builtin_nontemporal_load(t_ptr + i0);
        uint32_t nw1 = __builtin_nontemporal_load(t_ptr + i1);
        uint32_t nw2 = __builtin_nontemporal_load(t_ptr + i2);
#ifdef STRATA_M5_TURBO
        m5_mul1::store_tile<WORDS>(&sB[0][wid*16],lane,nw0,nw1,nw2,d_base);
#else
        _Float16 q[8];
        m5_decode_lane8_f16<WORDS>(nw0, nw1, nw2, d_base, q);
        *reinterpret_cast<uint4*>(&sB[0][wid * 16 + col][ri0]) = *reinterpret_cast<const uint4*>(q);
#endif
        __syncthreads();

        int buf = 0;
        const int local_m = m_wave + l16;
        const bool valid_m = (local_m < valid);
        const uint16_t* xp = x16 + (size_t)(valid_m ? (row0 + local_m) : row0) * Kpad;

        for (int kt = 0; kt < ki; ++kt) {
            const bool more = (kt + 1 < ki);
            if (more) {
                const uint32_t* nt_ptr = t_ptr + stride_kt;
                nw0 = __builtin_nontemporal_load(nt_ptr + i0);
                nw1 = __builtin_nontemporal_load(nt_ptr + i1);
                nw2 = __builtin_nontemporal_load(nt_ptr + i2);
            }
            m5_h16 a_frag = valid_m ? m5_frag_h16(reinterpret_cast<const _Float16*>(xp + kt * 16))
                                    : m5_h16{0};
            m5_h16 b_frag[N_SUB];
#pragma unroll
            for (int j = 0; j < N_SUB; ++j)
                b_frag[j] = m5_frag_h16(&sB[buf][n_off + j * 16 + l16][0]);
#if defined(__HIP_PLATFORM_AMD__)
            __builtin_amdgcn_s_setprio(1);
#endif
#pragma unroll
            for (int j = 0; j < N_SUB; ++j)
                acc[j] = m5_wmma_f16(a_frag, b_frag[j], acc[j]);
#if defined(__HIP_PLATFORM_AMD__)
            __builtin_amdgcn_s_setprio(0);
#endif
            if (more) {
                const int nb = buf ^ 1;
#ifdef STRATA_M5_TURBO
                m5_mul1::store_tile<WORDS>(&sB[nb][wid*16],lane,nw0,nw1,nw2,d_base);
#else
                m5_decode_lane8_f16<WORDS>(nw0, nw1, nw2, d_base, q);
                *reinterpret_cast<uint4*>(&sB[nb][wid * 16 + col][ri0]) = *reinterpret_cast<const uint4*>(q);
#endif
                __syncthreads();
                buf = nb;
                t_ptr += stride_kt;
            }
        }

#pragma unroll
        for (int j = 0; j < N_SUB; ++j) {
            const int out_n = nt_base * 16 + n_off + j * 16 + l16;
#pragma unroll
            for (int e_i = 0; e_i < 8; ++e_i) {
                const int lr = m_wave + strata::kernels::rdna_wmma_row(e_i, hi);
                if (lr < valid) {
                    partial[(size_t)(row0 + lr) * Npad + out_n] = acc[j][e_i];
                }
            }
        }
        if (tile_row + BM < nrows) __syncthreads();
    }
}

__global__ void __launch_bounds__(128) k_m5_bf16_wmma_f32in(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy,
    int rows, int N, int K) {
    constexpr int LDK = 16 + 8;
    alignas(16) __shared__ m5_bf16 sB[2][64][LDK];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;

    const int wr = tid >> 1;
    const int wk = (tid & 1) << 3;
    const int gn = n0 + wr;
    auto load_w = [&](int buf, int kt) {
        if (gn < N && kt + wk < K) {
            const uint4 v = *reinterpret_cast<const uint4*>(w + (size_t)gn * K + kt + wk);
            *reinterpret_cast<uint4*>(&sB[buf][wr][wk]) = v;
        } else {
            *reinterpret_cast<uint4*>(&sB[buf][wr][wk]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    load_w(0, 0);
    __syncthreads();

    m5_f8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    m5_f8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
    m5_f8 acc2 = {0, 0, 0, 0, 0, 0, 0, 0};
    m5_f8 acc3 = {0, 0, 0, 0, 0, 0, 0, 0};

    const int m_row = m0 + wid * 16 + l16;
    const bool valid_m = (m_row < rows);
    int buf = 0;
    for (int kt = 0; kt < K; kt += 16) {
        const bool more = (kt + 16 < K);
        if (more) load_w(buf ^ 1, kt + 16);

        m5_bf16x16 a_frag;
        if (valid_m) {
            const float* xp = x + (size_t)m_row * ldx + kt;
            const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
            const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
            const float4 x2 = __ldg(reinterpret_cast<const float4*>(xp + 8));
            const float4 x3 = __ldg(reinterpret_cast<const float4*>(xp + 12));
            const uint32_t p0 = (uint32_t)m5_f32_to_bf16_rn(x0.x) | ((uint32_t)m5_f32_to_bf16_rn(x0.y) << 16);
            const uint32_t p1 = (uint32_t)m5_f32_to_bf16_rn(x0.z) | ((uint32_t)m5_f32_to_bf16_rn(x0.w) << 16);
            const uint32_t p2 = (uint32_t)m5_f32_to_bf16_rn(x1.x) | ((uint32_t)m5_f32_to_bf16_rn(x1.y) << 16);
            const uint32_t p3 = (uint32_t)m5_f32_to_bf16_rn(x1.z) | ((uint32_t)m5_f32_to_bf16_rn(x1.w) << 16);
            const uint32_t p4 = (uint32_t)m5_f32_to_bf16_rn(x2.x) | ((uint32_t)m5_f32_to_bf16_rn(x2.y) << 16);
            const uint32_t p5 = (uint32_t)m5_f32_to_bf16_rn(x2.z) | ((uint32_t)m5_f32_to_bf16_rn(x2.w) << 16);
            const uint32_t p6 = (uint32_t)m5_f32_to_bf16_rn(x3.x) | ((uint32_t)m5_f32_to_bf16_rn(x3.y) << 16);
            const uint32_t p7 = (uint32_t)m5_f32_to_bf16_rn(x3.z) | ((uint32_t)m5_f32_to_bf16_rn(x3.w) << 16);
            const uint32_t ap[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
            a_frag = __builtin_bit_cast(m5_bf16x16, ap);
        } else {
            a_frag = m5_bf16x16{};
        }

#if defined(__HIP_PLATFORM_AMD__)
        __builtin_amdgcn_s_setprio(1);
#endif
        acc0 = m5_wmma_bf16(a_frag, m5_frag_bf16(&sB[buf][0 + l16][0]), acc0);
        acc1 = m5_wmma_bf16(a_frag, m5_frag_bf16(&sB[buf][16 + l16][0]), acc1);
        acc2 = m5_wmma_bf16(a_frag, m5_frag_bf16(&sB[buf][32 + l16][0]), acc2);
        acc3 = m5_wmma_bf16(a_frag, m5_frag_bf16(&sB[buf][48 + l16][0]), acc3);
#if defined(__HIP_PLATFORM_AMD__)
        __builtin_amdgcn_s_setprio(0);
#endif
        if (more) {
            __syncthreads();
            buf ^= 1;
        }
    }

    auto store_acc = [&](const m5_f8& a, int n_base) {
        const int out_n = n_base + l16;
        if (out_n >= N) return;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_m = m0 + wid * 16 + strata::kernels::rdna_wmma_row(e, hi);
            if (out_m < rows) y[(size_t)out_m * ldy + out_n] = a[e];
        }
    };
    store_acc(acc0, n0 + 0);
    store_acc(acc1, n0 + 16);
    store_acc(acc2, n0 + 32);
    store_acc(acc3, n0 + 48);
}

template <int DK = 128, int DV = 64, int NH = 3>
__global__ void __launch_bounds__(256) k_m5_gdp_recurrence_fast(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ log_decay, const float* __restrict__ beta,
    float* __restrict__ state, float* __restrict__ out,
    int rows, int heads) {
    static_assert(DK == 128 && DV == 64 && NH == 3, "exact GDP shape");
    constexpr int dper = DK / 4;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int vi = tid >> 2;
    const int sub = tid & 3;

    float* sh = state + (size_t)head * DV * DK;
    __shared__ float qh[DK];
    __shared__ float kh[NH][DK];
    __shared__ float vsh[NH][DV];
    __shared__ float betash[NH];

    float s[dper];
#pragma unroll
    for (int kk = 0; kk < dper; ++kk)
        s[kk] = sh[(size_t)vi * DK + sub * dper + kk];

    const float q_scale = rsqrtf((float)DK);

    for (int t = 0; t < rows; ++t) {
        const size_t base_t = (size_t)t * heads + head;
        if (wid < 1 + NH) {
            const float* src = (wid == 0)
                ? (q + base_t * DK)
                : (k + (base_t * NH + (wid - 1)) * DK);
            float4 x = __ldg(reinterpret_cast<const float4*>(src) + lane);
            float sq = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            sq += m5_shfl_xor_f32(sq, 16);
            sq += m5_shfl_xor_f32(sq, 8);
            sq += m5_shfl_xor_f32(sq, 4);
            sq += m5_shfl_xor_f32(sq, 2);
            sq += m5_shfl_xor_f32(sq, 1);
            const float inv = (wid == 0) ? (rsqrtf(sq + 1e-6f) * q_scale) : rsqrtf(sq + 1e-6f);
            float4 y = make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
            float* dst = (wid == 0) ? qh : kh[wid - 1];
            *reinterpret_cast<float4*>(dst + lane * 4) = y;
        } else if (wid == 4) {
            const float* vbase = v + base_t * NH * DV;
#pragma unroll
            for (int u = 0; u < NH; ++u) {
                float2 vv = __ldg(reinterpret_cast<const float2*>(vbase + u * DV) + lane);
                *reinterpret_cast<float2*>(vsh[u] + lane * 2) = vv;
            }
            if (lane < NH) betash[lane] = beta[base_t * NH + lane];
        }
        __syncthreads();

        const float decay = __expf(log_decay[base_t]);
#pragma unroll
        for (int kk = 0; kk < dper; ++kk) s[kk] *= decay;

#pragma unroll
        for (int u = 0; u < NH; ++u) {
            float sk = 0.0f;
#pragma unroll
            for (int kk = 0; kk < dper; ++kk)
                sk = fmaf(s[kk], kh[u][sub * dper + kk], sk);
            sk += m5_shfl_xor_f32(sk, 1, 4);
            sk += m5_shfl_xor_f32(sk, 2, 4);
            const float delta = betash[u] * (vsh[u][vi] - sk);
#pragma unroll
            for (int kk = 0; kk < dper; ++kk)
                s[kk] = fmaf(delta, kh[u][sub * dper + kk], s[kk]);
        }

        float o = 0.0f;
#pragma unroll
        for (int kk = 0; kk < dper; ++kk)
            o = fmaf(s[kk], qh[sub * dper + kk], o);
        o += m5_shfl_xor_f32(o, 1, 4);
        o += m5_shfl_xor_f32(o, 2, 4);
        if (sub == 0)
            out[base_t * DV + vi] = m5_bf16_round(o);
        __syncthreads();
    }

#pragma unroll
    for (int kk = 0; kk < dper; ++kk)
        sh[(size_t)vi * DK + sub * dper + kk] = s[kk];
}

#include "m5_wave_prefill.cuh"

}
