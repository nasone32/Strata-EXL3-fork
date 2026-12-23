#include "strata/mistral5/engine.hpp"

#include "strata/artifact/exl3_model.hpp"
#include "strata/artifact/safetensors.hpp"
#include "strata/core/exl3_flags.hpp"
#include "strata/core/peer_adapt_plan.hpp"
#include "strata/core/mimo_geometry.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/exl3_resident_host.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/logit_bias.hpp"
#include "strata/kernels/exl3_arena_layout.hpp"
#include "m5_retention.hpp"
#include "m5_ep_borrow.hpp"
#include "m5_cpu.hpp"
#include "m5_adaptive_mtp.hpp"
#if defined(STRATA_WMMA_GFX11)
#include "m5_fast_prefill.cuh"
#endif

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::mistral5 {
#ifdef STRATA_M5_TURBO
namespace turbo {
#else
namespace turbo { int run(int, char**); }
#endif
namespace {

#define CK_MSG(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } } while (0)
#define CK(x) CK_MSG(x)

__device__ __forceinline__ float f16_to_f32_d(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}
__device__ __forceinline__ float bf16_to_f32_d(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f32_to_f16_d(float x) { return __half_as_ushort(__float2half_rn(x)); }
__device__ __forceinline__ uint16_t f32_to_bf16_d(float x) {
    const uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((bits >> 16) | 0x40u);
    const uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t)((bits + 0x7fffu + lsb) >> 16);
}
__device__ __forceinline__ float bf16_round_d(float x) { return bf16_to_f32_d(f32_to_bf16_d(x)); }
__device__ __forceinline__ float sigmoid_d(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_d(float x) { return x * sigmoid_d(x); }
__device__ __forceinline__ float softplus_d(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

__device__ __forceinline__ void fwht128_smem(float* v, uint32_t tid) {
#pragma unroll
    for (int h = 1; h < 128; h <<= 1) {
        if (tid < 64u) {
            const int blk = (int)tid / h;
            const int rem = (int)tid % h;
            const int base = blk * (2 * h) + rem;
            const float a = v[base];
            const float b = v[base + h];
            v[base] = a + b;
            v[base + h] = a - b;
        }
        __syncthreads();
    }
    v[tid] = v[tid] * 0.08838834764831845f;
    __syncthreads();
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < 8) ? smem[lane] : 0.0f;
        total += __shfl_xor_sync(0xffffffffu, total, 4);
        total += __shfl_xor_sync(0xffffffffu, total, 2);
        total += __shfl_xor_sync(0xffffffffu, total, 1);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void exl3_prep_window(int words, int t_stream, int& wi, int& wi1, int& shift) {
    const int rate_x2 = words >> 3;
    const int nbits = words << 4;
    const int nwords = words >> 1;
    const uint32_t wend = ((uint32_t)(t_stream + 1) * (uint32_t)rate_x2) >> 1;
    uint32_t p0 = wend + (uint32_t)nbits - 16u;
    if (p0 >= (uint32_t)nbits) p0 -= (uint32_t)nbits;
    wi = (int)(p0 >> 5);
    shift = 48 - (int)(p0 & 31u);
    wi1 = wi + 1;
    if (wi1 == nwords) wi1 = 0;
}
__device__ __forceinline__ uint32_t m5_extract_u32_msb(uint32_t w0, uint32_t w1, uint32_t w2, int d) {
    if (d == 0) return w0;
    if (d < 32) {
#if defined(__HIP_PLATFORM_AMD__)
        return __builtin_amdgcn_alignbit(w0, w1, 32 - d);
#else
        return (w0 << d) | (w1 >> (32 - d));
#endif
    }
    if (d == 32) return w1;
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_alignbit(w1, w2, 64 - d);
#else
    return (w1 << (d - 32)) | (w2 >> (64 - d));
#endif
}
#include "m5_dense6.cuh"
#include "m5_moe_mr.cuh"
#ifdef STRATA_M5_TURBO
__device__ __forceinline__ float m5_mul1(uint32_t state) {
    const unsigned x = (state & 65535u) * 0x83DCD12Du;
    const int sum = __builtin_amdgcn_sad_u8(x, 0u, 1024u);
    return (float)(_Float16)fmaf(float(sum), 0.00676727294921875f, -10.3828125f);
}
#endif
#ifdef STRATA_M5_TURBO
using M5TileValue = _Float16;
#else
using M5TileValue = int8_t;
#endif
__device__ __forceinline__ M5TileValue exl3_decode_win(uint32_t hi, uint32_t lo, int shift, const int8_t* __restrict__ lut) {
    (void)lut;
    uint32_t state;
    if (shift >= 32) {
        state = (hi >> (shift - 32)) & 0xffffu;
    } else {
#if defined(__HIP_PLATFORM_AMD__)
        state = __builtin_amdgcn_alignbit(hi, lo, shift) & 0xffffu;
#else
        state = ((hi << (32 - shift)) | (lo >> shift)) & 0xffffu;
#endif
    }
#ifdef STRATA_M5_TURBO
    return m5_mul1(state);
#else
    return m5_decode_mul24_state(state);
#endif
}

template <int WORDS>
__device__ __forceinline__ void m5_mul24_wave_tile(
    const uint32_t* __restrict__ tr, const float* __restrict__ xrot,
    int nt, int nj, int kt0, int kt1, int Kpad, int lane, float& acc) {
    static_assert(WORDS == 48 || WORDS == 56 || WORDS == 96, "supported mul24 rates: K3, K3.5, K6");
    if (kt0 >= kt1) return;
    constexpr int nwu = WORDS >> 1;
    constexpr int nbits = WORDS << 4;
    constexpr int rate_x2 = WORDS >> 3;
    const uint32_t t0 = (uint32_t)(lane << 3);
    uint32_t p0 = (((t0 + 1u) * (uint32_t)rate_x2) >> 1) + (uint32_t)nbits - 16u;
    if (p0 >= (uint32_t)nbits) p0 -= (uint32_t)nbits;
    const int i0 = (int)(p0 >> 5);
    const int i1 = (i0 + 1 == nwu) ? 0 : i0 + 1;
    const int i2 = (i1 + 1 == nwu) ? 0 : i1 + 1;
    const int d_base = (int)(p0 & 31u);
    const int ri0 = (lane >> 4) << 3;
    const int stride_kt = nj * nwu;
    const uint32_t* tile = tr + ((size_t)kt0 * nj + nt) * nwu;
    const float* xp = xrot + (size_t)kt0 * 16 + ri0;
    uint32_t w0 = m5_load_nt_u32(tile + i0);
    uint32_t w1 = m5_load_nt_u32(tile + i1);
    uint32_t w2 = m5_load_nt_u32(tile + i2);
    float4 xa = __ldg(reinterpret_cast<const float4*>(xp));
    float4 xb = __ldg(reinterpret_cast<const float4*>(xp + 4));
    for (int kt = kt0; kt < kt1; ++kt) {
        uint32_t nw0 = 0, nw1 = 0, nw2 = 0;
        float4 nxa{}, nxb{};
        if (kt + 1 < kt1) {
            const uint32_t* ntile = tile + stride_kt;
            const float* nxp = xp + 16;
            nw0 = m5_load_nt_u32(ntile + i0);
            nw1 = m5_load_nt_u32(ntile + i1);
            nw2 = m5_load_nt_u32(ntile + i2);
            nxa = __ldg(reinterpret_cast<const float4*>(nxp));
            nxb = __ldg(reinterpret_cast<const float4*>(nxp + 4));
        }
        if constexpr (WORDS == 48) {
            const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
            const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 12);
            acc = fmaf(xa.x, (float)m5_decode_mul24_state(r0 >> 16), acc);
            acc = fmaf(xa.y, (float)m5_decode_mul24_state(r0 >> 13), acc);
            acc = fmaf(xa.z, (float)m5_decode_mul24_state(r0 >> 10), acc);
            acc = fmaf(xa.w, (float)m5_decode_mul24_state(r0 >> 7), acc);
            acc = fmaf(xb.x, (float)m5_decode_mul24_state(r1 >> 16), acc);
            acc = fmaf(xb.y, (float)m5_decode_mul24_state(r1 >> 13), acc);
            acc = fmaf(xb.z, (float)m5_decode_mul24_state(r1 >> 10), acc);
            acc = fmaf(xb.w, (float)m5_decode_mul24_state(r1 >> 7), acc);
        } else if constexpr (WORDS == 56) {
            const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
            const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 14);
            acc = fmaf(xa.x, (float)m5_decode_mul24_state(r0 >> 16), acc);
            acc = fmaf(xa.y, (float)m5_decode_mul24_state(r0 >> 12), acc);
            acc = fmaf(xa.z, (float)m5_decode_mul24_state(r0 >> 9), acc);
            acc = fmaf(xa.w, (float)m5_decode_mul24_state(r0 >> 5), acc);
            acc = fmaf(xb.x, (float)m5_decode_mul24_state(r1 >> 16), acc);
            acc = fmaf(xb.y, (float)m5_decode_mul24_state(r1 >> 12), acc);
            acc = fmaf(xb.z, (float)m5_decode_mul24_state(r1 >> 9), acc);
            acc = fmaf(xb.w, (float)m5_decode_mul24_state(r1 >> 5), acc);
        } else {
            const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
            const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 18);
            const uint32_t r2 = m5_extract_u32_msb(w0, w1, w2, d_base + 36);
            acc = fmaf(xa.x, (float)m5_decode_mul24_state(r0 >> 16), acc);
            acc = fmaf(xa.y, (float)m5_decode_mul24_state(r0 >> 10), acc);
            acc = fmaf(xa.z, (float)m5_decode_mul24_state(r0 >> 4), acc);
            acc = fmaf(xa.w, (float)m5_decode_mul24_state(r1 >> 16), acc);
            acc = fmaf(xb.x, (float)m5_decode_mul24_state(r1 >> 10), acc);
            acc = fmaf(xb.y, (float)m5_decode_mul24_state(r1 >> 4), acc);
            acc = fmaf(xb.z, (float)m5_decode_mul24_state(r2 >> 16), acc);
            acc = fmaf(xb.w, (float)m5_decode_mul24_state(r2 >> 10), acc);
        }
        w0 = nw0; w1 = nw1; w2 = nw2;
        xa = nxa; xb = nxb;
        tile += stride_kt;
        xp += 16;
    }
    (void)Kpad;
}

template <int WORDS>
__global__ __launch_bounds__(256) void k_exl3_matvec_mul24_w32_t1(
    const uint32_t* __restrict__ trellis, const float* __restrict__ xrot,
    float* __restrict__ partial, int Kpad, int Npad, int nj) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x * 8 + wid;
    if (nt >= nj) return;
    const int ki = Kpad >> 4;
    float acc = 0.0f;
    m5_mul24_wave_tile<WORDS>(trellis, xrot, nt, nj, 0, ki, Kpad, lane, acc);
    acc += m5_xor_f32_16(acc);
    if (lane < 16) partial[nt * 16 + lane] = acc;
    (void)Npad;
}

template <int WORDS, int PARTS>
__global__ __launch_bounds__(PARTS * 32) void k_exl3_matvec_mul24_w32_t1_sk(
    const uint32_t* __restrict__ trellis, const float* __restrict__ xrot,
    float* __restrict__ partial, int Kpad, int Npad, int nj) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x;
    if (nt >= nj) return;
    const int ki = Kpad >> 4;
    const int kt0 = (ki * wid) / PARTS;
    const int kt1 = (ki * (wid + 1)) / PARTS;
    float acc = 0.0f;
    m5_mul24_wave_tile<WORDS>(trellis, xrot, nt, nj, kt0, kt1, Kpad, lane, acc);
    acc += m5_xor_f32_16(acc);
    __shared__ float sm[PARTS][16];
    if (lane < 16) sm[wid][lane] = acc;
    __syncthreads();
    if (wid == 0 && lane < 16) {
        float s = sm[0][lane];
#pragma unroll
        for (int p = 1; p < PARTS; ++p) s += sm[p][lane];
        partial[nt * 16 + lane] = s;
    }
    (void)Npad;
}

struct ExpertMatDev {
    const uint32_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    int ki;
    int nj;
    int words;
};
using Exl3MatDev = ExpertMatDev;

template <int WORDS, int PARTS>
__global__ __launch_bounds__(PARTS * 32) void k_exl3_matvec_expert_mul24_w32(
    const ExpertMatDev* __restrict__ mats, const int32_t* __restrict__ row_expert,
    const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int nj) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x;
    const int row = blockIdx.y;
    if (row_expert[row] < 0) return;
    const ExpertMatDev* mp = &mats[row_expert[row]];
    const int ki = mp->ki;
    const int kt0 = (ki * wid) / PARTS;
    const int kt1 = (ki * (wid + 1)) / PARTS;
    float acc = 0.0f;
    m5_mul24_wave_tile<WORDS>(mp->trellis, xrot + (size_t)row * Kpad, nt, nj, kt0, kt1, Kpad, lane, acc);
    acc += m5_xor_f32_16(acc);
    if constexpr (PARTS == 1) {
        if (lane < 16) partial[(size_t)row * Npad + nt * 16 + lane] = acc;
    } else {
        __shared__ float sm[PARTS][16];
        if (lane < 16) sm[wid][lane] = acc;
        __syncthreads();
        if (wid == 0 && lane < 16) {
            float s = sm[0][lane];
#pragma unroll
            for (int p = 1; p < PARTS; ++p) s += sm[p][lane];
            partial[(size_t)row * Npad + nt * 16 + lane] = s;
        }
    }
}

template <int WORDS, int R, int PARTS>
__global__ __launch_bounds__(PARTS * 32) void k_exl3_matvec_mul24_w32_mr(
    const uint32_t* __restrict__ tr, const float* __restrict__ xrot,
    float* __restrict__ partial, int Kpad, int Npad, int nj) {
    static_assert(WORDS == 48 || WORDS == 56 || WORDS == 96, "supported mul24 rates");
    static_assert(R >= 1 && R <= 8, "R in 1..8");
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x;
    if (nt >= nj) return;
    constexpr int nwu = WORDS >> 1;
    constexpr int nbits = WORDS << 4;
    constexpr int rate_x2 = WORDS >> 3;
    const int ki = Kpad >> 4;
    const int kt0 = (ki * wid) / PARTS;
    const int kt1 = (ki * (wid + 1)) / PARTS;
    const uint32_t t0 = (uint32_t)(lane << 3);
    uint32_t p0 = (((t0 + 1u) * (uint32_t)rate_x2) >> 1) + (uint32_t)nbits - 16u;
    if (p0 >= (uint32_t)nbits) p0 -= (uint32_t)nbits;
    const int i0 = (int)(p0 >> 5);
    const int i1 = (i0 + 1 == nwu) ? 0 : i0 + 1;
    const int i2 = (i1 + 1 == nwu) ? 0 : i1 + 1;
    const int d_base = (int)(p0 & 31u);
    const int ri0 = (lane >> 4) << 3;
    const int stride_kt = nj * nwu;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const uint32_t* tile = tr + ((size_t)kt0 * nj + nt) * nwu;
    if (kt0 < kt1) {
        uint32_t w0 = m5_load_nt_u32(tile + i0);
        uint32_t w1 = m5_load_nt_u32(tile + i1);
        uint32_t w2 = m5_load_nt_u32(tile + i2);
        for (int kt = kt0; kt < kt1; ++kt) {
            uint32_t nw0 = 0, nw1 = 0, nw2 = 0;
            if (kt + 1 < kt1) {
                const uint32_t* ntile = tile + stride_kt;
                nw0 = m5_load_nt_u32(ntile + i0);
                nw1 = m5_load_nt_u32(ntile + i1);
                nw2 = m5_load_nt_u32(ntile + i2);
            }
            float qv[8];
            if constexpr (WORDS == 48) {
                const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
                const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 12);
                qv[0] = (float)m5_decode_mul24_state(r0 >> 16);
                qv[1] = (float)m5_decode_mul24_state(r0 >> 13);
                qv[2] = (float)m5_decode_mul24_state(r0 >> 10);
                qv[3] = (float)m5_decode_mul24_state(r0 >> 7);
                qv[4] = (float)m5_decode_mul24_state(r1 >> 16);
                qv[5] = (float)m5_decode_mul24_state(r1 >> 13);
                qv[6] = (float)m5_decode_mul24_state(r1 >> 10);
                qv[7] = (float)m5_decode_mul24_state(r1 >> 7);
            } else if constexpr (WORDS == 56) {
                const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
                const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 14);
                qv[0] = (float)m5_decode_mul24_state(r0 >> 16);
                qv[1] = (float)m5_decode_mul24_state(r0 >> 12);
                qv[2] = (float)m5_decode_mul24_state(r0 >> 9);
                qv[3] = (float)m5_decode_mul24_state(r0 >> 5);
                qv[4] = (float)m5_decode_mul24_state(r1 >> 16);
                qv[5] = (float)m5_decode_mul24_state(r1 >> 12);
                qv[6] = (float)m5_decode_mul24_state(r1 >> 9);
                qv[7] = (float)m5_decode_mul24_state(r1 >> 5);
            } else {
                const uint32_t r0 = m5_extract_u32_msb(w0, w1, w2, d_base);
                const uint32_t r1 = m5_extract_u32_msb(w0, w1, w2, d_base + 18);
                const uint32_t r2 = m5_extract_u32_msb(w0, w1, w2, d_base + 36);
                qv[0] = (float)m5_decode_mul24_state(r0 >> 16);
                qv[1] = (float)m5_decode_mul24_state(r0 >> 10);
                qv[2] = (float)m5_decode_mul24_state(r0 >> 4);
                qv[3] = (float)m5_decode_mul24_state(r1 >> 16);
                qv[4] = (float)m5_decode_mul24_state(r1 >> 10);
                qv[5] = (float)m5_decode_mul24_state(r1 >> 4);
                qv[6] = (float)m5_decode_mul24_state(r2 >> 16);
                qv[7] = (float)m5_decode_mul24_state(r2 >> 10);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float* xp = xrot + (size_t)r * Kpad + (size_t)kt * 16 + ri0;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xp));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xp + 4));
                acc[r] = fmaf(xa.x, qv[0], acc[r]);
                acc[r] = fmaf(xa.y, qv[1], acc[r]);
                acc[r] = fmaf(xa.z, qv[2], acc[r]);
                acc[r] = fmaf(xa.w, qv[3], acc[r]);
                acc[r] = fmaf(xb.x, qv[4], acc[r]);
                acc[r] = fmaf(xb.y, qv[5], acc[r]);
                acc[r] = fmaf(xb.z, qv[6], acc[r]);
                acc[r] = fmaf(xb.w, qv[7], acc[r]);
            }
            w0 = nw0; w1 = nw1; w2 = nw2;
            tile += stride_kt;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] += m5_xor_f32_16(acc[r]);
    if constexpr (PARTS == 1) {
        if (lane < 16) {
#pragma unroll
            for (int r = 0; r < R; ++r) partial[(size_t)r * Npad + nt * 16 + lane] = acc[r];
        }
    } else {
        __shared__ float sm[R][PARTS][16];
        if (lane < 16) {
#pragma unroll
            for (int r = 0; r < R; ++r) sm[r][wid][lane] = acc[r];
        }
        __syncthreads();
        if (wid == 0 && lane < 16) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s = sm[r][0][lane];
#pragma unroll
                for (int p = 1; p < PARTS; ++p) s += sm[r][p][lane];
                partial[(size_t)r * Npad + nt * 16 + lane] = s;
            }
        }
    }
}

template <int WORDS>
__global__ __launch_bounds__(256) void k_exl3_matvec_expert_mul24_w32_8t(
    const ExpertMatDev* __restrict__ mats, const int32_t* __restrict__ row_expert,
    const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int nj) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x * 8 + wid;
    if (nt >= nj) return;
    const int row = blockIdx.y;
    const ExpertMatDev* mp = &mats[row_expert[row]];
    float acc = 0.0f;
    m5_mul24_wave_tile<WORDS>(mp->trellis, xrot + (size_t)row * Kpad, nt, nj, 0, mp->ki, Kpad, lane, acc);
    acc += m5_xor_f32_16(acc);
    if (lane < 16) partial[(size_t)row * Npad + nt * 16 + lane] = acc;
}

__device__ __forceinline__ int exl3_stream_index_mul24(int ri, int col) {
#ifdef STRATA_M5_TURBO
    return (col & 7) * 32 + ((ri & 7) >> 1) * 8 + (col >> 3) * 4 + (ri >> 3) * 2 + (ri & 1);
#else

    return ((ri >> 3) << 7) + (col << 3) + (ri & 7);
#endif
}

#ifdef STRATA_M5_TURBO
constexpr float kExl3GridStep = 1.f;
#else
constexpr float kExl3GridStep = 4.0f * 887.0f / 131072.0f;
#endif

__global__ void __launch_bounds__(256) k_mtp_norm_concat_eh(
    const float* __restrict__ e_in, const float* __restrict__ h_in,
    const float* __restrict__ w_e, const float* __restrict__ w_h,
    float* __restrict__ dst_2d, int dim, float eps) {
    const int which = blockIdx.x;
    const int row = blockIdx.y;
    const float* src = (which == 0) ? (e_in + (size_t)row * dim) : (h_in + (size_t)row * dim);
    const float* w = (which == 0) ? w_e : w_h;
    float* dst = dst_2d + (size_t)row * (2 * dim) + (which == 0 ? 0 : dim);
    __shared__ float sred[8];
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float x = src[d];
        sq = fmaf(x, x, sq);
    }
    const float tot = block_sum_256(sq, sred);
    const float inv = rsqrtf(tot / (float)dim + eps);
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        dst[d] = bf16_round_d(src[d] * inv * w[d]);
}

__global__ void __launch_bounds__(256) k_mtp_add_rmsnorm(
    const float* __restrict__ x_in, const float* __restrict__ extra_in,
    const float* res_in, const float* __restrict__ weight,
    float* __restrict__ norm_out, float* res_out,
    int dim, float eps) {
    const int row = blockIdx.x;
    const size_t base = (size_t)row * dim;
    __shared__ float sred[8];
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = x_in[base + d] + res_in[base + d];
        if (extra_in) v += extra_in[base + d];
        if (res_out) res_out[base + d] = v;
        sq = fmaf(v, v, sq);
    }
    const float tot = block_sum_256(sq, sred);
    const float inv = rsqrtf(tot / (float)dim + eps);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float v = res_out
            ? res_out[base + d]
            : (x_in[base + d] + res_in[base + d] + (extra_in ? extra_in[base + d] : 0.0f));
        norm_out[base + d] = bf16_round_d(v * inv * weight[d]);
    }
}

__global__ void __launch_bounds__(256) k_embed_i8w32(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const int32_t* __restrict__ toks, float* __restrict__ streams,
    int dim, int nstreams) {
    const int row = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const int t = toks[row];
#ifdef STRATA_M5_TURBO
    const int lane = threadIdx.x;
    const auto* ring = reinterpret_cast<const uint16_t*>(codes) + ((size_t)t * 12 + blockIdx.x) * 97;
    unsigned state = 0;
    for (int j = 0; j < 3; ++j) {
        const int bit = ((lane - j) & 255) * 6;
        const unsigned pair = ring[1 + bit / 16] | (unsigned(ring[1 + (bit / 16 + 1) % 96]) << 16);
        state |= ((pair >> (bit & 15)) & 63u) << (6 * j);
    }
    __shared__ float v[256];
    v[lane] = m5_mul1(state) * f16_to_f32_d(ring[0]);
    __syncthreads();
    for (int h = 1; h < 256; h *= 2) {
        if (lane < 128) {
            const int a = lane + (lane & -h);
            const float lo = v[a], hi = v[a+h];
            v[a] = lo + hi;
            v[a+h] = lo - hi;
        }
        __syncthreads();
    }
    const float val = (float)(_Float16)(v[lane] * (1.f / 16) * f16_to_f32_d(scales[d]));
#else
    const float sc = f16_to_f32_d(scales[(size_t)t * (dim >> 5) + (d >> 5)]);
    const float val = (float)codes[(size_t)t * dim + d] * sc;
#endif
    float* dst = streams + (size_t)row * nstreams * dim;
    for (int s = 0; s < nstreams; ++s) dst[(size_t)s * dim + d] = val;
}

__global__ void __launch_bounds__(256) k_m5_override_embeds(
    const float* __restrict__ img_embd, const int32_t* __restrict__ img_row_idx,
    float* __restrict__ streams, int dim, int nstreams) {
    const int row = blockIdx.y;
    const int idx = img_row_idx[row];
    if (idx < 0) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const float val = img_embd[(size_t)idx * dim + d];
    float* dst = streams + (size_t)row * nstreams * dim;
    for (int s = 0; s < nstreams; ++s) dst[(size_t)s * dim + d] = val;
}

__global__ void __launch_bounds__(256) k_m5_override_mtp_embeds(
    const float* __restrict__ img_embd, const int32_t* __restrict__ img_row_idx,
    float* __restrict__ e_buf, int dim) {
    const int row = blockIdx.y;
    const int idx = img_row_idx[row];
    if (idx < 0) return;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    e_buf[(size_t)row * dim + d] = img_embd[(size_t)idx * dim + d];
}

__global__ void __launch_bounds__(128) k_rotate_input(
    const float* __restrict__ x, const uint16_t* __restrict__ suh, float* __restrict__ xrot,
    int rows, int Kpad, int x_stride) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float v[128];
    const int col = g * 128 + tid;
    const float xv = (col < x_stride) ? x[(size_t)row * x_stride + col] : 0.0f;
    v[tid] = xv * f16_to_f32_d(suh[col]);
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    xrot[(size_t)row * Kpad + col] = v[tid];
}

__global__ void __launch_bounds__(128) k_rotate_input_f16(
    const float* __restrict__ x, const uint16_t* __restrict__ suh, uint16_t* __restrict__ x16,
    int rows, int Kpad, int x_stride) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float v[128];
    const int col = g * 128 + tid;
    const float xv = (col < x_stride) ? x[(size_t)row * x_stride + col] : 0.0f;
    v[tid] = xv * f16_to_f32_d(suh[col]);
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    x16[(size_t)row * Kpad + col] = f32_to_f16_d(v[tid]);
}

__global__ void __launch_bounds__(256) k_exl3_reconstruct_q16_mul24(
    const uint32_t* __restrict__ trellis, uint16_t* __restrict__ q16,
    int Kpad, int Npad, int words, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int kt = blockIdx.y;
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int nwu = words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(words, t_stream, wi, wi1, shift);
    const uint32_t* tile = trellis + ((size_t)kt * nj + nt) * nwu;
    const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
    q16[(size_t)(nt * 16 + col) * Kpad + (size_t)kt * 16 + ri] = f32_to_f16_d((float)q);
    (void)Npad;
}

__global__ void __launch_bounds__(128) k_rotate_input_expert_f16(
    const float* __restrict__ x, const ExpertMatDev* __restrict__ mats,
    const int32_t* __restrict__ row_expert, const int32_t* __restrict__ row_src,
    uint16_t* __restrict__ x16, int rows, int Kpad, int x_stride, int route_topk) {
    (void)rows;
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float v[128];
    const int e = row_expert[row];
    if (e < 0) return;
    const int src = row_src ? row_src[row] : (route_topk > 0 ? (row / route_topk) : row);
    const uint16_t* suh = mats[e].suh;
    const int col = g * 128 + tid;
    const float xv = (col < x_stride) ? x[(size_t)src * x_stride + col] : 0.0f;
    v[tid] = xv * f16_to_f32_d(suh[col]);
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    x16[(size_t)row * Kpad + col] = f32_to_f16_d(v[tid]);
}

__global__ void __launch_bounds__(128) k_rotate_input_expert(
    const float* __restrict__ x, const ExpertMatDev* __restrict__ mats,
    const int32_t* __restrict__ row_expert, const int32_t* __restrict__ row_src,
    float* __restrict__ xrot, int rows, int Kpad, int x_stride, int route_topk) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float v[128];
    const int e = row_expert[row];
    if (e < 0) return;
    const int src = row_src ? row_src[row] : (route_topk > 0 ? (row / route_topk) : row);
    const uint16_t* suh = mats[e].suh;
    const int col = g * 128 + tid;
    const float xv = (col < x_stride) ? x[(size_t)src * x_stride + col] : 0.0f;
    v[tid] = xv * f16_to_f32_d(suh[col]);
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    xrot[(size_t)row * Kpad + col] = v[tid];
}

template <int R>
__global__ void __launch_bounds__(256) k_exl3_matvec_mul24_mr(
    const uint32_t* __restrict__ trellis, const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int words, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int ki = Kpad >> 4;
    const int nwu = words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(words, t_stream, wi, wi1, shift);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int kt = 0; kt < ki; ++kt) {
        const uint32_t* tile = trellis + ((size_t)kt * nj + nt) * nwu;
        const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
#pragma unroll
        for (int r = 0; r < R; ++r)
            acc[r] = fmaf(xrot[(size_t)r * Kpad + (size_t)kt * 16 + ri], (float)q, acc[r]);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 8, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 4, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1, 16);
        if (ri == 0) partial[(size_t)r * Npad + nt * 16 + col] = acc[r];
    }
}

__global__ void __launch_bounds__(256) k_exl3_matvec_mul24_mr8_bounded(
    const uint32_t* __restrict__ trellis, const float* __restrict__ xrot, float* __restrict__ partial,
    int rows, int Kpad, int Npad, int words, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int row0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int ki = Kpad >> 4;
    const int nwu = words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(words, t_stream, wi, wi1, shift);
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (int kt = 0; kt < ki; ++kt) {
        const uint32_t* tile = trellis + ((size_t)kt * nj + nt) * nwu;
        const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = row0 + r;
            if (row < rows)
                acc[r] = fmaf(xrot[(size_t)row * Kpad + (size_t)kt * 16 + ri], (float)q, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 8, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 4, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1, 16);
        const int row = row0 + r;
        if (ri == 0 && row < rows) partial[(size_t)row * Npad + nt * 16 + col] = acc[r];
    }
}

__global__ void __launch_bounds__(256) k_exl3_matvec_mul24_mr16_full(
    const uint32_t* __restrict__ trellis, const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int words, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int row0 = blockIdx.y * 16;
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int ki = Kpad >> 4;
    const int nwu = words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(words, t_stream, wi, wi1, shift);
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    for (int kt = 0; kt < ki; ++kt) {
        const uint32_t* tile = trellis + ((size_t)kt * nj + nt) * nwu;
        const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
#pragma unroll
        for (int r = 0; r < 16; ++r)
            acc[r] = fmaf(xrot[(size_t)(row0 + r) * Kpad + (size_t)kt * 16 + ri], (float)q, acc[r]);
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 8, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 4, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1, 16);
        if (ri == 0) partial[(size_t)(row0 + r) * Npad + nt * 16 + col] = acc[r];
    }
}

__global__ void __launch_bounds__(512) k_exl3_matvec_mul24_mr32_full(
    const uint32_t* __restrict__ trellis, const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int words, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int tid = threadIdx.x;
    const int half = tid >> 8;
    const int lane = tid & 255;
    const int row0 = blockIdx.y * 32 + half * 16;
    const int col = lane >> 4;
    const int ri = lane & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int ki = Kpad >> 4;
    const int nwu = words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(words, t_stream, wi, wi1, shift);
    __shared__ M5TileValue qs[256];
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    for (int kt = 0; kt < ki; ++kt) {
        if (half == 0) {
            const uint32_t* tile = trellis + ((size_t)kt * nj + nt) * nwu;
            const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
            qs[ri * 16 + col] = q;
        }
        __syncthreads();
        const auto q = qs[ri * 16 + col];
#pragma unroll
        for (int r = 0; r < 16; ++r)
            acc[r] = fmaf(xrot[(size_t)(row0 + r) * Kpad + (size_t)kt * 16 + ri], (float)q, acc[r]);
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 8, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 4, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1, 16);
        if (ri == 0) partial[(size_t)(row0 + r) * Npad + nt * 16 + col] = acc[r];
    }
}

__global__ void __launch_bounds__(256) k_exl3_matvec_mul24_mr32_acc32(
    const uint32_t* __restrict__ trellis, const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int words, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int row0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int ki = Kpad >> 4;
    const int nwu = words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(words, t_stream, wi, wi1, shift);
    float acc[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) acc[r] = 0.0f;
    for (int kt = 0; kt < ki; ++kt) {
        const uint32_t* tile = trellis + ((size_t)kt * nj + nt) * nwu;
        const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
#pragma unroll
        for (int r = 0; r < 32; ++r)
            acc[r] = fmaf(xrot[(size_t)(row0 + r) * Kpad + (size_t)kt * 16 + ri], (float)q, acc[r]);
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 8, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 4, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1, 16);
        if (ri == 0) partial[(size_t)(row0 + r) * Npad + nt * 16 + col] = acc[r];
    }
}

__global__ void __launch_bounds__(256) k_exl3_matvec_expert_mul24(
    const ExpertMatDev* __restrict__ mats, const int32_t* __restrict__ row_expert,
    const float* __restrict__ xrot, float* __restrict__ partial,
    int rows, int Kpad, int Npad, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    if (row_expert[row] < 0) return;
    const ExpertMatDev* mp = &mats[row_expert[row]];
    const float* xr = xrot + (size_t)row * Kpad;
    const int nwu = mp->words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(mp->words, t_stream, wi, wi1, shift);
    const uint32_t* tr = mp->trellis;
    const int ki = mp->ki;
    float acc = 0.0f;
    for (int kt = 0; kt < ki; ++kt) {
        const uint32_t* tile = tr + ((size_t)kt * nj + nt) * nwu;
        const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
        acc = fmaf(xr[(size_t)kt * 16 + ri], (float)q, acc);
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 8, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 4, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 2, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 1, 16);
    if (ri == 0) partial[(size_t)row * Npad + nt * 16 + col] = acc;
}

__global__ void __launch_bounds__(256) k_exl3_gemm_mul24(
    const uint32_t* __restrict__ trellis, const float* __restrict__ xrot, float* __restrict__ partial,
    int rows, int Kpad, int Npad, int words, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int row0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int rl = tid & 15;
    const int t_stream = exl3_stream_index_mul24(rl, col);
    __shared__ M5TileValue qs[256];
    float acc[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) acc[g] = 0.0f;
    const int ki = Kpad >> 4;
    const int nwu = words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(words, t_stream, wi, wi1, shift);
    for (int kt = 0; kt < ki; ++kt) {
        const uint32_t* tile = trellis + ((size_t)kt * nj + nt) * nwu;
        const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
        qs[rl * 16 + col] = q;
        __syncthreads();
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int tok = row0 + rl + g * 16;
            if (tok < rows) {
                const float* xr = xrot + (size_t)tok * Kpad + (size_t)kt * 16;
#pragma unroll
                for (int r = 0; r < 16; ++r) acc[g] = fmaf(xr[r], (float)qs[r * 16 + col], acc[g]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int tok = row0 + rl + g * 16;
        if (tok < rows) partial[(size_t)tok * Npad + nt * 16 + col] = acc[g];
    }
}

__global__ void __launch_bounds__(256) k_exl3_gemm_grouped_mul24(
    const ExpertMatDev* __restrict__ mats, const int32_t* __restrict__ sb_expert,
    const int32_t* __restrict__ sb_start, const int32_t* __restrict__ sb_rows,
    const int32_t* __restrict__ sb_count, const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int sb = blockIdx.y;
    if (sb >= *sb_count) return;
    const int e = sb_expert[sb];
    const int group_start = sb_start[sb];
    const int nrows = sb_rows[sb];
    const ExpertMatDev* mp = &mats[e];
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int rl = tid & 15;
    const int t_stream = exl3_stream_index_mul24(rl, col);
    __shared__ M5TileValue qs[256];
    const int nwu = mp->words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(mp->words, t_stream, wi, wi1, shift);
    const uint32_t* tr = mp->trellis;
    const int ki = mp->ki;
    for (int tile_row = 0; tile_row < nrows; tile_row += 64) {
        const int row0 = group_start + tile_row;
        const int valid = min(64, nrows - tile_row);
        float acc[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) acc[g] = 0.0f;
        for (int kt = 0; kt < ki; ++kt) {
            const uint32_t* tile = tr + ((size_t)kt * nj + nt) * nwu;
            const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
            qs[rl * 16 + col] = q;
            __syncthreads();
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int lr = rl + g * 16;
                if (lr < valid) {
                    const float* xr = xrot + (size_t)(row0 + lr) * Kpad + (size_t)kt * 16;
#pragma unroll
                    for (int r = 0; r < 16; ++r) acc[g] = fmaf(xr[r], (float)qs[r * 16 + col], acc[g]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int lr = rl + g * 16;
            if (lr < valid) partial[(size_t)(row0 + lr) * Npad + nt * 16 + col] = acc[g];
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_exl3_gemm_grouped_mul24_mr8(
    const ExpertMatDev* __restrict__ mats, const int32_t* __restrict__ sb_expert,
    const int32_t* __restrict__ sb_start, const int32_t* __restrict__ sb_rows,
    const int32_t* __restrict__ sb_count, const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int sb = blockIdx.y;
    if (sb >= *sb_count) return;
    const int e = sb_expert[sb];
    const int group_start = sb_start[sb];
    const int nrows = sb_rows[sb];
    const ExpertMatDev* mp = &mats[e];
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int nwu = mp->words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(mp->words, t_stream, wi, wi1, shift);
    const uint32_t* tr = mp->trellis;
    const int ki = mp->ki;
    for (int tile_row = 0; tile_row < nrows; tile_row += 8) {
        const int row0 = group_start + tile_row;
        const int valid = min(8, nrows - tile_row);
        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (int kt = 0; kt < ki; ++kt) {
            const uint32_t* tile = tr + ((size_t)kt * nj + nt) * nwu;
            const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < valid)
                    acc[r] = fmaf(xrot[(size_t)(row0 + r) * Kpad + (size_t)kt * 16 + ri],
                                  (float)q, acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 8, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 4, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1, 16);
            if (ri == 0 && r < valid) partial[(size_t)(row0 + r) * Npad + nt * 16 + col] = acc[r];
        }
    }
}

__global__ void __launch_bounds__(256) k_exl3_gemm_grouped_mul24_mr16_full(
    const ExpertMatDev* __restrict__ mats, const int32_t* __restrict__ sb_expert,
    const int32_t* __restrict__ sb_start, const int32_t* __restrict__ sb_rows,
    const int32_t* __restrict__ sb_count, const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int sb = blockIdx.y;
    if (sb >= *sb_count) return;
    const int e = sb_expert[sb];
    const int group_start = sb_start[sb];
    const int nrows = sb_rows[sb];
    const ExpertMatDev* mp = &mats[e];
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int nwu = mp->words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(mp->words, t_stream, wi, wi1, shift);
    const uint32_t* tr = mp->trellis;
    const int ki = mp->ki;
    for (int tile_row = 0; tile_row + 16 <= nrows; tile_row += 16) {
        const int row0 = group_start + tile_row;
        float acc[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
        for (int kt = 0; kt < ki; ++kt) {
            const uint32_t* tile = tr + ((size_t)kt * nj + nt) * nwu;
            const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
#pragma unroll
            for (int r = 0; r < 16; ++r)
                acc[r] = fmaf(xrot[(size_t)(row0 + r) * Kpad + (size_t)kt * 16 + ri],
                              (float)q, acc[r]);
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 8, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 4, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1, 16);
            if (ri == 0) partial[(size_t)(row0 + r) * Npad + nt * 16 + col] = acc[r];
        }
    }
}

__global__ void __launch_bounds__(256) k_exl3_gemm_grouped_mul24_mr32_full(
    const ExpertMatDev* __restrict__ mats, const int32_t* __restrict__ sb_expert,
    const int32_t* __restrict__ sb_start, const int32_t* __restrict__ sb_rows,
    const int32_t* __restrict__ sb_count, const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int sb = blockIdx.y;
    if (sb >= *sb_count) return;
    const int e = sb_expert[sb];
    const int group_start = sb_start[sb];
    const int nrows = sb_rows[sb];
    const ExpertMatDev* mp = &mats[e];
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int nwu = mp->words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(mp->words, t_stream, wi, wi1, shift);
    const uint32_t* tr = mp->trellis;
    const int ki = mp->ki;
    for (int tile_row = 0; tile_row + 32 <= nrows; tile_row += 32) {
        const int row0 = group_start + tile_row;
        float acc[32];
#pragma unroll
        for (int r = 0; r < 32; ++r) acc[r] = 0.0f;
        for (int kt = 0; kt < ki; ++kt) {
            const uint32_t* tile = tr + ((size_t)kt * nj + nt) * nwu;
            const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
#pragma unroll
            for (int r = 0; r < 32; ++r)
                acc[r] = fmaf(xrot[(size_t)(row0 + r) * Kpad + (size_t)kt * 16 + ri],
                              (float)q, acc[r]);
        }
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 8, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 4, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1, 16);
            if (ri == 0) partial[(size_t)(row0 + r) * Npad + nt * 16 + col] = acc[r];
        }
    }
}

__global__ void __launch_bounds__(256) k_exl3_gemm_grouped_mul24_mr16_tail(
    const ExpertMatDev* __restrict__ mats, const int32_t* __restrict__ sb_expert,
    const int32_t* __restrict__ sb_start, const int32_t* __restrict__ sb_rows,
    const int32_t* __restrict__ sb_count, const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int sb = blockIdx.y;
    if (sb >= *sb_count) return;
    const int e = sb_expert[sb];
    const int group_start = sb_start[sb];
    const int nrows = sb_rows[sb];
    const ExpertMatDev* mp = &mats[e];
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int nwu = mp->words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(mp->words, t_stream, wi, wi1, shift);
    const uint32_t* tr = mp->trellis;
    const int ki = mp->ki;
    const int tile_row = nrows & ~31;
    if (tile_row + 16 > (nrows & ~15)) return;
    const int row0 = group_start + tile_row;
    float acc[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    for (int kt = 0; kt < ki; ++kt) {
        const uint32_t* tile = tr + ((size_t)kt * nj + nt) * nwu;
        const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
#pragma unroll
        for (int r = 0; r < 16; ++r)
            acc[r] = fmaf(xrot[(size_t)(row0 + r) * Kpad + (size_t)kt * 16 + ri],
                          (float)q, acc[r]);
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 8, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 4, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2, 16);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1, 16);
        if (ri == 0) partial[(size_t)(row0 + r) * Npad + nt * 16 + col] = acc[r];
    }
}

__global__ void __launch_bounds__(256) k_exl3_gemm_grouped_mul24_mr8_tail(
    const ExpertMatDev* __restrict__ mats, const int32_t* __restrict__ sb_expert,
    const int32_t* __restrict__ sb_start, const int32_t* __restrict__ sb_rows,
    const int32_t* __restrict__ sb_count, const float* __restrict__ xrot, float* __restrict__ partial,
    int Kpad, int Npad, int nj, const int8_t* __restrict__ lut) {
    const int nt = blockIdx.x;
    const int sb = blockIdx.y;
    if (sb >= *sb_count) return;
    const int e = sb_expert[sb];
    const int group_start = sb_start[sb];
    const int nrows = sb_rows[sb];
    const ExpertMatDev* mp = &mats[e];
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int ri = tid & 15;
    const int t_stream = exl3_stream_index_mul24(ri, col);
    const int nwu = mp->words >> 1;
    int wi = 0, wi1 = 0, shift = 0;
    exl3_prep_window(mp->words, t_stream, wi, wi1, shift);
    const uint32_t* tr = mp->trellis;
    const int ki = mp->ki;
    for (int tile_row = nrows & ~15; tile_row < nrows; tile_row += 8) {
        const int row0 = group_start + tile_row;
        const int valid = min(8, nrows - tile_row);
        float acc[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (int kt = 0; kt < ki; ++kt) {
            const uint32_t* tile = tr + ((size_t)kt * nj + nt) * nwu;
            const auto q = exl3_decode_win(tile[wi], tile[wi1], shift, lut);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < valid)
                    acc[r] = fmaf(xrot[(size_t)(row0 + r) * Kpad + (size_t)kt * 16 + ri],
                                  (float)q, acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 8, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 4, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2, 16);
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1, 16);
            if (ri == 0 && r < valid) partial[(size_t)(row0 + r) * Npad + nt * 16 + col] = acc[r];
        }
    }
}

__device__ __forceinline__ float m5_mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

template <int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) k_m5_bf16_f32_mmvf_r16(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int n_in) {
    const int t = threadIdx.x;
    const int row0 = blockIdx.y * 16;
    const uint16_t* row = w + (size_t)blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[16][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < 16; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = __ldg(weights2 + pair);
        const float w0 = bf16_to_f32_d((uint16_t)weight);
        const float w1 = bf16_to_f32_d((uint16_t)(weight >> 16));
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float2 input = __ldg(reinterpret_cast<const float2*>(
                x + (size_t)(row0 + k) * ldx) + pair);
            acc[k] = __fmaf_rn(w0, input.x, acc[k]);
            acc[k] = __fmaf_rn(w1, input.y, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] = m5_mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) {
#pragma unroll
            for (int k = 0; k < 16; ++k) partials[k][t / 32] = acc[k];
        }
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int k = 0; k < 16; ++k) acc[k] = m5_mmvf_warp_sum(partials[k][t]);
        }
    }
    if (t == 0) {
#pragma unroll
        for (int k = 0; k < 16; ++k) y[(size_t)(row0 + k) * ldy + blockIdx.x] = acc[k];
    }
}

template <int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE) k_m5_bf16_f32_mmvf_r32(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int n_in) {
    const int t = threadIdx.x;
    const int row0 = blockIdx.y * 32;
    const uint16_t* row = w + (size_t)blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[32][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < 32; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) acc[k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = __ldg(weights2 + pair);
        const float w0 = bf16_to_f32_d((uint16_t)weight);
        const float w1 = bf16_to_f32_d((uint16_t)(weight >> 16));
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float2 input = __ldg(reinterpret_cast<const float2*>(
                x + (size_t)(row0 + k) * ldx) + pair);
            acc[k] = __fmaf_rn(w0, input.x, acc[k]);
            acc[k] = __fmaf_rn(w1, input.y, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < 32; ++k) acc[k] = m5_mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) {
#pragma unroll
            for (int k = 0; k < 32; ++k) partials[k][t / 32] = acc[k];
        }
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int k = 0; k < 32; ++k) acc[k] = m5_mmvf_warp_sum(partials[k][t]);
        }
    }
    if (t == 0) {
#pragma unroll
        for (int k = 0; k < 32; ++k) y[(size_t)(row0 + k) * ldy + blockIdx.x] = acc[k];
    }
}

int m5_mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

__device__ __forceinline__ float post_out_value(float v, const uint16_t* svh_entry, bool clamp_relu2, float clamp_scale) {
    float x = bf16_round_d(v * f16_to_f32_d(*svh_entry));
    if (clamp_relu2) {
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = c > 0.0f ? c : 0.0f;
        x = bf16_round_d(r * r);
    }
    return x;
}

#include "m5_fusion.cuh"

__global__ void __launch_bounds__(128) k_exl3_out_h128(
    const float* __restrict__ partial, const uint16_t* __restrict__ svh, float* __restrict__ y,
    int rows, int Npad, int n_out, int y_stride, int bf16_out) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float v[128];
    v[tid] = partial[(size_t)row * Npad + (size_t)g * 128 + tid] * kExl3GridStep;
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    const int col = g * 128 + tid;
    if (col < n_out) {
        float val = v[tid] * f16_to_f32_d(svh[col]);
        if (bf16_out) val = bf16_round_d(val);
        y[(size_t)row * y_stride + col] = val;
    }
}

__global__ void __launch_bounds__(128) k_exl3_out_h128_expert(
    const float* __restrict__ partial, const ExpertMatDev* __restrict__ mats,
    const int32_t* __restrict__ row_expert, const int32_t* __restrict__ row_dst,
    float* __restrict__ y, int rows, int Npad, int n_out, int y_stride,
    int clamp_relu2, float clamp_scale) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    if (row_expert[row] < 0) return;
    const int tid = threadIdx.x;
    __shared__ float v[128];
    v[tid] = partial[(size_t)row * Npad + (size_t)g * 128 + tid] * kExl3GridStep;
    __syncthreads();
    fwht128_smem(v, (uint32_t)tid);
    const int col = g * 128 + tid;
    if (col < n_out) {
        const int e = row_expert[row];
        const int dst = row_dst ? row_dst[row] : row;
        y[(size_t)dst * y_stride + col] =
            post_out_value(v[tid], mats[e].svh + col, clamp_relu2 != 0, clamp_scale);
    }
}

template <int NT>
__global__ void __launch_bounds__(256) k_f32_matvec_w_t(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    int K, int N, int x_stride, int y_stride, int bf16_out) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + wid;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (o < N) {
        const float* wr = w + (size_t)o * K;
        for (int k = lane; k < K; k += 32) {
            const float wv = wr[k];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fmaf(wv, x[(size_t)t * x_stride + k], acc[t]);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[t];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) y[(size_t)t * y_stride + o] = bf16_out ? bf16_round_d(v) : v;
        }
    }
}

__global__ void __launch_bounds__(256) k_f32_to_bf16_rows(
    const float* __restrict__ x, uint16_t* __restrict__ y, int K, int x_stride) {
    const int row = blockIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < K) y[(size_t)row * K + k] = f32_to_bf16_d(x[(size_t)row * x_stride + k]);
}

__global__ void __launch_bounds__(256) k_bf16_round_inplace(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = bf16_round_d(x[i]);
}

__global__ void __launch_bounds__(256) k_f32_gemm_w(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    int rows, int K, int N, int x_stride, int y_stride, int bf16_out) {
    const int nt = blockIdx.x;
    const int row0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int col = tid >> 4;
    const int tok_lane = tid & 15;
    const int o = nt * 16 + col;
    float acc[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) acc[g] = 0.0f;
    if (o < N) {
        const float* wr = w + (size_t)o * K;
        for (int k = 0; k < K; ++k) {
            const float wv = wr[k];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int tok = row0 + tok_lane + g * 16;
                if (tok < rows) acc[g] = fmaf(wv, x[(size_t)tok * x_stride + k], acc[g]);
            }
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int tok = row0 + tok_lane + g * 16;
            if (tok < rows) y[(size_t)tok * y_stride + o] = bf16_out ? bf16_round_d(acc[g]) : acc[g];
        }
    }
}

template <int NT>
__global__ __launch_bounds__(256) void k_int8_head_vec_t(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y,
    int K, int N, int x_stride, int y_stride) {
    constexpr int ROWS = 4;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * (8 * ROWS) + wid * ROWS;
    if (o >= N) return;
    const int n_scales = K >> 5;
    const int s_lane = lane >> 1;
    float acc[NT][ROWS];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[t][r] = 0.0f;
    }
    for (int base = 0; base < K; base += 512) {
        const int off = base + (lane << 4);
        float4 xv0[NT], xv1[NT], xv2[NT], xv3[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float* xp = x + (size_t)t * x_stride + off;
            xv0[t] = *reinterpret_cast<const float4*>(xp);
            xv1[t] = *reinterpret_cast<const float4*>(xp + 4);
            xv2[t] = *reinterpret_cast<const float4*>(xp + 8);
            xv3[t] = *reinterpret_cast<const float4*>(xp + 12);
        }
        const int s_off = (base >> 5) + s_lane;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (o + r < N) {
                const uint32_t* wptr = reinterpret_cast<const uint32_t*>(codes + (size_t)(o + r) * K + off);
                const uint32_t p0 = m5_load_nt_u32(wptr);
                const uint32_t p1 = m5_load_nt_u32(wptr + 1);
                const uint32_t p2 = m5_load_nt_u32(wptr + 2);
                const uint32_t p3 = m5_load_nt_u32(wptr + 3);
                const float sc = f16_to_f32_d(scales[(size_t)(o + r) * n_scales + s_off]);

#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    float s = 0.0f;
                    s = fmaf((float)(int8_t)(p0),       xv0[t].x, s);
                    s = fmaf((float)(int8_t)(p0 >> 8),  xv0[t].y, s);
                    s = fmaf((float)(int8_t)(p0 >> 16), xv0[t].z, s);
                    s = fmaf((float)(int8_t)(p0 >> 24), xv0[t].w, s);
                    s = fmaf((float)(int8_t)(p1),       xv1[t].x, s);
                    s = fmaf((float)(int8_t)(p1 >> 8),  xv1[t].y, s);
                    s = fmaf((float)(int8_t)(p1 >> 16), xv1[t].z, s);
                    s = fmaf((float)(int8_t)(p1 >> 24), xv1[t].w, s);
                    s = fmaf((float)(int8_t)(p2),       xv2[t].x, s);
                    s = fmaf((float)(int8_t)(p2 >> 8),  xv2[t].y, s);
                    s = fmaf((float)(int8_t)(p2 >> 16), xv2[t].z, s);
                    s = fmaf((float)(int8_t)(p2 >> 24), xv2[t].w, s);
                    s = fmaf((float)(int8_t)(p3),       xv3[t].x, s);
                    s = fmaf((float)(int8_t)(p3 >> 8),  xv3[t].y, s);
                    s = fmaf((float)(int8_t)(p3 >> 16), xv3[t].z, s);
                    s = fmaf((float)(int8_t)(p3 >> 24), xv3[t].w, s);
                    acc[t][r] = fmaf(s, sc, acc[t][r]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float v = acc[t][r];
            v += m5_xor_f32_16(v);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0 && o + r < N) y[(size_t)t * y_stride + o + r] = v;
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256) k_int8_head_t(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y,
    int K, int N, int x_stride, int y_stride) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + wid;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (o < N) {
        const int srow = o * (K >> 5);
        const int8_t* crow = codes + (size_t)o * K;
        for (int k = lane; k < K; k += 32) {
            const float sc = f16_to_f32_d(scales[srow + (k >> 5)]);
            const float wv = (float)crow[k] * sc;
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fmaf(wv, x[(size_t)t * x_stride + k], acc[t]);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[t];
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (lane == 0) y[(size_t)t * y_stride + o] = v;
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256) k_int8_head_packed_t(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y,
    int K, int N, int x_stride, int y_stride) {
    constexpr int ROWS = 4;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * (8 * ROWS) + wid * ROWS;
    const int component = lane & 3;
    float acc[NT][ROWS];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[t][r] = 0.0f;
    }
    if (o < N) {
        for (int base = 0; base < K; base += 128) {
            float4 xv[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                xv[t] = *reinterpret_cast<const float4*>(x + (size_t)t * x_stride + base + 4 * lane);
            }
            uint32_t packed[ROWS] = {};
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (o + r < N) {
                    const int8_t* crow = codes + (size_t)(o + r) * K + base + 4 * lane;
                    packed[r] = *reinterpret_cast<const uint32_t*>(crow);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int src = (lane >> 2) + 8 * j;
                float xv_j[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) {

                    const float x0 = __shfl_sync(0xffffffffu, xv[t].x, src);
                    const float x1 = __shfl_sync(0xffffffffu, xv[t].y, src);
                    const float x2 = __shfl_sync(0xffffffffu, xv[t].z, src);
                    const float x3 = __shfl_sync(0xffffffffu, xv[t].w, src);
                    xv_j[t] = component == 0 ? x0 : component == 1 ? x1 : component == 2 ? x2 : x3;
                }
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const uint32_t bits = __shfl_sync(0xffffffffu, packed[r], src);
                    int code = (int)((bits >> (8 * component)) & 0xffu);
                    if (code >= 128) code -= 256;
                    const float sc = o + r < N
                        ? f16_to_f32_d(scales[(size_t)(o + r) * (K >> 5) + (base >> 5) + j])
                        : 0.0f;
                    const float wv = (float)code * sc;
#pragma unroll
                    for (int t = 0; t < NT; ++t) acc[t][r] = fmaf(wv, xv_j[t], acc[t][r]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float v = acc[t][r];
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (lane == 0 && o + r < N) y[(size_t)t * y_stride + o + r] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_wide_read_rms(
    const float* __restrict__ streams, const float* __restrict__ read_logit,
    const float* __restrict__ norm_w, float* __restrict__ out,
    int dim, int nstreams, float eps) {
    __shared__ float sred[8];
    __shared__ float sfac[8];
    const int row = blockIdx.x;
    if (threadIdx.x < nstreams && threadIdx.x < 8) sfac[threadIdx.x] = sigmoid_d(read_logit[threadIdx.x]);
    __syncthreads();
    const float* row_s = streams + (size_t)row * nstreams * dim;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < nstreams; ++s) mix += sfac[s] * row_s[(size_t)s * dim + d];
        const float x = bf16_round_d(mix);
        sq = fmaf(x, x, sq);
    }
    const float tot = block_sum_256(sq, sred);
    const float inv = rsqrtf(tot / (float)dim + eps);
    float* dst = out + (size_t)row * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float mix = 0.0f;
        for (int s = 0; s < nstreams; ++s) mix += sfac[s] * row_s[(size_t)s * dim + d];
        const float x = bf16_round_d(mix);
        dst[d] = bf16_round_d(x * inv * norm_w[d]);
    }
}

__global__ void __launch_bounds__(256) k_wide_write(
    float* __restrict__ streams, const float* __restrict__ update, const float* __restrict__ extra_update,
    const float* __restrict__ write_logit, const float* __restrict__ retention_logit,
    float max_forget, int dim, int nstreams) {
    __shared__ float sw[8];
    __shared__ float sr[8];
    if (threadIdx.x < nstreams && threadIdx.x < 8) {
        sw[threadIdx.x] = 2.0f * sigmoid_d(write_logit[threadIdx.x]);
        sr[threadIdx.x] = 1.0f - max_forget * sigmoid_d(-retention_logit[threadIdx.x]);
    }
    __syncthreads();
    const int row = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const size_t uidx = (size_t)row * dim + d;
    float u = update ? update[uidx] : 0.0f;
    if (extra_update) u = bf16_round_d(u + extra_update[uidx]);
    float* row_s = streams + (size_t)row * nstreams * dim;
    for (int s = 0; s < nstreams; ++s) {
        const size_t idx = (size_t)s * dim + d;
        row_s[idx] = row_s[idx] * sr[s] + u * sw[s];
    }
}

__global__ void __launch_bounds__(256) k_rmsnorm_out(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int dim, float eps) {
    __shared__ float sred[8];
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * dim;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) sq = fmaf(xr[d], xr[d], sq);
    const float tot = block_sum_256(sq, sred);
    const float inv = rsqrtf(tot / (float)dim + eps);
    float* yr = y + (size_t)row * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) yr[d] = bf16_round_d(xr[d] * inv * w[d]);
}

__global__ void __launch_bounds__(256) k_layernorm_out(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ y, int dim, float eps, const int* live_pos = nullptr) {
    __shared__ float sred[8];
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * dim;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) sum += xr[d];
    const float mean = block_sum_256(sum, sred) / (float)dim;
    float var = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float df = xr[d] - mean;
        var = fmaf(df, df, var);
    }
    const float inv = rsqrtf(block_sum_256(var, sred) / (float)dim + eps);
    float* yr = y + (size_t)(row + (live_pos ? *live_pos : 0)) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        yr[d] = bf16_round_d((xr[d] - mean) * inv * w[d] + b[d]);
}

__global__ void __launch_bounds__(256) k_clamped_relu2(float* __restrict__ x, int64_t n, float scale) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c = scale * tanhf(x[i] / scale);
    const float r = c > 0.0f ? c : 0.0f;
    x[i] = bf16_round_d(r * r);
}

__global__ void __launch_bounds__(128) k_clamped_relu2_out(
    const float* __restrict__ x, float* __restrict__ y, int64_t n, float scale) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c = scale * tanhf(x[i] / scale);
    const float r = c > 0.0f ? c : 0.0f;
    y[i] = bf16_round_d(r * r);
}

__global__ void __launch_bounds__(256) k_gdp_conv_silu(
    float* __restrict__ hist, const float* __restrict__ x, const float* __restrict__ wconv,
    float* __restrict__ out, int rows, int channels, float* __restrict__ snap, int snap_stride) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float w0 = wconv[c * 4 + 0], w1 = wconv[c * 4 + 1], w2 = wconv[c * 4 + 2], w3 = wconv[c * 4 + 3];
    float s0 = hist[c * 3 + 0], s1 = hist[c * 3 + 1], s2 = hist[c * 3 + 2];
    for (int t = 0; t < rows; ++t) {
        const float xv = x[(size_t)t * channels + c];
        float y = s0 * w0 + s1 * w1 + s2 * w2 + xv * w3;
        y = bf16_round_d(y);
        out[(size_t)t * channels + c] = bf16_round_d(silu_d(y));
        s0 = s1; s1 = s2; s2 = bf16_round_d(xv);
        if (snap) {
            float* sp = snap + (size_t)t * snap_stride + c * 3;
            sp[0] = s0; sp[1] = s1; sp[2] = s2;
        }
    }
    hist[c * 3 + 0] = s0; hist[c * 3 + 1] = s1; hist[c * 3 + 2] = s2;
}

__global__ void __launch_bounds__(256) k_gdp_gates(
    const float* __restrict__ decay_logits, const float* __restrict__ beta_logits,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float* __restrict__ log_decay, float* __restrict__ beta,
    int rows, int heads, int nh) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads) return;
    const int h = i % heads;
    const float x = decay_logits[i] + dt_bias[h];
    log_decay[i] = -__expf(a_log[h]) * softplus_d(x);
    const size_t b = (size_t)i * nh;
    for (int u = 0; u < nh; ++u) beta[b + u] = sigmoid_d(beta_logits[b + u]);
}

__global__ void __launch_bounds__(256) k_gdp_recurrence(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ log_decay, const float* __restrict__ beta,
    float* __restrict__ state, float* __restrict__ out,
    float* __restrict__ snap_ssm, int snap_stride,
    int rows, int heads, int dk, int dv, int nh) {
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int vi = tid >> 2;
    const int sub = tid & 3;
    const int dper = dk >> 2;
    float* sh = state + (size_t)head * dv * dk;
    __shared__ float qh[128];
    __shared__ float kh[4][128];
    __shared__ float vsh[4][64];
    __shared__ float betash[4];
    __shared__ float red[8];
    const float q_scale = rsqrtf((float)dk);
    for (int t = 0; t < rows; ++t) {
        if (tid < dk) qh[tid] = q[((size_t)t * heads + head) * dk + tid];
        for (int u = 0; u < nh; ++u) {
            if (tid < dk) kh[u][tid] = k[(((size_t)t * heads + head) * nh + u) * dk + tid];
            if (tid < dv) vsh[u][tid] = v[(((size_t)t * heads + head) * nh + u) * dv + tid];
        }
        if (tid < nh) betash[tid] = beta[((size_t)t * heads + head) * nh + tid];
        __syncthreads();
        float sq = (tid < dk) ? qh[tid] * qh[tid] : 0.0f;
        float qsum = block_sum_256(sq, red);
        const float qinv = rsqrtf(qsum + 1e-6f) * q_scale;
        if (tid < dk) qh[tid] *= qinv;
        for (int u = 0; u < nh; ++u) {
            float ks = (tid < dk) ? kh[u][tid] * kh[u][tid] : 0.0f;
            float ksum = block_sum_256(ks, red);
            const float kinv = rsqrtf(ksum + 1e-6f);
            if (tid < dk) kh[u][tid] *= kinv;
        }
        __syncthreads();
        const float decay = __expf(log_decay[(size_t)t * heads + head]);
        if (vi < dv) {
            for (int kk = 0; kk < dper; ++kk) {
                const size_t idx = (size_t)vi * dk + sub * dper + kk;
                sh[idx] *= decay;
            }
        }
        __syncthreads();
        for (int u = 0; u < nh; ++u) {
            float sk = 0.0f;
            if (vi < dv) {
                for (int kk = 0; kk < dper; ++kk) {
                    const int kd = sub * dper + kk;
                    sk = fmaf(sh[(size_t)vi * dk + kd], kh[u][kd], sk);
                }
            }
            sk += __shfl_xor_sync(0xffffffffu, sk, 1, 4);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2, 4);
            const float delta = betash[u] * (vsh[u][vi < dv ? vi : 0] - sk);
            if (vi < dv) {
                for (int kk = 0; kk < dper; ++kk) {
                    const int kd = sub * dper + kk;
                    const size_t idx = (size_t)vi * dk + kd;
                    sh[idx] = fmaf(delta, kh[u][kd], sh[idx]);
                }
            }
            __syncthreads();
        }
        float o = 0.0f;
        if (vi < dv) {
            for (int kk = 0; kk < dper; ++kk) {
                const int kd = sub * dper + kk;
                o = fmaf(sh[(size_t)vi * dk + kd], qh[kd], o);
            }
        }
        o += __shfl_xor_sync(0xffffffffu, o, 1, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 2, 4);
        if (sub == 0 && vi < dv)
            out[((size_t)t * heads + head) * dv + vi] = bf16_round_d(o);
        if (snap_ssm && vi < dv) {
            float* sdst = snap_ssm + (size_t)t * snap_stride + (size_t)head * dv * dk;
            for (int kk = 0; kk < dper; ++kk) {
                const int kd = sub * dper + kk;
                const size_t idx = (size_t)vi * dk + kd;
                sdst[idx] = sh[idx];
            }
        }
        __syncthreads();
    }
}

template <int DK, int DV, int NH>
__global__ void __launch_bounds__(256) k_gdp_recurrence_reg(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ log_decay, const float* __restrict__ beta,
    float* __restrict__ state, float* __restrict__ out,
    float* __restrict__ snap_ssm, int snap_stride,
    int rows, int heads) {
    static_assert(DK == 128 && DV == 64 && NH == 3, "register GDP arm requires DK=128/DV=64/NH=3");
    constexpr int dper = DK / 4;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int vi = tid >> 2;
    const int sub = tid & 3;
    float* sh = state + (size_t)head * DV * DK;
    __shared__ float qh[DK];
    __shared__ float kh[NH][DK];
    __shared__ float vsh[NH][DV];
    __shared__ float betash[NH];
    __shared__ float red[8];
    float s[dper];
#pragma unroll
    for (int kk = 0; kk < dper; ++kk)
        s[kk] = sh[(size_t)vi * DK + sub * dper + kk];
    const float q_scale = rsqrtf((float)DK);
    for (int t = 0; t < rows; ++t) {
        if (tid < DK) qh[tid] = q[((size_t)t * heads + head) * DK + tid];
        for (int u = 0; u < NH; ++u) {
            if (tid < DK) kh[u][tid] = k[(((size_t)t * heads + head) * NH + u) * DK + tid];
            if (tid < DV) vsh[u][tid] = v[(((size_t)t * heads + head) * NH + u) * DV + tid];
        }
        if (tid < NH) betash[tid] = beta[((size_t)t * heads + head) * NH + tid];
        __syncthreads();
        float sq = (tid < DK) ? qh[tid] * qh[tid] : 0.0f;
        float qsum = block_sum_256(sq, red);
        const float qinv = rsqrtf(qsum + 1e-6f) * q_scale;
        if (tid < DK) qh[tid] *= qinv;
        for (int u = 0; u < NH; ++u) {
            float ks = (tid < DK) ? kh[u][tid] * kh[u][tid] : 0.0f;
            float ksum = block_sum_256(ks, red);
            const float kinv = rsqrtf(ksum + 1e-6f);
            if (tid < DK) kh[u][tid] *= kinv;
        }
        __syncthreads();
        const float decay = __expf(log_decay[(size_t)t * heads + head]);
#pragma unroll
        for (int kk = 0; kk < dper; ++kk) s[kk] *= decay;
        for (int u = 0; u < NH; ++u) {
            float sk = 0.0f;
#pragma unroll
            for (int kk = 0; kk < dper; ++kk) {
                const int kd = sub * dper + kk;
                sk = fmaf(s[kk], kh[u][kd], sk);
            }
            sk += __shfl_xor_sync(0xffffffffu, sk, 1, 4);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2, 4);
            const float delta = betash[u] * (vsh[u][vi] - sk);
#pragma unroll
            for (int kk = 0; kk < dper; ++kk) {
                const int kd = sub * dper + kk;
                s[kk] = fmaf(delta, kh[u][kd], s[kk]);
            }
        }
        float o = 0.0f;
#pragma unroll
        for (int kk = 0; kk < dper; ++kk) {
            const int kd = sub * dper + kk;
            o = fmaf(s[kk], qh[kd], o);
        }
        o += __shfl_xor_sync(0xffffffffu, o, 1, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 2, 4);
        if (sub == 0)
            out[((size_t)t * heads + head) * DV + vi] = bf16_round_d(o);
        if (snap_ssm) {
            float* sdst = snap_ssm + (size_t)t * snap_stride + (size_t)head * DV * DK;
#pragma unroll
            for (int kk = 0; kk < dper; ++kk)
                sdst[(size_t)vi * DK + sub * dper + kk] = s[kk];
        }
        __syncthreads();
    }
    if (!snap_ssm) {
#pragma unroll
        for (int kk = 0; kk < dper; ++kk)
            sh[(size_t)vi * DK + sub * dper + kk] = s[kk];
    }
}

__global__ void __launch_bounds__(256) k_m5_batch_gdp_conv_qkv(
    const M5BatchGdpPtrs* __restrict__ table, const M5BatchMeta* __restrict__ meta,
    int gdp_idx, int gdp_total,
    const float* __restrict__ xq, const float* __restrict__ wq, float* __restrict__ oq, float* __restrict__ sq,
    const float* __restrict__ xk, const float* __restrict__ wk, float* __restrict__ ok, float* __restrict__ sk,
    const float* __restrict__ xv, const float* __restrict__ wv, float* __restrict__ ov, float* __restrict__ sv,
    int per_slot, int qdim, int kdim, int vdim) {
    const int a = (int)blockIdx.y;
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const M5BatchGdpPtrs& gp = table[(size_t)meta->slot_ids[a] * (size_t)gdp_total + (size_t)gdp_idx];
    const int r0 = a * per_slot;
    float* hist;
    const float* x;
    const float* wconv;
    float* out;
    float* snap;
    int c, channels;
    if (idx < qdim) {
        c = idx; channels = qdim;
        hist = gp.cq; x = xq + (size_t)r0 * qdim; wconv = wq; out = oq + (size_t)r0 * qdim;
        snap = sq ? (sq + (size_t)r0 * qdim * 3) : nullptr;
    } else if (idx < qdim + kdim) {
        c = idx - qdim; channels = kdim;
        hist = gp.ck; x = xk + (size_t)r0 * kdim; wconv = wk; out = ok + (size_t)r0 * kdim;
        snap = sk ? (sk + (size_t)r0 * kdim * 3) : nullptr;
    } else if (idx < qdim + kdim + vdim) {
        c = idx - qdim - kdim; channels = vdim;
        hist = gp.cv; x = xv + (size_t)r0 * vdim; wconv = wv; out = ov + (size_t)r0 * vdim;
        snap = sv ? (sv + (size_t)r0 * vdim * 3) : nullptr;
    } else {
        return;
    }
    const int snap_stride = channels * 3;
    const float w0 = wconv[c * 4 + 0], w1 = wconv[c * 4 + 1], w2 = wconv[c * 4 + 2], w3 = wconv[c * 4 + 3];
    float s0 = hist[c * 3 + 0], s1 = hist[c * 3 + 1], s2 = hist[c * 3 + 2];
    for (int t = 0; t < per_slot; ++t) {
        const float val = x[(size_t)t * channels + c];
        float y = __fmaf_rn(val, w3, __fmaf_rn(s2, w2, __fmaf_rn(s1, w1, __fmul_rn(s0, w0))));
        y = bf16_round_d(y);
        out[(size_t)t * channels + c] = bf16_round_d(silu_d(y));
        s0 = s1; s1 = s2; s2 = bf16_round_d(val);
        if (snap) {
            float* sp = snap + (size_t)t * snap_stride + c * 3;
            sp[0] = s0; sp[1] = s1; sp[2] = s2;
        }
    }
    hist[c * 3 + 0] = s0; hist[c * 3 + 1] = s1; hist[c * 3 + 2] = s2;
}

template <int DK, int DV, int NH>
__global__ void __launch_bounds__(256) k_m5_batch_gdp_recurrence_reg(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ log_decay, const float* __restrict__ beta,
    const M5BatchGdpPtrs* __restrict__ table, const M5BatchMeta* __restrict__ meta,
    int gdp_idx, int gdp_total,
    float* __restrict__ out, float* __restrict__ snap_ssm, int snap_stride,
    int per_slot, int heads) {
    static_assert(DK == 128 && DV == 64 && NH == 3, "register GDP arm requires DK=128/DV=64/NH=3");
    constexpr int dper = DK / 4;
    const int head = blockIdx.x;
    const int a = blockIdx.y;
    const int tid = threadIdx.x;
    const int vi = tid >> 2;
    const int sub = tid & 3;
    const int r0 = a * per_slot;
    q += (size_t)r0 * heads * DK;
    k += (size_t)r0 * heads * NH * DK;
    v += (size_t)r0 * heads * NH * DV;
    log_decay += (size_t)r0 * heads;
    beta += (size_t)r0 * heads * NH;
    out += (size_t)r0 * heads * DV;
    if (snap_ssm) snap_ssm += (size_t)r0 * snap_stride;
    float* sh = table[(size_t)meta->slot_ids[a] * (size_t)gdp_total + (size_t)gdp_idx].ssm + (size_t)head * DV * DK;
    __shared__ float qh[DK];
    __shared__ float kh[NH][DK];
    __shared__ float vsh[NH][DV];
    __shared__ float betash[NH];
    __shared__ float red[8];
    float s[dper];
#pragma unroll
    for (int kk = 0; kk < dper; ++kk)
        s[kk] = sh[(size_t)vi * DK + sub * dper + kk];
    const float q_scale = rsqrtf((float)DK);
    for (int t = 0; t < per_slot; ++t) {
        if (tid < DK) qh[tid] = q[((size_t)t * heads + head) * DK + tid];
        for (int u = 0; u < NH; ++u) {
            if (tid < DK) kh[u][tid] = k[(((size_t)t * heads + head) * NH + u) * DK + tid];
            if (tid < DV) vsh[u][tid] = v[(((size_t)t * heads + head) * NH + u) * DV + tid];
        }
        if (tid < NH) betash[tid] = beta[((size_t)t * heads + head) * NH + tid];
        __syncthreads();
        float sq = (tid < DK) ? qh[tid] * qh[tid] : 0.0f;
        float qsum = block_sum_256(sq, red);
        const float qinv = rsqrtf(qsum + 1e-6f) * q_scale;
        if (tid < DK) qh[tid] *= qinv;
        for (int u = 0; u < NH; ++u) {
            float ks = (tid < DK) ? kh[u][tid] * kh[u][tid] : 0.0f;
            float ksum = block_sum_256(ks, red);
            const float kinv = rsqrtf(ksum + 1e-6f);
            if (tid < DK) kh[u][tid] *= kinv;
        }
        __syncthreads();
        const float decay = __expf(log_decay[(size_t)t * heads + head]);
#pragma unroll
        for (int kk = 0; kk < dper; ++kk) s[kk] *= decay;
        for (int u = 0; u < NH; ++u) {
            float sk = 0.0f;
#pragma unroll
            for (int kk = 0; kk < dper; ++kk) {
                const int kd = sub * dper + kk;
                sk = fmaf(s[kk], kh[u][kd], sk);
            }
            sk += __shfl_xor_sync(0xffffffffu, sk, 1, 4);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2, 4);
            const float delta = betash[u] * (vsh[u][vi] - sk);
#pragma unroll
            for (int kk = 0; kk < dper; ++kk) {
                const int kd = sub * dper + kk;
                s[kk] = fmaf(delta, kh[u][kd], s[kk]);
            }
        }
        float o = 0.0f;
#pragma unroll
        for (int kk = 0; kk < dper; ++kk) {
            const int kd = sub * dper + kk;
            o = fmaf(s[kk], qh[kd], o);
        }
        o += __shfl_xor_sync(0xffffffffu, o, 1, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 2, 4);
        if (sub == 0)
            out[((size_t)t * heads + head) * DV + vi] = bf16_round_d(o);
        if (snap_ssm) {
            float* sdst = snap_ssm + (size_t)t * snap_stride + (size_t)head * DV * DK;
#pragma unroll
            for (int kk = 0; kk < dper; ++kk)
                sdst[(size_t)vi * DK + sub * dper + kk] = s[kk];
        }
        __syncthreads();
    }
    if (!snap_ssm) {
#pragma unroll
        for (int kk = 0; kk < dper; ++kk)
            sh[(size_t)vi * DK + sub * dper + kk] = s[kk];
    }
}

__global__ void __launch_bounds__(256) k_m5_batch_gdp_recurrence(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ log_decay, const float* __restrict__ beta,
    const M5BatchGdpPtrs* __restrict__ table, const M5BatchMeta* __restrict__ meta,
    int gdp_idx, int gdp_total,
    float* __restrict__ out, float* __restrict__ snap_ssm, int snap_stride,
    int per_slot, int heads, int dk, int dv, int nh) {
    const int head = blockIdx.x;
    const int a = blockIdx.y;
    const int tid = threadIdx.x;
    const int vi = tid >> 2;
    const int sub = tid & 3;
    const int dper = dk / 4;
    const int r0 = a * per_slot;
    q += (size_t)r0 * heads * dk;
    k += (size_t)r0 * heads * nh * dk;
    v += (size_t)r0 * heads * nh * dv;
    log_decay += (size_t)r0 * heads;
    beta += (size_t)r0 * heads * nh;
    out += (size_t)r0 * heads * dv;
    if (snap_ssm) snap_ssm += (size_t)r0 * snap_stride;
    float* sh = table[(size_t)meta->slot_ids[a] * (size_t)gdp_total + (size_t)gdp_idx].ssm + (size_t)head * dv * dk;
    __shared__ float qh[128];
    __shared__ float kh[4][128];
    __shared__ float vsh[4][64];
    __shared__ float betash[4];
    __shared__ float red[8];
    const float q_scale = rsqrtf((float)dk);
    for (int t = 0; t < per_slot; ++t) {
        if (tid < dk) qh[tid] = q[((size_t)t * heads + head) * dk + tid];
        for (int u = 0; u < nh; ++u) {
            if (tid < dk) kh[u][tid] = k[(((size_t)t * heads + head) * nh + u) * dk + tid];
            if (tid < dv) vsh[u][tid] = v[(((size_t)t * heads + head) * nh + u) * dv + tid];
        }
        if (tid < nh) betash[tid] = beta[((size_t)t * heads + head) * nh + tid];
        __syncthreads();
        float sq = (tid < dk) ? qh[tid] * qh[tid] : 0.0f;
        float qsum = block_sum_256(sq, red);
        const float qinv = rsqrtf(qsum + 1e-6f) * q_scale;
        if (tid < dk) qh[tid] *= qinv;
        for (int u = 0; u < nh; ++u) {
            float ks = (tid < dk) ? kh[u][tid] * kh[u][tid] : 0.0f;
            float ksum = block_sum_256(ks, red);
            const float kinv = rsqrtf(ksum + 1e-6f);
            if (tid < dk) kh[u][tid] *= kinv;
        }
        __syncthreads();
        const float decay = __expf(log_decay[(size_t)t * heads + head]);
        if (vi < dv) {
            for (int kk = 0; kk < dper; ++kk) {
                const int kd = sub * dper + kk;
                sh[(size_t)vi * dk + kd] *= decay;
            }
        }
        __syncthreads();
        for (int u = 0; u < nh; ++u) {
            float sk = 0.0f;
            if (vi < dv) {
                for (int kk = 0; kk < dper; ++kk) {
                    const int kd = sub * dper + kk;
                    sk = fmaf(sh[(size_t)vi * dk + kd], kh[u][kd], sk);
                }
            }
            sk += __shfl_xor_sync(0xffffffffu, sk, 1, 4);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2, 4);
            const float delta = betash[u] * (vsh[u][vi < dv ? vi : 0] - sk);
            if (vi < dv) {
                for (int kk = 0; kk < dper; ++kk) {
                    const int kd = sub * dper + kk;
                    sh[(size_t)vi * dk + kd] = fmaf(delta, kh[u][kd], sh[(size_t)vi * dk + kd]);
                }
            }
            __syncthreads();
        }
        float o = 0.0f;
        if (vi < dv) {
            for (int kk = 0; kk < dper; ++kk) {
                const int kd = sub * dper + kk;
                o = fmaf(sh[(size_t)vi * dk + kd], qh[kd], o);
            }
        }
        o += __shfl_xor_sync(0xffffffffu, o, 1, 4);
        o += __shfl_xor_sync(0xffffffffu, o, 2, 4);
        if (sub == 0 && vi < dv)
            out[((size_t)t * heads + head) * dv + vi] = bf16_round_d(o);
        if (snap_ssm && vi < dv) {
            float* sdst = snap_ssm + (size_t)t * snap_stride + (size_t)head * dv * dk;
            for (int kk = 0; kk < dper; ++kk) {
                const int kd = sub * dper + kk;
                const size_t idx = (size_t)vi * dk + kd;
                sdst[idx] = sh[idx];
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(64) k_gdp_onorm(
    const float* __restrict__ rec, const float* __restrict__ gate, const float* __restrict__ w,
    float* __restrict__ out, int heads, int dv, float eps) {
    const int row = blockIdx.y;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[4];
    const size_t base = ((size_t)row * heads + head) * dv;
    float z = 0.0f;
    for (int d = tid; d < dv; d += 64) {
        const float g = gate[base + d];
        z = rec[base + d] * silu_d(g);

        (void)z;
    }
    float sq = 0.0f;
    if (tid < dv) {
        const float g = gate[base + tid];
        const float zv = rec[base + tid] * silu_d(g);
        sq = zv * zv;
    }

    sq += __shfl_xor_sync(0xffffffffu, sq, 16);
    sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) red[wid] = sq;
    __syncthreads();
    const float total = red[0] + red[1];
    if (tid < dv) {
        const float g = gate[base + tid];
        const float zv = rec[base + tid] * silu_d(g);
        const float inv = rsqrtf(total / (float)dv + eps);
        out[base + tid] = bf16_round_d(zv * inv * w[head * dv + tid]);
    }
}

__global__ void __launch_bounds__(32) k_m5_position(int* dst, int pos) {
    if (!threadIdx.x) *dst = pos;
}

__global__ void __launch_bounds__(256) k_copy_kv(
    const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ kcache, float* __restrict__ vcache,
    int rows, int pos0, int head_dim, const int* live_pos = nullptr) {
    const int row = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    const size_t dst = (size_t)((live_pos ? *live_pos : pos0) + row) * head_dim + d;
    kcache[dst] = k[(size_t)row * head_dim + d];
    vcache[dst] = v[(size_t)row * head_dim + d];
}

__global__ void __launch_bounds__(256) k_copy_rows(
    const float* __restrict__ src, float* __restrict__ dst, int rows, int dim,
    const int* live_pos = nullptr) {
    const int row = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    dst[(size_t)(row + (live_pos ? *live_pos : 0)) * dim + d] = src[(size_t)row * dim + d];
}

__global__ void __launch_bounds__(256) k_copy_stream0(
    const float* __restrict__ streams, float* __restrict__ out, int rows, int dim, int nstreams) {
    const int row = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    out[(size_t)row * dim + d] = streams[(size_t)row * nstreams * dim + d];
}

__global__ void __launch_bounds__(256) k_m5_copy_u4(
    uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n4; i += stride) dst[i] = src[i];
}

#include "m5_q8.cuh"

#include "m5_dsa_fast.cuh"

template<class Cache>
__global__ void __launch_bounds__(256) k_dsa_scores(
    const float* __restrict__ dq, const float* __restrict__ dw,
    const Cache* __restrict__ kcache, float* __restrict__ scores,
    int rows, int pos0, int nh_heads, int dim, int stride, const int* live_pos = nullptr, bool fast = false) {
    const int row = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int valid_len = (live_pos ? *live_pos : pos0) + row + 1;
    if constexpr (std::is_same_v<Cache, M5Q8Group>) {
        if (fast) return m5_index_wave(dq, dw, kcache, scores, row, valid_len, stride);
    }
    const float wscale = rsqrtf((float)(nh_heads * dim));

    for (size_t j = blockIdx.x * 8 + wid; j < (size_t)valid_len; j += gridDim.x * 8) {
        const size_t key = j * dim;
        float sc = 0.0f;
        for (int h = 0; h < nh_heads; ++h) {
            const float* qh = dq + ((size_t)row * nh_heads + h) * dim;
            float dot = 0.0f;
            for (int d = lane; d < dim; d += 32) dot = fmaf(qh[d], m5_cache_get(kcache, key + d), dot);
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            const float rel = dot > 0.0f ? dot : 0.0f;
            sc = fmaf(dw[(size_t)row * nh_heads + h] * wscale, rel, sc);
        }
        if (lane == 0) scores[(size_t)row * stride + j] = sc;
    }
}

__global__ void __launch_bounds__(256) k_dsa_topk_select(
    const float* __restrict__ scores, int32_t* __restrict__ topk_idx, int32_t* __restrict__ topk_cnt,
    int rows, int pos0, int topk, int stride, const int* live_pos = nullptr, bool fast = false) {
    const int row = blockIdx.y;
    const int valid_len = (live_pos ? *live_pos : pos0) + row + 1;
    m5_select_keys(scores, topk_idx, topk_cnt, row, valid_len, topk, stride, fast);
}

template<class Cache>
__global__ void __launch_bounds__(256) k_dsa_attention(
    const float* __restrict__ q, const Cache* __restrict__ kcache, const Cache* __restrict__ vcache,
    const int32_t* __restrict__ topk_idx, const int32_t* __restrict__ topk_cnt,
    float* __restrict__ attn_out, int rows, int n_q_heads, int head_dim, int topk, float scale,
    const Cache* __restrict__ k_gtt = nullptr, const Cache* __restrict__ v_gtt = nullptr,
    int ring_cap = 0, int pos0 = 0, const int* live_pos = nullptr) {
    const int row = blockIdx.x;
    const int qh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int cnt = topk_cnt[row];
    const int dper = head_dim >> 5;
    const int cur_pos0 = live_pos ? *live_pos : pos0;
    const int hwm = cur_pos0 + (rows > 8 ? rows : 8);
    const int vram_lo = (ring_cap > 0 && k_gtt && v_gtt && hwm > ring_cap) ? (hwm - ring_cap) : 0;
    const float* qp = q + ((size_t)row * n_q_heads + qh) * head_dim;
    float qreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qreg[i] = (lane * 8 + i < head_dim) ? qp[lane * 8 + i] : 0.0f;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int mi = wid; mi < cnt; mi += 8) {
        const int pos = topk_idx[(size_t)row * topk + mi];
        const bool in_vram = (ring_cap <= 0 || !k_gtt || !v_gtt) || (pos >= vram_lo);
        const Cache* ksrc = in_vram ? kcache : k_gtt;
        const Cache* vsrc = in_vram ? vcache : v_gtt;
        const size_t slot_pos = (ring_cap > 0 && k_gtt && in_vram) ? (size_t)(pos % ring_cap) : (size_t)pos;
        const size_t base = slot_pos * head_dim;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane * 8 + i;
            if (d < head_dim) dot = fmaf(qreg[i], m5_cache_get(ksrc, base + d), dot);
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        const float logit = dot * scale;
        if (logit > m) {
            const float a = __expf(m - logit);
            l = l * a + 1.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane * 8 + i;
                acc[i] = acc[i] * a + ((d < head_dim) ? m5_cache_get(vsrc, base + d) : 0.0f);
            }
            m = logit;
        } else {
            const float e = __expf(logit - m);
            l += e;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane * 8 + i;
                if (d < head_dim) acc[i] = fmaf(e, m5_cache_get(vsrc, base + d), acc[i]);
            }
        }
    }
    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float soff[8][256];
    if (lane == 0) { sm[wid] = m; sl[wid] = l; }
    for (int i = 0; i < 8; ++i) soff[wid][lane * 8 + i] = acc[i];
    __syncthreads();
    if (wid == 0) {
        float mg = -INFINITY;
        for (int w = 0; w < 8; ++w) if (sm[w] > mg) mg = sm[w];
        float tot = 0.0f;
        float ww[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            ww[w] = (sm[w] == -INFINITY) ? 0.0f : __expf(sm[w] - mg);
            tot += ww[w] * sl[w];
        }
        float* dst = attn_out + ((size_t)row * n_q_heads + qh) * head_dim;
        for (int i = 0; i < 8; ++i) {
            const int d = lane * 8 + i;
            if (d < head_dim) {
                float v = 0.0f;
                for (int w = 0; w < 8; ++w) v += ww[w] * soff[w][d];
                v = (tot > 0.0f) ? v / tot : 0.0f;

                dst[d] = std::is_same_v<Cache, M5Q8Group> ? v : bf16_round_d(v);
            }
        }
    }
}

__global__ void __launch_bounds__(32) k_m5_batch_dsa_cache_q8(
    const float* __restrict__ dk, const float* __restrict__ dv,
    const M5BatchDsaPtrs* __restrict__ table, const M5BatchMeta* __restrict__ meta,
    int dsa_idx, int dsa_total, int per_slot, int kv_groups, int ring_cap, int32_t* __restrict__ status) {
    const int kind = (int)blockIdx.y;
    const int idx = (int)blockIdx.x;
    const int row = idx / kv_groups;
    const int g = idx - row * kv_groups;
    const int a = row / per_slot;
    const int r_in = row - a * per_slot;
    const int lane = (int)threadIdx.x;
    const float* src = (kind == 0 ? dk : dv) + (size_t)idx * 64 + lane;
    float x = src[0], y = src[32];
    m5_h64(x, y);
    float peak = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, bit));
    const uint16_t bits = f32_to_f16_d(peak / 127.0f);
    const float scale = f16_to_f32_d(bits);
    if (!isfinite(x) || !isfinite(y) || !isfinite(scale)) {
        atomicOr((unsigned*)status, 1u << a);
        x = y = 0.0f;
    }
    const int8_t c0 = scale > 0.0f ? (int8_t)fminf(127.f, fmaxf(-127.f, rintf(x / scale))) : 0;
    const int8_t c1 = scale > 0.0f ? (int8_t)fminf(127.f, fmaxf(-127.f, rintf(y / scale))) : 0;
    const int pos = meta->pos[a] + r_in;
    const M5BatchDsaPtrs& dp = table[(size_t)meta->slot_ids[a] * (size_t)dsa_total + (size_t)dsa_idx];
    M5Q8Group* ring = (kind == 0) ? dp.q8_k : dp.q8_v;
    M5Q8Group* gtt = (kind == 0) ? dp.gtt_k : dp.gtt_v;
    if (ring_cap > 0 && gtt) {
        M5Q8Group& rout = ring[(size_t)(pos % ring_cap) * (size_t)kv_groups + (size_t)g];
        if (!lane) rout.scale = bits;
        rout.code[lane] = c0;
        rout.code[lane + 32] = c1;
        M5Q8Group& gout = gtt[(size_t)pos * (size_t)kv_groups + (size_t)g];
        if (!lane) gout.scale = bits;
        gout.code[lane] = c0;
        gout.code[lane + 32] = c1;
    } else {
        M5Q8Group& out = ring[(size_t)pos * (size_t)kv_groups + (size_t)g];
        if (!lane) out.scale = bits;
        out.code[lane] = c0;
        out.code[lane + 32] = c1;
    }
}

__global__ void __launch_bounds__(32) k_m5_batch_dsa_idx_q8(
    const float* __restrict__ idx_dk,
    const M5BatchDsaPtrs* __restrict__ table, const M5BatchMeta* __restrict__ meta,
    int dsa_idx, int dsa_total, int per_slot, int idx_groups, int32_t* __restrict__ status) {
    const int idx = (int)blockIdx.x;
    const int row = idx / idx_groups;
    const int g = idx - row * idx_groups;
    const int a = row / per_slot;
    const int r_in = row - a * per_slot;
    const int lane = (int)threadIdx.x;
    const float* src = idx_dk + (size_t)idx * 64 + lane;
    float x = src[0], y = src[32];
    m5_h64(x, y);
    float peak = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, bit));
    const uint16_t bits = f32_to_f16_d(peak / 127.0f);
    const float scale = f16_to_f32_d(bits);
    if (!isfinite(x) || !isfinite(y) || !isfinite(scale)) {
        atomicOr((unsigned*)status, 1u << a);
        x = y = 0.0f;
    }
    const int8_t c0 = scale > 0.0f ? (int8_t)fminf(127.f, fmaxf(-127.f, rintf(x / scale))) : 0;
    const int8_t c1 = scale > 0.0f ? (int8_t)fminf(127.f, fmaxf(-127.f, rintf(y / scale))) : 0;
    const int pos = meta->pos[a] + r_in;
    const M5BatchDsaPtrs& dp = table[(size_t)meta->slot_ids[a] * (size_t)dsa_total + (size_t)dsa_idx];
    M5Q8Group& out = dp.q8_idx[(size_t)pos * (size_t)idx_groups + (size_t)g];
    if (!lane) out.scale = bits;
    out.code[lane] = c0;
    out.code[lane + 32] = c1;
}

__global__ void __launch_bounds__(256) k_m5_batch_copy_kv_idx(
    const float* __restrict__ dk, const float* __restrict__ dv, const float* __restrict__ idx_dk,
    const M5BatchDsaPtrs* __restrict__ table, const M5BatchMeta* __restrict__ meta,
    int dsa_idx, int dsa_total, int per_slot, int head_dim, int idx_dim) {
    const int row = (int)blockIdx.y;
    const int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int a = row / per_slot;
    const int r_in = row - a * per_slot;
    const int pos = meta->pos[a] + r_in;
    const M5BatchDsaPtrs& dp = table[(size_t)meta->slot_ids[a] * (size_t)dsa_total + (size_t)dsa_idx];
    if (d < head_dim) {
        const size_t dst = (size_t)pos * (size_t)head_dim + (size_t)d;
        dp.kcache[dst] = dk[(size_t)row * (size_t)head_dim + (size_t)d];
        dp.vcache[dst] = dv[(size_t)row * (size_t)head_dim + (size_t)d];
    }
    if (d < idx_dim) {
        dp.idx_kcache[(size_t)pos * (size_t)idx_dim + (size_t)d] = idx_dk[(size_t)row * (size_t)idx_dim + (size_t)d];
    }
}

template<class Cache>
__global__ void __launch_bounds__(256) k_m5_batch_dsa_scores(
    const float* __restrict__ dq, const float* __restrict__ dw,
    const M5BatchDsaPtrs* __restrict__ table, const M5BatchMeta* __restrict__ meta,
    int dsa_idx, int dsa_total, int per_slot, int topk,
    float* __restrict__ scores, int nh_heads, int dim, int stride, bool fast = false) {
    const int row = (int)blockIdx.y;
    const int a = row / per_slot;
    const int r_in = row - a * per_slot;
    const int pos0_a = meta->pos[a];
    if (pos0_a + per_slot <= topk) return;
    const int valid_len = pos0_a + r_in + 1;
    const M5BatchDsaPtrs& dp = table[(size_t)meta->slot_ids[a] * (size_t)dsa_total + (size_t)dsa_idx];
    const Cache* kcache = nullptr;
    if constexpr (std::is_same_v<Cache, M5Q8Group>) kcache = dp.q8_idx;
    else kcache = dp.idx_kcache;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    if constexpr (std::is_same_v<Cache, M5Q8Group>) {
        if (fast) return m5_index_wave(dq, dw, kcache, scores, row, valid_len, stride);
    }
    const float wscale = rsqrtf((float)(nh_heads * dim));
    for (size_t j = (size_t)blockIdx.x * 8 + wid; j < (size_t)valid_len; j += (size_t)gridDim.x * 8) {
        const size_t key = j * (size_t)dim;
        float sc = 0.0f;
        for (int h = 0; h < nh_heads; ++h) {
            const float* qh = dq + ((size_t)row * nh_heads + h) * dim;
            float dot = 0.0f;
            for (int d = lane; d < dim; d += 32) dot = fmaf(qh[d], m5_cache_get(kcache, key + d), dot);
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            const float rel = dot > 0.0f ? dot : 0.0f;
            sc = fmaf(dw[(size_t)row * nh_heads + h] * wscale, rel, sc);
        }
        if (lane == 0) scores[(size_t)row * stride + j] = sc;
    }
}

__global__ void __launch_bounds__(256) k_m5_batch_dsa_topk_select(
    const float* __restrict__ scores, int32_t* __restrict__ topk_idx, int32_t* __restrict__ topk_cnt,
    const M5BatchMeta* __restrict__ meta, int per_slot, int topk, int stride, bool fast) {
    const int row = (int)blockIdx.y;
    const int a = row / per_slot;
    const int r_in = row - a * per_slot;
    const int valid_len = meta->pos[a] + r_in + 1;
    m5_select_keys(scores, topk_idx, topk_cnt, row, valid_len, topk, stride, fast);
}

template<class Cache>
__global__ void __launch_bounds__(256) k_m5_batch_dsa_attention(
    const float* __restrict__ q,
    const M5BatchDsaPtrs* __restrict__ table, const M5BatchMeta* __restrict__ meta,
    int dsa_idx, int dsa_total, int per_slot, int ring_cap,
    const int32_t* __restrict__ topk_idx, const int32_t* __restrict__ topk_cnt,
    float* __restrict__ attn_out, int n_q_heads, int head_dim, int topk, float scale) {
    const int row = (int)blockIdx.x;
    const int qh = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int a = row / per_slot;
    const int pos0_a = meta->pos[a];
    const M5BatchDsaPtrs& dp = table[(size_t)meta->slot_ids[a] * (size_t)dsa_total + (size_t)dsa_idx];
    const Cache* kcache = nullptr;
    const Cache* vcache = nullptr;
    const Cache* k_gtt = nullptr;
    const Cache* v_gtt = nullptr;
    if constexpr (std::is_same_v<Cache, M5Q8Group>) {
        kcache = dp.q8_k; vcache = dp.q8_v; k_gtt = dp.gtt_k; v_gtt = dp.gtt_v;
    } else {
        kcache = dp.kcache; vcache = dp.vcache;
    }
    const int cnt = topk_cnt[row];
    const int hwm = pos0_a + (per_slot > 8 ? per_slot : 8);
    const int vram_lo = (ring_cap > 0 && k_gtt && v_gtt && hwm > ring_cap) ? (hwm - ring_cap) : 0;
    const float* qp = q + ((size_t)row * n_q_heads + qh) * head_dim;
    float qreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qreg[i] = (lane * 8 + i < head_dim) ? qp[lane * 8 + i] : 0.0f;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int mi = wid; mi < cnt; mi += 8) {
        const int pos = topk_idx[(size_t)row * topk + mi];
        const bool in_vram = (ring_cap <= 0 || !k_gtt || !v_gtt) || (pos >= vram_lo);
        const Cache* ksrc = in_vram ? kcache : k_gtt;
        const Cache* vsrc = in_vram ? vcache : v_gtt;
        const size_t slot_pos = (ring_cap > 0 && k_gtt && in_vram) ? (size_t)(pos % ring_cap) : (size_t)pos;
        const size_t base = slot_pos * (size_t)head_dim;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane * 8 + i;
            if (d < head_dim) dot = fmaf(qreg[i], m5_cache_get(ksrc, base + d), dot);
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        const float logit = dot * scale;
        if (logit > m) {
            const float a_f = __expf(m - logit);
            l = l * a_f + 1.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane * 8 + i;
                acc[i] = acc[i] * a_f + ((d < head_dim) ? m5_cache_get(vsrc, base + d) : 0.0f);
            }
            m = logit;
        } else {
            const float e = __expf(logit - m);
            l += e;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = lane * 8 + i;
                if (d < head_dim) acc[i] = fmaf(e, m5_cache_get(vsrc, base + d), acc[i]);
            }
        }
    }
    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float soff[8][256];
    if (lane == 0) { sm[wid] = m; sl[wid] = l; }
    for (int i = 0; i < 8; ++i) soff[wid][lane * 8 + i] = acc[i];
    __syncthreads();
    if (wid == 0) {
        float mg = -INFINITY;
        for (int w = 0; w < 8; ++w) if (sm[w] > mg) mg = sm[w];
        float tot = 0.0f;
        float ww[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            ww[w] = (sm[w] == -INFINITY) ? 0.0f : __expf(sm[w] - mg);
            tot += ww[w] * sl[w];
        }
        float* dst = attn_out + ((size_t)row * n_q_heads + qh) * head_dim;
        for (int i = 0; i < 8; ++i) {
            const int d = lane * 8 + i;
            if (d < head_dim) {
                float v = 0.0f;
                for (int w = 0; w < 8; ++w) v += ww[w] * soff[w][d];
                v = (tot > 0.0f) ? v / tot : 0.0f;
                dst[d] = std::is_same_v<Cache, M5Q8Group> ? v : bf16_round_d(v);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_router_sigmoid_topk(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int32_t* __restrict__ ids, float* __restrict__ weights,
    int rows, int n_expert, int topk, float routed_scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* lr = logits + (size_t)row * n_expert;
    __shared__ float skeys[8];
    __shared__ int sids[8];
    __shared__ int sel_ids[32];
    __shared__ float sel_scores[32];
    int e0 = tid;
    int e1 = tid + 256;
    float k0 = -INFINITY, k1 = -INFINITY;
    float sc0 = 0.0f, sc1 = 0.0f;
    int id0 = 0x7fffffff, id1 = 0x7fffffff;
    auto load_e = [&](int e, float& key, float& sc, int& id) {
        if (e < n_expert) {
            const float l = lr[e];
            const float s = sigmoid_d(l);
            const float b = bias ? bias[e] : 0.0f;
            const float k = s + b;
            key = k; sc = s; id = e;
        } else {
            key = -INFINITY; sc = 0.0f; id = 0x7fffffff;
        }
    };
    load_e(e0, k0, sc0, id0);
    if (n_expert > 256) load_e(e1, k1, sc1, id1);
    for (int sel = 0; sel < topk; ++sel) {
        float bk = (k0 > k1 || (k0 == k1 && id0 < id1)) ? k0 : k1;
        int bi = (k0 > k1 || (k0 == k1 && id0 < id1)) ? id0 : id1;

        for (int off = 16; off > 0; off >>= 1) {
            const float k2 = __shfl_down_sync(0xffffffffu, bk, off);
            const int i2 = __shfl_down_sync(0xffffffffu, bi, off);
            if (k2 > bk || (k2 == bk && i2 < bi)) { bk = k2; bi = i2; }
        }
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) { skeys[wid] = bk; sids[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bk = (lane < 8) ? skeys[lane] : -INFINITY;
            bi = (lane < 8) ? sids[lane] : 0x7fffffff;
            for (int off = 4; off > 0; off >>= 1) {
                const float k2 = __shfl_down_sync(0xffffffffu, bk, off);
                const int i2 = __shfl_down_sync(0xffffffffu, bi, off);
                if (k2 > bk || (k2 == bk && i2 < bi)) { bk = k2; bi = i2; }
            }
            if (lane == 0) { skeys[0] = bk; sids[0] = bi; }
        }
        __syncthreads();
        bk = skeys[0];
        bi = sids[0];
        if (tid == 0) {
            sel_ids[sel] = bi;
            sel_scores[sel] = sigmoid_d(lr[bi]);
        }
        if (id0 == bi) { k0 = -INFINITY; id0 = 0x7fffffff; sc0 = 0.0f; }
        if (id1 == bi) { k1 = -INFINITY; id1 = 0x7fffffff; sc1 = 0.0f; }
        __syncthreads();
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            ids[(size_t)row * topk + k] = sel_ids[k];
            sum += sel_scores[k];
        }
        const float denom = sum > 0.0f ? sum : 1.0f;
        for (int k = 0; k < topk; ++k)
            weights[(size_t)row * topk + k] = sel_scores[k] * routed_scale / denom;
    }
}

__global__ void __launch_bounds__(256) k_m5_ep_publish(
    int32_t* ids, int32_t* peer_ids, const float* x, float* peer_x,
    int routes, int elements, int cut_lo, int cut_hi, uint32_t* peer_count, const uint8_t* owned) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < routes) {
        const int e = ids[i];
        const bool is_peer = owned ? (e >= 0 && e < 512 && owned[e]) : (e >= cut_lo && e < cut_hi);
        peer_ids[i] = is_peer ? e : -1;
        if (is_peer) {
            ids[i] = -1;
            if (peer_count) atomicAdd(peer_count, 1u);
        }
    }
    if (i < elements / 4)
        reinterpret_cast<float4*>(peer_x)[i] = reinterpret_cast<const float4*>(x)[i];
}

__global__ void __launch_bounds__(256) k_m5_ep_send_bf16(
        int* ids, int* peer_ids, const float* weights, float* peer_weights,
        const float* x, uint16_t* packed, int routes, int lo, int hi, const uint8_t* owned) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < routes) {
        const int e = ids[i];
        const bool remote = owned ? (e >= 0 && e < 512 && owned[e]) : e >= lo && e < hi;
        peer_ids[i] = remote ? e : -1;
        if (remote) ids[i] = -1;
        peer_weights[i] = weights[i];
    }
    const float4 v = reinterpret_cast<const float4*>(x)[i];
    reinterpret_cast<ushort4*>(packed)[i] = make_ushort4(f32_to_bf16_d(v.x), f32_to_bf16_d(v.y),
                                                          f32_to_bf16_d(v.z), f32_to_bf16_d(v.w));
}

__global__ void __launch_bounds__(256) k_m5_ep_unpack(const uint16_t* packed, float* x) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = bf16_to_f32_d(packed[i]);
}

template<bool Merge>
__global__ void __launch_bounds__(256) k_m5_ep_reduce(const float* routes, const int* ids,
        const float* weights, float* sum, int topk) {
    const int row = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    float acc = 0;
    for (int i = row * topk; i < (row + 1) * topk; ++i)
        if (ids[i] >= 0) acc = fmaf(weights[i], routes[i * 768 + d], acc);
    const int dst = row * 768 + d;
    if constexpr (Merge) acc = bf16_round_d(acc + sum[dst]);
    sum[dst] = acc;
}

__global__ void k_m5_ep_copy_k_input(const float* src, float* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
}

struct M5EpBell { uint32_t incoming, seq, failed, routes; };

__global__ void __launch_bounds__(32) k_m5_ep_signal(M5EpBell* local, M5EpBell* remote, bool primary) {
    if (threadIdx.x) return;
    if (primary) ++local->seq;
    __threadfence_system();
    __hip_atomic_store(&remote->incoming, local->seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void __launch_bounds__(32) k_m5_ep_wait(M5EpBell* local, bool primary) {
    if (threadIdx.x || local->failed) return;
    if (!primary) ++local->seq;
    const uint32_t expected = local->seq;
    for (uint32_t i = 0; i < (1u << 23); ++i) {
        if (__hip_atomic_load(&local->incoming, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == expected) {
            (void)__hip_atomic_load(&local->incoming, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            __threadfence_system();
            return;
        }
        __builtin_amdgcn_s_sleep(2);
    }
    local->failed = 1;
}

__global__ void __launch_bounds__(256) k_m5_route_count(
    const int32_t* __restrict__ ids, int n_routes, int32_t* __restrict__ counts) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n_routes && ids[r] >= 0) atomicAdd(&counts[ids[r]], 1);
}

__global__ void __launch_bounds__(32) k_m5_route_scan(
    const int32_t* __restrict__ counts, int n_experts,
    int32_t* __restrict__ sb_expert, int32_t* __restrict__ sb_start, int32_t* __restrict__ sb_rows,
    int32_t* __restrict__ cur, int32_t* __restrict__ sb_count) {
    if (threadIdx.x != 0) return;
    int pos = 0, groups = 0;
    for (int e = 0; e < n_experts; ++e) {
        cur[e] = pos;
        const int n = counts[e];
        if (n > 0) {
            sb_expert[groups] = e;
            sb_start[groups] = pos;
            sb_rows[groups] = n;
            ++groups;
            pos += n;
        }
    }
    *sb_count = groups;
}

__global__ void __launch_bounds__(256) k_m5_route_scatter(
    const int32_t* __restrict__ ids, int n_routes, int top_k, int32_t* __restrict__ cur,
    int32_t* __restrict__ sorted_expert, int32_t* __restrict__ sorted_token,
    int32_t* __restrict__ sorted_route_orig) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_routes) return;
    const int e = ids[r];
    if (e < 0) return;
    const int dst = atomicAdd(&cur[e], 1);
    sorted_expert[dst] = e;
    sorted_token[dst] = r / top_k;
    sorted_route_orig[dst] = r;
}

__global__ void __launch_bounds__(256) k_combine_routes(
    const float* __restrict__ route_out, const float* __restrict__ weights,
    float* __restrict__ latent_acc, int rows, int topk, int dim) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float sdummy[8];
    (void)sdummy;
    for (int d = tid; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < topk; ++k)
            acc = fmaf(weights[(size_t)row * topk + k],
                       route_out[((size_t)row * topk + k) * dim + d], acc);
        latent_acc[(size_t)row * dim + d] = bf16_round_d(acc);
    }
}

struct BlockSpec {
    int block_idx = 0;
    int sublayer = 0;
    int mixer = 0;
    int ffn = 0;
    bool has_indexer = false;
    bool shortcut_moe = false;
};

struct ModelConfig {
#ifdef STRATA_M5_TURBO
    bool turbo412 = false;
#endif
    std::string model_dir;
    int dim = 3072;
    int n_vocab = 262144;
    int n_heads = 16;
    int kv_heads = 1;
    int head_dim = 256;
    float eps = 1e-5f;
    int gdp_heads = 24;
    int gdp_nh = 3;
    int gdp_dk = 128;
    int gdp_dv = 64;
    int gdp_conv = 4;
    bool gdp_lower = false;
    float gdp_lower_val = 0.0f;
    int dsa_topk = 2048;
    bool native_mtp_layout = false;
    int idx_heads = 4;
    int idx_dim = 128;
    float idx_eps = 1e-6f;
    bool dsa_nonfull_sharing = false;
    int nstreams = 3;
    float max_forget = 0.1f;
    int num_experts = 512;
    int top_k = 10;
    int moe_ff = 4096;
    int latent = 768;
    int shared_ff = 4096;
    float routed_scale = 3.16f;
    float clamp_scale = 16.0f;
    int dense_ff = 12288;
    bool router_bias_logit = false;
    std::string pattern;
    std::vector<BlockSpec> blocks;
    int n_gdp = 0, n_dsa = 0;
    int image_token_id = 10;
    std::vector<int32_t> config_eos_ids;
};

static std::string read_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static bool load_sve1_embeddings(const std::string& path, int expected_dim,
                                 std::vector<float>& out, int& total_rows, std::string& err) {
    out.clear();
    total_rows = 0;
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open SVE1 embeddings file: " + path; return false; }
    for (;;) {
        int32_t hdr[5] = {};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (f.eof() && f.gcount() == 0) break;
        if (f.gcount() != (std::streamsize)sizeof(hdr)) {
            err = "truncated SVE1 header in " + path;
            return false;
        }
        if (hdr[0] != 0x31455653 || hdr[1] <= 0 || hdr[4] != expected_dim) {
            err = "bad SVE1 record header (expected magic=SVE1 and n_embd=" + std::to_string(expected_dim) + ")";
            return false;
        }
        const size_t n = (size_t)hdr[1] * (size_t)expected_dim;
        const size_t off = out.size();
        out.resize(off + n);
        f.read(reinterpret_cast<char*>(out.data() + off), (std::streamsize)(n * sizeof(float)));
        if (!f) {
            err = "truncated SVE1 payload in " + path;
            return false;
        }
        total_rows += hdr[1];
    }
    return total_rows > 0;
}

static int j_int(const strata::core::mimo_json::Value* o, const char* k, int def) {
    const auto* v = o ? o->find(k) : nullptr;
    if (!v || v->type != strata::core::mimo_json::Value::Type::Number) return def;
    return (int)std::llround(v->num);
}
static double j_num(const strata::core::mimo_json::Value* o, const char* k, double def) {
    const auto* v = o ? o->find(k) : nullptr;
    if (!v || v->type != strata::core::mimo_json::Value::Type::Number) return def;
    return v->num;
}
static std::string j_str(const strata::core::mimo_json::Value* o, const char* k, const std::string& def) {
    const auto* v = o ? o->find(k) : nullptr;
    if (!v || v->type != strata::core::mimo_json::Value::Type::String) return def;
    return v->str;
}

static void append_config_eos(const strata::core::mimo_json::Value* owner, int n_vocab,
                              std::vector<int32_t>& out) {
    using strata::core::mimo_json::Value;
    const auto* value = owner ? owner->find("eos_token_id") : nullptr;
    if (!value || value->type == Value::Type::Null) return;
    auto append_one = [&](const Value* v) {
        if (!v || v->type != Value::Type::Number || !std::isfinite(v->num) ||
            std::floor(v->num) != v->num || v->num < 0.0 || v->num >= (double)n_vocab ||
            v->num > (double)std::numeric_limits<int32_t>::max())
            throw std::runtime_error("mistral5: config eos_token_id must contain integer token IDs in [0, vocab_size)");
        const int32_t id = (int32_t)v->num;
        if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
    };
    if (value->type == Value::Type::Number) {
        append_one(value);
    } else if (value->type == Value::Type::Array) {
        if (value->arr.empty())
            throw std::runtime_error("mistral5: config eos_token_id array must not be empty");
        for (const auto& v : value->arr) append_one(v.get());
    } else {
        throw std::runtime_error("mistral5: config eos_token_id must be an integer or an array of integers");
    }
}

static ModelConfig parse_model_config(const std::string& dir) {
    using namespace strata::core;
    const std::string cfg_path = dir + "/config.json";
    auto doc = mimo_json::Parser(read_text_file(cfg_path)).document();
    if (!doc || doc->type != mimo_json::Value::Type::Object)
        throw std::runtime_error("mistral5: invalid config.json");
    const auto* params = doc->find("mistral5_params");
    if (!params || params->type != mimo_json::Value::Type::Object) params = doc.get();
    const auto* config_params = params;
    const auto* text = params->find("text_config");
    if (text && text->type == mimo_json::Value::Type::Object && !params->find("dim")) params = text;
    ModelConfig c;
    c.model_dir = dir;
    c.dim = j_int(params, "dim", j_int(params, "hidden_size", 3072));
    c.n_vocab = j_int(params, "vocab_size", 262144);
    c.n_heads = j_int(params, "n_heads", j_int(params, "num_attention_heads", 16));
    c.kv_heads = j_int(params, "n_kv_heads", j_int(params, "num_key_value_heads", 1));
    c.head_dim = j_int(params, "head_dim", 256);
    c.eps = (float)j_num(params, "norm_eps", j_num(params, "rms_norm_eps", 1e-5));
    c.dense_ff = j_int(params, "hidden_dim", j_int(params, "intermediate_size", 12288));
    c.pattern = j_str(params, "hybrid_layer_pattern", "");
    if (c.pattern.empty()) throw std::runtime_error("mistral5: config lacks hybrid_layer_pattern");
    c.clamp_scale = (float)j_num(params, "squared_relu_tanh_clamp_scale", 16.0);

    const auto* gdp = params->find("gdp");
    if (gdp) {
        c.gdp_heads = j_int(gdp, "n_v_heads", j_int(gdp, "n_qk_heads", 24));
        c.gdp_nh = j_int(gdp, "num_householder", 3);
        c.gdp_dk = j_int(gdp, "qk_head_dim", 128);
        c.gdp_dv = j_int(gdp, "v_head_dim", 64);
        c.gdp_conv = j_int(gdp, "conv_kernel_size", 4);
        const auto* decay = gdp->find("decay");
        const auto* lb = decay ? decay->find("lower_bound") : nullptr;
        if (lb && lb->type != mimo_json::Value::Type::Null) {
            c.gdp_lower = true;
            if (lb->type == mimo_json::Value::Type::Number) c.gdp_lower_val = (float)lb->num;
        }
    }
    const auto* dsa = params->find("dsa");
    if (dsa) {
        c.dsa_topk = j_int(dsa, "topk", 2048);
        c.idx_heads = j_int(dsa, "n_heads", 4);
        c.idx_dim = j_int(dsa, "head_dim", 128);
        c.idx_eps = (float)j_num(dsa, "norm_eps", 1e-6);
    }
    if (const auto* mtp = params->find("mtp")) {
        const auto* index = mtp->find("dsa");
        const auto* moe = mtp->find("is_moe");
        const auto* shortcut = mtp->find("shortcut_moe");
        c.native_mtp_layout = j_int(mtp, "n_layers", 0) == 1 && j_int(mtp, "depth", 0) == 3 &&
            j_str(mtp, "norm_strategy", "") == "megatron" && j_str(mtp, "target_activation_layers", "") == "-1" &&
            moe && moe->b && shortcut && shortcut->b && index && j_int(index, "topk", 0) == c.dsa_topk &&
            j_int(index, "n_heads", 0) == c.idx_heads && j_int(index, "head_dim", 0) == c.idx_dim &&
            j_int(index, "rope_head_dim", -1) == 0 && (float)j_num(index, "norm_eps", 0) == c.idx_eps;
    }
#ifdef STRATA_M5_TURBO
    const auto* quant = doc->find("quantization_config");
    const double bits = j_num(quant, "bits", 0);
    c.turbo412 = std::abs(bits - 4.12) < 0.0001;
    if ((!c.turbo412 && std::abs(bits - 3.12) >= 0.0001) ||
        j_str(quant, "codebook", "") != "mul1" ||
        j_int(quant, "head_bits", 0) != (c.turbo412 ? 5 : 4) ||
        j_int(quant, "mtp_bits", 0) != (c.turbo412 ? 4 : 3))
        throw std::runtime_error("unsupported NemoChonk quantization; expected sc_3.12bpw or experimental sc_4.12bpw");
    std::fprintf(stderr,"mistral5: detected NemoChonk Turboderp %s (mul1)\n",
                 c.turbo412 ? "4.12 bpw experimental" : "3.12 bpw");
    c.native_mtp_layout = j_int(params, "mtp_depth", 0) == 3 && j_int(params, "mtp_num_hidden_layers", 0) == 1 &&
        j_str(params, "mtp_norm_strategy", "") == "megatron";
    if (c.dim != 3072 || c.n_vocab != 262144 || c.pattern != "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-")
        throw std::runtime_error("unsupported NemoChonk text geometry");
#endif
    const auto* residual = params->find("residual");
    const auto* wide = residual ? residual->find("wide_residual") : nullptr;
    if (wide) {
        c.nstreams = j_int(wide, "num_residuals", 3);
        const auto* ret = wide->find("retention");
        if (ret) c.max_forget = (float)j_num(ret, "max_forget", 0.1);
    }
    const auto* moe = params->find("moe");
    if (moe) {
        c.num_experts = j_int(moe, "num_experts", 512);
        c.top_k = j_int(moe, "num_experts_per_tok", 10);
        c.moe_ff = j_int(moe, "expert_hidden_dim", 4096);
        c.latent = j_int(moe, "expert_latent_dim", 768);
        c.shared_ff = c.moe_ff * std::max(1, j_int(moe, "num_shared_experts", 1));
        c.routed_scale = (float)j_num(moe, "routed_scale", 3.16);
        c.router_bias_logit = j_str(moe, "router_bias_space", "score") == "logit";
    }
    const auto* vision_enc = params->find("vision_encoder");
    if (vision_enc)
        c.image_token_id = j_int(vision_enc, "image_token_id", 10);

    std::vector<std::string> sharing;
    if (dsa) {
        const auto* sh = dsa->find("sharing");
        if (sh && sh->type == mimo_json::Value::Type::String && !sh->str.empty()) {
            std::stringstream ss(sh->str);
            std::string item;
            while (std::getline(ss, item, ',')) sharing.push_back(item);
        }
    }

    const std::string& pat = c.pattern;
    for (size_t i = 0; i < pat.size();) {
        const char ch = pat[i];
        BlockSpec b;
        b.block_idx = (int)c.blocks.size();
        b.sublayer = (int)i;
        if (ch == 'M' || ch == '*') {
            b.mixer = ch == 'M' ? 1 : 2;
            if (ch == '*') {
                const bool full = sharing.empty() || (i < sharing.size() && sharing[i] == "full");
                if (!full) c.dsa_nonfull_sharing = true;
                b.has_indexer = full;
            }
            if (i + 1 < pat.size() && pat[i + 1] == 'E') {
                b.ffn = 2; b.shortcut_moe = true; ++i;
            }
            ++i;
        } else if (ch == '-') {
            b.ffn = 1; ++i;
        } else if (ch == 'E') {
            b.ffn = 2; ++i;
        } else {
            throw std::runtime_error("mistral5: bad symbol in hybrid_layer_pattern");
        }
        if (b.mixer == 1) ++c.n_gdp;
        if (b.mixer == 2) ++c.n_dsa;
        c.blocks.push_back(b);
    }
    append_config_eos(config_params, c.n_vocab, c.config_eos_ids);
    if (params != config_params) append_config_eos(params, c.n_vocab, c.config_eos_ids);
    if (doc.get() != config_params) append_config_eos(doc.get(), c.n_vocab, c.config_eos_ids);
    return c;
}

class Checkpoint {
public:
    explicit Checkpoint(const std::string& dir, [[maybe_unused]] const ModelConfig& cfg) : dir_(dir) {
        const std::string idx = read_text_file(dir + "/model.safetensors.index.json");
        wmap_ = strata::exl3_detail::parse_weight_map(idx);
        for (const auto& kv : wmap_) {
            if (shards_.count(kv.second)) continue;
            const std::string path = dir + "/" + kv.second;
            shards_.emplace(kv.second, std::make_unique<strata::SafetensorsFile>(path));
            paths_[kv.second] = path;
#if defined(_WIN32)
            fds_[kv.second] = -1;
#else
            fds_[kv.second] = ::open(path.c_str(), O_RDONLY);
#endif
        }
#ifdef STRATA_M5_TURBO
        map_turbo(cfg);
#endif
    }
    ~Checkpoint() {
#if !defined(_WIN32)
        for (auto& kv : fds_) if (kv.second >= 0) ::close(kv.second);
#endif
    }
    bool has(const std::string& name) const { return wmap_.count(name) != 0; }
    const std::map<std::string, std::string>& weight_map() const { return wmap_; }
    const strata::StTensor* meta(const std::string& name) const {
#ifdef STRATA_M5_TURBO
        auto v = views_.find(name);
        return v == views_.end() ? nullptr : &v->second;
#else
        auto it = wmap_.find(name);
        if (it == wmap_.end()) return nullptr;
        auto sit = shards_.find(it->second);
        if (sit == shards_.end()) return nullptr;
        return sit->second->find(name);
#endif
    }
    const strata::StTensor& req(const std::string& name) const {
        const auto* t = meta(name);
        if (!t) throw std::runtime_error("mistral5: missing tensor " + name);
        return *t;
    }
    void pread_tensor(const std::string& name, size_t off, size_t n, void* dst) const {
        const auto& t = req(name);
        auto it = wmap_.find(name);
        const std::string& shard = it->second;
        const auto& sf = *shards_.at(shard);
        const uint64_t abs_off = (uint64_t)sf.data_offset() + (uint64_t)t.begin + (uint64_t)off;
        const int fd = fds_.at(shard);
#if defined(_WIN32)
        std::ifstream f(paths_.at(shard), std::ios::binary);
        f.seekg((std::streamoff)abs_off);
        f.read((char*)dst, (std::streamsize)n);
#else
        size_t done = 0;
        while (done < n) {
            const ssize_t r = ::pread(fd, (char*)dst + done, n - done, (off_t)(abs_off + done));
            if (r <= 0) throw std::runtime_error("mistral5: pread failed for " + name);
            done += (size_t)r;
        }
#endif
    }
    void read_host(const std::string& name, std::vector<uint8_t>& out) const {
        const auto& t = req(name);
        out.resize(t.nbytes());
        pread_tensor(name, 0, t.nbytes(), out.data());
    }

private:
    std::string dir_;
    std::map<std::string, std::string> wmap_;
    std::map<std::string, std::unique_ptr<strata::SafetensorsFile>> shards_;
    std::map<std::string, std::string> paths_;
    std::map<std::string, int> fds_;
#ifdef STRATA_M5_TURBO
#include "m5_turbo_layout.inc"
#endif
};

struct Allocation {
    int dev = 0;
    bool mapped = false;
    void* device = nullptr;
    void* host = nullptr;
    size_t bytes = 0;
};

class MemoryPool {
public:
    Allocation create(int dev, size_t bytes) {
        Allocation a;
        a.dev = dev;
        a.bytes = bytes;
        if (dev < 0) {
            a.mapped = true;
            CK(cudaSetDevice(0));
            void* hp = nullptr;
            CK(cudaHostAlloc(&hp, bytes ? bytes : 1, cudaHostAllocMapped));
            void* dp = nullptr;
            CK(cudaHostGetDevicePointer(&dp, hp, 0));
            a.host = hp;
            a.device = dp;
            return a;
        }
        CK(cudaSetDevice(dev));
        size_t rounded = (bytes + 255) & ~(size_t)255;
        void* p = nullptr;
        CK(cudaMalloc(&p, rounded ? rounded : 256));
        a.device = p;
        a.bytes = rounded;
        return a;
    }
    void* alloc_device(int dev, size_t bytes) {
        Allocation a = create(dev, bytes);
        gpu_allocs_.push_back(a);
        return a.device;
    }
    void* alloc_mapped(size_t bytes) {
        Allocation a;
        a.mapped = true;
        a.dev = 0;
        CK(cudaSetDevice(0));
        void* hp = nullptr;
        CK(cudaHostAlloc(&hp, bytes ? bytes : 1, cudaHostAllocMapped));
        void* dp = nullptr;
        CK(cudaHostGetDevicePointer(&dp, hp, 0));
        a.host = hp; a.device = dp; a.bytes = bytes;
        mapped_allocs_.push_back(a);
        return dp;
    }
    void* host_of_mapped(void* device_ptr) const {
        for (const auto& a : mapped_allocs_) if (a.device == device_ptr) return a.host;
        return nullptr;
    }
    void release_all() {
        for (auto& a : gpu_allocs_) {
            if (a.device) { cudaSetDevice(a.dev); cudaFree(a.device); }
        }
        gpu_allocs_.clear();
        for (auto& a : mapped_allocs_) {
            if (a.host) { cudaSetDevice(0); cudaFreeHost(a.host); }
        }
        mapped_allocs_.clear();
    }
private:
    std::vector<Allocation> gpu_allocs_, mapped_allocs_;
};

struct MatW {
    const uint32_t* tr = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, words = 0;
    Exl3MatDev dev() const { return Exl3MatDev{tr, suh, svh, ki, nj, words}; }
};
struct BF16Mat {
    const uint16_t* w = nullptr;
};
struct ConnW {
    float* read_logit = nullptr;
    float* write_logit = nullptr;
    float* retention_logit = nullptr;
    float* norm = nullptr;
};
struct GdpW {
    MatW peer_k;
    MatW wq, wk, wv, wo_gate, wo;
    BF16Mat w_decay;
    BF16Mat w_beta;
    float* a_log = nullptr;
    float* dt_bias = nullptr;
    float* q_conv = nullptr;
    float* k_conv = nullptr;
    float* v_conv = nullptr;
    float* o_norm = nullptr;
    float* ssm_state = nullptr;
    float* conv_q = nullptr;
    float* conv_k = nullptr;
    float* conv_v = nullptr;
    float* snap_ssm = nullptr;
    float* snap_q = nullptr;
    float* snap_k = nullptr;
    float* snap_v = nullptr;
    int gdp_idx = -1;
};
struct DsaW {
    M5Q8Group *q8_k = nullptr, *q8_v = nullptr, *q8_idx = nullptr;
    M5Q8Group *gtt_k = nullptr, *gtt_v = nullptr;
    MatW wq, wk, wv, wo;
    float* idx_qnorm_w = nullptr;
    float* idx_qnorm_b = nullptr;
    BF16Mat idx_wq_b;
    BF16Mat idx_wk;
    float* idx_knorm_w = nullptr;
    float* idx_knorm_b = nullptr;
    BF16Mat idx_weigh;
    float* kcache = nullptr;
    float* vcache = nullptr;
    float* idx_kcache = nullptr;
    int dsa_idx = -1;
};
struct DenseW { MatW w1, w2; };
struct MoeW {
    int loan_layer = -1;
    Exl3MatDev* loan_tables[2] = {};
    uint8_t* peer_mask = nullptr;
    Exl3MatDev *peer_w1 = nullptr, *peer_w2 = nullptr;
    MatW shared_w1, shared_w2;
    BF16Mat gate;
    float* router_bias = nullptr;
    BF16Mat down_proj;
    float* latent_norm = nullptr;
    BF16Mat up_proj;
    Exl3MatDev* experts_w1 = nullptr;
    Exl3MatDev* experts_w2 = nullptr;
    int nj1 = 256, ki1 = 48, words1 = 48;
    int nj2 = 48, ki2 = 256, words2 = 56;
};

struct MtpW {
    bool loaded = false;
    int dev = 0;
    MatW mtp_linear;
    float* norm_e = nullptr;
    float* norm_h = nullptr;
    float* norm = nullptr;
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* shortcut_norm = nullptr;
    DsaW dsa;
    MoeW moe;
    int32_t* tok_buf = nullptr;
    float* e_buf = nullptr;
    float* eh_cat = nullptr;
    float* res_buf = nullptr;
    float* h_next_buf = nullptr;
    float* last_target_h = nullptr;
    float* verify_h_buf = nullptr;
    float* pinned_embed = nullptr;
    int32_t* pinned_ids = nullptr;
    M5Q8Group *q8_k = nullptr, *q8_v = nullptr, *q8_idx = nullptr;
    M5Q8Group *gtt_k = nullptr, *gtt_v = nullptr;
    float* draft_logits = nullptr;
    struct M5DraftNorm* draft_norm = nullptr;
    int32_t* q_buf = nullptr;
    strata::kernels::SamplerParams* spec_sampler_params = nullptr;
    strata::kernels::SamplerParams* pinned_spec_params = nullptr;
    int32_t* spec_ring = nullptr;
    float* draft_prob_tmp = nullptr;
    float* pinned_probs = nullptr;
};

struct BlockW {
    int dev = 0;
    BlockSpec spec;
    ConnW attn_conn, ffn_conn;
    float* shortcut_read = nullptr;
    float* shortcut_norm = nullptr;
    GdpW gdp;
    DsaW dsa;
    DenseW dense;
    MoeW moe;
};

constexpr int kM5MinExpertCacheSlots = 16;
enum class M5ExpertCopyMode : int {
    Gpu = 0,
    Dma = 1,
    Bounce = 2,
};
struct M5ExpertCacheLayout {
    size_t offset[6] = {};
    size_t bytes[6] = {};
    size_t total = 0;
};
struct M5ExpertCacheSlot {
    int block = -1;
    int expert = -1;
    uint8_t* base = nullptr;
    MatW w1, w2;
};
struct M5ExpertCacheBlockInfo {
    Exl3MatDev* pf_table = nullptr;
    std::vector<uint8_t> peer;
    std::vector<float> usage;
    int observed = 0;
    bool active = false;
    int sublayer = -1;
    int min_expert_id = 0;
    std::vector<Exl3MatDev> orig_w1, orig_w2;
    std::vector<Exl3MatDev> host_w1, host_w2;
    bool desc_dirty = false;
    std::vector<uint8_t> contig;
};
struct M5ExpertCacheTokenInfo {
    int cpu = 0;
    uint64_t hit = 0, staged = 0, direct = 0;
    uint64_t distinct = 0, staged_experts = 0, bytes = 0;
    bool fallback = false;
};

struct M5LogprobRecord;
struct Workspace {
    int* graph_pos = nullptr;
    int dev = 0;
    int tmax = 0;
    int rmax = 0;
    int max_ctx = 0;
    float* streams = nullptr;
    float* xn = nullptr;
    float* shortcut = nullptr;
    float* out_a = nullptr;
    float* out_b = nullptr;
    float* xrot = nullptr;
    float* xrot_b = nullptr;
    float* xrot_c = nullptr;
    float* xrot_d = nullptr;
    float* partial = nullptr;
    float* mid = nullptr;

    uint16_t* pf_q16_x = nullptr;
    uint16_t* pf_q16_w = nullptr;
    size_t pf_q16_w_bytes = 0;
    int pf_q16_x_stride = 0;

    float* gq = nullptr;
    float* gk = nullptr;
    float* gv = nullptr;
    float* gq_c = nullptr;
    float* gk_c = nullptr;
    float* gv_c = nullptr;
    float* gate = nullptr;
    float* dlog = nullptr;
    float* blog = nullptr;
    float* logdec = nullptr;
    float* beta = nullptr;
    float* rec = nullptr;
    float* onorm = nullptr;

    float* dq_lin = nullptr;
    float* dk_lin = nullptr;
    float* dv_lin = nullptr;
    float* attn_out = nullptr;
    float* qnorm = nullptr;
    float* idx_dq = nullptr;
    float* idx_dk = nullptr;
    float* idx_dw = nullptr;
    int32_t* q8_status = nullptr;
    void* attn_tiles = nullptr;
    float* scores = nullptr;
    float* scores_decode = nullptr;
    int score_rows_cap = 0;
    uint8_t* scratch_perm = nullptr;
    size_t scratch_perm_bytes = 0;
    bool borrow_prefill_ws = false;
    int borrowed_ws_rows = 0;
    float* img_embd = nullptr;
    float* pinned_img_embd = nullptr;
    int32_t* img_row_idx = nullptr;
    int32_t* pinned_img_row_idx = nullptr;
    int32_t* topk_idx = nullptr;
    int32_t* topk_cnt = nullptr;
    float* router_logits = nullptr;
    int32_t* router_ids = nullptr;
    float* router_w = nullptr;
    float* shared_mid = nullptr;
    float* shared_out = nullptr;
    float* latent_in = nullptr;
    float* latent_acc = nullptr;
    float* latent_normed = nullptr;
    float* routed_out = nullptr;

    float* xrot_r = nullptr;
    float* partial_r = nullptr;
    float* mid_r = nullptr;
    float* xrot1_r = nullptr;
    float* partial2_r = nullptr;
    float* route_out = nullptr;
    int32_t* sb_expert = nullptr;
    int32_t* sb_start = nullptr;
    int32_t* sb_rows = nullptr;
    int32_t* sb_count = nullptr;
    int32_t* route_counts = nullptr;
    int32_t* route_cur = nullptr;
    int32_t* sorted_expert = nullptr;
    int32_t* sorted_src = nullptr;
    int32_t* sorted_token = nullptr;
    int32_t* sorted_route_orig = nullptr;

    float* logits = nullptr;
    int32_t* picked = nullptr;
    int32_t* pinned_picked = nullptr;
    M5LogprobRecord* logprob_rows = nullptr;
    M5LogprobRecord* pinned_logprob_rows = nullptr;
    void* argmax_scratch = nullptr;
    strata::kernels::SamplerDeviceParams* sampler_params = nullptr;
    strata::kernels::SamplerDeviceParams* pinned_sampler_params = nullptr;
    void* sampler_scratch = nullptr;

    void* topk_off_scratch = nullptr;
    size_t topk_off_scratch_bytes = 0;
    int32_t* tok_in = nullptr;
    int8_t* mul24_lut = nullptr;
    void* pinned_stage = nullptr;
    void* pinned_logits = nullptr;
};

static void* alloc_zero(cudaStream_t st, int dev, size_t bytes) {
    CK(cudaSetDevice(dev));
    void* p = nullptr;
    CK(cudaMalloc(&p, bytes ? bytes : 16));
    CK(cudaMemsetAsync(p, 0, bytes, st));
    return p;
}

struct UploadArena {
    int dev = 0;
    bool mapped = false;
    bool ram_mmap = false;
    uint8_t* base = nullptr;
    uint8_t* host_base = nullptr;
    size_t cap = 0, used = 0, mmap_cap = 0, gpu_reg_bytes = 0;
    struct RegChunk {
        uint8_t* host = nullptr;
        uint8_t* dev = nullptr;
        size_t off = 0, len = 0;
    };
    std::vector<RegChunk> chunks;
    ~UploadArena() { release(); }
    void release() {
        if (ram_mmap && host_base) {
            for (const auto& c : chunks) {
                if (c.host) (void)cudaHostUnregister(c.host);
            }
            chunks.clear();
#if !defined(_WIN32)
            (void)munmap(host_base, mmap_cap ? mmap_cap : 4096);
#endif
        } else if (mapped && host_base) {
            (void)cudaSetDevice(0);
            (void)cudaFreeHost(host_base);
        } else if (!mapped && base) {
            (void)cudaSetDevice(dev);
            (void)cudaFree(base);
        }
        base = host_base = nullptr;
        cap = used = mmap_cap = gpu_reg_bytes = 0;
        mapped = ram_mmap = false;
    }
    void init_gpu(int d, size_t bytes) {
        release();
        dev = d; mapped = false; ram_mmap = false;
        CK(cudaSetDevice(d));
        CK(cudaMalloc(&base, bytes ? (bytes + 255) / 256 * 256 : 256));
        host_base = nullptr;
        cap = bytes;
        used = 0;
    }
    void init_mapped(size_t bytes) {
        release();
        dev = -1; mapped = true; ram_mmap = false;
        CK(cudaSetDevice(0));
        void* hp = nullptr;
        CK(cudaHostAlloc(&hp, bytes ? bytes : 1, cudaHostAllocMapped));
        void* dp = nullptr;
        CK(cudaHostGetDevicePointer(&dp, hp, 0));
        base = (uint8_t*)dp;
        host_base = (uint8_t*)hp;
        cap = bytes;
        used = 0;
    }
    void init_ram_arena(size_t bytes) {
        release();
        if (bytes == 0) return;
#if defined(_WIN32)
        init_mapped(bytes);
#else
        dev = -1; mapped = true; ram_mmap = true;
        CK(cudaSetDevice(0));
        const auto opts = strata::kernels::exl3_resident_host_options((uint64_t)bytes);
        if (opts.available_bytes < (uint64_t)bytes + opts.headroom_bytes) {
            throw std::runtime_error("mistral5: insufficient available host RAM for expert arena");
        }
        constexpr size_t kAlign = 2ull << 20;
        mmap_cap = (bytes + kAlign - 1) & ~(kAlign - 1);
        void* p = mmap(nullptr, mmap_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
            throw std::runtime_error("mistral5: mmap failed for host expert arena");
        (void)madvise(p, mmap_cap, MADV_WILLNEED);
        host_base = (uint8_t*)p;
        base = host_base;
        cap = bytes;
        used = 0;
        gpu_reg_bytes = 0;
        const size_t kChunk = 64ull << 20;
        const size_t page = 4096;
        for (size_t off = 0; off < bytes; off += kChunk) {
            const size_t len = std::min(kChunk, bytes - off);
            volatile uint8_t* vp = host_base + off;
            for (size_t po = 0; po < len; po += page) vp[po] = 0;
            std::string err;
            if (opts.check_headroom && !opts.check_headroom(0, err))
                throw std::runtime_error("mistral5: " + err);
            if (gpu_reg_bytes + len <= opts.max_gpu_register_bytes) {
                if (cudaHostRegister(host_base + off, len, cudaHostRegisterPortable) == cudaSuccess) {
                    void* dp = nullptr;
                    if (cudaHostGetDevicePointer(&dp, host_base + off, 0) == cudaSuccess && dp != nullptr) {
                        chunks.push_back(RegChunk{host_base + off, (uint8_t*)dp, off, len});
                        gpu_reg_bytes += len;
                        continue;
                    }
                    (void)cudaHostUnregister(host_base + off);
                } else {
                    (void)cudaGetLastError();
                }
            }
            chunks.push_back(RegChunk{host_base + off, nullptr, off, len});
        }
        std::fprintf(stderr, "M5RAM_ARENA bytes=%.2f GiB gpu_registered=%.2f GiB (cap=%.2f GiB%s)\n",
                     (double)bytes / (1u << 30), (double)gpu_reg_bytes / (1u << 30),
                     opts.max_gpu_register_bytes == UINT64_MAX
                         ? (double)bytes / (1u << 30)
                         : (double)opts.max_gpu_register_bytes / (1u << 30),
                     opts.gpu_register_note.empty() ? "" : (", " + opts.gpu_register_note).c_str());
#endif
    }
    bool ptr_is_gpu_pinned(const void* ptr) const {
        if (!mapped) return false;
        if (!ram_mmap) return true;
        const uintptr_t p = (uintptr_t)ptr;
        for (const auto& c : chunks) {
            if (!c.dev) continue;
            const uintptr_t hb = (uintptr_t)c.host;
            const uintptr_t db = (uintptr_t)c.dev;
            if ((p >= hb && p < hb + c.len) || (p >= db && p < db + c.len)) return true;
        }
        return false;
    }
    const void* host_of(const void* ptr) const {
        if (!mapped || !ptr) return nullptr;
        const uintptr_t p = (uintptr_t)ptr;
        if (!ram_mmap) {
            const uintptr_t b = (uintptr_t)base;
            if (p >= b && p < b + used) return host_base + (p - b);
            const uintptr_t hb = (uintptr_t)host_base;
            if (p >= hb && p < hb + used) return ptr;
            return nullptr;
        }
        const uintptr_t hb0 = (uintptr_t)host_base;
        if (p >= hb0 && p < hb0 + used) return ptr;
        for (const auto& c : chunks) {
            if (!c.dev) continue;
            const uintptr_t db = (uintptr_t)c.dev;
            if (p >= db && p < db + c.len) return c.host + (p - db);
        }
        return nullptr;
    }
    void* alloc(size_t n, void** host_out = nullptr) {
        size_t a = strata::kernels::Exl3ArenaLayout::align(used);
        if (ram_mmap && n <= (64ull << 20)) {
            constexpr size_t kChunk = 64ull << 20;
            const size_t c0 = a / kChunk;
            const size_t c1 = strata::kernels::Exl3ArenaLayout::add(a, n ? n-1 : 0) / kChunk;
            if (c0 != c1) a = c1 * kChunk;
        }
        if (a > cap || n > cap-a) throw std::runtime_error("mistral5: upload arena out of space");
        void* p = nullptr;
        if (ram_mmap) {
            for (const auto& c : chunks) {
                if (a >= c.off && a + n <= c.off + c.len && c.dev != nullptr) {
                    p = c.dev + (a - c.off);
                    break;
                }
            }
            if (!p) p = host_base + a;
        } else {
            p = base + a;
        }
        if (host_out) *host_out = mapped ? (void*)(host_base + a) : nullptr;
        used = a + n;
        return p;
    }
};

struct M5GttBuffer {
    void* host = nullptr;
    void* dev = nullptr;
    size_t bytes = 0;
    size_t mmap_cap = 0;
    bool mmap_reg = false;
    ~M5GttBuffer() { release(); }
    void release() {
        if (mmap_reg && host) {
            (void)cudaHostUnregister(host);
#if !defined(_WIN32)
            (void)munmap(host, mmap_cap ? mmap_cap : bytes);
#endif
        } else if (host) {
            (void)cudaSetDevice(0);
            (void)cudaFreeHost(host);
        }
        host = dev = nullptr;
        bytes = mmap_cap = 0;
        mmap_reg = false;
    }
    void alloc(size_t need, int target_dev, size_t already_reserved = 0) {
        release();
        if (need == 0) return;
        CK(cudaSetDevice(target_dev));
        const auto opts = strata::kernels::exl3_resident_host_options((uint64_t)(need + already_reserved));
        if (opts.available_bytes < (uint64_t)need + opts.headroom_bytes) {
            throw std::runtime_error("mistral5: insufficient available host RAM for --kv-resident GTT KV");
        }
#if !defined(_WIN32)
        if (opts.max_gpu_register_bytes >= (uint64_t)(need + already_reserved)) {
            constexpr size_t kAlign = 2ull << 20;
            mmap_cap = (need + kAlign - 1) & ~(kAlign - 1);
            void* p = mmap(nullptr, mmap_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                (void)madvise(p, mmap_cap, MADV_WILLNEED);
                volatile uint8_t* vp = (volatile uint8_t*)p;
                for (size_t po = 0; po < need; po += 4096) vp[po] = 0;
                std::string err;
                if (opts.check_headroom && !opts.check_headroom(0, err)) {
                    (void)munmap(p, mmap_cap);
                    mmap_cap = 0;
                    throw std::runtime_error("mistral5: " + err);
                }
                if (cudaHostRegister(p, mmap_cap, cudaHostRegisterPortable) == cudaSuccess) {
                    void* dp = nullptr;
                    if (cudaHostGetDevicePointer(&dp, p, 0) == cudaSuccess && dp != nullptr) {
                        host = p;
                        dev = dp;
                        bytes = need;
                        mmap_reg = true;
                        return;
                    }
                    (void)cudaHostUnregister(p);
                } else {
                    (void)cudaGetLastError();
                }
                (void)munmap(p, mmap_cap);
                mmap_cap = 0;
            }
        }
#endif
        void* hp = nullptr;
        CK(cudaHostAlloc(&hp, need, cudaHostAllocMapped | cudaHostAllocPortable));
        void* dp = nullptr;
        CK(cudaHostGetDevicePointer(&dp, hp, 0));
        host = hp;
        dev = dp;
        bytes = need;
        mmap_reg = false;
    }
};

struct EpLoan {
    UploadArena host;
    uint8_t* scratch = nullptr;
    uint8_t* weights = nullptr;
    size_t stripe = 0;
    cudaStream_t dma = nullptr;
    cudaEvent_t ready[2] = {}, consumed[2] = {};
    int dev = 0;

    void release() {
        if (dma) {
            (void)cudaSetDevice(dev);
            (void)cudaStreamSynchronize(dma);
            for (int i : {0, 1}) {
                if (ready[i]) (void)cudaEventDestroy(ready[i]);
                if (consumed[i]) (void)cudaEventDestroy(consumed[i]);
            }
            (void)cudaStreamDestroy(dma);
            dma = nullptr;
        }
        host.release();
    }
    ~EpLoan() { release(); }

    void init(UploadArena& ar, size_t permanent, size_t bytes, size_t stride) {
        dev = ar.dev;
        stripe = stride;
        scratch = static_cast<uint8_t*>(ar.alloc(permanent + bytes));
        weights = scratch + permanent;
        CK(cudaSetDevice(dev));

        host.mapped = true;
        host.dev = -1;
        CK(cudaHostAlloc((void**)&host.host_base, bytes, cudaHostAllocPortable));
        host.base = host.host_base;
        host.cap = bytes;
        CK(cudaStreamCreateWithFlags(&dma, cudaStreamNonBlocking));
        for (int i : {0, 1}) {
            CK(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&consumed[i], cudaEventDisableTiming));
        }
    }

    uint8_t* bank(int layer) const { return weights + host.cap - (2 - (layer & 1)) * stripe; }
    void stage(int layer) {
        const size_t off = size_t(layer) * stripe;
        if (off >= host.cap) return;
        const int i = layer & 1;
        CK(cudaStreamWaitEvent(dma, consumed[i], 0));
        CK(cudaMemcpyAsync(bank(layer), host.host_base + off, stripe, cudaMemcpyHostToDevice, dma));
        CK(cudaEventRecord(ready[i], dma));
    }
    void finish_layer(int layer, cudaStream_t compute) {
        CK(cudaEventRecord(consumed[layer & 1], compute));
        stage(layer + 2);
    }
    void restore(cudaStream_t compute) {
        CK(cudaMemcpyAsync(weights, host.host_base, host.cap, cudaMemcpyHostToDevice, compute));
    }
};

struct LoaderBatch {
    int dev = 0;
    cudaStream_t st = nullptr;
    uint8_t* slab = nullptr;
    size_t cap = 0, used = 0;
    struct Pending { void* dst; size_t off; size_t bytes; };
    std::vector<Pending> pending;
    void init(int d, cudaStream_t s, size_t bytes) {
        dev = d; st = s; cap = bytes; used = 0;
        CK(cudaSetDevice(0));
        CK(cudaHostAlloc((void**)&slab, cap, cudaHostAllocPortable));
    }
    void flush() {
        if (pending.empty()) return;
        CK(cudaSetDevice(dev));
        for (const auto& p : pending)
            CK(cudaMemcpyAsync(p.dst, slab + p.off, p.bytes, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        pending.clear();
        used = 0;
    }
    void push_bytes(void* dst, const void* src, size_t n) {
        const size_t a = (used + 255) & ~(size_t)255;
        if (a + n > cap) { flush(); return push_bytes(dst, src, n); }
        std::memcpy(slab + a, src, n);
        pending.push_back(Pending{dst, a, n});
        used = a + n;
        if (used + 4096 >= cap) flush();
    }
    void push_tensor(const Checkpoint& ck, const std::string& name, void* dst) {
        const auto& t = ck.req(name);
        const size_t bytes = t.nbytes();
        size_t done = 0;
        while (done < bytes) {
            if (used + 4096 >= cap) flush();
            size_t n = std::min(bytes - done, cap - used);
            ck.pread_tensor(name, done, n, slab + used);
            pending.push_back(Pending{(uint8_t*)dst + done, used, n});
            used += n;
            done += n;
            if (used + 4096 >= cap) flush();
        }
    }
    ~LoaderBatch() noexcept {
        if (!slab) return;

        if (!pending.empty()) {
            (void)cudaSetDevice(dev);
            for (const auto& p : pending)
                (void)cudaMemcpyAsync(p.dst, slab + p.off, p.bytes, cudaMemcpyHostToDevice, st);
            (void)cudaStreamSynchronize(st);
            pending.clear();
            used = 0;
        }
        (void)cudaSetDevice(0);
        (void)cudaFreeHost(slab);
        slab = nullptr;
    }
};

static float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t mant = (uint32_t)h & 0x3ffu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) bits = sign << 31;
        else {
            int e = -14;
            while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            bits = (sign << 31) | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) bits = (sign << 31) | 0x7f800000u | (mant << 13);
    else bits = (sign << 31) | ((exp - 15u + 127u) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
static float host_bf16_to_f32(uint16_t h) {
    const uint32_t bits = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

__global__ void m5_probe_push(uint4* dst, const uint4* src) {
    dst[threadIdx.x] = src[threadIdx.x];
}

static void probe_peer_roundtrip(int primary, int peer, bool required) {
    constexpr size_t bytes = 256*sizeof(uint4);
    struct Buffers {
        int devices[2];
        uint4* gpu[2]{};
        uint8_t* host = nullptr;
        ~Buffers() {
            for (int i = 1; i >= 0; --i) {
                (void)cudaSetDevice(devices[i]);
                if (gpu[i]) (void)cudaFree(gpu[i]);
            }
            if (host) (void)cudaFreeHost(host);
        }
    } buf{{primary,peer}};
    CK(cudaHostAlloc((void**)&buf.host, bytes, cudaHostAllocPortable));
    for (int i = 0; i < 2; ++i) {
        CK(cudaSetDevice(buf.devices[i]));
        CK(cudaMalloc(&buf.gpu[i], bytes));
    }
    auto measure = [&](bool direct, int from) {
        for (int j = 0; j < 2; ++j) {
            CK(cudaSetDevice(buf.devices[j]));
            CK(cudaMemset(buf.gpu[j], j == from ? 0x5a : 0, bytes));
            CK(cudaDeviceSynchronize());
        }
        auto leg = [&](int i) {
            CK(cudaSetDevice(buf.devices[i]));
            if (direct) {
                m5_probe_push<<<1,256>>>(buf.gpu[1-i], buf.gpu[i]);
                CK(cudaDeviceSynchronize());
            } else {
                CK(cudaMemcpy(buf.host, buf.gpu[i], bytes, cudaMemcpyDeviceToHost));
                CK(cudaSetDevice(buf.devices[1-i]));
                CK(cudaMemcpy(buf.gpu[1-i], buf.host, bytes, cudaMemcpyHostToDevice));
            }
        };
        leg(from);
        CK(cudaSetDevice(buf.devices[1-from]));
        CK(cudaMemcpy(buf.host, buf.gpu[1-from], bytes, cudaMemcpyDeviceToHost));
        if (!std::all_of(buf.host, buf.host+bytes, [](uint8_t v){return v==0x5a;}))
            throw std::runtime_error("mistral5: peer transfer verification failed from GPU " +
                                     std::to_string(buf.devices[from]) + " to " + std::to_string(buf.devices[1-from]));
        leg(1-from);
        const auto start = std::chrono::steady_clock::now();
        for (int n = 0; n < 32; ++n) { leg(from); leg(1-from); }
        return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/32;
    };
    bool faster = true;
    for (int i = 0; i < 2; ++i) {
        const double bounce = measure(false,i), bar = measure(true,i);
        std::fprintf(stderr,"mistral5: GPU %d->%d->%d 4 KiB RTT BAR1 %.2f us, host %.2f us (%s)\n",
            buf.devices[i],buf.devices[1-i],buf.devices[i],bar,bounce,required?"forced":"auto");
        faster &= bar <= bounce*0.90;
    }
    if (!faster && !required)
        throw std::runtime_error("mistral5: BAR1 did not beat host RTT by 10% in both directions; EP requires P2P. "
                                 "Use one GPU or --peer-p2p on to force verified peer access");
}

struct Sampling {
    std::vector<float> bias;
    std::vector<uint64_t> img_keys;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repeat = 1.0f, freq = 0.0f, present = 0.0f;
    int top_k = 20;
    int last_n = 0;
    int logprobs = -1;
    uint64_t seed = 0;
    bool ckpt = true;
    int64_t pin = 0;
    bool needs_logits() const {
        return !bias.empty() || temperature > 0.0f || repeat != 1.0f || freq != 0.0f || present != 0.0f;
    }
    bool has_penalties() const {
        return !bias.empty() || repeat != 1.0f || freq != 0.0f || present != 0.0f;
    }
};

constexpr int kM5MaxLogprobs = 20;
struct M5LogprobRecord {
    int32_t id = -1;
    int32_t count = 0;
    int32_t status = 0;
    int32_t reserved = 0;
    double chosen = 0.0;
    double top[kM5MaxLogprobs] = {};
    int32_t top_ids[kM5MaxLogprobs] = {};
};

constexpr int kM5NonfinitePickSlot = 8;

__global__ void k_logits_nonfinite(const float* __restrict__ logits, size_t count, int* flag) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && !isfinite(logits[i])) atomicExch(flag, 1);
}

__global__ void k_batch_finite(float* logits, size_t n, int stride, int* mask) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(logits[i])) {
        atomicOr((unsigned*)mask, 1u << (i / stride));
        logits[i] = 0;
    }
}

__global__ void k_inject_nonfinite_logit(float* logits) {
    if (blockIdx.x == 0 && threadIdx.x == 0) logits[0] = __int_as_float(0x7fc00000);
}

__device__ __forceinline__ void m5_philox_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                                 uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = __umulhi(0x9E3779B9u, c0);
    const uint32_t hi1 = __umulhi(0xBB67AE85u, c2);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
}

__device__ __forceinline__ float m5_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t)counter, c1 = (uint32_t)(counter >> 32);
    uint32_t c2 = (uint32_t)seed, c3 = (uint32_t)(seed >> 32);
    for (int i = 0; i < 10; ++i) m5_philox_round(c0, c1, c2, c3, (uint32_t)i, 0u);
    return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void m5_block_first(float bv, int bi, float* swap_v, int* swap_i,
                                                float* result_v, int* result_i) {
    const int lane = (int)(threadIdx.x & 31), warp = (int)(threadIdx.x >> 5);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { swap_v[warp] = bv; swap_i[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float wv = lane < 8 ? swap_v[lane] : __int_as_float(0xff800000);
        int wi = lane < 8 ? swap_i[lane] : 0x7fffffff;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { *result_v = wv; *result_i = wi; }
    }
    __syncthreads();
}

__device__ __forceinline__ uint64_t m5_topk_off_key(float value, int id) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    const uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    const uint32_t descending = ~(bits ^ mask);
    return ((uint64_t)descending << 32) | (uint32_t)id;
}

__device__ __forceinline__ float m5_topk_off_key_value(uint64_t key) {
    const uint32_t ordered = ~(uint32_t)(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int m5_topk_off_key_id(uint64_t key) {
    return (int)(uint32_t)key;
}

__device__ __forceinline__ void m5_topk_off_max_update(float value, int id, float& best_value, int& best_id) {
    if (value > best_value || (value == best_value && id < best_id)) {
        best_value = value;
        best_id = id;
    }
}

static size_t m5_logprob_shared_bytes(int n_vocab) {
    const size_t words = ((size_t)n_vocab + 31) / 32;
    const size_t aligned = (words + 1) & ~(size_t)1;
    return aligned * sizeof(uint32_t) + 256 * sizeof(double);
}

__global__ void __launch_bounds__(256) k_logprobs_raw_rows(
        const float* __restrict__ logits, const int* __restrict__ picks, const int* __restrict__ nonfinite,
        int n_vocab, int n_rows, int k, M5LogprobRecord* __restrict__ out) {
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (row >= n_rows) return;
    M5LogprobRecord* result = out + row;
    if ((nonfinite && *nonfinite) || n_vocab <= 0 || k < 0 || k > kM5MaxLogprobs) {
        if (tid == 0) result->status = 1;
        return;
    }
    extern __shared__ uint32_t lp_shared[];
    const int selected_words = (n_vocab + 31) / 32;
    const int aligned_words = (selected_words + 1) & ~1;
    uint32_t* selected = lp_shared;
    double* reduction = (double*)(lp_shared + aligned_words);
    for (int i = tid; i < selected_words; i += 256) selected[i] = 0;
    __shared__ float swap_v[8], max_value;
    __shared__ int swap_i[8], max_id, row_status;
    __shared__ double log_z;
    __syncthreads();

    const float* l = logits + (size_t)row * n_vocab;
    float bv = __int_as_float(0xff800000);
    int bi = n_vocab;
    for (int v = tid; v < n_vocab; v += 256) m5_topk_off_max_update(l[v], v, bv, bi);
    m5_block_first(bv, bi, swap_v, swap_i, &max_value, &max_id);
    double local = 0.0;
    for (int v = tid; v < n_vocab; v += 256)
        local += exp((double)l[v] - (double)max_value);
    reduction[tid] = local;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) reduction[tid] += reduction[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        log_z = (double)max_value + log(reduction[0]);
        const int chosen = picks[row];
        result->id = chosen;
        result->count = min(k, n_vocab);
        result->chosen = chosen >= 0 && chosen < n_vocab ? (double)l[chosen] - log_z : 0.0;
        row_status = !(reduction[0] > 0.0) || !isfinite(reduction[0]) || !isfinite(log_z) ||
                     chosen < 0 || chosen >= n_vocab || !isfinite(result->chosen) ? 2 : 0;
        result->status = row_status;
    }
    __syncthreads();
    if (row_status != 0) return;

    for (int rank = 0; rank < min(k, n_vocab); ++rank) {
        bv = __int_as_float(0xff800000);
        bi = n_vocab;
        for (int v = tid; v < n_vocab; v += 256) {
            if ((selected[v >> 5] & (1u << (v & 31))) == 0)
                m5_topk_off_max_update(l[v], v, bv, bi);
        }
        m5_block_first(bv, bi, swap_v, swap_i, &max_value, &max_id);
        if (tid == 0) {
            const int id = max_id;
            result->top_ids[rank] = id;
            result->top[rank] = id >= 0 && id < n_vocab ? (double)l[id] - log_z : 0.0;
            if (id < 0 || id >= n_vocab || !isfinite(result->top[rank])) {
                row_status = 2;
                result->status = row_status;
            } else {
                selected[id >> 5] |= 1u << (id & 31);
            }
        }
        __syncthreads();
        if (row_status != 0) return;
    }
}

constexpr int kM5TopkOffBitonicMax = 1024;

__device__ __forceinline__ void m5_topk_off_sort_short(
        uint64_t* keys, int n, uint64_t* shared) {
    const int tid = (int)threadIdx.x;
    int padded = 1;
    while (padded < n) padded <<= 1;
    for (int i = tid; i < padded; i += 256)
        shared[i] = i < n ? keys[i] : 0xffffffffffffffffULL;
    __syncthreads();
    for (int size = 2; size <= padded; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < padded; i += 256) {
                const int other = i ^ stride;
                if (other > i) {
                    const uint64_t a = shared[i], b = shared[other];
                    const bool down = (i & size) != 0;
                    if ((!down && a > b) || (down && a < b)) {
                        shared[i] = b;
                        shared[other] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < n; i += 256) keys[i] = shared[i];
    __syncthreads();
}

__device__ __forceinline__ void m5_topk_off_radix_sort_parallel(
        uint64_t* keys, uint64_t* tmp, int n, int* hist, int* bin_totals, int* bin_bases) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int begin = (int)(((int64_t)n * tid) / 256);
    const int end = (int)(((int64_t)n * (tid + 1)) / 256);
    uint64_t* src = keys;
    uint64_t* dst = tmp;
    for (int pass = 0; pass < 16; ++pass) {
        const int shift = pass * 4;
        for (int bin = 0; bin < 16; ++bin) hist[tid * 16 + bin] = 0;
        __syncthreads();
        for (int i = begin; i < end; ++i) {
            const int bin = (int)((src[i] >> shift) & 15u);
            ++hist[tid * 16 + bin];
        }
        __syncthreads();
        for (int bin = warp; bin < 16; bin += 8) {
            int running = 0;
            for (int base = 0; base < 256; base += 32) {
                const int index = base + lane;
                const int count = hist[index * 16 + bin];
                int inclusive = count;
                for (int off = 1; off < 32; off <<= 1) {
                    const int other = __shfl_up_sync(0xffffffffu, inclusive, off);
                    if (lane >= off) inclusive += other;
                }
                hist[index * 16 + bin] = running + inclusive - count;
                running += __shfl_sync(0xffffffffu, inclusive, 31);
            }
            if (lane == 0) bin_totals[bin] = running;
        }
        __syncthreads();
        if (tid < 16) {
            int base = 0;
            for (int bin = 0; bin < tid; ++bin) base += bin_totals[bin];
            bin_bases[tid] = base;
        }
        __syncthreads();
        for (int bin = 0; bin < 16; ++bin) hist[tid * 16 + bin] += bin_bases[bin];
        for (int i = begin; i < end; ++i) {
            const uint64_t key = src[i];
            const int bin = (int)((key >> shift) & 15u);
            dst[hist[tid * 16 + bin]++] = key;
        }
        __syncthreads();
        uint64_t* swap = src;
        src = dst;
        dst = swap;
    }

}

__global__ void __launch_bounds__(256) k_sample_topk_off_prefix(
        const float* __restrict__ logits, int n_vocab, int n_rows, float min_p, float temperature,
        uint64_t seed, uint64_t counter, void* __restrict__ scratch,
        const int* __restrict__ nonfinite, int* __restrict__ out) {
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (row >= n_rows) return;
    if ((nonfinite && *nonfinite) || !(temperature > 0.0f) || !isfinite(temperature) ||
        !isfinite(min_p) || min_p < 0.0f || min_p > 1.0f) {
        if (tid == 0) out[row] = -1;
        return;
    }
    const float* l = logits + (size_t)row * n_vocab;
    const size_t segment_slots = (n_vocab & 3) == 0
        ? 4 * (((size_t)(n_vocab / 4) + 255) / 256)
        : ((size_t)n_vocab + 255) / 256;
    const size_t row_slots = (size_t)256 * segment_slots;
    uint64_t* all_keys = (uint64_t*)scratch;
    uint64_t* all_tmp = all_keys + (size_t)n_rows * row_slots;
    uint64_t* keys = all_keys + (size_t)row * row_slots;
    uint64_t* tmp = all_tmp + (size_t)row * row_slots;

    __shared__ float swap_v[8], reduce_v;
    __shared__ int swap_i[8], reduce_i, survivor_count;
    __shared__ int radix_hist[256 * 16], radix_bin_totals[16], radix_bin_bases[16];
    __shared__ uint64_t short_keys[kM5TopkOffBitonicMax];
    if (tid == 0) survivor_count = 0;
    float bv = __int_as_float(0xff800000);
    int bi = n_vocab;
    if ((n_vocab & 3) == 0) {
        const float4* l4 = (const float4*)l;
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += 256) {
            const float4 s = l4[i];
            const int v = i << 2;
            m5_topk_off_max_update(s.x, v, bv, bi);
            m5_topk_off_max_update(s.y, v + 1, bv, bi);
            m5_topk_off_max_update(s.z, v + 2, bv, bi);
            m5_topk_off_max_update(s.w, v + 3, bv, bi);
        }
    } else {
        for (int v = tid; v < n_vocab; v += 256) m5_topk_off_max_update(l[v], v, bv, bi);
    }
    m5_block_first(bv, bi, swap_v, swap_i, &reduce_v, &reduce_i);
    const float threshold = min_p > 0.0f ? reduce_v + logf(min_p) : __int_as_float(0xff800000);

    int count = 0;
    if ((n_vocab & 3) == 0) {
        const float4* l4 = (const float4*)l;
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += 256) {
            const float4 s = l4[i];
            const int v = i << 2;
            if (s.x >= threshold) tmp[(size_t)tid * segment_slots + count++] = m5_topk_off_key(s.x, v);
            if (s.y >= threshold) tmp[(size_t)tid * segment_slots + count++] = m5_topk_off_key(s.y, v + 1);
            if (s.z >= threshold) tmp[(size_t)tid * segment_slots + count++] = m5_topk_off_key(s.z, v + 2);
            if (s.w >= threshold) tmp[(size_t)tid * segment_slots + count++] = m5_topk_off_key(s.w, v + 3);
        }
    } else {
        for (int v = tid; v < n_vocab; v += 256) {
            const float s = l[v];
            if (s >= threshold) tmp[(size_t)tid * segment_slots + count++] = m5_topk_off_key(s, v);
        }
    }
    const int offset = atomicAdd(&survivor_count, count);
    __syncthreads();
    const int survivors = survivor_count;
    if (survivors <= 0 || survivors > n_vocab) {
        if (tid == 0) out[row] = -1;
        return;
    }
    for (int i = 0; i < count; ++i)
        keys[offset + i] = tmp[(size_t)tid * segment_slots + i];
    __syncthreads();
    if (survivors <= kM5TopkOffBitonicMax) {
        m5_topk_off_sort_short(keys, survivors, short_keys);
    } else {
        m5_topk_off_radix_sort_parallel(keys, tmp, survivors, radix_hist,
                                        radix_bin_totals, radix_bin_bases);
    }
    uint64_t* sorted = keys;

    double* weights = (double*)tmp;
    const double scaled_max = (double)m5_topk_off_key_value(sorted[0]) / (double)temperature;
    for (int i = tid; i < survivors; i += 256) {
        const double scaled = (double)m5_topk_off_key_value(sorted[i]) / (double)temperature;
        weights[i] = exp(scaled - scaled_max);
    }
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (int i = 0; i < survivors; ++i) sum += weights[i];
        int pick = m5_topk_off_key_id(sorted[survivors - 1]);
        if (isfinite(sum) && sum > 0.0) {
            const float u = m5_philox_uniform(seed, counter + (uint64_t)row);
            double cumulative = 0.0;
            for (int i = 0; i < survivors; ++i) {
                cumulative += weights[i] / sum;
                if ((double)u < cumulative) { pick = m5_topk_off_key_id(sorted[i]); break; }
            }
        } else {
            pick = -1;
        }
        out[row] = pick;
    }
}

static size_t m5_topk_off_scratch_bytes(int rows, int n_vocab) {
    if (rows <= 0 || n_vocab <= 0) return 0;
    static_assert(sizeof(double) == sizeof(uint64_t), "top-k-off weight reuse requires eight-byte doubles");
    const size_t segment_slots = (n_vocab & 3) == 0
        ? 4 * (((size_t)(n_vocab / 4) + 255) / 256)
        : ((size_t)n_vocab + 255) / 256;
    const size_t n = (size_t)rows * 256 * segment_slots;
    return n * (2 * sizeof(uint64_t));
}

struct M5DraftNorm {
    float max_logit;
    double inv_z;
};

__device__ __forceinline__ double m5_gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)token * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = ((double)(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(u);
}

__device__ __forceinline__ float m5_block_max_1024(float v, float* s_warp) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = s_warp[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, off));
        if (lane == 0) s_warp[0] = w;
    }
    __syncthreads();
    return s_warp[0];
}

__device__ __forceinline__ double m5_block_sum_1024(double v, double* s_warp) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        double w = s_warp[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            w += __shfl_xor_sync(0xffffffffu, w, off);
        if (lane == 0) s_warp[0] = w;
    }
    __syncthreads();
    return s_warp[0];
}

__device__ __forceinline__ int m5_block_argmax_gumbel_1024(double bg, int bid, int n_vocab,
                                                            double* s_g, int* s_id) {
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double og = __shfl_xor_sync(0xffffffffu, bg, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bid, off);
        if (og > bg || (og == bg && oi < bid)) { bg = og; bid = oi; }
    }
    if (lane == 0) { s_g[warp] = bg; s_id[warp] = bid; }
    __syncthreads();
    if (warp == 0) {
        double wg = s_g[lane];
        int wi = s_id[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double og = __shfl_xor_sync(0xffffffffu, wg, off);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (og > wg || (og == wg && oi < wi)) { wg = og; wi = oi; }
        }
        if (lane == 0) s_id[0] = wi < n_vocab ? wi : -1;
    }
    __syncthreads();
    return s_id[0];
}

__global__ void __launch_bounds__(1024) k_m5_draft_topk_off(
    const float* __restrict__ logits, int n_vocab,
    const strata::kernels::SamplerDeviceParams* __restrict__ d_params,
    const int* __restrict__ d_pos, int draft_idx,
    M5DraftNorm* __restrict__ draft_norm, int* __restrict__ out_tok,
    float* __restrict__ out_prob = nullptr) {
    const int tid = (int)threadIdx.x;
    const strata::kernels::SamplerDeviceParams dp = *d_params;
    const uint64_t ctr = ((uint64_t)(*d_pos + 1)) | strata::core::kSpecCtrDraft;
    __shared__ float s_max[32];
    __shared__ double s_sum[32], s_g[32];
    __shared__ int s_id[32];

    float lmax = __int_as_float(0xff800000);
    if ((n_vocab & 3) == 0) {
        const float4* l4 = (const float4*)logits;
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += 1024) {
            const float4 s = l4[i];
            if (isfinite(s.x)) lmax = fmaxf(lmax, s.x);
            if (isfinite(s.y)) lmax = fmaxf(lmax, s.y);
            if (isfinite(s.z)) lmax = fmaxf(lmax, s.z);
            if (isfinite(s.w)) lmax = fmaxf(lmax, s.w);
        }
    } else {
        for (int v = tid; v < n_vocab; v += 1024)
            if (isfinite(logits[v])) lmax = fmaxf(lmax, logits[v]);
    }
    const float m = m5_block_max_1024(lmax, s_max);
    if (!isfinite(m) || !(dp.temperature > 0.0f) || !isfinite(dp.temperature)) {
        if (tid == 0) {
            draft_norm[draft_idx] = {0.0f, 0.0};
            out_tok[0] = 0;
            if (out_prob) out_prob[0] = 0.0f;
        }
        return;
    }
    const float thresh = dp.min_p > 0.0f ? m + logf(dp.min_p) : __int_as_float(0xff800000);
    const double inv_t = 1.0 / (double)dp.temperature;
    double lsum = 0.0;
    double bg = -INFINITY;
    int bid = n_vocab;
    auto step = [&](int v, float val) {
        if (isfinite(val) && val >= thresh) {
            const double lw = ((double)val - (double)m) * inv_t;
            lsum += exp(lw);
            const double g = lw - log(m5_gumbel_exp(dp.seed, ctr, (uint32_t)v));
            if (g > bg || (g == bg && v < bid)) { bg = g; bid = v; }
        }
    };
    if ((n_vocab & 3) == 0) {
        const float4* l4 = (const float4*)logits;
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += 1024) {
            const float4 s = l4[i];
            const int v = i << 2;
            step(v, s.x); step(v + 1, s.y); step(v + 2, s.z); step(v + 3, s.w);
        }
    } else {
        for (int v = tid; v < n_vocab; v += 1024) step(v, logits[v]);
    }
    const double Z = m5_block_sum_1024(lsum, s_sum);
    const int pick = m5_block_argmax_gumbel_1024(bg, bid, n_vocab, s_g, s_id);
    if (tid == 0) {
        const double inv_z = (isfinite(Z) && Z > 0.0) ? (1.0 / Z) : 0.0;
        draft_norm[draft_idx] = {m, inv_z};
        const int ptok = pick >= 0 ? pick : 0;
        out_tok[0] = ptok;
        if (out_prob) {
            const float lv = logits[ptok];
            out_prob[0] = (inv_z > 0.0 && isfinite(lv) && lv >= thresh)
                ? (float)(exp(((double)lv - (double)m) * inv_t) * inv_z)
                : 0.0f;
        }
    }
}

__global__ void __launch_bounds__(1024) k_m5_verify_topk_off(
    const float* __restrict__ p_logits, const float* __restrict__ q_logits,
    const M5DraftNorm* __restrict__ draft_norm, const int32_t* __restrict__ drafts,
    int n_rows, int n_vocab, int q_vocab, int n_q,
    float min_p, float temperature, uint64_t seed,
    uint64_t pos0, const int* __restrict__ nonfinite, int* __restrict__ out_tok) {
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= n_rows) return;
    if (nonfinite && *nonfinite) {
        if (tid == 0) out_tok[t] = -1;
        return;
    }
    if (!(temperature > 0.0f) || !isfinite(temperature) ||
        !isfinite(min_p) || min_p < 0.0f || min_p > 1.0f) {
        if (tid == 0) out_tok[t] = -1;
        return;
    }
    const float* p_row = p_logits + (size_t)t * n_vocab;
    __shared__ float s_max[32];
    __shared__ double s_sum[32], s_g[32];
    __shared__ int s_id[32], s_accept;

    float lmax = __int_as_float(0xff800000);
    if ((n_vocab & 3) == 0) {
        const float4* l4 = (const float4*)p_row;
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += 1024) {
            const float4 s = l4[i];
            lmax = fmaxf(lmax, fmaxf(fmaxf(s.x, s.y), fmaxf(s.z, s.w)));
        }
    } else {
        for (int v = tid; v < n_vocab; v += 1024) lmax = fmaxf(lmax, p_row[v]);
    }
    const float m_p = m5_block_max_1024(lmax, s_max);
    if (!isfinite(m_p)) {
        if (tid == 0) out_tok[t] = -1;
        return;
    }
    const float thresh_p = min_p > 0.0f ? m_p + logf(min_p) : __int_as_float(0xff800000);
    const double inv_t = 1.0 / (double)temperature;

    if (t == n_rows - 1) {
        const uint64_t ctr = pos0 + (uint64_t)t;
        double bg = -INFINITY;
        int bid = n_vocab;
        auto step_plain = [&](int v, float val) {
            if (val >= thresh_p) {
                const double lw = ((double)val - (double)m_p) * inv_t;
                const double g = lw - log(m5_gumbel_exp(seed, ctr, (uint32_t)v));
                if (g > bg || (g == bg && v < bid)) { bg = g; bid = v; }
            }
        };
        if ((n_vocab & 3) == 0) {
            const float4* l4 = (const float4*)p_row;
            const int n4 = n_vocab >> 2;
            for (int i = tid; i < n4; i += 1024) {
                const float4 s = l4[i];
                const int v = i << 2;
                step_plain(v, s.x); step_plain(v + 1, s.y); step_plain(v + 2, s.z); step_plain(v + 3, s.w);
            }
        } else {
            for (int v = tid; v < n_vocab; v += 1024) step_plain(v, p_row[v]);
        }
        const int pick = m5_block_argmax_gumbel_1024(bg, bid, n_vocab, s_g, s_id);
        if (tid == 0) out_tok[t] = pick >= 0 ? pick : 0;
        return;
    }

    double lsum = 0.0;
    if ((n_vocab & 3) == 0) {
        const float4* l4 = (const float4*)p_row;
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += 1024) {
            const float4 s = l4[i];
            if (s.x >= thresh_p) lsum += exp(((double)s.x - (double)m_p) * inv_t);
            if (s.y >= thresh_p) lsum += exp(((double)s.y - (double)m_p) * inv_t);
            if (s.z >= thresh_p) lsum += exp(((double)s.z - (double)m_p) * inv_t);
            if (s.w >= thresh_p) lsum += exp(((double)s.w - (double)m_p) * inv_t);
        }
    } else {
        for (int v = tid; v < n_vocab; v += 1024)
            if (p_row[v] >= thresh_p) lsum += exp(((double)p_row[v] - (double)m_p) * inv_t);
    }
    const double Z_p = m5_block_sum_1024(lsum, s_sum);
    if (!isfinite(Z_p) || !(Z_p > 0.0)) {
        if (tid == 0) out_tok[t] = -1;
        return;
    }
    const double inv_zp = 1.0 / Z_p;
    const int d = drafts[t];
    const bool row_has_q = (t < n_q) && (q_vocab > 0) && q_logits != nullptr && draft_norm != nullptr;
    const float* q_row = row_has_q ? (q_logits + (size_t)t * q_vocab) : nullptr;
    const M5DraftNorm qn = row_has_q ? draft_norm[t] : M5DraftNorm{0.0f, 0.0};
    const float thresh_q = min_p > 0.0f ? qn.max_logit + logf(min_p) : __int_as_float(0xff800000);
    const bool has_q = row_has_q && qn.inv_z > 0.0 && d >= 0 && d < q_vocab && isfinite(q_row[d]) && q_row[d] >= thresh_q;
    if (tid == 0) {
        double pd = 0.0;
        if (d >= 0 && d < n_vocab && p_row[d] >= thresh_p)
            pd = exp(((double)p_row[d] - (double)m_p) * inv_t) * inv_zp;
        double qd = 0.0;
        if (has_q)
            qd = exp(((double)q_row[d] - (double)qn.max_logit) * inv_t) * qn.inv_z;
        const bool point = !(qd > 0.0);
        const float u = m5_philox_uniform(seed, (pos0 + (uint64_t)t) | strata::core::kSpecCtrAccept);
        const bool acc = pd > 0.0 && (point ? (double)u < pd : (double)u * qd < pd);
        s_accept = acc ? 1 : 0;
        if (acc) out_tok[t] = d;
    }
    __syncthreads();
    if (s_accept) return;

    const bool point = !has_q;
    const uint64_t rctr = (pos0 + (uint64_t)t) | strata::core::kSpecCtrResid;
    double bg = -INFINITY;
    int bid = n_vocab;
    auto step_resid = [&](int v, float pv_logit, float qv_logit) {
        if (pv_logit >= thresh_p) {
            const double pv = exp(((double)pv_logit - (double)m_p) * inv_t) * inv_zp;
            double rv;
            if (point) {
                rv = (v == d) ? 0.0 : pv;
            } else {
                const double qv = (isfinite(qv_logit) && qv_logit >= thresh_q)
                    ? exp(((double)qv_logit - (double)qn.max_logit) * inv_t) * qn.inv_z
                    : 0.0;
                rv = pv - qv;
            }
            if (rv > 0.0) {
                const double g = log(rv) - log(m5_gumbel_exp(seed, rctr, (uint32_t)v));
                if (g > bg || (g == bg && v < bid)) { bg = g; bid = v; }
            }
        }
    };
    if ((n_vocab & 3) == 0) {
        const float4* p4 = (const float4*)p_row;
        const float4* q4 = !point ? (const float4*)q_row : nullptr;
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += 1024) {
            const float4 ps = p4[i];
            const int v = i << 2;
            if (q4 && v + 3 < q_vocab) {
                const float4 qs = q4[i];
                step_resid(v, ps.x, qs.x);
                step_resid(v + 1, ps.y, qs.y);
                step_resid(v + 2, ps.z, qs.z);
                step_resid(v + 3, ps.w, qs.w);
            } else if (q4 && v < q_vocab) {
                step_resid(v,     ps.x, v < q_vocab ? q_row[v] : -INFINITY);
                step_resid(v + 1, ps.y, v + 1 < q_vocab ? q_row[v + 1] : -INFINITY);
                step_resid(v + 2, ps.z, v + 2 < q_vocab ? q_row[v + 2] : -INFINITY);
                step_resid(v + 3, ps.w, v + 3 < q_vocab ? q_row[v + 3] : -INFINITY);
            } else {
                step_resid(v,     ps.x, -INFINITY);
                step_resid(v + 1, ps.y, -INFINITY);
                step_resid(v + 2, ps.z, -INFINITY);
                step_resid(v + 3, ps.w, -INFINITY);
            }
        }
    } else {
        for (int v = tid; v < n_vocab; v += 1024)
            step_resid(v, p_row[v], (!point && v < q_vocab) ? q_row[v] : -INFINITY);
    }
    const int pick = m5_block_argmax_gumbel_1024(bg, bid, n_vocab, s_g, s_id);
    if (tid == 0) out_tok[t] = (pick >= 0) ? pick : ((d >= 0 && d < n_vocab) ? d : 0);
}

class Mistral5Engine {
public:
    ModelConfig cfg;
    Checkpoint ck;
    MemoryPool mem;
    int peer_dev = -1;
    int dev_list[2] = {0, -1};
    int n_dev = 1;
    int prefill_chunk = 512;
    int max_ctx = 16384;
    int spec_max = 4;
    size_t reserve_mib = 640;
    size_t peer_reserve_mib = 1700;
    float clamp_scale = 16.0f;
    bool dump_layer0 = false;
    bool inject_nonfinite = false;
    int inject_batch_slot = -1;
    std::string dump_dir;
    std::string final_logits_dump;
    std::vector<float> logits_fixture;
    std::vector<float> verify_logits_fixture;
    std::string logits_fixture_path;
    int emit_delay_ms = 0;
    int dump_dsa_block = -1;
    std::set<int32_t> stop_ids;

    std::vector<BlockW> blocks;
    UploadArena arena0, arena1, arena_host;
    EpLoan ep_loan[2];
    int ep_perm_rows = 0;
    bool ep_borrowed = false;
    int ep_loan_width[2] = {};
    std::unique_ptr<LoaderBatch> batch0, batch1;
    cudaStream_t stream0 = nullptr, stream1 = nullptr;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    void* pinned_xfer = nullptr;
    size_t pinned_xfer_bytes = 0;
    int32_t* pinned_tokens = nullptr;
    size_t pinned_token_capacity = 0;
    static constexpr size_t kPinnedTokenHeadroom = 8;

    int8_t* embed_codes = nullptr;
    uint16_t* embed_scales = nullptr;
    float* final_read = nullptr;
    float* final_norm = nullptr;
    int8_t* out_codes = nullptr;
#ifdef STRATA_M5_TURBO
    MatW turbo_head;
    float *head_rot = nullptr, *head_part = nullptr;
#endif
    uint16_t* out_scales = nullptr;
    bool packed_head = false;
    bool fast_head = true;
    bool fast_w32 = true;
    bool fast_pf = true;
    bool graph_enabled = false;
    bool dense6 = false;
    bool wave_grouped = false, ep_reduce = false;
    bool wave_gdp = false, batch_head = false;
    bool dense_p8 = false;
    bool dense_native = false;
    bool gdp_wave2 = false, ep_shared_overlap = false;
    bool batch_dense = false, tiled_attn = false, fast_index = false, adaptive_mtp = false;
    bool moe_mr = false;
    bool fuse_kernels = false;
#ifdef STRATA_M5_TURBO
    bool mul1_wave = false;
    bool lt_bf16 = false;
    void mul1_expert(cudaStream_t st, const ExpertMatDev* mats, const int* ids,
                     const float* x, float* out, int routes, int ki, int nj) {
        const dim3 grid(nj,routes);
        auto launch = [&]<int Bits>() {
            if (nj >= 128)
                m5_mul1::project<Bits,1,1,ExpertMatDev,true><<<grid,32,0,st>>>(nullptr,mats,ids,x,out,ki,nj);
            else
                m5_mul1::project<Bits,1,8,ExpertMatDev,true><<<grid,256,0,st>>>(nullptr,mats,ids,x,out,ki,nj);
        };
        if (cfg.turbo412) launch.template operator()<4>();
        else launch.template operator()<3>();
    }

    template<int Bits, int Parts>
    void mul1_dense(cudaStream_t st, const MatW& m, const float* x, float* out, int rows, int tiles) {
        auto launch = [&]<int R>() {
            m5_mul1::project<Bits,R,Parts,ExpertMatDev><<<tiles,Parts*32,0,st>>>(
                m.tr,nullptr,nullptr,x,out,m.ki,m.nj);
            x += R*m.ki*16;
            out += R*m.nj*16;
        };
        while (rows >= 3) { launch.template operator()<3>(); rows -= 3; }
        if (rows == 2) launch.template operator()<2>();
        if (rows == 1) launch.template operator()<1>();
    }
#endif
    M5GdpSnapPtrs* gdp_snap_table_[2] = {nullptr, nullptr};
    int gdp_snap_count_[2] = {0, 0};
    bool expert_parallel = false;
    bool mirror_k = false;
    float *peer_k_input = nullptr, *main_k_result = nullptr;
    int ep_cut = 0;
    M5EpBell *ep_main = nullptr, *ep_peer = nullptr, *ep_host = nullptr;
    bool ep_replay = false;
    int ep_cut_lo = 0, ep_cut_hi = 0;
    struct M5Checkpoint {
        std::vector<int32_t> ids;
        std::vector<std::pair<int32_t, uint64_t>> imgs;
        std::vector<float> gdp_data;
        std::vector<float> mtp_last_h;
        bool mtp_valid = false;
        bool pinned = false;
        uint64_t used = 0;
    };
    struct M5KvLayerImg {

        struct Part {
            size_t rows;
            std::shared_ptr<strata::core::ConversationBuffer> data;
        };
        std::vector<Part> parts;
    };
    struct M5ParkedConv {
        bool pinned() const {
            return std::any_of(checks.begin(),checks.end(),[](const auto& c){ return c.pinned; });
        }
        bool holds(const M5Checkpoint& c) const {
            return holds_checkpoint(*this, c);
        }
        bool supersedes(const M5ParkedConv& old) const {
            return supersedes_snapshot(*this, old);
        }
        uint64_t generation = 0;
        std::vector<int32_t> ids;
        std::vector<std::pair<int32_t, uint64_t>> imgs;
        std::vector<M5Checkpoint> checks;
        std::vector<M5KvLayerImg> dsa_kv;
        M5KvLayerImg mtp_kv;
        bool mtp_valid = false;
        size_t bytes = 0;
        uint64_t used = 0;
    };
    struct M5SlotState {
        M5HotPage* hot = nullptr;
        uint64_t kv_generation = 0;
        size_t unchanged = 0;
        struct GdpBuf {
            int dev = 0;
            float *ssm = nullptr, *cq = nullptr, *ck = nullptr, *cv = nullptr;
        };
        struct DsaBuf {
            int dev = 0;
            M5Q8Group *q8_k = nullptr, *q8_v = nullptr, *q8_idx = nullptr;
            M5Q8Group *gtt_k = nullptr, *gtt_v = nullptr;
            uint8_t *gtt_k_host = nullptr, *gtt_v_host = nullptr;
            float *kcache = nullptr, *vcache = nullptr, *idx_kcache = nullptr;
        };
        std::vector<GdpBuf> gdp;
        std::vector<DsaBuf> dsa;
        M5Q8Group *mtp_q8_k = nullptr, *mtp_q8_v = nullptr, *mtp_q8_idx = nullptr;
        M5Q8Group *mtp_gtt_k = nullptr, *mtp_gtt_v = nullptr;
        uint8_t *mtp_gtt_k_host = nullptr, *mtp_gtt_v_host = nullptr;
        float *mtp_kcache = nullptr, *mtp_vcache = nullptr, *mtp_idx_kcache = nullptr;
        float *mtp_last_h = nullptr;
        M5GdpSnapPtrs* snap_table[2] = {nullptr, nullptr};
        M5GttBuffer gtt_target, gtt_mtp;
        std::vector<int32_t> held_ids;
        std::vector<std::pair<int32_t, uint64_t>> held_imgs;
        bool held_mtp_valid = false;
        std::vector<M5Checkpoint> checks;
    };
    std::vector<M5SlotState> slots_;
    int active_slot_ = 0;
    int prompt_cache_cap = 12;
    int prompt_cache_every = 4096;
    int64_t conv_cache_mib = -1;
    int conv_cache_slots = 16;
    int conv_cache_min_tokens = 512;
    bool cache_trace = false;
    uint64_t ckpt_clock_ = 0;
    std::vector<M5ParkedConv> conv_cache_;
    size_t conv_cache_bytes_ = 0;
    M5BatchGdpPtrs* d_batch_gdp_table_ = nullptr;
    M5BatchDsaPtrs* d_batch_dsa_table_ = nullptr;
    M5BatchMeta* d_batch_meta_ = nullptr;
    M5BatchMeta* pinned_batch_meta_ = nullptr;

    bool vision_enabled = false;
    int parallel_slots = 1;
    int kv_resident = 0;
    int kv_resident_flag = -1;
    size_t gtt_kv_bytes_ = 0;
    bool batch_mtp = true;
    bool prefill_borrow_enabled = true;
    bool expert_cache_explicit_off = false;
    enum class GraphPart { Target, Head, Draft, DraftSampledTopkOff, DraftSampledTopk, BatchTarget, BatchHead };
    using GraphKey = std::tuple<GraphPart, int, bool>;
    std::map<GraphKey, strata::core::CapturedGraph> graphs[2];
    cudaEvent_t result_ready = nullptr;
    int32_t* pinned_q8_status = nullptr;
    uint64_t graph_launches = 0;

    template<class Body>
    void submit_graph(int dev, GraphPart part, int rows, bool variant, Body&& body, bool prepare = false) {
        auto& table = graphs[dev == dev_list[0] ? 0 : 1];
        auto& graph = table[{part, rows, variant}];
        const auto st = stream_of_dev(dev);
        std::string err;
        if (!graph.valid()) {
            if (!graph.begin(st, err)) throw std::runtime_error("mistral5: " + err);
            try {
                body();
                CK(cudaGetLastError());
            } catch (...) {
                cudaGraph_t abandoned = nullptr;
                (void)cudaStreamEndCapture(st, &abandoned);
                if (abandoned) (void)cudaGraphDestroy(abandoned);
                throw;
            }
            if (!graph.end(st, err)) throw std::runtime_error("mistral5: " + err);
            const char* pname = part == GraphPart::Target ? "target"
                              : part == GraphPart::Head ? "head"
                              : part == GraphPart::Draft ? "draft"
                              : part == GraphPart::DraftSampledTopkOff ? "draft_topk_off"
                              : part == GraphPart::BatchTarget ? "batch_target"
                              : part == GraphPart::BatchHead ? "batch_head"
                              : "draft_topk";
            std::fprintf(stderr, "M5GRAPH capture dev=%d part=%s rows=%d variant=%d nodes=%zu\n",
                         dev, pname, rows, (int)variant, graph.nodes());
        }
        if (prepare) return;

        if (!graph.launch(st, err)) throw std::runtime_error("mistral5: " + err);
        ++graph_launches;
    }

    void await_result(cudaStream_t st) {
        if (!graph_enabled || !account_routes) {
            CK(cudaStreamSynchronize(st));
            return;
        }

        CK(cudaEventRecord(result_ready, st));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        for (;;) {
            const auto status = cudaEventQuery(result_ready);
            if (status == cudaSuccess) return;
            if (status != cudaErrorNotReady) CK(status);
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("mistral5: HIP graph result timed out after 60s");
            std::this_thread::sleep_for(std::chrono::microseconds(25));
        }
    }
    bool kv_q8 = false;
    bool use_mtp = false;
    int mtp_max_drafts = 3;
    int mtp_draft_vocab = 0;
    int mtp_verify_pos0 = 0;
    bool last_verify_used_mtp = false;
    int suffix_min_match = 10;
    bool use_draft_policy = true;
    bool mtp_gate = false;
    float mtp_gate_bar = 0.35f;
    MtpW mtp;
    bool wmma_dev0_ok = false;
    bool wmma_dev1_ok = false;
    bool gdp_reg = false;
    bool gdp_wy = false, ep_adapt = true;
    bool compact_dsa = true, index_append = true, conv_reuse = true;
    bool adaptive_chunks = true, multi_prefill = false, hot_kv = true;
    int decode_deadline_ms = 200;
    int ep_adapt_next = -1;
    int ep_adapt_budget = 0;
    bool pf_q16 = false;

    bool row_invariant = true;
    size_t pf_q16_weight_bytes = 0;
    int pf_q16_max_k = 0;

    Workspace ws0, ws2;
    std::unique_ptr<strata::prefill::Gemm> pf0, pf2;
    int gdp_total = 0, dsa_total = 0;
    bool peer_ok = false;
    int peer_p2p_mode = 1;
    int ws_head_dev_ = 0;
    bool account_routes = false;
    uint64_t routes_main = 0, routes_peer = 0, routes_host = 0, routes_total = 0;

    bool expert_cache_requested = false;
    bool expert_cache_active = false;
    bool expert_cache_trace = false;
    bool pf_overlap = false;
    cudaStream_t pf_dma = nullptr;
    cudaEvent_t pf_ready[2]{}, pf_free[2]{};
    Exl3MatDev* pf_tables = nullptr;
    std::vector<int> pf_layers;
    int pf_index = -1;
    int pf_width = 0;
    int expert_cache_slots_override_ = 0;
    int expert_cache_max_blocks_ = 0;
    M5ExpertCopyMode expert_cache_copy_mode_ = M5ExpertCopyMode::Gpu;
    int expert_cache_dev_ = 0;
    int expert_cache_num_blocks_ = 0;
    int expert_cache_num_slots_ = 0;
    int expert_active_slots_ = 0;
    int borrowed_slots_ = 0;
    std::vector<std::pair<int, int>> borrowed_saved_;
    bool expert_cache_hot_nonmoe_ = false;
    UploadArena* expert_source_arena_ = nullptr;
    M5ExpertCacheLayout expert_cache_layout_;
    std::vector<M5ExpertCacheBlockInfo> expert_blocks_;
    std::vector<M5ExpertCacheSlot> expert_slots_;

    std::vector<int32_t> expert_slot_of_key_;

    std::vector<int32_t> expert_lru_prev_, expert_lru_next_;
    int32_t expert_lru_head_ = -1, expert_lru_tail_ = -1;

    Exl3MatDev* expert_cache_desc_w1_ = nullptr;
    Exl3MatDev* expert_cache_desc_w2_ = nullptr;
    int32_t* expert_cache_route_ids_ = nullptr;
    void* expert_pinned_router_ = nullptr;
    std::string cpu_mode = "auto";
    int cpu_threads = 0, cpu_limit = 0, cpu_divisor = 3;
    std::unique_ptr<m5cpu::Pool> cold_pool;
    float* cold_io = nullptr;
    std::vector<m5cpu::Job> cold_jobs;
    std::vector<int> cold_routes;
    uint64_t cold_count = 0, routes_cache_cpu_ = 0;
    void* expert_pinned_bounce_ = nullptr;
    Exl3MatDev* expert_pinned_desc_w1_ = nullptr;
    Exl3MatDev* expert_pinned_desc_w2_ = nullptr;
    int32_t* expert_pinned_route_ids_ = nullptr;

    std::vector<int> expert_tmp_unique_;
    std::vector<int> expert_tmp_slot_of_u_;
    std::vector<uint8_t> expert_tmp_hit_of_u_;
    std::vector<int> expert_tmp_pinned_;
    std::vector<uint64_t> expert_tmp_stamp_;
    uint64_t expert_stamp_cur_ = 0;
    uint64_t routes_cache_hit_ = 0, routes_cache_staged_ = 0, routes_cache_direct_ = 0;
    uint64_t cache_distinct_experts_ = 0, cache_staged_experts_ = 0, cache_bytes_staged_ = 0;
    uint64_t cache_fallbacks_ = 0;
    int expert_cache_block_ = -1;

    std::vector<std::vector<int32_t>> forced_router_windows_;
    int route_override_block_ = -1;
    void* forced_pinned_router_ = nullptr;

    bool profile_blocks = false;
    std::vector<cudaEvent_t> prof_begin, prof_end;
    cudaEvent_t prof_head_begin = nullptr, prof_head_end = nullptr;

    explicit Mistral5Engine(const std::string& dir) : cfg(parse_model_config(dir)), ck(dir, cfg) {
        clamp_scale = cfg.clamp_scale;
        CK(cudaFree(nullptr));
        int count = 0;
        CK(cudaGetDeviceCount(&count));
        (void)count;
    }
    ~Mistral5Engine() {

        for (auto& loan : ep_loan) {
            if (!loan.dma) continue;
            (void)cudaSetDevice(loan.dev);
            (void)cudaStreamSynchronize(stream_of_dev(loan.dev));
            loan.release();
        }
        if (pf_dma) {
            (void)cudaSetDevice(0);
            (void)cudaStreamSynchronize(pf_dma);
            (void)cudaStreamSynchronize(stream0);
            for (int i : {0,1}) {
                if (pf_ready[i]) (void)cudaEventDestroy(pf_ready[i]);
                if (pf_free[i]) (void)cudaEventDestroy(pf_free[i]);
            }
            if (pf_tables) (void)cudaFreeHost(pf_tables);
            (void)cudaStreamDestroy(pf_dma);
        }
        cold_pool.reset();
        if (cold_io) {
            std::fprintf(stderr,"M5CPU routes=%llu\n",(unsigned long long)cold_count);
            (void)cudaFreeHost(cold_io);
        }
        if (graph_enabled) {
            std::fprintf(stderr, "M5GRAPH captures=%zu launches=%llu\n", graphs[0].size() + graphs[1].size(),
                         (unsigned long long)graph_launches);
            for (int i = 0; i < n_dev; ++i) {
                (void)cudaSetDevice(dev_list[i]);
                graphs[i].clear();
            }
            if (result_ready) {
                (void)cudaSetDevice(ws_head_dev_);
                (void)cudaEventDestroy(result_ready);
            }
        }
        for (size_t s = 0; s < slots_.size(); ++s) {
            if (slots_[s].hot) {
                (void)cudaSetDevice(dev_list[0]);
                (void)cudaFree(slots_[s].hot);
            }
            slots_[s].gtt_target.release();
            slots_[s].gtt_mtp.release();
            for (int i = 0; i < n_dev; ++i) {
                if (slots_[s].snap_table[i]) {
                    (void)cudaSetDevice(dev_list[i]);
                    (void)cudaFree(slots_[s].snap_table[i]);
                }
            }
            if (s > 0) {
                for (const auto& gb : slots_[s].gdp) {
                    (void)cudaSetDevice(gb.dev);
                    if (gb.ssm) (void)cudaFree(gb.ssm);
                    if (gb.cq) (void)cudaFree(gb.cq);
                    if (gb.ck) (void)cudaFree(gb.ck);
                    if (gb.cv) (void)cudaFree(gb.cv);
                }
                for (const auto& db : slots_[s].dsa) {
                    (void)cudaSetDevice(db.dev);
                    if (db.q8_k) (void)cudaFree(db.q8_k);
                    if (db.q8_v) (void)cudaFree(db.q8_v);
                    if (db.q8_idx) (void)cudaFree(db.q8_idx);
                    if (db.kcache) (void)cudaFree(db.kcache);
                    if (db.vcache) (void)cudaFree(db.vcache);
                    if (db.idx_kcache) (void)cudaFree(db.idx_kcache);
                }
                if (mtp.loaded) {
                    (void)cudaSetDevice(mtp.dev);
                    if (slots_[s].mtp_q8_k) (void)cudaFree(slots_[s].mtp_q8_k);
                    if (slots_[s].mtp_q8_v) (void)cudaFree(slots_[s].mtp_q8_v);
                    if (slots_[s].mtp_q8_idx) (void)cudaFree(slots_[s].mtp_q8_idx);
                    if (slots_[s].mtp_kcache) (void)cudaFree(slots_[s].mtp_kcache);
                    if (slots_[s].mtp_vcache) (void)cudaFree(slots_[s].mtp_vcache);
                    if (slots_[s].mtp_idx_kcache) (void)cudaFree(slots_[s].mtp_idx_kcache);
                    if (slots_[s].mtp_last_h) (void)cudaFree(slots_[s].mtp_last_h);
                }
            }
        }
        if (slots_.empty()) {
            for (int i = 0; i < n_dev; ++i) {
                if (gdp_snap_table_[i]) {
                    (void)cudaSetDevice(dev_list[i]);
                    (void)cudaFree(gdp_snap_table_[i]);
                }
            }
        }
        if (pinned_q8_status) (void)cudaFreeHost(pinned_q8_status);
        if (d_batch_gdp_table_) { (void)cudaSetDevice(dev_list[0]); (void)cudaFree(d_batch_gdp_table_); }
        if (d_batch_dsa_table_) { (void)cudaSetDevice(dev_list[0]); (void)cudaFree(d_batch_dsa_table_); }
        if (d_batch_meta_) { (void)cudaSetDevice(dev_list[0]); (void)cudaFree(d_batch_meta_); }
        if (pinned_batch_meta_) (void)cudaFreeHost(pinned_batch_meta_);
        if (ep_host) (void)cudaFreeHost(ep_host);
        for (int i = 0; i < n_dev && expert_parallel; ++i) {
            (void)cudaSetDevice(dev_list[i]);
            if (i && ep_peer) (void)cudaFree(ep_peer);
            if (!i && ep_main) (void)cudaFree(ep_main);
            if (i && peer_k_input) (void)cudaFree(peer_k_input);
            if (!i && main_k_result) (void)cudaFree(main_k_result);
        }
        for (auto* w : {&ws0, &ws2}) {
            if (w->pinned_logprob_rows) (void)cudaFreeHost(w->pinned_logprob_rows);
            if (w->pinned_logits) (void)cudaFreeHost(w->pinned_logits);
            if (w->pinned_picked) (void)cudaFreeHost(w->pinned_picked);
            if (w->pinned_sampler_params) (void)cudaFreeHost(w->pinned_sampler_params);
            if (w->pinned_img_embd) (void)cudaFreeHost(w->pinned_img_embd);
            if (w->pinned_img_row_idx) (void)cudaFreeHost(w->pinned_img_row_idx);
        }
        if (mtp.pinned_ids) (void)cudaFreeHost(mtp.pinned_ids);
        if (mtp.pinned_embed) (void)cudaFreeHost(mtp.pinned_embed);
        if (mtp.pinned_spec_params) (void)cudaFreeHost(mtp.pinned_spec_params);
        if (mtp.pinned_probs) (void)cudaFreeHost(mtp.pinned_probs);
        if (pf2) { (void)cudaSetDevice(dev_list[1]); pf2.reset(); }
        if (pf0) { (void)cudaSetDevice(dev_list[0]); pf0.reset(); }
        for (size_t i = 0; i < prof_begin.size(); ++i) {
            (void)cudaSetDevice(blocks[i].dev);
            if (prof_begin[i]) (void)cudaEventDestroy(prof_begin[i]);
            if (prof_end[i]) (void)cudaEventDestroy(prof_end[i]);
        }
        if (prof_head_begin || prof_head_end) (void)cudaSetDevice(ws_head_dev_);
        if (prof_head_begin) (void)cudaEventDestroy(prof_head_begin);
        if (prof_head_end) (void)cudaEventDestroy(prof_head_end);
        if (pinned_xfer) { (void)cudaSetDevice(0); (void)cudaFreeHost(pinned_xfer); }
        if (pinned_tokens) (void)cudaFreeHost(pinned_tokens);
        if (expert_pinned_router_) { (void)cudaSetDevice(0); (void)cudaFreeHost(expert_pinned_router_); }
        if (expert_pinned_bounce_) { (void)cudaSetDevice(0); (void)cudaFreeHost(expert_pinned_bounce_); }
        if (expert_pinned_desc_w1_) { (void)cudaSetDevice(0); (void)cudaFreeHost(expert_pinned_desc_w1_); }
        if (expert_pinned_desc_w2_) { (void)cudaSetDevice(0); (void)cudaFreeHost(expert_pinned_desc_w2_); }
        if (expert_pinned_route_ids_) { (void)cudaSetDevice(0); (void)cudaFreeHost(expert_pinned_route_ids_); }
        if (forced_pinned_router_) { (void)cudaSetDevice(0); (void)cudaFreeHost(forced_pinned_router_); }
        if (stream0) (void)cudaStreamDestroy(stream0);
        if (stream1) (void)cudaStreamDestroy(stream1);
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) {
                (void)cudaSetDevice(dev_list[i]);
                (void)cudaEventDestroy(ev[i]);
            }
        }
        (void)cudaSetDevice(dev_list[0]);
        (void)cudaDeviceSynchronize();
        (void)hipDeviceReset();
        if (n_dev == 2) {
            (void)cudaSetDevice(dev_list[1]);
            (void)cudaDeviceSynchronize();
            (void)hipDeviceReset();
        }
    }
    int exec_dev_of_block(int) const { return dev_list[0]; }
    Workspace& ws_of_dev(int d) { return d == dev_list[0] ? ws0 : ws2; }
    cudaStream_t stream_of_dev(int d) { return d == dev_list[0] ? stream0 : stream1; }

    void dump_f32(const char* name, const float* dptr, size_t elems, int dev) {
        if (!dump_layer0 || !dptr) return;
        std::vector<float> h(elems);
        CK(cudaSetDevice(dev));
        CK(cudaMemcpyAsync(h.data(), dptr, elems * sizeof(float), cudaMemcpyDeviceToHost, stream_of_dev(dev)));
        CK(cudaStreamSynchronize(stream_of_dev(dev)));
        std::string path = dump_dir + "/" + name;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (f) { std::fwrite(h.data(), sizeof(float), elems, f); std::fclose(f); }
    }
    void dump_i32(const char* name, const int32_t* dptr, size_t elems, int dev) {
        if (!dump_layer0 || !dptr) return;
        std::vector<int32_t> h(elems);
        CK(cudaSetDevice(dev));
        CK(cudaMemcpyAsync(h.data(), dptr, elems * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_of_dev(dev)));
        CK(cudaStreamSynchronize(stream_of_dev(dev)));
        std::string path = dump_dir + "/" + name;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (f) { std::fwrite(h.data(), sizeof(int32_t), elems, f); std::fclose(f); }
    }

    static bool native_bf16_projection(const strata::StTensor& t) {
        if (t.dtype != "BF16") return false;
        static const char* const suffixes[] = {
            "attention.w_decay.weight", "attention.w_beta.weight",
            "attention.indexer.wq_b.weight", "attention.indexer.wk.weight",
            "attention.indexer.weights_proj.weight", "gate.weight",
            "routed_expert_down_proj.weight", "routed_expert_up_proj.weight",
        };
        for (const char* suffix : suffixes) {
            const size_t n = std::strlen(suffix);
            if (t.name.size() >= n && t.name.compare(t.name.size() - n, n, suffix) == 0) return true;
        }
        return false;
    }

    size_t upload_bytes_for_tensor(const strata::StTensor& t) const {
#ifdef STRATA_M5_TURBO
        if (t.name.find("routed_expert_down_proj.trellis") != std::string::npos ||
            t.name.find("routed_expert_up_proj.trellis") != std::string::npos) return 3072*768*2;
        if (t.name == "embed_tokens.signs") return t.nbytes();
#endif
        if (t.name.size() >= 5 && t.name.substr(t.name.size() - 5) == ".mul1") return 0;
        if (t.name.size() >= 4 && t.name.substr(t.name.size() - 4) == ".suh") return t.nbytes();
        if (t.name.size() >= 4 && t.name.substr(t.name.size() - 4) == ".svh") return t.nbytes();
        if (t.name.find(".int8_w32") != std::string::npos) return t.nbytes();
        if (native_bf16_projection(t)) return t.nbytes();
        if (t.dtype == "BF16" || t.dtype == "F16") return t.nbytes() * 2;
        return t.nbytes();
    }

    void compute_pf_q16_sizes() {
        pf_q16_weight_bytes = 0;
        pf_q16_max_k = 0;
        if (!pf_q16) return;
        for (const auto& kv : ck.weight_map()) {
            const std::string& name = kv.first;
            if (name.size() < 8 || name.compare(name.size() - 8, 8, ".trellis") != 0 ||
                name.find(".experts.") != std::string::npos) continue;
            const auto* t = ck.meta(name);
            if (!t || t->shape.size() != 3 || t->dtype != "I16") continue;
            const int words = (int)t->shape[2];
            if (words != 48 && words != 56 && words != 96) continue;
            const int64_t Kpad = (int64_t)t->shape[0] * 16;
            const int64_t Npad = (int64_t)t->shape[1] * 16;

            if (Kpad <= 0 || Npad <= 0 || Kpad > 12288 || Npad > 12288 ||
                (Kpad & 127) != 0 || (Npad & 127) != 0) continue;
            pf_q16_weight_bytes = std::max(pf_q16_weight_bytes,
                                           (size_t)(Kpad * Npad * (int64_t)sizeof(uint16_t)));
            pf_q16_max_k = std::max(pf_q16_max_k, (int)Kpad);
        }
    }

    size_t expert_hot_bytes(int bi) const {
        const std::string prefix = "layers." + std::to_string(cfg.blocks[bi].sublayer) + ".";
        size_t bytes = 0;
        for (const auto& kv : ck.weight_map()) {
            const std::string& name = kv.first;
            if (name.rfind(prefix, 0) != 0 || name.find(".experts.") != std::string::npos) continue;
            const auto* t = ck.meta(name);
            if (t) bytes += upload_bytes_for_tensor(*t);
        }
        return bytes;
    }

    M5ExpertCacheLayout make_expert_cache_layout(int bi) const {
        M5ExpertCacheLayout layout;
        const std::string prefix = "layers." + std::to_string(cfg.blocks[bi].sublayer) + ".experts.";
        static const char* const projections[2] = {"w1", "w2"};
        static const char* const planes[3] = {".trellis", ".suh", ".svh"};
        for (int e = 0; e < cfg.num_experts; ++e) {
            for (int p = 0; p < 2; ++p) {
                for (int plane = 0; plane < 3; ++plane) {
                    const int index = p * 3 + plane;
                    const std::string name = prefix + std::to_string(e) + "." + projections[p] + planes[plane];
                    const size_t bytes = ck.req(name).nbytes();
                    layout.bytes[index] = std::max(layout.bytes[index], bytes);
                }
            }
        }
        size_t cursor = 0;
        for (int i = 0; i < 6; ++i) {
            if (!layout.bytes[i]) throw std::runtime_error("mistral5: empty expert cache plane");
            layout.offset[i] = strata::kernels::Exl3ArenaLayout::align(cursor);
            cursor = strata::kernels::Exl3ArenaLayout::add(layout.offset[i], layout.bytes[i]);
        }
        layout.total = strata::kernels::Exl3ArenaLayout::align(cursor);
        return layout;
    }

    size_t mtp_reserve_bytes() const {
        if (!use_mtp) return 0;
        if (!cfg.native_mtp_layout)
            throw std::runtime_error("mistral5: native MTP requires the Nano shared depth-3 shortcut MoE layout");

        const std::string p = "mtp_layers.0.";
        auto shape = [&](const std::string& name, std::initializer_list<int> dims) {
            const auto& t = ck.req(name);
            std::vector<int> expected(dims);
#ifdef STRATA_M5_TURBO
            if (expected.size() == 3)
                expected[2] = (name.find(".attention.") != std::string::npos ? 112 :
                              name.find(".experts.") != std::string::npos ? 48 : 80) + (cfg.turbo412 ? 16 : 0);
#endif
            if (t.shape.size() != expected.size() || !std::equal(expected.begin(), expected.end(), t.shape.begin()))
                throw std::runtime_error("mistral5: invalid MTP shape for " + name);
        };
        shape("mtp_linear.trellis", {384, 192, 96});
        for (auto name : {"mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight"})
            shape(name, {3072});
        for (auto name : {"attention_norm.weight", "ffn_norm.weight", "shortcut_moe_pre_norm.weight",
                          "attention.indexer.q_input_norm.weight", "attention.indexer.q_input_norm.bias"})
            shape(p + name, {3072});
        shape(p + "attention.wq.trellis", {192, 256, 96});
        shape(p + "attention.wk.trellis", {192, 16, 96});
        shape(p + "attention.wv.trellis", {192, 16, 96});
        shape(p + "attention.wo.trellis", {256, 192, 96});
        shape(p + "attention.indexer.k_norm.weight", {128});
        shape(p + "attention.indexer.k_norm.bias", {128});
        shape(p + "attention.indexer.wq_b.weight", {512, 3072});
        shape(p + "attention.indexer.wk.weight", {128, 3072});
        shape(p + "attention.indexer.weights_proj.weight", {4, 3072});
        shape(p + "gate.weight", {512, 3072});
        shape(p + "router_biases", {512});
        shape(p + "routed_expert_norm.weight", {768});
#ifndef STRATA_M5_TURBO
        shape(p + "routed_expert_down_proj.weight", {768, 3072});
        shape(p + "routed_expert_up_proj.weight", {3072, 768});
#endif
        shape(p + "shared_experts.w1.trellis", {192, 256, 96});
        shape(p + "shared_experts.w2.trellis", {256, 192, 96});
        for (int e = 0; e < cfg.num_experts; ++e) {
            const auto base = p + "experts." + std::to_string(e);
            shape(base + ".w1.trellis", {48, 256, 48});
            shape(base + ".w2.trellis", {256, 48, 56});
        }
        size_t b = 0;
        for (const auto& entry : ck.weight_map())
            if (entry.first.rfind("mtp_", 0) == 0)
                b += upload_bytes_for_tensor(ck.req(entry.first));
        b += (size_t)cfg.num_experts * 2 * sizeof(Exl3MatDev) + 4096;
        return b;
    }

    void load_mtp() {
        const int sd = store_dev_of_head();
        UploadArena& ar = arena_of_store(sd);
        mtp.dev = sd;
        mtp.mtp_linear = load_exl3("mtp_linear", ar);
        upload_f32_from("mtp_norm_e.weight", ar, mtp.norm_e);
        upload_f32_from("mtp_norm_h.weight", ar, mtp.norm_h);
        upload_f32_from("mtp_norm.weight", ar, mtp.norm);
        const std::string pfx = "mtp_layers.0.";
        upload_f32_from(pfx + "attention_norm.weight", ar, mtp.attn_norm);
        upload_f32_from(pfx + "ffn_norm.weight", ar, mtp.ffn_norm);
        upload_f32_from(pfx + "shortcut_moe_pre_norm.weight", ar, mtp.shortcut_norm);
        DsaW& d = mtp.dsa;
        d.dsa_idx = 0;
        d.wq = load_exl3(pfx + "attention.wq", ar);
        d.wk = load_exl3(pfx + "attention.wk", ar);
        d.wv = load_exl3(pfx + "attention.wv", ar);
        d.wo = load_exl3(pfx + "attention.wo", ar);
        upload_f32_from(pfx + "attention.indexer.q_input_norm.weight", ar, d.idx_qnorm_w);
        upload_f32_from(pfx + "attention.indexer.q_input_norm.bias", ar, d.idx_qnorm_b);
        upload_bf16_from(pfx + "attention.indexer.wq_b.weight", ar, d.idx_wq_b);
        upload_bf16_from(pfx + "attention.indexer.wk.weight", ar, d.idx_wk);
        upload_f32_from(pfx + "attention.indexer.k_norm.weight", ar, d.idx_knorm_w);
        upload_f32_from(pfx + "attention.indexer.k_norm.bias", ar, d.idx_knorm_b);
        upload_bf16_from(pfx + "attention.indexer.weights_proj.weight", ar, d.idx_weigh);
        MoeW& m = mtp.moe;
        upload_bf16_from(pfx + "gate.weight", ar, m.gate);
        upload_f32_from(pfx + "router_biases", ar, m.router_bias);
        upload_bf16_from(pfx + "routed_expert_down_proj.weight", ar, m.down_proj);
        upload_f32_from(pfx + "routed_expert_norm.weight", ar, m.latent_norm);
        upload_bf16_from(pfx + "routed_expert_up_proj.weight", ar, m.up_proj);
        m.shared_w1 = load_exl3(pfx + "shared_experts.w1", ar);
        m.shared_w2 = load_exl3(pfx + "shared_experts.w2", ar);
        std::vector<Exl3MatDev> h1(cfg.num_experts), h2(cfg.num_experts);
        for (int e = 0; e < cfg.num_experts; ++e) {
            const std::string eb = pfx + "experts." + std::to_string(e) + ".";
            MatW w1 = load_exl3(eb + "w1", ar);
            MatW w2 = load_exl3(eb + "w2", ar);
            if (e == 0) {
                m.nj1 = w1.nj; m.ki1 = w1.ki; m.words1 = w1.words;
                m.nj2 = w2.nj; m.ki2 = w2.ki; m.words2 = w2.words;
            }
            h1[e] = w1.dev();
            h2[e] = w2.dev();
        }
        void* p = nullptr;
        m.experts_w1 = (Exl3MatDev*)ar.alloc(h1.size() * sizeof(Exl3MatDev), &p);
        if (ar.mapped) std::memcpy(p, h1.data(), h1.size() * sizeof(Exl3MatDev));
        else batch_of_store(ar.dev)->push_bytes(m.experts_w1, h1.data(), h1.size() * sizeof(Exl3MatDev));
        m.experts_w2 = (Exl3MatDev*)ar.alloc(h2.size() * sizeof(Exl3MatDev), &p);
        if (ar.mapped) std::memcpy(p, h2.data(), h2.size() * sizeof(Exl3MatDev));
        else batch_of_store(ar.dev)->push_bytes(m.experts_w2, h2.data(), h2.size() * sizeof(Exl3MatDev));
        CK(cudaSetDevice(mtp.dev));
        const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx) ? kv_resident : 0;
        const size_t kv_rows = kv_ring > 0 ? (size_t)kv_ring : (size_t)max_ctx;
        const size_t kv_n = kv_rows * cfg.kv_heads * cfg.head_dim;
        const size_t idx_n = (size_t)max_ctx * cfg.idx_dim;
        if (kv_q8) {
            CK(cudaMalloc(&mtp.q8_k, kv_n / 64 * sizeof(M5Q8Group)));
            CK(cudaMalloc(&mtp.q8_v, kv_n / 64 * sizeof(M5Q8Group)));
            CK(cudaMalloc(&mtp.q8_idx, idx_n / 64 * sizeof(M5Q8Group)));
        } else {
            CK(cudaMalloc(&d.kcache, kv_n * sizeof(float)));
            CK(cudaMalloc(&d.vcache, kv_n * sizeof(float)));
            CK(cudaMalloc(&d.idx_kcache, idx_n * sizeof(float)));
        }
        const size_t T = (size_t)std::max(8, prefill_chunk);
        const size_t D = (size_t)cfg.dim;
        CK(cudaMalloc(&mtp.tok_buf, T * sizeof(int32_t)));
        CK(cudaHostAlloc((void**)&mtp.pinned_ids, 7 * sizeof(int32_t), cudaHostAllocPortable));
        CK(cudaMalloc(&mtp.e_buf, T * D * sizeof(float)));
        CK(cudaMalloc(&mtp.eh_cat, T * 2 * D * sizeof(float)));
        CK(cudaMalloc(&mtp.res_buf, T * D * sizeof(float)));
        CK(cudaMalloc(&mtp.h_next_buf, T * D * sizeof(float)));
        CK(cudaMalloc(&mtp.last_target_h, D * sizeof(float)));
        CK(cudaMalloc(&mtp.verify_h_buf, 8 * D * sizeof(float)));
        const int draft_vocab = mtp_draft_vocab > 0 ? mtp_draft_vocab : cfg.n_vocab;
        const int draft_slots = std::max(mtp_max_drafts, parallel_slots);
        CK(cudaMalloc(&mtp.draft_logits, (size_t)draft_slots * draft_vocab * sizeof(float)));
        CK(cudaMalloc(&mtp.draft_norm, (size_t)draft_slots * sizeof(M5DraftNorm)));
        CK(cudaMalloc(&mtp.q_buf, (size_t)draft_slots * strata::core::kSpecQStride * sizeof(int32_t)));
        CK(cudaMalloc(&mtp.spec_sampler_params, sizeof(strata::kernels::SamplerParams)));
        CK(cudaHostAlloc((void**)&mtp.pinned_spec_params, sizeof(strata::kernels::SamplerParams), cudaHostAllocPortable));
        CK(cudaMalloc(&mtp.spec_ring, 8 * sizeof(int32_t)));
        CK(cudaMalloc(&mtp.draft_prob_tmp, sizeof(float)));
        CK(cudaHostAlloc((void**)&mtp.pinned_probs, 8 * sizeof(float), cudaHostAllocPortable));
        if (n_dev == 2 && !peer_ok)
            CK(cudaHostAlloc((void**)&mtp.pinned_embed, T * D * sizeof(float), cudaHostAllocPortable));
        mtp.loaded = true;
        const double cache_mib = kv_q8
            ? ((double)kv_rows * 8 * sizeof(M5Q8Group) + (double)max_ctx * 2 * sizeof(M5Q8Group)) / (double)(1 << 20)
            : (double)max_ctx * (2 * cfg.head_dim + cfg.idx_dim) * sizeof(float) / (double)(1 << 20);
        std::fprintf(stderr, "mistral5: loaded native MTP depth=%d on dev=%d (1.29 GiB, kv+idx=%s %.1f MiB @ %d ctx%s, draft_vocab=%d)\n",
                     mtp_max_drafts, mtp.dev, kv_q8 ? "Hadamard Q8" : "FP32", cache_mib, max_ctx,
                     kv_ring > 0 ? ", GTT streamed" : "", draft_vocab);
    }

    void mtp_lookup_embeds(const int32_t* host_toks, int rows, cudaStream_t hst) {
        const int D = cfg.dim;
        if (n_dev == 1) {
            CK(cudaMemcpyAsync(mtp.tok_buf, host_toks, (size_t)rows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, hst));
            k_embed_i8w32<<<dim3((D + 255) / 256, rows), 256, 0, hst>>>(
                embed_codes, embed_scales, mtp.tok_buf, mtp.e_buf, D, 1);
            return;
        }
        CK(cudaSetDevice(dev_list[0]));
        CK(cudaMemcpyAsync(ws0.tok_in, host_toks, (size_t)rows * sizeof(int32_t),
                           cudaMemcpyHostToDevice, stream0));
        float* src_dev0 = ws0.out_a;
        k_embed_i8w32<<<dim3((D + 255) / 256, rows), 256, 0, stream0>>>(
            embed_codes, embed_scales, ws0.tok_in, src_dev0, D, 1);
        const size_t bytes = (size_t)rows * D * sizeof(float);
        if (peer_ok) {
            CK(cudaEventRecord(ev[0], stream0));
            CK(cudaSetDevice(mtp.dev));
            CK(cudaStreamWaitEvent(hst, ev[0], 0));
            CK(cudaMemcpyPeerAsync(mtp.e_buf, mtp.dev, src_dev0, dev_list[0], bytes, hst));
        } else {
            CK(cudaMemcpyAsync(mtp.pinned_embed, src_dev0, bytes, cudaMemcpyDeviceToHost, stream0));
            CK(cudaEventRecord(ev[0], stream0));
            CK(cudaSetDevice(mtp.dev));
            CK(cudaStreamWaitEvent(hst, ev[0], 0));
            CK(cudaMemcpyAsync(mtp.e_buf, mtp.pinned_embed, bytes, cudaMemcpyHostToDevice, hst));
        }

        CK(cudaEventRecord(ev[1], hst));
        CK(cudaSetDevice(dev_list[0]));
        CK(cudaStreamWaitEvent(stream0, ev[1], 0));
        CK(cudaSetDevice(mtp.dev));
    }

    void mtp_forward_step(const float* h_in, int rows, int pos0, float* h_out, cudaStream_t st,
                          const int* live_pos = nullptr) {
        const int D = cfg.dim, LD = cfg.latent, K = cfg.top_k, R = rows * K;
        Workspace& w = ws_of_dev(mtp.dev);
        DsaW& d = mtp.dsa;
        MoeW& m = mtp.moe;
        const bool fuse_mtp = fuse_kernels && rows >= 1 && rows <= 8 && D == 3072 && LD == 768;
        k_mtp_norm_concat_eh<<<dim3(2, rows), 256, 0, st>>>(
            mtp.e_buf, h_in, mtp.norm_e, mtp.norm_h, mtp.eh_cat, D, cfg.eps);
        linear_exl3(w, st, mtp.mtp_linear, mtp.eh_cat, rows, 2 * D, mtp.res_buf);
        k_rmsnorm_out<<<rows, 256, 0, st>>>(mtp.res_buf, mtp.attn_norm, w.xn, D, cfg.eps);
        const int qdim = cfg.n_heads * cfg.head_dim;
        const int kvhd = cfg.kv_heads * cfg.head_dim;
        const bool fuse_dsa_qkv_q8 = fuse_mtp && h_out && dense6 && kv_q8 &&
                                     d.wq.words == 96 && d.wk.words == 96 && d.wv.words == 96 &&
                                     d.wq.ki == 192 && d.wk.ki == 192 && d.wv.ki == 192 &&
                                     (d.wq.ki % 32) == 0 && (qdim & 127) == 0 && (kvhd & 127) == 0;
        const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx && mtp.gtt_k && mtp.gtt_v) ? kv_resident : 0;
        if (fuse_dsa_qkv_q8) {
            k_m5_rotate_input_4<<<dim3(D / 128, rows), 128, 0, st>>>(
                w.xn, D, D,
                d.wq.suh, w.xrot,
                d.wk.suh, w.xrot_b,
                d.wv.suh, w.xrot_c,
                nullptr, nullptr);
            float* pq = w.partial;
            float* pk = pq + (size_t)rows * qdim;
            float* pv = pk + (size_t)rows * kvhd;
            launch_dense6_multi3(st, rows, d.wq, w.xrot, pq, d.wk, w.xrot_b, pk, d.wv, w.xrot_c, pv);
            const int groups = kvhd / 64;
            k_m5_dsa_out_h128_qkv_q8<<<dim3((qdim + 2 * kvhd) / 128, rows), 128, 0, st>>>(
                pq, d.wq.svh, w.dq_lin,
                pk, d.wk.svh, kv_ring > 0 ? mtp.gtt_k : (mtp.q8_k + (live_pos ? 0 : (size_t)pos0 * groups)),
                pv, d.wv.svh, kv_ring > 0 ? mtp.gtt_v : (mtp.q8_v + (live_pos ? 0 : (size_t)pos0 * groups)),
                w.q8_status, live_pos, qdim, kvhd, groups,
                kv_ring > 0 ? mtp.q8_k : nullptr, kv_ring > 0 ? mtp.q8_v : nullptr,
                kv_ring, live_pos ? 0 : pos0);
        } else {
            if (fuse_mtp && h_out) {
                k_m5_rotate_input_4<<<dim3(D / 128, rows), 128, 0, st>>>(
                    w.xn, D, D,
                    d.wq.suh, w.xrot,
                    d.wk.suh, w.xrot_b,
                    d.wv.suh, w.xrot_c,
                    nullptr, nullptr);
                linear_exl3_from_xrot(w, st, d.wk, w.xrot_b, rows, w.dk_lin);
                linear_exl3_from_xrot(w, st, d.wv, w.xrot_c, rows, w.dv_lin);
            } else {
                linear_exl3(w, st, d.wk, w.xn, rows, D, w.dk_lin);
                linear_exl3(w, st, d.wv, w.xn, rows, D, w.dv_lin);
            }
            if (kv_q8) {
                const int groups = cfg.head_dim / 64;
                const int min_rp = (kv_ring > 0 && rows > kv_ring) ? (pos0 + rows - kv_ring) : 0;
                k_m5_cache_q8<<<rows * groups, 32, 0, st>>>(
                    w.dk_lin, kv_ring > 0 ? mtp.gtt_k : (mtp.q8_k + (live_pos ? 0 : (size_t)pos0 * groups)),
                    w.q8_status, live_pos, groups,
                    kv_ring > 0 ? mtp.q8_k : nullptr, kv_ring, live_pos ? 0 : pos0, min_rp);
                k_m5_cache_q8<<<rows * groups, 32, 0, st>>>(
                    w.dv_lin, kv_ring > 0 ? mtp.gtt_v : (mtp.q8_v + (live_pos ? 0 : (size_t)pos0 * groups)),
                    w.q8_status, live_pos, groups,
                    kv_ring > 0 ? mtp.q8_v : nullptr, kv_ring, live_pos ? 0 : pos0, min_rp);
            } else {
                k_copy_kv<<<dim3((cfg.head_dim + 255) / 256, rows), 256, 0, st>>>(
                    w.dk_lin, w.dv_lin, d.kcache, d.vcache, rows, pos0, cfg.head_dim, live_pos);
            }
        }
        linear_bf16(w, st, d.idx_wk, D, cfg.idx_dim, w.xn, rows, D, w.idx_dk, cfg.idx_dim, true);
        if (kv_q8 && index_append && rows >= 2) {
            k_m5_index_append<<<rows,256,0,st>>>(w.idx_dk,d.idx_knorm_w,d.idx_knorm_b,cfg.idx_eps,
                mtp.q8_idx + (live_pos ? 0 : (size_t)pos0*2),w.q8_status,live_pos);
        } else if (kv_q8) {
            k_layernorm_out<<<rows, 256, 0, st>>>(w.idx_dk, d.idx_knorm_w, d.idx_knorm_b,
                w.idx_dk, cfg.idx_dim, cfg.idx_eps);
            const int groups = cfg.idx_dim / 64;
            k_m5_cache_q8<<<rows * groups, 32, 0, st>>>(
                w.idx_dk, mtp.q8_idx + (live_pos ? 0 : (size_t)pos0 * groups), w.q8_status, live_pos, groups);
        } else {
            k_layernorm_out<<<rows, 256, 0, st>>>(w.idx_dk, d.idx_knorm_w, d.idx_knorm_b,
                d.idx_kcache + (live_pos ? 0 : (size_t)pos0 * cfg.idx_dim), cfg.idx_dim, cfg.idx_eps, live_pos);
        }

        if (!h_out) return;
        k_rmsnorm_out<<<rows, 256, 0, st>>>(mtp.res_buf, mtp.shortcut_norm, w.shortcut, D, cfg.eps);
        if (!fuse_dsa_qkv_q8) {
            if (fuse_mtp)
                linear_exl3_from_xrot(w, st, d.wq, w.xrot, rows, w.dq_lin);
            else
                linear_exl3(w, st, d.wq, w.xn, rows, D, w.dq_lin);
        }
        k_layernorm_out<<<rows, 256, 0, st>>>(w.xn, d.idx_qnorm_w, d.idx_qnorm_b, w.qnorm, D, cfg.idx_eps);
        linear_bf16(w, st, d.idx_wq_b, D, cfg.idx_heads * cfg.idx_dim, w.qnorm, rows, D,
                    w.idx_dq, cfg.idx_heads * cfg.idx_dim, true);
        linear_bf16(w, st, d.idx_weigh, D, cfg.idx_heads, w.xn, rows, D, w.idx_dw, cfg.idx_heads, true);
        const int max_valid = pos0 + rows;
        if (max_valid > cfg.dsa_topk) {
            const int nblocks = live_pos ? 512 : (max_valid + 7) / 8;
            if (kv_q8) {
                k_m5_rotate64<false><<<rows * cfg.idx_heads * cfg.idx_dim / 64, 32, 0, st>>>(w.idx_dq);
                k_dsa_scores<<<dim3(nblocks, rows), 256, 0, st>>>(
                    w.idx_dq, w.idx_dw, mtp.q8_idx, w.scores, rows, pos0,
                    cfg.idx_heads, cfg.idx_dim, w.max_ctx, live_pos, fast_index);
            } else {
                k_dsa_scores<<<dim3(nblocks, rows), 256, 0, st>>>(
                    w.idx_dq, w.idx_dw, d.idx_kcache, w.scores, rows, pos0,
                    cfg.idx_heads, cfg.idx_dim, w.max_ctx, live_pos);
            }
        }
        k_dsa_topk_select<<<dim3(1, rows), 256, 0, st>>>(
            w.scores, w.topk_idx, w.topk_cnt, rows, pos0, cfg.dsa_topk, w.max_ctx, live_pos, fast_index);
        const float scale = 1.0f / std::sqrt((float)cfg.head_dim);
        if (kv_q8) {
            if (!fuse_dsa_qkv_q8) k_m5_rotate64<false><<<rows * qdim / 64, 32, 0, st>>>(w.dq_lin);
            if (!run_tiled_attention(w, st, w.dq_lin, mtp.q8_k, mtp.q8_v, w.topk_idx, w.topk_cnt,
                    w.attn_out, rows, mtp.gtt_k, mtp.gtt_v, kv_ring, live_pos ? 0 : pos0, live_pos))
                k_dsa_attention<<<dim3(rows, cfg.n_heads), 256, 0, st>>>(
                    w.dq_lin, mtp.q8_k, mtp.q8_v, w.topk_idx, w.topk_cnt, w.attn_out,
                    rows, cfg.n_heads, cfg.head_dim, cfg.dsa_topk, scale,
                    kv_ring > 0 ? mtp.gtt_k : nullptr, kv_ring > 0 ? mtp.gtt_v : nullptr,
                    kv_ring, live_pos ? 0 : pos0, live_pos);
            k_m5_rotate64<true><<<rows * qdim / 64, 32, 0, st>>>(w.attn_out);
        } else {
            k_dsa_attention<<<dim3(rows, cfg.n_heads), 256, 0, st>>>(
                w.dq_lin, d.kcache, d.vcache, w.topk_idx, w.topk_cnt, w.attn_out,
                rows, cfg.n_heads, cfg.head_dim, cfg.dsa_topk, scale);
        }
        linear_exl3(w, st, d.wo, w.attn_out, rows, qdim, w.out_a);
        k_mtp_add_rmsnorm<<<rows, 256, 0, st>>>(
            w.out_a, nullptr, mtp.res_buf, mtp.ffn_norm, w.xn, mtp.res_buf, D, cfg.eps);
        if (fuse_mtp) {
            linear_bf16_dual(w, st, m.gate, cfg.num_experts, w.router_logits, false,
                             m.down_proj, LD, w.latent_in, true, D, w.shortcut, rows, D);
            k_router_sigmoid_topk<<<rows, 256, 0, st>>>(
                w.router_logits, m.router_bias, w.router_ids, w.router_w,
                rows, cfg.num_experts, K, cfg.routed_scale);
            k_rotate_input<<<dim3((m.shared_w1.ki * 16) / 128, rows), 128, 0, st>>>(
                w.xn, m.shared_w1.suh, w.xrot, rows, m.shared_w1.ki * 16, D);
            launch_exl3_matvec_xrot(w, st, m.shared_w1, w.xrot, rows);
            k_m5_out_h128_act_rot<<<dim3((m.shared_w1.nj * 16) / 128, rows), 128, 0, st>>>(
                w.partial, m.shared_w1.svh, m.shared_w2.suh, w.xrot, m.shared_w1.nj * 16, clamp_scale);
            linear_exl3_from_xrot(w, st, m.shared_w2, w.xrot, rows, w.shared_out);
        } else {
            linear_bf16(w, st, m.gate, D, cfg.num_experts, w.shortcut, rows, D, w.router_logits, cfg.num_experts, false);
            k_router_sigmoid_topk<<<rows, 256, 0, st>>>(
                w.router_logits, m.router_bias, w.router_ids, w.router_w,
                rows, cfg.num_experts, K, cfg.routed_scale);
            linear_bf16(w, st, m.down_proj, D, LD, w.shortcut, rows, D, w.latent_in, LD, true);
            linear_exl3(w, st, m.shared_w1, w.xn, rows, D, w.shared_mid);
            k_clamped_relu2<<<(int)(((size_t)rows * 4096 + 255) / 256), 256, 0, st>>>(
                w.shared_mid, (int64_t)rows * 4096, clamp_scale);
            linear_exl3(w, st, m.shared_w2, w.shared_mid, rows, 4096, w.shared_out);
        }
        const int kpad1 = m.ki1 * 16, npad1 = m.nj1 * 16;
        const int kpad2 = m.ki2 * 16, npad2 = m.nj2 * 16;
        if (rows <= 8) {
            k_rotate_input_expert<<<dim3(kpad1 / 128, R), 128, 0, st>>>(
                w.latent_in, m.experts_w1, w.router_ids, nullptr, w.xrot1_r, R, kpad1, LD, K);
#ifdef STRATA_M5_TURBO
            if (mul1_wave) mul1_expert(st,m.experts_w1,w.router_ids,w.xrot1_r,w.partial_r,R,m.ki1,m.nj1);
            else
#endif
            if (moe_mr && rows == 1 && m.words1 == 48) {
                k_m5_moe_t1_pf<Exl3MatDev, 48, 1, 4, 4><<<dim3((m.nj1 + 3) / 4, R), 128, 0, st>>>(
                    m.experts_w1, w.router_ids, w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1);
            } else if (fast_w32 && m.words1 == 48) {
                k_exl3_matvec_expert_mul24_w32<48, 1><<<dim3(m.nj1, R), 32, 0, st>>>(
                    m.experts_w1, w.router_ids, w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1);
            } else {
                k_exl3_matvec_expert_mul24<<<dim3(m.nj1, R), 256, 0, st>>>(
                    m.experts_w1, w.router_ids, w.xrot1_r, w.partial_r, R, kpad1, npad1, m.nj1, w.mul24_lut);
            }
            if (fuse_mtp && npad1 == kpad2) {
                k_m5_out_h128_expert_act_rot<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                    w.partial_r, m.experts_w1, m.experts_w2, w.router_ids, w.xrot_r, npad1, clamp_scale);
            } else {
                k_exl3_out_h128_expert<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                    w.partial_r, m.experts_w1, w.router_ids, nullptr, w.mid_r, R, npad1, npad1, npad1, 1, clamp_scale);
                k_rotate_input_expert<<<dim3(kpad2 / 128, R), 128, 0, st>>>(
                    w.mid_r, m.experts_w2, w.router_ids, nullptr, w.xrot_r, R, kpad2, npad1, 0);
            }
#ifdef STRATA_M5_TURBO
            if (mul1_wave) mul1_expert(st,m.experts_w2,w.router_ids,w.xrot_r,w.partial2_r,R,m.ki2,m.nj2);
            else
#endif
            if (moe_mr && rows == 1 && m.words2 == 56) {
                k_m5_moe_t1_pf<Exl3MatDev, 56, 8, 1, 4><<<dim3(m.nj2, R), 256, 0, st>>>(
                    m.experts_w2, w.router_ids, w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2);
            } else if (fast_w32 && m.words2 == 56) {
                k_exl3_matvec_expert_mul24_w32<56, 8><<<dim3(m.nj2, R), 256, 0, st>>>(
                    m.experts_w2, w.router_ids, w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2);
            } else {
                k_exl3_matvec_expert_mul24<<<dim3(m.nj2, R), 256, 0, st>>>(
                    m.experts_w2, w.router_ids, w.xrot_r, w.partial2_r, R, kpad2, npad2, m.nj2, w.mul24_lut);
            }
            k_exl3_out_h128_expert<<<dim3(npad2 / 128, R), 128, 0, st>>>(
                w.partial2_r, m.experts_w2, w.router_ids, nullptr, w.route_out, R, npad2, npad2, npad2, 0, clamp_scale);
        }
        if (fuse_mtp) {
            k_m5_combine_rmsnorm<<<rows, 256, 0, st>>>(w.route_out, w.router_w, m.latent_norm, w.latent_normed, K, LD, cfg.eps);
        } else {
            k_combine_routes<<<rows, 256, 0, st>>>(w.route_out, w.router_w, w.latent_acc, rows, K, LD);
            k_rmsnorm_out<<<rows, 256, 0, st>>>(w.latent_acc, m.latent_norm, w.latent_normed, LD, cfg.eps);
        }
        linear_bf16(w, st, m.up_proj, LD, D, w.latent_normed, rows, LD, w.routed_out, D, true);
        k_mtp_add_rmsnorm<<<rows, 256, 0, st>>>(
            w.routed_out, w.shared_out, mtp.res_buf, mtp.norm, h_out, nullptr, D, cfg.eps);
    }

    int enqueue_mtp_graph(int32_t last_tok, int pos0, int steps, const Sampling* sampling = nullptr) {
        Workspace& wh = ws_of_dev(mtp.dev);
        const auto st = stream_of_dev(mtp.dev);
        const bool bounce = n_dev == 2 && !peer_ok;
        const bool sampled = sampling != nullptr && sampling->temperature > 0.0f;
        const bool topk_off = sampled && sampling->top_k == 0;
        const bool gate_on = mtp_gate && sampled;
        if (sampled && !topk_off) {
            auto& sp = *mtp.pinned_spec_params;
            sp = {};
            sp.top_k = sampling->top_k;
            sp.top_p = sampling->top_p;
            sp.min_p = sampling->min_p;
            sp.temperature = sampling->temperature;
            sp.min_keep = 1;
            sp.seed = sampling->seed;
            sp.greedy = false;
            CK(cudaMemcpyAsync(mtp.spec_sampler_params, &sp, sizeof(sp), cudaMemcpyHostToDevice, st));
        } else {
            auto& hp = *wh.pinned_sampler_params;
            hp = {};
            if (sampled) {
                hp.seed = sampling->seed;
                hp.temperature = sampling->temperature;
                hp.min_p = sampling->min_p;
                hp.top_k = 0;
                hp.top_p = 1.0f;
                hp.min_keep = 1;
                hp.greedy = 0;
            } else {
                hp.greedy = hp.min_keep = hp.top_k = 1;
                hp.top_p = 1.0f;
            }
            CK(cudaMemcpyAsync(wh.sampler_params, &hp, sizeof(hp), cudaMemcpyHostToDevice, st));
        }
        mtp.pinned_ids[0] = last_tok;
        if (!bounce)
            CK(cudaMemcpyAsync(mtp.tok_buf, mtp.pinned_ids, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        const GraphPart part = !sampled ? GraphPart::Draft
                                        : (topk_off ? GraphPart::DraftSampledTopkOff : GraphPart::DraftSampledTopk);
        const int draft_vocab = mtp_draft_vocab > 0 ? mtp_draft_vocab : cfg.n_vocab;
        int actual_steps = steps;
        float cum_prob = 1.0f;
        for (int k = 0; k < steps; ++k) {
            if (bounce) {
                if (k) {
                    CK(cudaMemcpyAsync(mtp.pinned_ids + k, mtp.tok_buf + k, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                    CK(cudaEventRecord(ev[1], st));
                    CK(cudaSetDevice(dev_list[0]));
                    CK(cudaStreamWaitEvent(stream0, ev[1], 0));
                }
                mtp_lookup_embeds(mtp.pinned_ids + k, 1, st);
            }
            const int pos = pos0 - 1 + k;
            k_m5_position<<<1, 32, 0, st>>>(wh.graph_pos, pos);
            submit_graph(mtp.dev, part, k + 1, pos >= cfg.dsa_topk, [&] {
                if (!bounce)
                    k_embed_i8w32<<<dim3((cfg.dim + 255) / 256, 1), 256, 0, st>>>(
                        embed_codes, embed_scales, mtp.tok_buf + k, mtp.e_buf, cfg.dim, 1);
                mtp_forward_step(k ? mtp.h_next_buf : mtp.last_target_h, 1, pos,
                                 mtp.h_next_buf, st, wh.graph_pos);
                if (!sampled) {
                    linear_head(st, mtp.h_next_buf, 1, cfg.dim, wh.logits, draft_vocab);
                    strata::kernels::sample_tokens_graph(wh.logits, 1, draft_vocab, wh.sampler_params,
                                                         wh.sampler_scratch, mtp.tok_buf + k + 1, st);
                } else {
                    float* dlogits = mtp.draft_logits + (size_t)k * draft_vocab;
                    linear_head(st, mtp.h_next_buf, 1, cfg.dim, dlogits, draft_vocab);
                    if (topk_off) {
                        k_m5_draft_topk_off<<<1, 1024, 0, st>>>(
                            dlogits, draft_vocab, wh.sampler_params, wh.graph_pos, k,
                            mtp.draft_norm, mtp.tok_buf + k + 1, mtp.draft_prob_tmp);
                    } else {
                        strata::kernels::spec_draft_sample(
                            dlogits, draft_vocab, nullptr, nullptr, draft_vocab,
                            mtp.spec_sampler_params, mtp.spec_ring, 0, k, wh.graph_pos,
                            wh.sampler_scratch, mtp.tok_buf + k + 1, mtp.draft_prob_tmp,
                            mtp.q_buf, 1, 1.0f, st);
                    }
                }
            });
            if (gate_on && k + 1 < steps) {
                CK(cudaMemcpyAsync(mtp.pinned_ids + k + 1, mtp.tok_buf + k + 1, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(mtp.pinned_probs + k, mtp.draft_prob_tmp, sizeof(float),
                                   cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                cum_prob *= mtp.pinned_probs[k];
                if (is_eos(mtp.pinned_ids[k + 1]) || cum_prob < mtp_gate_bar) {
                    actual_steps = k + 1;
                    break;
                }
            }
        }
        if (!gate_on || actual_steps == steps) {
            CK(cudaMemcpyAsync(mtp.pinned_ids + 1, mtp.tok_buf + 1, actual_steps * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, st));
        }

        const size_t bytes = (actual_steps + 1) * sizeof(int32_t);
        if (n_dev == 1) {
            CK(cudaMemcpyAsync(ws0.tok_in, mtp.tok_buf, bytes, cudaMemcpyDeviceToDevice, st));
        } else {
            CK(cudaEventRecord(ev[1], st));
            CK(cudaSetDevice(dev_list[0]));
            CK(cudaStreamWaitEvent(stream0, ev[1], 0));
            if (peer_ok)
                CK(cudaMemcpyPeerAsync(ws0.tok_in, dev_list[0], mtp.tok_buf, mtp.dev, bytes, stream0));
            else
                CK(cudaMemcpyAsync(ws0.tok_in, mtp.pinned_ids, bytes, cudaMemcpyHostToDevice, stream0));
        }
        return actual_steps;
    }

    int draft_mtp_tokens(int32_t last_tok, int pos0, int max_drafts, int32_t* drafts,
                         const Sampling* sampling = nullptr) {
        if (!mtp.loaded || max_drafts <= 0 || pos0 < 1) return 0;
        const int steps = std::min({max_drafts, mtp_max_drafts, max_ctx - pos0 - 1});
        if (steps <= 0) return 0;
        CK(cudaSetDevice(mtp.dev));
        if (graph_enabled) return steps;
        cudaStream_t hst = stream_of_dev(mtp.dev);
        Workspace& wh = ws_of_dev(mtp.dev);
        const bool sampled = sampling != nullptr && sampling->temperature > 0.0f;
        const bool topk_off = sampled && sampling->top_k == 0;
        if (sampled && !topk_off) {
            auto& sp = *mtp.pinned_spec_params;
            sp = {};
            sp.top_k = sampling->top_k;
            sp.top_p = sampling->top_p;
            sp.min_p = sampling->min_p;
            sp.temperature = sampling->temperature;
            sp.min_keep = 1;
            sp.seed = sampling->seed;
            sp.greedy = false;
            CK(cudaMemcpyAsync(mtp.spec_sampler_params, &sp, sizeof(sp), cudaMemcpyHostToDevice, hst));
        } else {
            strata::kernels::SamplerDeviceParams hp{};
            if (sampled) {
                hp.seed = sampling->seed;
                hp.temperature = sampling->temperature;
                hp.min_p = sampling->min_p;
                hp.top_k = 0;
                hp.top_p = 1.0f;
                hp.min_keep = 1;
                hp.greedy = 0;
            } else {
                hp.greedy = 1;
                hp.min_keep = 1;
                hp.top_k = 1;
                hp.top_p = 1;
            }
            *wh.pinned_sampler_params = hp;
            CK(cudaMemcpyAsync(wh.sampler_params, wh.pinned_sampler_params, sizeof(hp), cudaMemcpyHostToDevice, hst));
        }
        const int draft_vocab = mtp_draft_vocab > 0 ? mtp_draft_vocab : cfg.n_vocab;
        mtp.pinned_ids[0] = last_tok;
        const float* cur_h = mtp.last_target_h;
        int drafted = 0;
        float cum_prob = 1.0f;
        for (int k = 0; k < steps; ++k) {
            const int kv_pos = (pos0 - 1) + k;
            mtp_lookup_embeds(mtp.pinned_ids, 1, hst);
            mtp_forward_step(cur_h, 1, kv_pos, mtp.h_next_buf, hst);
            if (!sampled) {
                linear_head(hst, mtp.h_next_buf, 1, cfg.dim, wh.logits, draft_vocab);
                strata::kernels::sample_tokens_graph(wh.logits, 1, draft_vocab,
                    wh.sampler_params, wh.sampler_scratch, wh.picked, hst);
            } else {
                float* dlogits = mtp.draft_logits + (size_t)k * draft_vocab;
                linear_head(hst, mtp.h_next_buf, 1, cfg.dim, dlogits, draft_vocab);
                k_m5_position<<<1, 32, 0, hst>>>(wh.graph_pos, kv_pos);
                if (topk_off) {
                    k_m5_draft_topk_off<<<1, 1024, 0, hst>>>(
                        dlogits, draft_vocab, wh.sampler_params, wh.graph_pos, k,
                        mtp.draft_norm, wh.picked, mtp.draft_prob_tmp);
                } else {
                    strata::kernels::spec_draft_sample(
                        dlogits, draft_vocab, nullptr, nullptr, draft_vocab,
                        mtp.spec_sampler_params, mtp.spec_ring, 0, k, wh.graph_pos,
                        wh.sampler_scratch, wh.picked, mtp.draft_prob_tmp,
                        mtp.q_buf, 1, 1.0f, hst);
                }
                if (mtp_gate)
                    CK(cudaMemcpyAsync(mtp.pinned_probs + k, mtp.draft_prob_tmp, sizeof(float),
                                       cudaMemcpyDeviceToHost, hst));
            }
            CK(cudaMemcpyAsync(wh.pinned_picked, wh.picked, sizeof(int32_t), cudaMemcpyDeviceToHost, hst));
            CK(cudaStreamSynchronize(hst));
            const int32_t tok = wh.pinned_picked[0];
            if (tok < 0 || tok >= cfg.n_vocab) break;
            drafts[drafted++] = tok;
            if (is_eos(tok)) break;
            if (mtp_gate && sampled && k + 1 < steps) {
                cum_prob *= mtp.pinned_probs[k];
                if (cum_prob < mtp_gate_bar) break;
            }
            mtp.pinned_ids[0] = tok;
            cur_h = mtp.h_next_buf;
        }
        return drafted;
    }

    size_t carve_ws(Workspace& w, uint8_t* base, int T, bool is_primary, bool is_ep_peer) const {
        size_t off = 0;
        auto alloc = [&](size_t bytes) -> void* {
            off = strata::kernels::Exl3ArenaLayout::align(off);
            void* p = base ? (void*)(base + off) : nullptr;
            off = strata::kernels::Exl3ArenaLayout::add(off, bytes ? bytes : 16);
            return p;
        };
        const bool wmma_ok = is_primary ? wmma_dev0_ok : wmma_dev1_ok;
        const bool use_f16_xrot_r = fast_pf && wmma_ok && (cfg.latent & 127) == 0 && (cfg.moe_ff & 127) == 0;
        const bool need_full_mid_r = !(wave_grouped && use_f16_xrot_r && cfg.moe_ff == 4096);
        const size_t t = (size_t)T, r = t * (size_t)cfg.top_k;
        const size_t t_dec = is_ep_peer ? (size_t)std::min(T, 8) : t;
        const size_t D = (size_t)cfg.dim, S = (size_t)cfg.nstreams;

        auto set_p = [&](auto*& dst, size_t bytes) {
            void* p = alloc(bytes);
            if (base) dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(p);
        };
        set_p(w.streams, t * S * D * 4);
        set_p(w.xn, t * D * 4);
        set_p(w.out_a, t * D * 4);
        set_p(w.shortcut, t_dec * D * 4);
        set_p(w.out_b, t_dec * D * 4);
        set_p(w.xrot, (is_ep_peer ? std::max<size_t>(8 * 12288, t * 2 * D) : t * 12288) * 4);
        set_p(w.partial, (is_ep_peer ? std::max<size_t>(8 * 18432, t * D)
                                     : std::max<size_t>(t * 12288, (size_t)8 * 18432)) * 4);
        set_p(w.mid, (is_ep_peer ? std::max<size_t>(8 * 12288, t * D) : t * 12288) * 4);
        if (pf_q16 && pf_q16_weight_bytes && pf_q16_max_k > 0)
            set_p(w.pf_q16_x, t_dec * (size_t)pf_q16_max_k * sizeof(uint16_t));

        set_p(w.dk_lin, t * 256 * 4);
        set_p(w.dv_lin, t * 256 * 4);
        set_p(w.idx_dk, t * 128 * 4);

        set_p(w.router_logits, t_dec * (size_t)cfg.num_experts * 4);
        set_p(w.shared_mid, t_dec * 4096 * 4);
        set_p(w.shared_out, t_dec * 3072 * 4);
        set_p(w.latent_normed, t_dec * 768 * 4);
        set_p(w.routed_out, t_dec * 3072 * 4);

        if (is_primary) {
            set_p(w.img_embd, (t + 1) * D * sizeof(float));
            set_p(w.img_row_idx, (t + 1) * sizeof(int32_t));
            set_p(w.tok_in, t * sizeof(int32_t));
        }
        if (!is_ep_peer) {
            set_p(w.router_ids, t * (size_t)cfg.top_k * 4);
            set_p(w.router_w, t * (size_t)cfg.top_k * 4);
            set_p(w.latent_in, t * 768 * 4);
        }
        if (is_ep_peer || !ep_reduce) {
            set_p(w.latent_acc, t * 768 * 4);
        }
        if (is_ep_peer) {
            set_p(w.route_out, r * 768 * 4);
        }

        const size_t xrot_r_bytes = std::max<size_t>((size_t)8 * (size_t)cfg.top_k * 4096 * 4,
                                                     r * 4096 * (use_f16_xrot_r ? 2 : 4));
        set_p(w.xrot_r, xrot_r_bytes);
        if (base) w.xrot1_r = w.xrot_r;

        const size_t t_alias = is_ep_peer ? (size_t)std::min(T, 8) : t;
        const size_t partial_r_bytes = std::max<size_t>(r * 4096 * 4, t_alias * 40960 * 4);
        set_p(w.partial_r, partial_r_bytes);
        if (base) w.partial2_r = w.partial_r;

        const size_t mid_r_rows = need_full_mid_r ? r : (size_t)std::min(T, 8) * (size_t)cfg.top_k;
        set_p(w.mid_r, mid_r_rows * 4096 * 4);

        set_p(w.sorted_expert, r * 4);
        set_p(w.sorted_src, r * 4);
        set_p(w.sorted_token, r * 4);
        set_p(w.sorted_route_orig, r * 4);

        if (base) {
            uint8_t* pbase = reinterpret_cast<uint8_t*>(w.partial_r);
            size_t goff = 0;
            auto g_sub = [&](auto*& dst, size_t bytes) {
                goff = strata::kernels::Exl3ArenaLayout::align(goff);
                dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(pbase + goff);
                goff = strata::kernels::Exl3ArenaLayout::add(goff,bytes);
            };
            g_sub(w.gq, t_alias * 3072 * 4);
            g_sub(w.gk, t_alias * 9216 * 4);
            g_sub(w.gv, t_alias * 4608 * 4);
            g_sub(w.gq_c, t_alias * 3072 * 4);
            g_sub(w.gk_c, t_alias * 9216 * 4);
            g_sub(w.gv_c, t_alias * 4608 * 4);
            g_sub(w.gate, t_alias * 1536 * 4);
            g_sub(w.dlog, t_alias * 24 * 4);
            g_sub(w.blog, t_alias * 72 * 4);
            g_sub(w.logdec, t_alias * 24 * 4);
            g_sub(w.beta, t_alias * 72 * 4);
            g_sub(w.rec, t_alias * 1536 * 4);
            g_sub(w.onorm, t_alias * 1536 * 4);
            if (goff > partial_r_bytes) throw std::runtime_error("mistral5: GDP alias overflow");

            size_t doff = 0;
            auto d_sub = [&](auto*& dst, size_t bytes) {
                doff = strata::kernels::Exl3ArenaLayout::align(doff);
                dst = reinterpret_cast<std::remove_reference_t<decltype(dst)>>(pbase + doff);
                doff = strata::kernels::Exl3ArenaLayout::add(doff,bytes);
            };
            d_sub(w.dq_lin, t_alias * 4096 * 4);
            d_sub(w.attn_out, t_alias * 4096 * 4);
            d_sub(w.qnorm, t_alias * 3072 * 4);
            d_sub(w.idx_dq, t_alias * 512 * 4);
            d_sub(w.idx_dw, t_alias * 4 * 4);
            d_sub(w.topk_idx, t_alias * 2048 * 4);
            d_sub(w.topk_cnt, t_alias * 4);
            if (doff > partial_r_bytes) throw std::runtime_error("mistral5: DSA alias overflow");
        }
        return strata::kernels::Exl3ArenaLayout::align(off);
    }

    size_t compute_weights_and_split(bool force_ep) {
        compute_pf_q16_sizes();
        int max_sub = -1;
        for (const auto& b : cfg.blocks) max_sub = std::max(max_sub, b.sublayer);
        std::map<int, int> sub_to_block;
        for (const auto& b : cfg.blocks) sub_to_block[b.sublayer] = b.block_idx;
        std::vector<size_t> blk(cfg.blocks.size(), 0);
        std::vector<size_t> expert_bytes(cfg.num_experts, 0);
        const bool try_loan = expert_parallel && prefill_borrow_enabled && prefill_chunk > 1024 &&
            !expert_cache_requested && !expert_cache_slots_override_ &&
            m5_opt("STRATA_M5_EP_BORROW", false);
        std::vector<size_t> slots(try_loan ? cfg.blocks.size() * cfg.num_experts : 0);
        size_t embed_b = 0, out_b = 0, final_b = 0;
        for (const auto& kv : ck.weight_map()) {
            const std::string& name = kv.first;
            const auto* t = ck.meta(name);
            if (!t) continue;
            const size_t ub = upload_bytes_for_tensor(*t);
            if (name.rfind("layers.", 0) == 0) {
                size_t p = 7;
                int s = 0;
                while (p < name.size() && name[p] >= '0' && name[p] <= '9') { s = s * 10 + (name[p] - '0'); ++p; }
                auto it = sub_to_block.find(s);
                if (it != sub_to_block.end()) {
                    blk[it->second] += ub;
                    if (expert_parallel && name.compare(p, 9, ".experts.") == 0) {
                        const auto e = std::stoul(name.substr(p + 9));
                        expert_bytes.at(e) += ub;
                        if (try_loan)
                            slots.at(it->second * cfg.num_experts + e) += strata::kernels::Exl3ArenaLayout::align(ub);
                    }
                }
            } else if (name.rfind("embed_tokens.", 0) == 0 || name == "tok_embeddings.int8_w32" || name == "tok_embeddings.int8_w32_scales") {
                embed_b += ub;
            } else if (name.rfind("output.", 0) == 0) {
                out_b += ub;
#ifdef STRATA_M5_TURBO
                if (name == "output.trellis") out_b += 8 * (cfg.n_vocab + cfg.dim) * sizeof(float);
#endif
            } else if (name == "norm.weight" || name == "wide_residual_readout.read_logit") {
                final_b += ub;
            }
        }
        for (int b = 0; b < (int)cfg.blocks.size(); ++b) {
            if (cfg.blocks[b].ffn == 2)
                blk[b] += (size_t)cfg.num_experts * 2 * sizeof(Exl3MatDev) + 4096;
            blk[b] += 1024;
        }
        size_t total_blk = 0;
        for (size_t x : blk) total_blk += x;
        int dev_count = 0;
        CK(cudaGetDeviceCount(&dev_count));
        const bool have_two_gpus = (peer_dev >= 0 && peer_dev < dev_count);
        const int ws_T = std::max(8, prefill_chunk);
        Workspace dummy_ws;
        const size_t ws0_carve_T = carve_ws(dummy_ws, nullptr, ws_T, true, false);
        const size_t ws0_carve_8 = carve_ws(dummy_ws, nullptr, 8, true, false);
        const size_t prefill_ws_extra = ws0_carve_T > ws0_carve_8 ? (ws0_carve_T - ws0_carve_8) : 0;
        const size_t ws0_mailboxes = have_two_gpus && expert_parallel
            ? ((ep_reduce ? (size_t)ws_T * 768 * 4 : 0) + (size_t)ws_T * (size_t)cfg.top_k * 768 * 4)
            : 0;
        const size_t ws1_carve_T = (have_two_gpus && expert_parallel)
            ? carve_ws(dummy_ws, nullptr, ws_T, false, true) : 0;
        const size_t ws1_mailboxes = (have_two_gpus && expert_parallel)
            ? (size_t)ws_T * ((size_t)cfg.top_k * 8 + 768 * 4) : 0;
        const int score_rows_max = std::min(64, ws_T);
        const size_t scores_est = (uint64_t)score_rows_max * (uint64_t)max_ctx * 4ull;
        const size_t scores_dec_est = 8ull * (uint64_t)max_ctx * 4ull;
        const size_t prefill_scores_extra = scores_est > scores_dec_est ? (scores_est - scores_dec_est) : 0;
        const size_t prefill_borrow_need = ((scores_est + 255ull) & ~255ull) + ws0_carve_T;
        const size_t gdp_live_est = (size_t)cfg.n_gdp *
            ((size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk +
             (size_t)cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1) * (1 + cfg.gdp_nh) +
             (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1)) * 4ull;
        const size_t extra_slots = (size_t)std::max(0, parallel_slots - 1);
        size_t ws_fixed0 = (96ull << 20) + scores_est + gdp_live_est * extra_slots;
        if (kv_q8) ws_fixed0 += sizeof(int32_t);
#if defined(STRATA_WMMA_GFX11)
        if (kv_q8 && tiled_attn && wmma_dev0_ok) ws_fixed0 += kM5AttnTileBytes;
#endif
        if (spec_max > 0) ws_fixed0 += 256ull << 20;
        if (pf_q16) ws_fixed0 += pf_q16_weight_bytes;
        size_t ws_est = ws0_carve_T + ws0_mailboxes + ws_fixed0;
        ws_est += m5_topk_off_scratch_bytes(8, cfg.n_vocab);

        size_t ws_fixed1_ep = (64ull << 20) + m5_topk_off_scratch_bytes(8, cfg.n_vocab);
        if (kv_q8) ws_fixed1_ep += sizeof(int32_t);
#if defined(STRATA_WMMA_GFX11)
        if (kv_q8 && tiled_attn && wmma_dev1_ok) ws_fixed1_ep += kM5AttnTileBytes;
#endif
        if (spec_max > 0) ws_fixed1_ep += 64ull << 20;
        const size_t ws_est_peer_ep = ws1_carve_T + ws1_mailboxes + ws_fixed1_ep;
        const size_t mtp_b = mtp_reserve_bytes();
        const int draft_vocab = mtp_draft_vocab > 0 ? mtp_draft_vocab : cfg.n_vocab;
        const int draft_slots = std::max(mtp_max_drafts, parallel_slots);
        const size_t mtp_ws_fixed = use_mtp ? (
            (size_t)draft_slots * (size_t)draft_vocab * sizeof(float) + sizeof(float) *
            (size_t)std::max(8, prefill_chunk) * (5 * cfg.dim + 1) + 9 * cfg.dim) : 0;
        auto target_kv_vram_bytes = [&](int res) -> size_t {
            if (!kv_q8) return (size_t)parallel_slots * (size_t)max_ctx * 2560ull * 8ull;
            const size_t ring = (res > 0 && res < max_ctx) ? (size_t)res : (size_t)max_ctx;
            const size_t hot = hot_kv && ring < (size_t)max_ctx && ring >= 32
                ? kM5HotRows * sizeof(M5HotPage) : 0;
            return (size_t)parallel_slots *
                ((size_t)max_ctx * 2ull * sizeof(M5Q8Group) + ring * 8ull * sizeof(M5Q8Group) + hot) * 8ull;
        };
        auto mtp_kv_vram_bytes = [&](int res) -> size_t {
            if (!use_mtp) return 0;
            if (!kv_q8) return (size_t)parallel_slots * (size_t)max_ctx *
                (size_t)(2 * cfg.kv_heads * cfg.head_dim + cfg.idx_dim) * sizeof(float);
            const size_t ring = (res > 0 && res < max_ctx) ? (size_t)res : (size_t)max_ctx;
            return (size_t)parallel_slots *
                ((size_t)max_ctx * 2ull * sizeof(M5Q8Group) + ring * 8ull * sizeof(M5Q8Group));
        };
        auto gtt_kv_need_bytes = [&](int res) -> size_t {
            if (!kv_q8 || res <= 0 || res >= max_ctx) return 0;
            return (size_t)parallel_slots * (size_t)max_ctx * 8ull * sizeof(M5Q8Group) *
                (8ull + (use_mtp ? 1ull : 0ull));
        };
        auto gtt_fits_host = [&](int res) -> bool {
            const size_t need = gtt_kv_need_bytes(res);
            if (need == 0) return true;
            try {
                const auto opts = strata::kernels::exl3_resident_host_options((uint64_t)need);
                if (opts.available_bytes < (uint64_t)need + opts.headroom_bytes) return false;
                if (opts.max_gpu_register_bytes > 0 && opts.max_gpu_register_bytes < (uint64_t)need) return false;
                return true;
            } catch (...) {
                return false;
            }
        };
        size_t free0 = 0, tot0 = 0;
        CK(cudaSetDevice(0)); CK(cudaMemGetInfo(&free0, &tot0));
        size_t free1 = 0, tot1 = 0;
        if (have_two_gpus) {
            CK(cudaSetDevice(peer_dev)); CK(cudaMemGetInfo(&free1, &tot1));
            CK(cudaSetDevice(0));
        }
        auto compute_caps = [&](int res, size_t& cap0_out, size_t& cap0_dec_out, size_t& cap1_ep_out) {
            const size_t dsa_kv = target_kv_vram_bytes(res);
            const size_t mtp_ws = mtp_ws_fixed + mtp_kv_vram_bytes(res);
            const size_t headroom0 = (reserve_mib << 20) + ws_est + dsa_kv + (peer_dev < 0 ? mtp_ws : 0);
            const size_t borrow_saved0 = prefill_borrow_enabled ? (prefill_scores_extra + prefill_ws_extra) : 0;
            const size_t headroom0_dec = headroom0 > borrow_saved0 ? headroom0 - borrow_saved0 : 0;
            const size_t ep_peer_scores = (uint64_t)(use_mtp ? 8 : 0) * (uint64_t)max_ctx * 4ull;
            const size_t headroom1_ep = (peer_reserve_mib << 20) + ws_est_peer_ep + ep_peer_scores + mtp_ws;
            cap0_out = free0 > headroom0 ? free0 - headroom0 : 1;
            cap0_dec_out = free0 > headroom0_dec ? free0 - headroom0_dec : 1;
            cap1_ep_out = free1 > headroom1_ep ? free1 - headroom1_ep : 1;
        };
        auto fits_full_vram_weights = [&](int res) -> bool {
            size_t c0 = 0, c0d = 0, c1 = 0;
            compute_caps(res, c0, c0d, c1);
            if (have_two_gpus && expert_parallel) {
                size_t primary = embed_b + total_blk;
                size_t peer = out_b + final_b + mtp_b;
                for (const auto& b : cfg.blocks) if (b.ffn == 2)
                    peer += 2 * cfg.num_experts * sizeof(Exl3MatDev) + 4096;
                int cut = cfg.num_experts;
                while (primary > c0 && cut > 0) {
                    const size_t bytes = expert_bytes[--cut];
                    primary -= bytes;
                    peer += bytes;
                }
                return cut > 0 && cut < cfg.num_experts && peer <= c1;
            }
            const size_t fixed0 = embed_b + out_b + final_b + mtp_b;
            return fixed0 + total_blk <= c0;
        };
        if (kv_resident_flag == 0) {
            kv_resident = 0;
        } else if (kv_resident_flag > 0) {
            if (!kv_q8) throw std::runtime_error("mistral5: --kv-resident requires --kv q8_0");
            kv_resident = (kv_resident_flag < max_ctx) ? kv_resident_flag : 0;
        } else if (kv_q8) {
            if (fits_full_vram_weights(0)) {
                kv_resident = 0;
            } else {
                int chosen = 0;
                for (int cand : {131072, 65536, 32768, 16384}) {
                    if (cand < max_ctx && gtt_fits_host(cand) && fits_full_vram_weights(cand)) {
                        chosen = cand;
                        break;
                    }
                }
                if (chosen == 0 && max_ctx > 131072) {
                    const int pref = (parallel_slots == 1 && max_ctx >= 500000) ? 131072 : 65536;
                    if (gtt_fits_host(pref)) chosen = pref;
                    else if (gtt_fits_host(32768)) chosen = 32768;
                }
                kv_resident = chosen;
            }
        }
        size_t cap0 = 0, cap0_dec = 0, cap1_ep = 0;
        compute_caps(kv_resident, cap0, cap0_dec, cap1_ep);
        const size_t mtp_ws = mtp_ws_fixed + mtp_kv_vram_bytes(kv_resident);
        if (have_two_gpus) {
            n_dev = 2;
            dev_list[0] = 0;
            dev_list[1] = peer_dev;
            {
                if (expert_parallel) {

                    size_t primary = embed_b + total_blk;
                    size_t peer = out_b + final_b + mtp_b;
                    for (const auto& b : cfg.blocks) if (b.ffn == 2)
                        peer += 2 * cfg.num_experts * sizeof(Exl3MatDev) + 4096;
                    ep_cut = cfg.num_experts;
                    while (primary > cap0 && ep_cut > 0) {
                        const size_t bytes = expert_bytes[--ep_cut];
                        primary -= bytes;
                        peer += bytes;
                    }
                    if (ep_cut && ep_cut < cfg.num_experts && peer <= cap1_ep) {
                        ep_cut_lo = ep_cut;
                        ep_cut_hi = cfg.num_experts;
                        arena0.init_gpu(0, primary);

                        constexpr size_t mirror_bytes = 32ull * (192 * 576 * 192 + 32768);
                        if (m5_opt("NEMO_PEER_K", false) && graph_enabled && fuse_kernels && dense6 &&
                            !dump_layer0 && cfg.n_gdp == 32 && cap0 - primary >= (1ull << 20) &&
                            cap1_ep - peer >= mirror_bytes + (1ull << 20)) {
                            try {
                                arena1.init_gpu(peer_dev, peer + mirror_bytes);
                                CK(hipExtMallocWithFlags((void**)&peer_k_input, 3 * 3072 * sizeof(float), hipDeviceMallocUncached));
                                CK(cudaSetDevice(0));
                                CK(hipExtMallocWithFlags((void**)&main_k_result, 3 * 9216 * sizeof(float), hipDeviceMallocUncached));
                                mirror_k = true;
                            } catch (const std::exception& e) {
                                CK(cudaSetDevice(peer_dev));
                                if (peer_k_input) (void)cudaFree(peer_k_input);
                                peer_k_input = nullptr;
                                arena1.release();
                                (void)cudaGetLastError();
                                std::fprintf(stderr, "M5EP K mirror unavailable: %s\n", e.what());
                            }
                        }
                        if (!mirror_k) arena1.init_gpu(peer_dev, peer);
                        CK(cudaSetDevice(peer_dev));
                        std::fprintf(stderr, "M5EP primary=%d peer=%d experts/layer, weights=%.2f+%.2f GiB (%s)\n",
                                     ep_cut, cfg.num_experts - ep_cut, primary / 1073741824., peer / 1073741824.,
                                     force_ep ? "forced" : "auto");
                        return 0;
                    }

                    if (try_loan && cap0 > 1 && cap1_ep > 1) {
                        int layers = 0;
                        size_t slot = 0;
                        bool uniform = true;
                        for (size_t b = 0; b < cfg.blocks.size(); ++b) {
                            if (cfg.blocks[b].ffn != 2) continue;
                            ++layers;
                            for (int e = 0; e < cfg.num_experts; ++e) {
                                const size_t bytes = slots[b * cfg.num_experts + e];
                                if (!slot) slot = bytes;
                                uniform &= bytes && bytes == slot;
                            }
                        }
                        size_t routed = 0;
                        for (size_t bytes : expert_bytes) {
                            uniform &= bytes == slot * layers;
                            routed += bytes;
                        }
                        const size_t tables = size_t(layers) * 2 *
                            strata::kernels::Exl3ArenaLayout::align(cfg.num_experts * sizeof(Exl3MatDev));
                        const size_t base[2] = {embed_b + total_blk - routed + tables,
                            out_b + final_b + mtp_b + tables * 2 + size_t(layers) * 4096};
                        const size_t full[2] = {ws0_carve_T, ws1_carve_T};
                        const size_t caps[2] = {cap0 + full[0], cap1_ep + full[1]};
                        for (int rows = 1024; uniform && rows >= 8; rows /= 2) {
                            const size_t perm[2] = {carve_ws(dummy_ws, nullptr, rows, true, false),
                                                    carve_ws(dummy_ws, nullptr, rows, false, true)};
                            const auto plan = plan_ep_borrow(layers, cfg.num_experts, slot, base, caps, perm, full);
                            if (!plan.cut) continue;
                            const size_t host = plan.payload[0] + plan.payload[1];
                            const size_t need = host + gtt_kv_need_bytes(kv_resident);
                            try {
                                const auto opts = strata::kernels::exl3_resident_host_options(need);
                                if (opts.available_bytes < need + opts.headroom_bytes ||
                                    (opts.max_gpu_register_bytes && opts.max_gpu_register_bytes < need))
                                    throw std::runtime_error("insufficient host headroom");
                                arena0.init_gpu(0, plan.arena[0]);
                                arena1.init_gpu(peer_dev, plan.arena[1]);
                                for (int d : {0, 1}) {
                                    ep_loan[d].init(d ? arena1 : arena0, perm[d], plan.payload[d], plan.stripe[d]);
                                    ep_loan_width[d] = plan.width[d];
                                }
                            } catch (const std::exception& e) {
                                for (auto& loan : ep_loan) loan.release();
                                arena0.release();
                                arena1.release();
                                (void)cudaGetLastError();
                                CK(cudaSetDevice(0));
                                std::fprintf(stderr, "M5EP_BORROW allocation skipped: %s\n", e.what());
                                break;
                            }
                            ep_perm_rows = rows;
                            ep_cut_lo = ep_cut = plan.cut;
                            ep_cut_hi = cfg.num_experts;
                            std::fprintf(stderr, "M5EP_BORROW primary=%d peer=%d permanent_rows=%d "
                                         "borrowed=%d+%d experts/layer pinned=%.2f GiB graph=%d\n",
                                         ep_cut, cfg.num_experts - ep_cut, rows, plan.width[0], plan.width[1],
                                         host / 1073741824., int(graph_enabled));
                            return 0;
                        }
                        std::fprintf(stderr, "M5EP_BORROW unavailable; using original EP planner\n");
                    }

                    if (!expert_cache_explicit_off) {
                        int first_moe = -1;
                        int n_moe_blk = 0;
                        for (int b = 0; b < (int)cfg.blocks.size(); ++b) {
                            if (cfg.blocks[b].ffn == 2) {
                                if (first_moe < 0) first_moe = b;
                                ++n_moe_blk;
                            }
                        }
                        if (first_moe >= 0) {
                            const M5ExpertCacheLayout layout = make_expert_cache_layout(first_moe);
                            const size_t slot_total = layout.total;
                            const int borrow_slots = prefill_borrow_enabled
                                ? (int)((prefill_borrow_need + slot_total - 1) / slot_total) : 0;
                            const size_t cache_overhead = 256ull << 10;
                            size_t all_exp_b = 0;
                            for (size_t eb : expert_bytes) all_exp_b += eb;
                            const size_t primary_base = embed_b + total_blk - all_exp_b;
                            int min_slots = expert_cache_slots_override_ > 0
                                ? expert_cache_slots_override_
                                : std::max(kM5MinExpertCacheSlots, borrow_slots + 64);
                            if (expert_cache_slots_override_ <= 0 &&
                                primary_base + (size_t)min_slots * slot_total + cache_overhead > cap0_dec) {

                                min_slots = kM5MinExpertCacheSlots + 32;
                            }
                            size_t peer_base = out_b + final_b + mtp_b;
                            for (const auto& b : cfg.blocks) if (b.ffn == 2)
                                peer_base += 2 * cfg.num_experts * sizeof(Exl3MatDev) + 4096;
                            const size_t min_pool = (size_t)min_slots * slot_total + cache_overhead;
                            if (primary_base + min_pool <= cap0_dec && peer_base <= cap1_ep) {
                                int lo = 0;
                                size_t pri_exp_b = 0;
                                while (lo < cfg.num_experts &&
                                       primary_base + pri_exp_b + expert_bytes[lo] + min_pool <= cap0_dec) {
                                    pri_exp_b += expert_bytes[lo++];
                                }
                                int hi = lo;
                                size_t peer_exp_b = 0;
                                while (hi < cfg.num_experts &&
                                       peer_base + peer_exp_b + expert_bytes[hi] <= cap1_ep) {
                                    peer_exp_b += expert_bytes[hi++];
                                }
                                size_t ram_b = 0;
                                for (int e = hi; e < cfg.num_experts; ++e) ram_b += expert_bytes[e];
                                const size_t avail_pool = cap0_dec - (primary_base + pri_exp_b + cache_overhead);
                                int n_slots = (int)(avail_pool / slot_total);
                                if (expert_cache_slots_override_ > 0)
                                    n_slots = std::min(n_slots, expert_cache_slots_override_);
                                if (n_slots >= min_slots && hi < cfg.num_experts) {
                                    graph_enabled = false;
                                    expert_cache_requested = true;
                                    expert_cache_layout_ = layout;
                                    expert_blocks_.assign(cfg.blocks.size(), M5ExpertCacheBlockInfo{});
                                    for (int b = 0; b < (int)cfg.blocks.size(); ++b) {
                                        if (cfg.blocks[b].ffn == 2) {
                                            expert_blocks_[b].active = true;
                                            expert_blocks_[b].sublayer = cfg.blocks[b].sublayer;
                                            expert_blocks_[b].min_expert_id = hi;
                                            if (expert_cache_block_ < 0) expert_cache_block_ = b;
                                        }
                                    }
                                    expert_cache_num_blocks_ = n_moe_blk;
                                    expert_cache_num_slots_ = n_slots;
                                    ep_cut_lo = ep_cut = lo;
                                    ep_cut_hi = hi;
                                    const size_t gpu0_bytes = primary_base + pri_exp_b +
                                        (size_t)n_slots * slot_total + cache_overhead;
                                    const size_t gpu1_bytes = peer_base + peer_exp_b;
                                    const size_t ram_pad = ram_b + (ram_b / 24) + (64ull << 20);
                                    arena0.init_gpu(0, gpu0_bytes);
                                    arena1.init_gpu(peer_dev, gpu1_bytes);
                                    arena_host.init_ram_arena(ram_pad);
                                    std::fprintf(stderr,
                                        "M5EP_CACHE primary=%d peer=%d ram=%d experts/layer, "
                                        "vram=%.2f+%.2f GiB, ram_arena=%.2f GiB, cache_slots=%d (borrow_need=%d)\n",
                                        lo, hi - lo, cfg.num_experts - hi,
                                        (double)gpu0_bytes / (1 << 30), (double)gpu1_bytes / (1 << 30),
                                        (double)ram_b / (1 << 30), n_slots, borrow_slots);
                                    return 0;
                                }
                            }
                        }
                    }
                    throw std::runtime_error("mistral5: expert parallel split does not fit both VRAM/RAM budgets (EP is the only two-GPU mode)");
                }
                throw std::runtime_error("mistral5: two-GPU mode requires expert parallelism (EP)");
            }
        }
        if (expert_parallel) throw std::runtime_error("mistral5: expert parallelism requires a visible peer device");

        n_dev = 1;
        dev_list[0] = 0;
        dev_list[1] = -1;
        const size_t fixed0 = embed_b + out_b + final_b + mtp_b;
        if (fixed0 > cap0_dec) {
            throw std::runtime_error("mistral5: insufficient VRAM for the embedding and LM head; use --peer-device 1 "
                                     "or lower --max-context/--reserve");
        }
        size_t gpu_bytes = fixed0, host_b = 0;
        int mem_split = 0;
        while (mem_split < (int)cfg.blocks.size() && gpu_bytes + blk[mem_split] <= cap0) {
            gpu_bytes += blk[mem_split];
            ++mem_split;
        }
        for (int b = mem_split; b < (int)cfg.blocks.size(); ++b) host_b += blk[b];
        if (host_b && !expert_cache_explicit_off && !expert_cache_requested &&
            !profile_blocks && row_invariant) {
            expert_cache_requested = true;
            graph_enabled = false;
            std::fprintf(stderr, "mistral5: 1-GPU VRAM overflow detected; enabling GTT-safe RAM arena + hot-expert cache\n");
        }

        const size_t active_cap0 = (expert_cache_requested && prefill_borrow_enabled) ? cap0_dec : cap0;
        if (expert_cache_requested && host_b) {
            if (prefill_borrow_enabled) {
                mem_split = 0;
                gpu_bytes = fixed0;
                while (mem_split < (int)cfg.blocks.size() && gpu_bytes + blk[mem_split] <= cap0_dec) {
                    gpu_bytes += blk[mem_split];
                    ++mem_split;
                }
                host_b = 0;
                for (int b = mem_split; b < (int)cfg.blocks.size(); ++b) host_b += blk[b];
            }
            constexpr size_t slack = 65536;
            const int n_blk = (int)cfg.blocks.size();
            const size_t descriptors = (size_t)cfg.num_experts * 2 * sizeof(Exl3MatDev);
            const size_t scratch = (size_t)cfg.top_k * (2 * sizeof(Exl3MatDev) + sizeof(int32_t));
            expert_blocks_.assign((size_t)n_blk, M5ExpertCacheBlockInfo{});
            bool have_layout = false;
            size_t slot_total = 0;
            auto plan_from_split = [&](int try_split, std::vector<int>& out_blocks,
                                       size_t& out_hot_moe, size_t& out_hot_nonmoe,
                                       size_t& out_desc, size_t& out_gpu_base,
                                       size_t& out_host_base) -> bool {
                out_blocks.clear();
                int min_slots = expert_cache_slots_override_ > 0
                                ? expert_cache_slots_override_ : kM5MinExpertCacheSlots;
                out_hot_moe = out_hot_nonmoe = out_desc = 0;
                size_t base_gpu = fixed0;
                for (int b = 0; b < try_split; ++b) base_gpu += blk[b];
                size_t nonmoe_hot = 0;
                int nonmoe_cnt = 0;
                for (int b = try_split; b < n_blk; ++b) {
                    if (cfg.blocks[b].ffn != 2) {
                        nonmoe_hot += blk[b];
                        ++nonmoe_cnt;
                    }
                }

                size_t local_slot = slot_total;
                bool local_have = have_layout;
                M5ExpertCacheLayout local_layout = expert_cache_layout_;
                if (expert_cache_slots_override_ <= 0 && prefill_borrow_enabled) {
                    for (int b = try_split; b < n_blk; ++b) {
                        if (cfg.blocks[b].ffn == 2) {
                            const size_t stot = make_expert_cache_layout(b).total;
                            const int b_need = (int)((prefill_borrow_need + stot - 1) / stot);
                            if (base_gpu + nonmoe_hot + expert_hot_bytes(b) + descriptors + scratch +
                                (size_t)(b_need + 32) * stot + slack + 131072 <= active_cap0) {
                                min_slots = std::max(min_slots, b_need + 32);
                            } else {
                                min_slots = std::max(min_slots, kM5MinExpertCacheSlots + 32);
                            }
                            break;
                        }
                    }
                }
                size_t moe_hot = 0, moe_desc = 0;
                for (int b = try_split; b < n_blk; ++b) {
                    if (cfg.blocks[b].ffn != 2) continue;
                    if (expert_cache_max_blocks_ > 0 && (int)out_blocks.size() >= expert_cache_max_blocks_) break;
                    const M5ExpertCacheLayout layout = make_expert_cache_layout(b);
                    if (!local_have) {
                        local_layout = layout;
                        local_slot = layout.total;
                        local_have = true;
                    } else {
                        bool same = (layout.total == local_slot);
                        for (int i = 0; i < 6 && same; ++i)
                            same = (layout.offset[i] == local_layout.offset[i] &&
                                    layout.bytes[i] == local_layout.bytes[i]);
                        if (!same) continue;
                    }
                    const size_t hot = expert_hot_bytes(b);
                    const size_t align_pad = (out_blocks.size() + 1 + (size_t)nonmoe_cnt) * 65536;
                    const size_t need = base_gpu + nonmoe_hot + moe_hot + hot + moe_desc + descriptors +
                                        scratch + (size_t)min_slots * local_slot + slack + align_pad;
                    if (need > active_cap0) break;
                    moe_hot += hot;
                    moe_desc += descriptors;
                    out_blocks.push_back(b);
                }

                if (out_blocks.empty()) {
                    nonmoe_hot = 0;
                    nonmoe_cnt = 0;
                    moe_hot = moe_desc = 0;
                    for (int b = try_split; b < n_blk; ++b) {
                        if (cfg.blocks[b].ffn != 2) continue;
                        if (expert_cache_max_blocks_ > 0 && (int)out_blocks.size() >= expert_cache_max_blocks_) break;
                        const M5ExpertCacheLayout layout = make_expert_cache_layout(b);
                        if (!local_have) {
                            local_layout = layout;
                            local_slot = layout.total;
                            local_have = true;
                        } else {
                            bool same = (layout.total == local_slot);
                            for (int i = 0; i < 6 && same; ++i)
                                same = (layout.offset[i] == local_layout.offset[i] &&
                                        layout.bytes[i] == local_layout.bytes[i]);
                            if (!same) continue;
                        }
                        const size_t hot = expert_hot_bytes(b);
                        const size_t align_pad = (out_blocks.size() + 1) * 65536;
                        const size_t need = base_gpu + moe_hot + hot + moe_desc + descriptors +
                                            scratch + (size_t)min_slots * local_slot + slack + align_pad;
                        if (need > active_cap0) break;
                        moe_hot += hot;
                        moe_desc += descriptors;
                        out_blocks.push_back(b);
                    }
                }
                if (out_blocks.empty() || !local_have) return false;
                have_layout = true;
                slot_total = local_slot;
                expert_cache_layout_ = local_layout;
                out_hot_moe = moe_hot;
                out_hot_nonmoe = nonmoe_hot;
                out_desc = moe_desc;
                const size_t align_pad = (out_blocks.size() + (size_t)nonmoe_cnt) * 65536;
                out_gpu_base = base_gpu + nonmoe_hot + moe_hot + moe_desc + scratch + slack + align_pad;
                size_t total_spilled = 0;
                for (int b = try_split; b < n_blk; ++b) total_spilled += blk[b];
                const size_t moved = nonmoe_hot + moe_hot + moe_desc;
                out_host_base = total_spilled > moved ? (total_spilled - moved + slack + align_pad) : (slack + align_pad);
                return out_gpu_base + (size_t)min_slots * slot_total <= active_cap0;
            };
            std::vector<int> chosen_blocks;
            size_t chosen_hot_moe = 0, chosen_hot_nonmoe = 0, chosen_desc = 0;
            size_t chosen_gpu_base = 0, chosen_host_base = 0;
            int total_spilled_moe = 0;
            for (int b = mem_split; b < n_blk; ++b)
                if (cfg.blocks[b].ffn == 2) ++total_spilled_moe;
            bool ok = plan_from_split(mem_split, chosen_blocks, chosen_hot_moe, chosen_hot_nonmoe,
                                      chosen_desc, chosen_gpu_base, chosen_host_base);

            const bool search = m5_opt("STRATA_M5_ARENA_SEARCH", true) && expert_cache_max_blocks_ == 0;
            auto complete = [&](int split, size_t count, int total, size_t hot, size_t base) {
                if (!search) return (int)count == total && hot;
                if ((int)count != total || !slot_total || base > active_cap0) return false;
                for (int b = split; b < n_blk; ++b)
                    if (cfg.blocks[b].ffn != 2 && !hot) return false;
                if (expert_cache_slots_override_ > 0) return true;
                const size_t borrow = prefill_borrow_enabled ? (prefill_borrow_need + slot_total-1)/slot_total : 0;

                const int target = prefill_chunk >= 4096 ? (pf_overlap ? 2 : 1)*cfg.num_experts
                                                         : std::max(32, cfg.top_k*8);
                return (active_cap0-base)/slot_total >= borrow + target;
            };
            int try_split = mem_split;
            while (!ok || !complete(mem_split, chosen_blocks.size(), total_spilled_moe, chosen_hot_nonmoe, chosen_gpu_base)) {
                while (try_split > 0 && cfg.blocks[try_split - 1].ffn != 2) --try_split;
                if (!try_split) break;
                const auto saved_layout = expert_cache_layout_;
                const auto saved_slot = slot_total;
                const bool saved_have = have_layout;
                {
                    const int alt_split = --try_split;
                    std::vector<int> alt_blocks;
                    size_t alt_hm = 0, alt_hnm = 0, alt_desc = 0, alt_gb = 0, alt_hb = 0;
                    if (plan_from_split(alt_split, alt_blocks, alt_hm, alt_hnm, alt_desc, alt_gb, alt_hb)) {
                        int alt_total_moe = 0;
                        for (int b = alt_split; b < n_blk; ++b)
                            if (cfg.blocks[b].ffn == 2) ++alt_total_moe;
                        const bool full = complete(alt_split, alt_blocks.size(), alt_total_moe, alt_hnm, alt_gb);

                        const bool better = !ok || (search && alt_hnm &&
                            (!chosen_hot_nonmoe || alt_total_moe-(int)alt_blocks.size() <
                                                   total_spilled_moe-(int)chosen_blocks.size()));
                        if (full || better) {
                            mem_split = alt_split;
                            chosen_blocks = std::move(alt_blocks);
                            chosen_hot_moe = alt_hm;
                            chosen_hot_nonmoe = alt_hnm;
                            chosen_desc = alt_desc;
                            chosen_gpu_base = alt_gb;
                            chosen_host_base = alt_hb;
                            total_spilled_moe = alt_total_moe;
                            ok = true;
                            if (full || !search) break;
                            continue;
                        }
                    }
                }
                expert_cache_layout_ = saved_layout;
                slot_total = saved_slot;
                have_layout = saved_have;
                if (!search) break;
            }
            if (ok && !chosen_blocks.empty() && have_layout) {
                const size_t avail_for_slots = active_cap0 > chosen_gpu_base ? active_cap0 - chosen_gpu_base : 0;
                int n_slots = (int)(avail_for_slots / slot_total);
                if (expert_cache_slots_override_ > 0)
                    n_slots = std::min(n_slots, expert_cache_slots_override_);
                if (n_slots >= kM5MinExpertCacheSlots) {
                    const size_t pool_bytes = (size_t)n_slots * slot_total;
                    gpu_bytes = chosen_gpu_base + pool_bytes;
                    host_b = chosen_host_base;
                    for (int bi : chosen_blocks) {
                        expert_blocks_[bi].active = true;
                        expert_blocks_[bi].sublayer = cfg.blocks[bi].sublayer;
                        expert_blocks_[bi].min_expert_id = 0;
                    }
                    expert_cache_block_ = chosen_blocks.front();
                    expert_cache_num_blocks_ = (int)chosen_blocks.size();
                    expert_cache_num_slots_ = n_slots;
                    expert_cache_hot_nonmoe_ = (chosen_hot_nonmoe > 0);
                    const char* mode_name = expert_cache_copy_mode_ == M5ExpertCopyMode::Gpu ? "gpu" :
                                            expert_cache_copy_mode_ == M5ExpertCopyMode::Dma ? "dma" : "bounce";
                    std::fprintf(stderr,
                        "mistral5: expert cache planned: mem_split=%d/%d, %d/%d spilled MoE blocks cached, "
                        "nonmoe_hot=%d (%.1f MiB), slots=%d (%.1f MiB), moe_hot+desc=%.1f MiB, "
                        "gpu_arena=%.2f GiB, host_arena=%.2f GiB, cap0=%.2f GiB, copy=%s\n",
                        mem_split, n_blk, expert_cache_num_blocks_, total_spilled_moe,
                        expert_cache_hot_nonmoe_ ? 1 : 0, (double)chosen_hot_nonmoe / (1 << 20),
                        n_slots, (double)pool_bytes / (1 << 20),
                        (double)(chosen_hot_moe + chosen_desc) / (1 << 20),
                        (double)gpu_bytes / (1 << 30),
                        (double)host_b / (1 << 30),
                        (double)active_cap0 / (1 << 30),
                        mode_name);
                } else {
                    std::fprintf(stderr,
                        "mistral5: expert cache requested but only %d slots fit (< %d); using legacy path\n",
                        n_slots, kM5MinExpertCacheSlots);
                }
            } else {
                std::fprintf(stderr,
                    "mistral5: expert cache requested but no spilled MoE block fits (cap0=%.2f GiB, gpu_bytes=%.2f GiB); using legacy path\n",
                    (double)active_cap0 / (1 << 30), (double)gpu_bytes / (1 << 30));
            }
        } else if (expert_cache_requested) {
            std::fprintf(stderr, "mistral5: expert cache requested but no MoE block spills; using legacy path\n");
        }

        if (!forced_router_windows_.empty()) {
            route_override_block_ = expert_cache_block_;
            if (route_override_block_ < 0) {
                for (int b = mem_split; b < (int)cfg.blocks.size(); ++b) {
                    if (cfg.blocks[b].ffn == 2) { route_override_block_ = b; break; }
                }
            }
            if (route_override_block_ < 0)
                throw std::runtime_error("mistral5: STRATA_M5_FORCE_ROUTER_IDS requires an actually spilled MoE block");
        }
        arena0.init_gpu(0, gpu_bytes);
        host_arena_from_block_ = host_b ? mem_split : -1;
        if (host_b) {
            if (expert_cache_num_blocks_ > 0)
                arena_host.init_ram_arena(host_b + (host_b / 24) + (64ull << 20));
            else
                arena_host.init_mapped(host_b);
        }
        return 0;
    }
    int host_arena_from_block_ = -1;

    int store_dev_of_block(int b) const {
        if (n_dev == 2) return dev_list[0];
        if (host_arena_from_block_ >= 0 && b >= host_arena_from_block_) return -1;
        return 0;
    }
    int store_dev_of_embed() const { return 0; }
    int store_dev_of_head() const {
        return n_dev == 2 ? dev_list[1] : dev_list[0];
    }
    UploadArena& arena_of_store(int sd) {
        if (sd < 0) return arena_host;
        return sd == dev_list[0] ? arena0 : arena1;
    }
    LoaderBatch* batch_of_store(int sd) {
        if (sd < 0) return nullptr;
        return sd == dev_list[0] ? batch0.get() : batch1.get();
    }

    void upload_raw(const std::string& name, UploadArena& ar, void*& out) {
        const auto& t = ck.req(name);
        void* host_ptr = nullptr;
        out = ar.alloc(t.nbytes(), &host_ptr);
        if (ar.mapped) {
            ck.pread_tensor(name, 0, t.nbytes(), host_ptr);
        } else {
            LoaderBatch* b = batch_of_store(ar.dev);
            b->push_tensor(ck, name, out);
        }
    }
    void upload_f32_from(const std::string& name, UploadArena& ar, float*& out) {
        const auto& t = ck.req(name);
        std::vector<uint8_t> raw;
        ck.read_host(name, raw);
        const size_t n = t.nelem();
        std::vector<float> f(n);
        if (t.dtype == "F32") {
            if (raw.size() != n * 4) throw std::runtime_error("mistral5: bad F32 tensor " + name);
            std::memcpy(f.data(), raw.data(), raw.size());
        } else if (t.dtype == "BF16") {
            if (raw.size() != n * 2) throw std::runtime_error("mistral5: bad BF16 tensor " + name);
            const uint16_t* r = (const uint16_t*)raw.data();
            for (size_t i = 0; i < n; ++i) f[i] = host_bf16_to_f32(r[i]);
        } else if (t.dtype == "F16") {
            if (raw.size() != n * 2) throw std::runtime_error("mistral5: bad F16 tensor " + name);
            const uint16_t* r = (const uint16_t*)raw.data();
            for (size_t i = 0; i < n; ++i) f[i] = host_f16_to_f32(r[i]);
        } else {
            throw std::runtime_error("mistral5: unsupported dtype " + t.dtype + " for " + name);
        }
        void* host_ptr = nullptr;
        out = (float*)ar.alloc(n * sizeof(float), &host_ptr);
        if (ar.mapped) std::memcpy(host_ptr, f.data(), n * sizeof(float));
        else batch_of_store(ar.dev)->push_bytes(out, f.data(), n * sizeof(float));
    }
#ifdef STRATA_M5_TURBO
#include "m5_turbo_projection.inc"
#endif
    void upload_bf16_from(const std::string& name, UploadArena& ar, BF16Mat& out) {
#ifdef STRATA_M5_TURBO
        std::vector<uint16_t> converted;
        if (name.ends_with("routed_expert_down_proj.weight") || name.ends_with("routed_expert_up_proj.weight")) {
            converted = turbo_projection(name.substr(0,name.size()-7));
        } else if (ck.req(name).dtype == "F16") {
            converted.resize(ck.req(name).nelem());
            ck.pread_tensor(name,0,converted.size()*2,converted.data());
            for (auto& h : converted) h = turbo_bf16(host_f16_to_f32(h));
        }
        if (!converted.empty()) {
            void* host = nullptr;
            auto bytes = converted.size()*2;
            void* dst = ar.alloc(bytes,&host);
            if (ar.mapped) std::memcpy(host,converted.data(),bytes);
            else batch_of_store(ar.dev)->push_bytes(dst,converted.data(),bytes);
            out.w = (const uint16_t*)dst;
            return;
        }
#endif
        const auto& t = ck.req(name);
        if (t.dtype != "BF16") throw std::runtime_error("mistral5: expected BF16 projection " + name);
        void* p = nullptr;
        upload_raw(name, ar, p);
        out.w = (const uint16_t*)p;
    }
    MatW load_exl3(const std::string& base, UploadArena& ar) {

        const auto& mt = ck.req(base + ".mul1");
        uint32_t marker = 0;
        if (mt.nbytes() != 4) throw std::runtime_error("mistral5: invalid mul1 marker for " + base);
        ck.pread_tensor(base + ".mul1", 0, 4, &marker);
#ifdef STRATA_M5_TURBO
        if (marker != 0x83DCD12Du)
#else
        if (marker != 0xDCD12Du)
#endif
            throw std::runtime_error("mistral5: unsupported EXL3 mul1 marker for " + base);
        const auto& tt = ck.req(base + ".trellis");
        if (tt.shape.size() != 3 || tt.dtype != "I16")
            throw std::runtime_error("mistral5: bad trellis shape for " + base);
        const auto& su = ck.req(base + ".suh");
        const auto& sv = ck.req(base + ".svh");
        MatW m;
        m.ki = (int)tt.shape[0];
        m.nj = (int)tt.shape[1];
        m.words = (int)tt.shape[2];
        void* p = nullptr;
        upload_raw(base + ".trellis", ar, p); m.tr = (const uint32_t*)p;
        upload_raw(base + ".suh", ar, p); m.suh = (const uint16_t*)p;
        upload_raw(base + ".svh", ar, p); m.svh = (const uint16_t*)p;
        if (su.nelem() != (size_t)m.ki * 16 || sv.nelem() != (size_t)m.nj * 16)
            throw std::runtime_error("mistral5: suh/svh mismatch for " + base);
        return m;
    }
    ConnW load_conn(const std::string& prefix, UploadArena& ar) {
        ConnW c;
        upload_f32_from(prefix + ".reader.read_logit", ar, c.read_logit);
        upload_f32_from(prefix + ".writer.write_logit", ar, c.write_logit);
        upload_f32_from(prefix + ".writer.discount.retention_logit", ar, c.retention_logit);
        return c;
    }

    void register_expert_cache_block(int bi, BlockW& bw, MoeW& m, UploadArena& source_ar,
                                     const std::vector<Exl3MatDev>& h1,
                                     const std::vector<Exl3MatDev>& h2) {
        if (!source_ar.mapped)
            throw std::runtime_error("mistral5: expert cache requires a mapped/RAM cold source");
        if (!expert_source_arena_) expert_source_arena_ = &source_ar;
        expert_cache_dev_ = bw.dev;
        M5ExpertCacheBlockInfo& info = expert_blocks_[bi];
        info.orig_w1 = h1;
        info.orig_w2 = h2;
        info.host_w1 = h1;
        info.host_w2 = h2;
        info.desc_dirty = false;
        if (expert_parallel && ep_adapt && ep_cut_hi > ep_cut_lo) {
            info.peer.assign(cfg.num_experts, 0);
            info.usage.assign(cfg.num_experts, 0.f);
            std::fill(info.peer.begin()+ep_cut_lo,info.peer.begin()+ep_cut_hi,1);
            m.peer_mask = (uint8_t*)arena0.alloc(cfg.num_experts);
            batch0->push_bytes(m.peer_mask,info.peer.data(),cfg.num_experts);
        }
        info.contig.assign((size_t)cfg.num_experts, 0);
        for (int e = info.min_expert_id; e < cfg.num_experts; ++e) {
            const uint8_t* base = (const uint8_t*)h1[e].trellis;
            const uint8_t* ptrs[6] = {
                (const uint8_t*)h1[e].trellis,
                (const uint8_t*)h1[e].suh,
                (const uint8_t*)h1[e].svh,
                (const uint8_t*)h2[e].trellis,
                (const uint8_t*)h2[e].suh,
                (const uint8_t*)h2[e].svh,
            };
            bool c = (base != nullptr);
            for (int i = 0; i < 6 && c; ++i)
                c = (ptrs[i] == base + expert_cache_layout_.offset[i]);
            info.contig[e] = c ? 1 : 0;
        }
        (void)m;
    }

    void finalize_expert_cache(UploadArena& hot_ar, int ki1, int nj1, int words1,
                               int ki2, int nj2, int words2) {
        if (expert_cache_num_blocks_ <= 0 || expert_cache_num_slots_ < kM5MinExpertCacheSlots) return;
        if (hot_ar.mapped)
            throw std::runtime_error("mistral5: expert cache requires VRAM hot arena");
        const size_t route_desc_bytes = (size_t)cfg.top_k * sizeof(Exl3MatDev);
        auto alloc_hot = [&](size_t bytes, const void* initial) -> void* {
            void* host = nullptr;
            void* out = hot_ar.alloc(bytes, &host);
            if (initial) batch_of_store(hot_ar.dev)->push_bytes(out, initial, bytes);
            return out;
        };
        const std::vector<Exl3MatDev> zero_desc((size_t)cfg.top_k);
        const std::vector<int32_t> zero_ids((size_t)cfg.top_k, -1);
        expert_cache_desc_w1_ = (Exl3MatDev*)alloc_hot(route_desc_bytes, zero_desc.data());
        expert_cache_desc_w2_ = (Exl3MatDev*)alloc_hot(route_desc_bytes, zero_desc.data());
        expert_cache_route_ids_ = (int32_t*)alloc_hot((size_t)cfg.top_k * sizeof(int32_t), zero_ids.data());

        const int N = expert_cache_num_slots_;
        expert_active_slots_ = N;
        borrowed_slots_ = 0;
        expert_slots_.assign((size_t)N, M5ExpertCacheSlot{});
        for (int s = 0; s < N; ++s) {
            M5ExpertCacheSlot& slot = expert_slots_[s];
            slot.base = (uint8_t*)alloc_hot(expert_cache_layout_.total, nullptr);
            slot.w1.tr = (const uint32_t*)(slot.base + expert_cache_layout_.offset[0]);
            slot.w1.suh = (const uint16_t*)(slot.base + expert_cache_layout_.offset[1]);
            slot.w1.svh = (const uint16_t*)(slot.base + expert_cache_layout_.offset[2]);
            slot.w2.tr = (const uint32_t*)(slot.base + expert_cache_layout_.offset[3]);
            slot.w2.suh = (const uint16_t*)(slot.base + expert_cache_layout_.offset[4]);
            slot.w2.svh = (const uint16_t*)(slot.base + expert_cache_layout_.offset[5]);
            slot.w1.ki = ki1; slot.w1.nj = nj1; slot.w1.words = words1;
            slot.w2.ki = ki2; slot.w2.nj = nj2; slot.w2.words = words2;
        }
        expert_slot_of_key_.assign(cfg.blocks.size() * (size_t)cfg.num_experts, -1);
        expert_lru_prev_.assign((size_t)N, -1);
        expert_lru_next_.assign((size_t)N, -1);
        expert_tmp_stamp_.assign((size_t)N, 0);
        for (int s = 0; s < N; ++s) {
            expert_lru_prev_[s] = s - 1;
            expert_lru_next_[s] = (s + 1 < N) ? s + 1 : -1;
        }
        expert_lru_head_ = 0;
        expert_lru_tail_ = N - 1;

        CK(cudaSetDevice(0));
        const size_t max_r = (size_t)std::max(8, prefill_chunk) * (size_t)cfg.top_k;
        CK(cudaHostAlloc(&expert_pinned_router_, max_r * sizeof(int32_t), cudaHostAllocPortable));
        CK(cudaHostAlloc(&expert_pinned_desc_w1_, route_desc_bytes, cudaHostAllocPortable));
        CK(cudaHostAlloc(&expert_pinned_desc_w2_, route_desc_bytes, cudaHostAllocPortable));
        CK(cudaHostAlloc(&expert_pinned_route_ids_, (size_t)cfg.top_k * sizeof(int32_t), cudaHostAllocPortable));
        const bool need_bounce = expert_cache_copy_mode_ == M5ExpertCopyMode::Bounce ||
            (expert_source_arena_ && expert_source_arena_->ram_mmap &&
             expert_source_arena_->gpu_reg_bytes < expert_source_arena_->cap);
        if (need_bounce)
            CK(cudaHostAlloc(&expert_pinned_bounce_, expert_cache_layout_.total, cudaHostAllocPortable));

        expert_cache_active = true;
        if (cpu_mode != "off" && n_dev == 1 && !expert_parallel && expert_source_arena_ &&
            expert_source_arena_->mapped && expert_source_arena_->host_base) {
            if (!cpu_threads)
                cpu_threads = std::clamp((int)std::thread::hardware_concurrency()/2-2,1,14);
            if (moe_mr) cold_pool = m5cpu::create(cpu_threads,cpu_limit ? cpu_limit : 4);
            if (!cold_pool && cpu_mode=="on")
                throw std::runtime_error("mistral5: CPU experts require AVX2/FMA/F16C and STRATA_M5_MOE_MR=1; use --cpu off");
        }
        if (cold_pool) {
            const bool wide = std::strcmp(cold_pool->isa(),"AVX-512BW")==0;
            if (!cpu_limit) cpu_limit = cpu_threads >= 12 ? (wide ? 4 : 2) : 1;
            if (wide && cpu_threads >= 12) cpu_divisor=2;
            cold_jobs.resize(cpu_limit);
            cold_routes.resize(cpu_limit);
            CK(cudaHostAlloc((void**)&cold_io,(8+cpu_limit)*768*sizeof(float),cudaHostAllocPortable));
            std::fprintf(stderr,"M5CPU %s threads=%d max_cold=%d\n",cold_pool->isa(),cpu_threads,cpu_limit);
        }
        int contig_ok = 0, contig_tot = 0;
        for (size_t bi = 0; bi < expert_blocks_.size(); ++bi) {
            if (!expert_blocks_[bi].active) continue;
            for (int e = expert_blocks_[bi].min_expert_id; e < cfg.num_experts; ++e) {
                contig_ok += expert_blocks_[bi].contig[e] ? 1 : 0;
                ++contig_tot;
            }
        }
        const char* mode_name = expert_cache_copy_mode_ == M5ExpertCopyMode::Gpu ? "gpu" :
                                expert_cache_copy_mode_ == M5ExpertCopyMode::Dma ? "dma" : "bounce";
        const int first_ram = expert_parallel ? ep_cut_hi : 0;
        pf_width = cfg.num_experts - first_ram;
        auto compatible_banks = [&]() {
            for (int b=0;b<(int)expert_blocks_.size();++b) {
                const auto& info=expert_blocks_[b];
                if (!info.active) continue;
                if (info.min_expert_id!=first_ram) return false;
                for (int e=first_ram;e<cfg.num_experts;++e) {
                    const auto& a=info.orig_w1[e];
                    const auto& d=info.orig_w2[e];
                    if (a.ki!=ki1 || a.nj!=nj1 || a.words!=words1 ||
                        d.ki!=ki2 || d.nj!=nj2 || d.words!=words2) return false;
                }
                pf_layers.push_back(b);
            }
            return !pf_layers.empty();
        };
        if (pf_overlap && (n_dev==1 || expert_parallel) && !need_bounce && contig_ok==contig_tot &&
            prefill_chunk>=4096 && pf_width>0 && N>=2*pf_width && compatible_banks()) {
            CK(cudaStreamCreateWithFlags(&pf_dma,cudaStreamNonBlocking));
            const int E=cfg.num_experts;
            const size_t tables=expert_parallel ? pf_layers.size() : 2;
            CK(cudaHostAlloc((void**)&pf_tables,2*tables*E*sizeof(Exl3MatDev),cudaHostAllocPortable));
            for (int i : {0,1}) {
                CK(cudaEventCreateWithFlags(&pf_free[i],cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&pf_ready[i],cudaEventDisableTiming));
            }
            for (size_t i=0;i<pf_layers.size();++i) {
                auto& info=expert_blocks_[pf_layers[i]];
                auto* table=pf_tables+2*E*(expert_parallel ? i : i%2);
                info.pf_table=table;
                std::copy_n(info.orig_w1.data(),first_ram,table);
                std::copy_n(info.orig_w2.data(),first_ram,table+E);
                for (int j=0;j<pf_width;++j) {
                    auto& slot=expert_slots_[(i%2)*pf_width+j];
                    table[first_ram+j]=slot.w1.dev();
                    table[E+first_ram+j]=slot.w2.dev();
                }
            }
            std::fprintf(stderr,"M5PF_DMA banks=2 layers=%zu width=%d\n",pf_layers.size(),pf_width);
        }
        std::fprintf(stderr,
            "mistral5: expert cache active: blocks=%d dev=%d slots=%d slot_bytes=%zu "
            "pool=%.1f MiB contig=%d/%d copy=%s borrow=%s\n",
            expert_cache_num_blocks_, expert_cache_dev_, N, expert_cache_layout_.total,
            (double)((size_t)N * expert_cache_layout_.total) / (1 << 20),
            contig_ok, contig_tot, mode_name, prefill_borrow_enabled ? "on" : "off");
    }

    void validate_geometry() const {
        std::vector<std::string> errors;
        auto expect = [&](bool ok, const char* what) { if (!ok) errors.emplace_back(what); };
        expect(cfg.dim == 3072, "dim/hidden_size must be 3072");
        expect(cfg.n_vocab == 262144, "vocab_size must be 262144");
        expect(cfg.n_heads == 16 && cfg.kv_heads == 1 && cfg.head_dim == 256,
               "DSA attention shape must be 16 q heads, 1 KV head, head_dim 256");
        expect(cfg.dense_ff == 12288, "dense hidden_dim must be 12288");
        expect(cfg.nstreams == 3, "wide residual num_residuals must be 3");
        expect(cfg.gdp_heads == 24 && cfg.gdp_nh == 3 && cfg.gdp_dk == 128 &&
               cfg.gdp_dv == 64 && cfg.gdp_conv == 4,
               "GDP shape must be 24 heads, 3 householders, dk 128, dv 64, conv 4");
        expect(!cfg.gdp_lower, "GDP decay lower_bound is not implemented");
        expect(cfg.dsa_topk == 2048, "DSA topk must be 2048");
        expect(cfg.idx_heads == 4 && cfg.idx_dim == 128,
               "DSA indexer shape must be 4 heads and head_dim 128");
        expect(!cfg.dsa_nonfull_sharing, "shared/non-full DSA sharing is not implemented");
        expect(cfg.num_experts == 512, "MoE num_experts must be 512");
        expect(cfg.top_k == 10, "MoE num_experts_per_tok/top-k must be 10");
        expect(cfg.moe_ff == 4096 && cfg.latent == 768 && cfg.shared_ff == 4096,
               "MoE expert/shared hidden 4096 and latent 768 are required");
        expect(!cfg.router_bias_logit, "router_bias_space=logit is not implemented (score is required)");
        expect(!cfg.blocks.empty(), "hybrid_layer_pattern produced no physical blocks");
        expect(std::isfinite(cfg.eps) && cfg.eps > 0.0f && std::isfinite(cfg.idx_eps) && cfg.idx_eps > 0.0f,
               "norm epsilon values must be finite and positive");
        expect(max_ctx > 0, "max_ctx must be positive");
        expect(prefill_chunk >= 1 && prefill_chunk <= 8192, "prefill chunk must be in [1, 8192]");
        expect(spec_max >= 0 && spec_max <= 7, "speculative window must be in [0, 7]");
        if (!errors.empty()) {
            std::ostringstream msg;
            msg << "mistral5: unsupported model geometry:";
            for (const auto& error : errors) msg << " " << error << ";";
            throw std::runtime_error(msg.str());
        }
    }

    void load_stop_ids() {
        stop_ids.insert(cfg.config_eos_ids.begin(), cfg.config_eos_ids.end());
        const std::string path = cfg.model_dir + "/tekken.json";
        std::ifstream probe(path);
        if (probe.good()) {
            probe.close();
            using namespace strata::core;
            auto doc = mimo_json::Parser(read_text_file(path)).document();
            const auto* specials = doc ? doc->find("special_tokens") : nullptr;
            if (!doc || doc->type != mimo_json::Value::Type::Object || !specials ||
                specials->type != mimo_json::Value::Type::Array)
                throw std::runtime_error("mistral5: tekken.json lacks a special_tokens array");
            int tekken_eos = -1;
            for (const auto& entry : specials->arr) {
                const auto* token = entry ? entry->find("token_str") : nullptr;
                if (!token || token->type != mimo_json::Value::Type::String || token->str != "</s>") continue;
                const auto* rank = entry->find("rank");
                if (!rank || rank->type != mimo_json::Value::Type::Number || !std::isfinite(rank->num) ||
                    std::floor(rank->num) != rank->num || rank->num < 0.0 ||
                    rank->num >= (double)cfg.n_vocab || rank->num > (double)std::numeric_limits<int32_t>::max())
                    throw std::runtime_error("mistral5: Tekken </s> rank must be an integer in [0, vocab_size)");
                const int id = (int)rank->num;
                if (tekken_eos >= 0 && tekken_eos != id)
                    throw std::runtime_error("mistral5: conflicting Tekken </s> ranks");
                tekken_eos = id;
            }
            if (tekken_eos < 0) throw std::runtime_error("mistral5: tekken.json lacks special-token </s>");
            stop_ids.insert((int32_t)tekken_eos);
        }
        if (stop_ids.empty())
            throw std::runtime_error("mistral5: no EOS declared by config eos_token_id or Tekken special-token </s>");
        std::ostringstream ids;
        for (int32_t id : stop_ids) {
            if (ids.tellp() > 0) ids << ',';
            ids << id;
        }
        std::fprintf(stderr, "mistral5: EOS stop ids: %s\n", ids.str().c_str());
    }

    bool is_eos(int32_t token) const { return stop_ids.find(token) != stop_ids.end(); }

    void select_gdp_recurrence() {

        int count = 0;
        CK(cudaGetDeviceCount(&count));
        const bool use_peer = peer_dev >= 0 && peer_dev < count;
        const int probe_count = use_peer ? 2 : 1;
        for (int i = 0; i < probe_count; ++i) {
            const int dev = i == 0 ? 0 : peer_dev;
            CK(cudaSetDevice(dev));
            cudaDeviceProp prop{};
            CK(cudaGetDeviceProperties(&prop, dev));
            const bool is_wmma = strata::kernels::gfx_arch_is_rdna34_wmma(prop.gcnArchName);
            if (i == 0) wmma_dev0_ok = is_wmma;
            else wmma_dev1_ok = is_wmma;
            std::fprintf(stderr, "mistral5: GDP_REG runtime probe device=%d arch=%s name=%s\n",
                         dev, prop.gcnArchName, prop.name);
        }
        CK(cudaSetDevice(0));

        const char* reg = std::getenv("STRATA_M5_GDP_REG");
        const bool compatible = wmma_dev0_ok && (!use_peer || wmma_dev1_ok);
        const bool fast_rdna = compatible && m5_opt("STRATA_M5_RDNA_FAST",
            m5_opt("STRATA_EXL3_RDNA_FAST", true));
        graph_enabled = fast_rdna;
        dense6 = fast_rdna;

        dense_native = fast_rdna;
        moe_mr = fast_rdna;
        fuse_kernels = fast_rdna;
#ifdef STRATA_M5_TURBO
        mul1_wave = fast_rdna && m5_opt("STRATA_M5_MUL1_WAVE",true);
        lt_bf16 = fast_rdna && m5_opt("STRATA_M5_LT_BF16", false);
        fast_pf = fast_rdna;
#endif
        expert_parallel = use_peer && peer_dev > 0 && fast_rdna;
        gdp_wave2 = m5_opt("STRATA_M5_GDP_WAVE2", fast_rdna);
        ep_shared_overlap = m5_opt("STRATA_M5_EP_SHARED_OVERLAP", expert_parallel);
        const char* reason = nullptr;
        if (!reg) {
            gdp_reg = fast_rdna;
            reason = gdp_reg ? "RDNA fast path enabled" : "RDNA fast path disabled";
        } else if (std::strcmp(reg, "0") == 0) {
            gdp_reg = false;
            reason = "explicit STRATA_M5_GDP_REG=0 opt-out";
        } else if (std::strcmp(reg, "1") == 0) {
            gdp_reg = true;
            reason = "explicit STRATA_M5_GDP_REG=1 experimental override";
        } else {
            gdp_reg = false;
            reason = "unrecognized value: legacy generic/off behavior";
        }
        std::fprintf(stderr, "mistral5: GDP recurrence=%s (%s)\n",
                     gdp_reg ? "register-resident" : "generic", reason);
    }

    void load_expert_cache_options() {
        pf_overlap=m5_opt("STRATA_M5_PF_DMA",true) && !std::getenv("STRATA_M5_EXPERT_CACHE_COPY");
        const char* ec = std::getenv("STRATA_M5_EXPERT_CACHE");
        const char* exp = std::getenv("STRATA_M5_EXPERIMENTAL_EXPERT_CACHE");
        if (ec && std::strcmp(ec, "0") == 0) {
            expert_cache_explicit_off = true;
        } else if ((ec && std::strcmp(ec, "1") == 0) || (exp && std::strcmp(exp, "1") == 0)) {
            expert_cache_requested = true;
            std::fprintf(stderr,
                "mistral5: LRU hot-expert cache requested (supports 1/2 GPU decode & prefill)\n");
        }
        if (const char* pb = std::getenv("STRATA_M5_PREFILL_BORROW"); pb && std::strcmp(pb, "0") == 0)
            prefill_borrow_enabled = false;
        if (const char* slots = std::getenv("STRATA_M5_EXPERT_CACHE_SLOTS"); slots && *slots) {
            if (std::strcmp(slots, "auto") == 0 || std::strcmp(slots, "0") == 0) {
                expert_cache_slots_override_ = 0;
            } else {
                errno = 0;
                char* end = nullptr;
                const long long v = std::strtoll(slots, &end, 10);
                if (errno == ERANGE || end == slots || !end || *end ||
                    v < kM5MinExpertCacheSlots || v > 16384)
                    throw std::runtime_error("mistral5: STRATA_M5_EXPERT_CACHE_SLOTS must be 0/auto or in [16, 16384]");
                expert_cache_slots_override_ = (int)v;
            }
        }
        if (const char* mb = std::getenv("STRATA_M5_EXPERT_CACHE_MAX_BLOCKS"); mb && *mb) {
            errno = 0;
            char* end = nullptr;
            const long long v = std::strtoll(mb, &end, 10);
            if (errno == ERANGE || end == mb || !end || *end || v < 0 || v > 256)
                throw std::runtime_error("mistral5: STRATA_M5_EXPERT_CACHE_MAX_BLOCKS must be in [0, 256]");
            expert_cache_max_blocks_ = (int)v;
        }
        if (const char* cp = std::getenv("STRATA_M5_EXPERT_CACHE_COPY"); cp && *cp) {
            if (std::strcmp(cp, "gpu") == 0) expert_cache_copy_mode_ = M5ExpertCopyMode::Gpu;
            else if (std::strcmp(cp, "dma") == 0) expert_cache_copy_mode_ = M5ExpertCopyMode::Dma;
            else if (std::strcmp(cp, "bounce") == 0) expert_cache_copy_mode_ = M5ExpertCopyMode::Bounce;
            else throw std::runtime_error("mistral5: STRATA_M5_EXPERT_CACHE_COPY must be gpu, dma, or bounce");
        }
        if (const char* trace = std::getenv("STRATA_M5_EXPERT_CACHE_TRACE");
            trace && std::strcmp(trace, "1") == 0)
            expert_cache_trace = true;
        const char* forced = std::getenv("STRATA_M5_FORCE_ROUTER_IDS");
        if (!forced || !*forced) return;
        auto parse_id = [](const std::string& text, int32_t& out) {
            if (text.empty()) return false;
            errno = 0;
            char* end = nullptr;
            const long long value = std::strtoll(text.c_str(), &end, 10);
            if (errno == ERANGE || end == text.c_str() || !end || *end ||
                value < 0 || value >= 512 || value > std::numeric_limits<int32_t>::max())
                return false;
            out = (int32_t)value;
            return true;
        };
        size_t begin = 0;
        while (begin <= std::strlen(forced)) {
            const size_t end = std::strchr(forced + begin, ';') ? (size_t)(std::strchr(forced + begin, ';') - forced) : std::strlen(forced);
            const std::string window(forced + begin, end - begin);
            if (window.empty()) throw std::runtime_error("mistral5: empty STRATA_M5_FORCE_ROUTER_IDS window");
            std::vector<int32_t> ids;
            size_t p = 0;
            while (p <= window.size()) {
                const size_t comma = window.find(',', p);
                const std::string item = window.substr(p, comma == std::string::npos ? std::string::npos : comma - p);
                int32_t id = -1;
                if (!parse_id(item, id)) throw std::runtime_error("mistral5: invalid STRATA_M5_FORCE_ROUTER_IDS expert ID");
                ids.push_back(id);
                if (comma == std::string::npos) break;
                p = comma + 1;
            }
            if (ids.size() != (size_t)cfg.top_k)
                throw std::runtime_error("mistral5: each STRATA_M5_FORCE_ROUTER_IDS window must contain exactly top-k IDs");
            forced_router_windows_.push_back(std::move(ids));
            if (forced_router_windows_.size() > 4096)
                throw std::runtime_error("mistral5: too many STRATA_M5_FORCE_ROUTER_IDS windows");
            if (end == std::strlen(forced)) break;
            begin = end + 1;
        }
        std::fprintf(stderr, "mistral5: WARNING: test-only forced router IDs active in %zu T=1 window(s)\n",
                     forced_router_windows_.size());
    }

    static bool m5_opt(const char* name, bool def = false) {
        const char* v = std::getenv(name);
        if (!v || !*v) return def;
        if (std::strcmp(v, "0") && std::strcmp(v, "1"))
            throw std::runtime_error(std::string("mistral5: ") + name + " must be 0 or 1");
        return *v == '1';
    }

    void load_all(int cache_cap, int cache_every) {
        load_expert_cache_options();
        select_gdp_recurrence();
        validate_geometry();
        load_stop_ids();
        if (const char* dump = std::getenv("STRATA_M5_FINAL_LOGITS_DUMP"); dump && dump[0])
            final_logits_dump = dump;
        if (const char* fixture = std::getenv("STRATA_M5_LOGITS_FIXTURE"); fixture && fixture[0]) {
            logits_fixture_path = fixture;
            std::ifstream file(fixture, std::ios::binary | std::ios::ate);
            const std::streamsize row_bytes = (std::streamsize)((size_t)cfg.n_vocab * sizeof(float));
            std::streamsize bytes = 0;
            if (file) bytes = file.tellg();
            const std::streamsize rows = row_bytes > 0 && bytes % row_bytes == 0 ? bytes / row_bytes : 0;
            if (!file || (rows != 1 && rows != 8))
                throw std::runtime_error("mistral5: logits fixture must contain one or eight float32 vocabulary rows");
            logits_fixture.resize((size_t)bytes / sizeof(float));
            file.seekg(0);
            file.read(reinterpret_cast<char*>(logits_fixture.data()), bytes);
            if (!file) throw std::runtime_error("mistral5: cannot read logits fixture");
            if (rows == 1)
                std::fprintf(stderr, "mistral5: WARNING: opt-in logits fixture replaces every LM-head row for A/B tests\n");
            else
                std::fprintf(stderr, "mistral5: WARNING: opt-in 8-row logits fixture replaces LM-head rows for A/B tests\n");
        }
        if (const char* fixture = std::getenv("STRATA_M5_VERIFY_LOGITS_FIXTURE"); fixture && fixture[0]) {
            std::ifstream file(fixture, std::ios::binary | std::ios::ate);
            const std::streamsize row_bytes = (std::streamsize)((size_t)cfg.n_vocab * sizeof(float));
            std::streamsize bytes = 0;
            if (file) bytes = file.tellg();
            const std::streamsize rows = row_bytes > 0 && bytes % row_bytes == 0 ? bytes / row_bytes : 0;
            if (!file || (rows != 1 && rows != 8))
                throw std::runtime_error("mistral5: verify logits fixture must contain one or eight float32 vocabulary rows");
            verify_logits_fixture.resize((size_t)bytes / sizeof(float));
            file.seekg(0);
            file.read(reinterpret_cast<char*>(verify_logits_fixture.data()), bytes);
            if (!file) throw std::runtime_error("mistral5: cannot read verify logits fixture");
            std::fprintf(stderr, "mistral5: WARNING: opt-in %lld-row verify-only logits fixture for directed tests\n",
                         (long long)rows);
        }
        if (const char* delay = std::getenv("STRATA_M5_EMIT_DELAY_MS"); delay && delay[0]) {
            char* end = nullptr;
            const long value = std::strtol(delay, &end, 10);
            if (!end || *end || value < 0 || value > 10000)
                throw std::runtime_error("mistral5: STRATA_M5_EMIT_DELAY_MS must be an integer in 0..10000");
            emit_delay_ms = (int)value;
        }
        if (kv_q8)
            std::fprintf(stderr, "mistral5: Hadamard Q8 target KV/indexer, %zu bytes/token/layer\n",
                         10 * sizeof(M5Q8Group));
        if (const char* packed = std::getenv("STRATA_M5_PACKED_HEAD"); packed && packed[0] && packed[0] != '0')
            packed_head = true;
        if (const char* fh = std::getenv("STRATA_M5_FAST_HEAD"); fh && std::strcmp(fh, "0") == 0)
            fast_head = false;
        if (const char* fw = std::getenv("STRATA_M5_FAST_W32"); fw && std::strcmp(fw, "0") == 0)
            fast_w32 = false;
        if (const char* d = std::getenv("STRATA_M5_DENSE6"); d && *d) {
            if (std::strcmp(d, "0") && std::strcmp(d, "1"))
                throw std::runtime_error("mistral5: STRATA_M5_DENSE6 must be 0 or 1");
            dense6 = *d == '1';
        }
#ifdef STRATA_M5_TURBO

        mul1_wave = mul1_wave && fast_w32;
        std::fprintf(stderr, "mistral5: Turboderp mul1 wave32 projections %s\n", mul1_wave ? "enabled" : "off");
        fast_w32 = false;
        if (cpu_mode == "on") throw std::runtime_error("NemoChonk mul1: use --cpu off or auto");
        cpu_mode = "off";
#endif
        dense6 = dense6 && fast_w32;
        std::fprintf(stderr, "mistral5: dense6 register prefetch %s\n", dense6 ? "enabled" : "off");
        if (const char* mr = std::getenv("STRATA_M5_MOE_MR"); mr && *mr) {
            if (std::strcmp(mr, "0") && std::strcmp(mr, "1"))
                throw std::runtime_error("mistral5: STRATA_M5_MOE_MR must be 0 or 1");
            moe_mr = *mr == '1';
        }
        moe_mr = moe_mr && fast_w32;
        std::fprintf(stderr, "mistral5: grouped multi-row MoE %s\n", moe_mr ? "enabled" : "off");
        if (const char* fk = std::getenv("STRATA_M5_FUSE"); fk && *fk) {
            if (std::strcmp(fk, "0") && std::strcmp(fk, "1"))
                throw std::runtime_error("mistral5: STRATA_M5_FUSE must be 0 or 1");
            fuse_kernels = *fk == '1';
        }
#ifdef STRATA_M5_TURBO
        fuse_kernels = fuse_kernels && mul1_wave;
#else
        fuse_kernels = fuse_kernels && fast_w32;
#endif
        std::fprintf(stderr, "mistral5: decode kernel fusion %s\n", fuse_kernels ? "enabled" : "off");
        if (const char* fp = std::getenv("STRATA_M5_FAST_PF"); fp && std::strcmp(fp, "0") == 0)
            fast_pf = false;
        const char* graph = std::getenv("STRATA_M5_GRAPH");
        if (graph && *graph) {
            if (std::strcmp(graph, "0") && std::strcmp(graph, "1"))
                throw std::runtime_error("mistral5: STRATA_M5_GRAPH must be 0 or 1");
            graph_enabled = *graph == '1';
        }
        if (const char* md = std::getenv("STRATA_M5_MTP_DEPTH"); md && *md) {
            if (md[1] || *md < '1' || *md > '3')
                throw std::runtime_error("mistral5: STRATA_M5_MTP_DEPTH must be 1, 2 or 3");
            mtp_max_drafts = *md - '0';
        }
        mtp_draft_vocab = std::min(cfg.n_vocab, 65536);
        if (const char* mv = std::getenv("STRATA_M5_MTP_VOCAB"); mv && *mv) {
            char* endp = nullptr;
            const long long parsed = std::strtoll(mv, &endp, 10);
            if (!endp || *endp != '\0' || parsed < 32 || parsed > cfg.n_vocab || (parsed % 32) != 0)
                throw std::runtime_error("mistral5: STRATA_M5_MTP_VOCAB must be a multiple of 32 in 32..n_vocab");
            mtp_draft_vocab = (int)parsed;
        }
        if (const char* sm = std::getenv("STRATA_M5_SUFFIX_MIN_MATCH"); sm && *sm) {
            char* endp = nullptr;
            const long long parsed = std::strtoll(sm, &endp, 10);
            if (!endp || *endp != '\0' || parsed < 0 || parsed > 64)
                throw std::runtime_error("mistral5: STRATA_M5_SUFFIX_MIN_MATCH must be in 0..64");
            suffix_min_match = (int)parsed;
        }
        if (const char* mg = std::getenv("STRATA_M5_MTP_GATE"); mg && *mg) {
            if (std::strcmp(mg, "0") && std::strcmp(mg, "1"))
                throw std::runtime_error("mistral5: STRATA_M5_MTP_GATE must be 0 or 1");
            mtp_gate = *mg == '1';
        }
        if (const char* mb = std::getenv("STRATA_M5_MTP_BAR"); mb && *mb) {
            char* endp = nullptr;
            const double parsed = std::strtod(mb, &endp);
            if (!endp || *endp != '\0' || !(parsed >= 0.0 && parsed <= 1.0))
                throw std::runtime_error("mistral5: STRATA_M5_MTP_BAR must be in 0..1");
            mtp_gate_bar = (float)parsed;
        }
        wave_grouped = m5_opt("STRATA_M5_WAVE_GROUPED", true);
#ifdef STRATA_M5_TURBO
        wave_grouped = false;
#endif
        ep_reduce = m5_opt("STRATA_M5_EP_REDUCE", true);
        wave_gdp = m5_opt("STRATA_M5_WAVE_GDP", true);
        gdp_wy = m5_opt("STRATA_M5_GDP_WY", false);
        ep_adapt = m5_opt("STRATA_M5_EP_ADAPT", true);
        batch_head = m5_opt("STRATA_M5_BATCH_HEAD", true);
        dense_p8 = m5_opt("STRATA_M5_DENSE6_P8", true);
        dense_native = m5_opt("STRATA_M5_DENSE6_NATIVE", dense_native);
        batch_dense = m5_opt("STRATA_M5_BATCH_DENSE", true);
        tiled_attn = m5_opt("STRATA_M5_TILED_ATTN", true);
        compact_dsa = m5_opt("STRATA_M5_COMPACT_DSA", true);
        index_append = m5_opt("STRATA_M5_INDEX_APPEND", true);
        conv_reuse = m5_opt("STRATA_M5_CONV_REUSE", true);
        fast_index = m5_opt("STRATA_M5_FAST_INDEX", true);
        adaptive_mtp = m5_opt("STRATA_M5_MTP_ADAPT", false);
        use_draft_policy = m5_opt("STRATA_M5_DRAFT_POLICY", true);
        cache_trace = m5_opt("STRATA_M5_CACHE_TRACE", false);
        auto m5_int_env = [](const char* name, int64_t def, int64_t lo, int64_t hi) -> int64_t {
            const char* v = std::getenv(name);
            if (!v || !*v) return def;
            errno = 0;
            char* endp = nullptr;
            const long long parsed = std::strtoll(v, &endp, 10);
            if (errno == ERANGE || !endp || endp == v || *endp || parsed < lo || parsed > hi)
                throw std::runtime_error(std::string("mistral5: invalid ") + name);
            return (int64_t)parsed;
        };
        prompt_cache_cap = cache_cap >= 0 ? cache_cap : (int)m5_int_env("STRATA_M5_PROMPT_CACHE", 12, 0, 64);
        inject_batch_slot = (int)m5_int_env("STRATA_M5_INJECT_BATCH_SLOT", -1, 0, 3);
        adaptive_chunks = m5_opt("STRATA_M5_ADAPTIVE_CHUNKS", true);
        multi_prefill = m5_opt("STRATA_M5_MULTI_PREFILL", false);
        decode_deadline_ms = m5_opt("STRATA_M5_DECODE_DEADLINE", true)
            ? (int)m5_int_env("STRATA_M5_DECODE_DEADLINE_MS", 200, 1, 10000) : 0;
        hot_kv = m5_opt("STRATA_M5_HOT_KV", true) && compact_dsa && tiled_attn && wmma_dev0_ok;
        prompt_cache_every = cache_every >= 0 ? cache_every : (int)m5_int_env("STRATA_M5_PROMPT_CACHE_EVERY", 4096, 0, 10000000);
        conv_cache_mib = m5_int_env("STRATA_M5_CONV_CACHE_MIB", -1, 0, 1048576);
        conv_cache_slots = (int)m5_int_env("STRATA_M5_CONV_CACHE_SLOTS", 16, 0, 256);
        conv_cache_min_tokens = (int)m5_int_env("STRATA_M5_CONV_CACHE_MIN_TOKENS", 512, 1, 10000000);
        if (const char* q16 = std::getenv("STRATA_M5_PF_Q16"); q16 && std::strcmp(q16, "1") == 0)
            pf_q16 = true;
#ifdef STRATA_M5_TURBO
        pf_q16 = false;
#endif
        if (const char* invariant = std::getenv("STRATA_M5_ROW_INVARIANT");
            invariant && std::strcmp(invariant, "0") == 0) {
            row_invariant = false;
            std::fprintf(stderr, "mistral5: row-invariant tiles disabled; legacy chunk-variant path retained for A/B only\n");
        } else {
            row_invariant = true;
            std::fprintf(stderr, "mistral5: R32 projections with R16/R8 remainders for scalar prefill\n");
        }
        std::fprintf(stderr, "mistral5: direct WMMA prefill %s (STRATA_M5_FAST_PF=0 disables it)\n",
                     fast_pf && (wmma_dev0_ok || wmma_dev1_ok) ? "enabled on eligible devices" : "off");
        const char* profile = std::getenv("STRATA_M5_PROFILE");
        profile_blocks = profile && *profile && *profile != '0';
        if (graph_enabled && (expert_cache_requested || !forced_router_windows_.empty() ||
                              dump_layer0 || !final_logits_dump.empty() || !row_invariant || profile_blocks)) {
            if (graph && *graph)
                throw std::runtime_error("mistral5: STRATA_M5_GRAPH requires normal projections, FP32/Q8 caches, "
                                         "no CPU expert cache, forced routing, profiling or tensor dumps");
            graph_enabled = false;
        }
        std::fprintf(stderr, "mistral5: HIP Graph %s (%s)\n", graph_enabled ? "enabled" : "off",
                     graph && *graph ? "STRATA_M5_GRAPH" : "auto");
        const char* ep = std::getenv("STRATA_M5_EP");
        if (ep && *ep) {
            if (std::strcmp(ep, "1") && std::strcmp(ep, "0"))
                throw std::runtime_error("mistral5: STRATA_M5_EP must be 0 or 1");
            if (std::strcmp(ep, "0") == 0 && peer_dev > 0)
                throw std::runtime_error("mistral5: two-GPU mode only supports expert parallelism (STRATA_M5_EP=0 is removed)");
            expert_parallel = *ep == '1';
        }
        const bool force_ep = ep && *ep == '1';
        expert_parallel = expert_parallel && peer_dev > 0 && peer_p2p_mode && cfg.latent == 768;
        if (peer_dev > 0 && !expert_parallel)
            throw std::runtime_error("mistral5: two-GPU mode requires --peer-p2p on/auto and latent=768 (EP is the only two-GPU mode)");

        int visible = 0;
        CK(cudaGetDeviceCount(&visible));
        if (peer_dev >= 0 && peer_dev < visible) {
            dev_list[1] = peer_dev;
            if (peer_p2p_mode == 0) {
                throw std::runtime_error("mistral5: two-GPU EP mode requires bidirectional peer access (--peer-p2p off is unsupported)");
            } else {
                int can0 = 0, can1 = 0;
                cudaError_t e0 = cudaSuccess, e1 = cudaSuccess;
                CK(cudaSetDevice(dev_list[0]));
                if (cudaDeviceCanAccessPeer(&can0, dev_list[0], dev_list[1]) == cudaSuccess && can0)
                    e0 = cudaDeviceEnablePeerAccess(dev_list[1], 0);
                CK(cudaSetDevice(dev_list[1]));
                if (cudaDeviceCanAccessPeer(&can1, dev_list[1], dev_list[0]) == cudaSuccess && can1)
                    e1 = cudaDeviceEnablePeerAccess(dev_list[0], 0);
                auto enabled = [](cudaError_t e) { return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled; };
                if (!can0 || !can1 || !enabled(e0) || !enabled(e1))
                    throw std::runtime_error("mistral5: EP requires bidirectional peer access; primary->peer can=" +
                        std::to_string(can0) + " " + cudaGetErrorString(e0) + ", peer->primary can=" +
                        std::to_string(can1) + " " + cudaGetErrorString(e1));
                if (e0 != cudaSuccess || e1 != cudaSuccess) (void)cudaGetLastError();
                probe_peer_roundtrip(dev_list[0],dev_list[1],peer_p2p_mode==2);
                peer_ok = true;
            }
            CK(cudaSetDevice(dev_list[0]));
        }
        compute_weights_and_split(force_ep);
        CK(cudaSetDevice(0));
        CK(cudaStreamCreateWithFlags(&stream0, cudaStreamNonBlocking));
        if (n_dev == 2) {
            CK(cudaSetDevice(dev_list[1]));
            CK(cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking));
        }

        for (int i = 0; i < n_dev; ++i) {
            CK(cudaSetDevice(dev_list[i]));
            CK(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
        }
        CK(cudaSetDevice(dev_list[0]));
        pf0 = std::make_unique<strata::prefill::Gemm>();
        {
            CK(cudaSetDevice(dev_list[0]));
            std::string err;
            if (!pf0->init(stream0, 0, err)) throw std::runtime_error("mistral5: " + err);
        }
        if (n_dev == 2) {
            pf2 = std::make_unique<strata::prefill::Gemm>();
            CK(cudaSetDevice(dev_list[1]));
            std::string err;
            if (!pf2->init(stream1, 0, err)) throw std::runtime_error("mistral5: " + err);
            CK(cudaSetDevice(dev_list[0]));
        }
        batch0 = std::make_unique<LoaderBatch>();
        batch0->init(dev_list[0], stream0, 32ull << 20);
        if (n_dev == 2) {
            batch1 = std::make_unique<LoaderBatch>();
            batch1->init(dev_list[1], stream1, 32ull << 20);
        }
        int loan_layer = 0;

        {
            UploadArena& ar = arena0;
            void* p = nullptr;
#ifdef STRATA_M5_TURBO
            if (ck.req("embed_tokens.trellis").shape != std::vector<int64_t>{262144,1164} ||
                ck.req("embed_tokens.signs").shape != std::vector<int64_t>{12,256})
                throw std::runtime_error("unsupported Nano embedding layout");
            upload_raw("embed_tokens.trellis", ar, p); embed_codes = (int8_t*)p;
            upload_raw("embed_tokens.signs", ar, p); embed_scales = (uint16_t*)p;
#else
            upload_raw("tok_embeddings.int8_w32", ar, p); embed_codes = (int8_t*)p;
            upload_raw("tok_embeddings.int8_w32_scales", ar, p); embed_scales = (uint16_t*)p;
#endif
        }

        blocks.resize(cfg.blocks.size());
        gdp_total = 0; dsa_total = 0;
        if (n_dev == 2) {

        }
        int ec_ki1 = 0, ec_nj1 = 0, ec_words1 = 0, ec_ki2 = 0, ec_nj2 = 0, ec_words2 = 0;
        for (int bi = 0; bi < (int)cfg.blocks.size(); ++bi) {
            BlockW& bw = blocks[bi];
            bw.spec = cfg.blocks[bi];
            bw.dev = exec_dev_of_block(bi);
            const int sd = store_dev_of_block(bi);
            UploadArena& stored_ar = arena_of_store(sd);
            const bool cache_block = bi < (int)expert_blocks_.size() && expert_blocks_[bi].active;
            const bool hot_nonmoe_spilled = expert_cache_hot_nonmoe_ &&
                                            expert_cache_num_blocks_ > 0 &&
                                            sd < 0 &&
                                            bw.spec.ffn != 2;

            UploadArena& ar = (cache_block || hot_nonmoe_spilled) ? arena0 : stored_ar;
            UploadArena& expert_ar = cache_block ? stored_ar : ar;
            const std::string pfx = "layers." + std::to_string(bw.spec.sublayer) + ".";
            if (dump_layer0 && dump_dsa_block < 0 && bw.spec.mixer == 2) dump_dsa_block = bi;
            if (bw.spec.mixer != 0) {
                bw.attn_conn = load_conn(pfx + "attention_connection", ar);
                upload_f32_from(pfx + "attention_norm.weight", ar, bw.attn_conn.norm);
            }
            if (bw.spec.mixer == 1) {
                GdpW& g = bw.gdp;
                g.gdp_idx = gdp_total++;
                g.wq = load_exl3(pfx + "attention.wq", ar);
                g.wk = load_exl3(pfx + "attention.wk", ar);
                g.wv = load_exl3(pfx + "attention.wv", ar);
                g.wo_gate = load_exl3(pfx + "attention.wo_gate", ar);

                if (mirror_k && g.wq.nj == 192 && g.wk.nj == 576 && g.wv.nj == 288 && g.wo_gate.nj == 96 &&
                    g.wq.ki == 192 && g.wk.ki == 192 && g.wv.ki == 192 && g.wo_gate.ki == 192 &&
                    g.wq.words == 96 && g.wk.words == 96 && g.wv.words == 96 && g.wo_gate.words == 96)
                    g.peer_k = load_exl3(pfx + "attention.wk", arena1);
                g.wo = load_exl3(pfx + "attention.wo", ar);
                upload_bf16_from(pfx + "attention.w_decay.weight", ar, g.w_decay);
                upload_bf16_from(pfx + "attention.w_beta.weight", ar, g.w_beta);
                upload_f32_from(pfx + "attention.decay.A_log", ar, g.a_log);
                upload_f32_from(pfx + "attention.decay.dt_bias", ar, g.dt_bias);
                upload_f32_from(pfx + "attention.q_conv1d.weight", ar, g.q_conv);
                upload_f32_from(pfx + "attention.k_conv1d.weight", ar, g.k_conv);
                upload_f32_from(pfx + "attention.v_conv1d.weight", ar, g.v_conv);
                upload_f32_from(pfx + "attention.o_norm.weight", ar, g.o_norm);
            }
            if (bw.spec.mixer == 2) {
                DsaW& d = bw.dsa;
                d.dsa_idx = dsa_total++;
                d.wq = load_exl3(pfx + "attention.wq", ar);
                d.wk = load_exl3(pfx + "attention.wk", ar);
                d.wv = load_exl3(pfx + "attention.wv", ar);
                d.wo = load_exl3(pfx + "attention.wo", ar);
                if (bw.spec.has_indexer) {
                    upload_f32_from(pfx + "attention.indexer.q_input_norm.weight", ar, d.idx_qnorm_w);
                    upload_f32_from(pfx + "attention.indexer.q_input_norm.bias", ar, d.idx_qnorm_b);
                    upload_bf16_from(pfx + "attention.indexer.wq_b.weight", ar, d.idx_wq_b);
                    upload_bf16_from(pfx + "attention.indexer.wk.weight", ar, d.idx_wk);
                    upload_f32_from(pfx + "attention.indexer.k_norm.weight", ar, d.idx_knorm_w);
                    upload_f32_from(pfx + "attention.indexer.k_norm.bias", ar, d.idx_knorm_b);
                    upload_bf16_from(pfx + "attention.indexer.weights_proj.weight", ar, d.idx_weigh);
                }
            }
            if (bw.spec.ffn != 0) {
                bw.ffn_conn = load_conn(pfx + "ffn_connection", ar);
                upload_f32_from(pfx + "ffn_norm.weight", ar, bw.ffn_conn.norm);
            }
            if (bw.spec.ffn == 1) {
                bw.dense.w1 = load_exl3(pfx + "ffn.ffn.w1", ar);
                bw.dense.w2 = load_exl3(pfx + "ffn.ffn.w2", ar);
            } else if (bw.spec.ffn == 2) {
                MoeW& m = bw.moe;
                if (bw.spec.shortcut_moe) {
                    upload_f32_from(pfx + "shortcut_moe_pre_norm.weight", ar, bw.shortcut_norm);
                    upload_f32_from(pfx + "shortcut_moe_reader.read_logit", ar, bw.shortcut_read);
                }
                upload_bf16_from(pfx + "gate.weight", ar, m.gate);
                upload_f32_from(pfx + "router_biases", ar, m.router_bias);
                upload_bf16_from(pfx + "routed_expert_down_proj.weight", ar, m.down_proj);
                upload_f32_from(pfx + "routed_expert_norm.weight", ar, m.latent_norm);
                upload_bf16_from(pfx + "routed_expert_up_proj.weight", ar, m.up_proj);
                m.shared_w1 = load_exl3(pfx + "shared_experts.w1", ar);
                m.shared_w2 = load_exl3(pfx + "shared_experts.w2", ar);
                std::vector<Exl3MatDev> h1(cfg.num_experts), h2(cfg.num_experts);
                if (ep_perm_rows) m.loan_layer = loan_layer++;
                for (int e = 0; e < cfg.num_experts; ++e) {
                    const std::string eb = pfx + "experts." + std::to_string(e) + ".";
                    const int d = e < ep_cut_lo ? 0 : 1;
                    const bool backed = ep_perm_rows && e < (d ? ep_cut_hi : ep_cut_lo) &&
                        e >= (d ? ep_cut_hi : ep_cut_lo) - ep_loan_width[d];
                    UploadArena& owner = backed ? ep_loan[d].host : expert_parallel
                        ? (e < ep_cut_lo ? arena0 : (e < ep_cut_hi ? arena1 : arena_host))
                        : expert_ar;
                    MatW w1 = load_exl3(eb + "w1", owner);
                    MatW w2 = load_exl3(eb + "w2", owner);
                    if (e == 0) {
                        m.nj1 = w1.nj; m.ki1 = w1.ki; m.words1 = w1.words;
                        m.nj2 = w2.nj; m.ki2 = w2.ki; m.words2 = w2.words;
                    }
                    h1[e] = w1.dev();
                    h2[e] = w2.dev();
                    if (backed) {
                        auto& loan = ep_loan[d];
                        for (auto* mat : {&h1[e], &h2[e]})
                            relocate_expert(*mat, loan.host.host_base, loan.weights);
                    }
                }
                if (ep_perm_rows) {
                    for (int d : {0, 1}) {
                        auto& loan = ep_loan[d];
                        const size_t off = size_t(m.loan_layer) * loan.stripe;
                        if (loan.host.used != off + loan.stripe)
                            throw std::runtime_error("mistral5: EP loan stripe size mismatch");
                        const size_t bytes = cfg.num_experts * sizeof(Exl3MatDev);
                        auto& store = d ? arena1 : arena0;
                        m.loan_tables[d] = static_cast<Exl3MatDev*>(store.alloc(2 * bytes));
                        const int end = d ? ep_cut_hi : ep_cut_lo;
                        for (int j : {0, 1}) {
                            auto table = j ? h2 : h1;
                            for (int e = end - ep_loan_width[d]; e < end; ++e)
                                relocate_expert(table[e], loan.weights + off, loan.bank(m.loan_layer));
                            batch_of_store(store.dev)->push_bytes(m.loan_tables[d] + j * cfg.num_experts,
                                                                  table.data(), bytes);
                        }
                    }
                }
                void* p = nullptr;
                m.experts_w1 = (Exl3MatDev*)ar.alloc(h1.size() * sizeof(Exl3MatDev), &p);
                if (ar.mapped) std::memcpy(p, h1.data(), h1.size() * sizeof(Exl3MatDev));
                else batch_of_store(ar.dev)->push_bytes(m.experts_w1, h1.data(), h1.size() * sizeof(Exl3MatDev));
                m.experts_w2 = (Exl3MatDev*)ar.alloc(h2.size() * sizeof(Exl3MatDev), &p);
                if (ar.mapped) std::memcpy(p, h2.data(), h2.size() * sizeof(Exl3MatDev));
                else batch_of_store(ar.dev)->push_bytes(m.experts_w2, h2.data(), h2.size() * sizeof(Exl3MatDev));
                if (expert_parallel) {
                    const size_t bytes = h1.size() * sizeof(Exl3MatDev);
                    m.peer_w1 = (Exl3MatDev*)arena1.alloc(bytes);
                    m.peer_w2 = (Exl3MatDev*)arena1.alloc(bytes);
                    batch1->push_bytes(m.peer_w1, h1.data(), bytes);
                    batch1->push_bytes(m.peer_w2, h2.data(), bytes);
                }
                if (cache_block) {
                    if (ec_ki1 == 0) {
                        ec_ki1 = m.ki1; ec_nj1 = m.nj1; ec_words1 = m.words1;
                        ec_ki2 = m.ki2; ec_nj2 = m.nj2; ec_words2 = m.words2;
                    }
                    register_expert_cache_block(bi, bw, m, expert_parallel ? arena_host : expert_ar, h1, h2);
                }
            }
        }
        if (m5_opt("NEMO_PEER_K", false)) {
            int mirrored = 0;
            for (const auto& b : blocks) if (b.spec.mixer == 1 && b.gdp.peer_k.tr) ++mirrored;
            std::fprintf(stderr, "M5EP K mirrors=%d\n", mirrored);
        }
        finalize_expert_cache(arena0, ec_ki1, ec_nj1, ec_words1, ec_ki2, ec_nj2, ec_words2);

        {
            const int sd = store_dev_of_head();
            UploadArena& ar = arena_of_store(sd);
            upload_f32_from("wide_residual_readout.read_logit", ar, final_read);
            upload_f32_from("norm.weight", ar, final_norm);
#ifdef STRATA_M5_TURBO
            turbo_head = load_exl3("output",ar);
            if (turbo_head.ki != 192 || turbo_head.nj != 16384 || turbo_head.words != (cfg.turbo412 ? 80 : 64))
                throw std::runtime_error("unsupported Nano head layout");
            head_rot = (float*)ar.alloc(8*cfg.dim*sizeof(float));
            head_part = (float*)ar.alloc(8*cfg.n_vocab*sizeof(float));
#else
            void* p = nullptr;
            upload_raw("output.int8_w32", ar, p); out_codes = (int8_t*)p;
            upload_raw("output.int8_w32_scales", ar, p); out_scales = (uint16_t*)p;
#endif
        }
        if (use_mtp) load_mtp();
        if (batch0) batch0->flush();
        if (batch1) batch1->flush();
        if (ep_perm_rows) {
            for (int d : {0, 1}) {
                CK(cudaSetDevice(dev_list[d]));
                ep_loan[d].restore(stream_of_dev(dev_list[d]));
            }
            sync_all_devs();
        }

        alloc_workspace(ws0, dev_list[0]);
        if (n_dev == 2) alloc_workspace(ws2, dev_list[1]);
        if (expert_parallel) {
            CK(cudaHostAlloc((void**)&ep_host, 2 * sizeof(M5EpBell), cudaHostAllocPortable));
            for (int i = 0; i < 2; ++i) {
                CK(cudaSetDevice(dev_list[i]));
                auto& bell = i ? ep_peer : ep_main;
                CK(hipExtMallocWithFlags((void**)&bell, sizeof(M5EpBell), hipDeviceMallocUncached));
                CK(cudaMemset(bell, 0, sizeof(M5EpBell)));
            }
        }

        pinned_xfer_bytes = (size_t)std::max(8, prefill_chunk) * cfg.nstreams * cfg.dim * sizeof(float);
        CK(cudaSetDevice(0));
        CK(cudaHostAlloc(&pinned_xfer, pinned_xfer_bytes, cudaHostAllocPortable));

        pinned_token_capacity = (size_t)max_ctx + kPinnedTokenHeadroom;
        CK(cudaHostAlloc((void**)&pinned_tokens, pinned_token_capacity * sizeof(int32_t) * (mtp.loaded ? 2 : 1),
                         cudaHostAllocPortable));
        if (!forced_router_windows_.empty()) {
            const size_t bytes = forced_router_windows_.size() * (size_t)cfg.top_k * sizeof(int32_t);
            CK(cudaHostAlloc(&forced_pinned_router_, bytes, cudaHostAllocPortable));
            for (size_t i = 0; i < forced_router_windows_.size(); ++i)
                std::memcpy((uint8_t*)forced_pinned_router_ + i * (size_t)cfg.top_k * sizeof(int32_t),
                            forced_router_windows_[i].data(), (size_t)cfg.top_k * sizeof(int32_t));
        }

        for (auto& bw : blocks) {
            const int d = bw.dev;
            cudaStream_t st = stream_of_dev(d);
            if (bw.spec.mixer == 1) {
                GdpW& g = bw.gdp;
                CK(cudaSetDevice(d));
                const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
                const size_t q_n = (size_t)cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
                const size_t k_n = q_n * cfg.gdp_nh;
                const size_t v_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1);
                g.ssm_state = (float*)alloc_zero(st, d, ssm_n * 4);
                g.conv_q = (float*)alloc_zero(st, d, q_n * 4);
                g.conv_k = (float*)alloc_zero(st, d, k_n * 4);
                g.conv_v = (float*)alloc_zero(st, d, v_n * 4);
                if (spec_max > 0) {
                    CK(cudaMalloc(&g.snap_ssm, (size_t)8 * ssm_n * 4));
                    CK(cudaMalloc(&g.snap_q, (size_t)8 * q_n * 4));
                    CK(cudaMalloc(&g.snap_k, (size_t)8 * k_n * 4));
                    CK(cudaMalloc(&g.snap_v, (size_t)8 * v_n * 4));
                }
            } else if (bw.spec.mixer == 2) {
                DsaW& dsa = bw.dsa;
                CK(cudaSetDevice(d));
                const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx) ? kv_resident : 0;
                const size_t kv_rows = kv_ring > 0 ? (size_t)kv_ring : (size_t)max_ctx;
                const size_t kv_n = kv_rows * cfg.kv_heads * cfg.head_dim;
                const size_t idx_n = (size_t)max_ctx * cfg.idx_dim;
                if (kv_q8) {
                    CK(cudaMalloc(&dsa.q8_k, kv_n / 64 * sizeof(M5Q8Group)));
                    CK(cudaMalloc(&dsa.q8_v, kv_n / 64 * sizeof(M5Q8Group)));
                    CK(cudaMalloc(&dsa.q8_idx, idx_n / 64 * sizeof(M5Q8Group)));
                } else {
                    CK(cudaMalloc(&dsa.kcache, kv_n * 4));
                    CK(cudaMalloc(&dsa.vcache, kv_n * 4));
                    CK(cudaMalloc(&dsa.idx_kcache, idx_n * 4));
                }
            }
        }
        if (spec_max > 0) {
            for (int di = 0; di < n_dev; ++di) {
                std::vector<M5GdpSnapPtrs> snaps;
                for (auto& bw : blocks) {
                    if (bw.spec.mixer == 1 && bw.dev == dev_list[di]) {
                        GdpW& g = bw.gdp;
                        snaps.push_back(M5GdpSnapPtrs{
                            g.ssm_state, g.snap_ssm,
                            g.conv_q, g.snap_q,
                            g.conv_k, g.snap_k,
                            g.conv_v, g.snap_v,
                        });
                    }
                }
                gdp_snap_count_[di] = (int)snaps.size();
                if (!snaps.empty()) {
                    CK(cudaSetDevice(dev_list[di]));
                    CK(cudaMalloc(&gdp_snap_table_[di], snaps.size() * sizeof(M5GdpSnapPtrs)));
                    CK(cudaMemcpy(gdp_snap_table_[di], snaps.data(), snaps.size() * sizeof(M5GdpSnapPtrs),
                                  cudaMemcpyHostToDevice));
                }
            }
        }
        init_slots();

        {
            const int hd = (n_dev == 2) ? dev_list[1] : dev_list[0];
            CK(cudaSetDevice(hd));
            ws_head_dev_ = hd;
            Workspace& wh = (hd == dev_list[0]) ? ws0 : ws2;
            if (graph_enabled) CK(cudaEventCreateWithFlags(&result_ready, cudaEventDisableTiming));
            CK(cudaMalloc(&wh.logprob_rows, (size_t)8 * sizeof(M5LogprobRecord)));
            CK(cudaHostAlloc((void**)&wh.pinned_logprob_rows,
                             (size_t)8 * sizeof(M5LogprobRecord), cudaHostAllocPortable));
            if (kv_q8) {
                CK(cudaHostAlloc((void**)&pinned_q8_status, 2 * sizeof(int32_t), cudaHostAllocPortable));
                pinned_q8_status[0] = pinned_q8_status[1] = 0;
            }
            CK(cudaMalloc(&wh.logits, (size_t)8 * cfg.n_vocab * 4));
            CK(cudaHostAlloc((void**)&wh.pinned_logits, (size_t)8 * cfg.n_vocab * 4, cudaHostAllocPortable));
            CK(cudaMalloc(&wh.picked, (size_t)(kM5NonfinitePickSlot + 1) * sizeof(int32_t)));
            CK(cudaHostAlloc((void**)&wh.pinned_picked,
                             (size_t)(kM5NonfinitePickSlot + 1) * sizeof(int32_t), cudaHostAllocPortable));
            wh.argmax_scratch = alloc_zero(stream_of_dev(hd), hd,
                                           strata::kernels::argmax_rows_scratch_bytes(8));
            CK(cudaMalloc(&wh.sampler_params, sizeof(strata::kernels::SamplerDeviceParams)));
            CK(cudaHostAlloc((void**)&wh.pinned_sampler_params,
                             sizeof(strata::kernels::SamplerDeviceParams), cudaHostAllocPortable));
            const size_t sampler_bytes = strata::kernels::sampler_graph_scratch_bytes(8, cfg.n_vocab);
            if (sampler_bytes && strata::kernels::sampler_graph_supported(8, cfg.n_vocab))
                CK(cudaMalloc(&wh.sampler_scratch, sampler_bytes));
            if (mtp.loaded && !wh.sampler_scratch)
                throw std::runtime_error("mistral5: native MTP needs the HIP graph sampler");
            wh.topk_off_scratch_bytes = m5_topk_off_scratch_bytes(8, cfg.n_vocab);
            CK(cudaMalloc(&wh.topk_off_scratch, wh.topk_off_scratch_bytes));
            std::fprintf(stderr, "mistral5: true top-k-off sampler scratch: %.1f MiB (8 rows x %d logits)\n",
                         (double)wh.topk_off_scratch_bytes / (1024.0 * 1024.0), cfg.n_vocab);
        }
        if (profile_blocks) {
            prof_begin.resize(blocks.size(), nullptr);
            prof_end.resize(blocks.size(), nullptr);
            for (size_t i = 0; i < blocks.size(); ++i) {
                CK(cudaSetDevice(blocks[i].dev));
                CK(cudaEventCreate(&prof_begin[i]));
                CK(cudaEventCreate(&prof_end[i]));
            }
            CK(cudaSetDevice(ws_head_dev_));
            CK(cudaEventCreate(&prof_head_begin));
            CK(cudaEventCreate(&prof_head_end));
        }
    }

    void alloc_workspace(Workspace& w, int dev) {
        w.dev = dev;
        w.tmax = std::max(8, prefill_chunk);
        w.rmax = w.tmax * cfg.top_k;
        w.max_ctx = max_ctx;
        CK(cudaSetDevice(dev));
        auto A = [&](size_t bytes) -> void* {
            void* p = nullptr; CK(cudaMalloc(&p, bytes ? bytes : 16)); return p;
        };
        const bool is_primary = (dev == dev_list[0]);
        const bool is_ep_peer = (n_dev == 2 && expert_parallel && !is_primary);
        const size_t T = (size_t)w.tmax, R = (size_t)w.rmax, D = (size_t)cfg.dim;
        if (graph_enabled || use_mtp) w.graph_pos = (int*)A(sizeof(int));
        w.xrot_b = (float*)A(8 * 3072 * 4);
        w.xrot_c = (float*)A(8 * 3072 * 4);
        w.xrot_d = (float*)A(8 * 3072 * 4);
        if (pf_q16 && pf_q16_weight_bytes && pf_q16_max_k > 0) {
            w.pf_q16_w_bytes = pf_q16_weight_bytes;
            w.pf_q16_x_stride = pf_q16_max_k;
            w.pf_q16_w = (uint16_t*)A(pf_q16_weight_bytes);
        }
        if (kv_q8) w.q8_status = (int32_t*)A(2*sizeof(int32_t));
        const bool borrow_scores = is_primary && expert_cache_active && prefill_borrow_enabled;
        w.borrow_prefill_ws = borrow_scores;
        w.borrowed_ws_rows = 0;
        const size_t score_rows = is_ep_peer
            ? (size_t)(use_mtp ? 8 : 0)
            : (borrow_scores ? 8ull : (size_t)std::min(64, (int)T));
        w.score_rows_cap = (int)score_rows;
        w.scores_decode = (float*)A(score_rows * (size_t)max_ctx * 4);
        w.scores = w.scores_decode;
#if defined(STRATA_WMMA_GFX11)
        if (kv_q8 && tiled_attn && dev_wmma_ok(dev))
            w.attn_tiles = A(kM5AttnTileBytes);
#endif
        if (is_primary) {
            CK(cudaHostAlloc((void**)&w.pinned_img_embd, (T + 1) * D * sizeof(float), cudaHostAllocPortable));
            CK(cudaHostAlloc((void**)&w.pinned_img_row_idx, (T + 1) * sizeof(int32_t), cudaHostAllocPortable));
        }
        auto mailbox = [&](size_t bytes, bool remote_writer) -> void* {
            if (!expert_parallel || !remote_writer) return A(bytes);
            void* p = nullptr;
            CK(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached));
            CK(cudaMemset(p, 0, bytes));
            return p;
        };
        if (is_ep_peer) {
            w.router_ids = (int32_t*)mailbox(T * cfg.top_k * 4, true);
            w.router_w = (float*)mailbox(T * cfg.top_k * 4, ep_reduce);
            w.latent_in = (float*)mailbox(T * 768 * 4, true);
        }
        if (is_primary && ep_reduce) {
            w.latent_acc = (float*)mailbox(T * 768 * 4, true);
        }
        if (is_primary) {
            w.route_out = (float*)mailbox(R * 768 * 4, true);
        }
        const int T_perm = ep_perm_rows ? ep_perm_rows : (w.borrow_prefill_ws ? 8 : w.tmax);
        w.scratch_perm_bytes = carve_ws(w, nullptr, T_perm, is_primary, is_ep_peer);
        w.scratch_perm = ep_perm_rows ? ep_loan[is_ep_peer].scratch : (uint8_t*)A(w.scratch_perm_bytes);
        carve_ws(w, w.scratch_perm, T_perm, is_primary, is_ep_peer);
        const size_t E = (size_t)cfg.num_experts;
        w.sb_expert = (int32_t*)A(E * 4);
        w.sb_start = (int32_t*)A(E * 4);
        w.sb_rows = (int32_t*)A(E * 4);
        w.sb_count = (int32_t*)A(4);
        w.route_counts = (int32_t*)A(E * 4);
        w.route_cur = (int32_t*)A(E * 4);
        w.mul24_lut = (int8_t*)A(65536);
        std::vector<int8_t> lut(65536);
        for (int stv = 0; stv < 65536; ++stv) {
            const uint32_t x = (uint32_t)stv * 0xDCD12Du;
            const int b = (int)((x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + ((x >> 24) & 255u));
            lut[(size_t)stv] = (int8_t)((b - 509) >> 2);
        }
        CK(cudaMemcpy(w.mul24_lut, lut.data(), 65536, cudaMemcpyHostToDevice));
    }

    bool run_tiled_attention(Workspace& w, cudaStream_t st, const float* q,
        const M5Q8Group* k, const M5Q8Group* v, const int* ids, const int* counts, float* out,
        int rows, const M5Q8Group* gk, const M5Q8Group* gv, int ring, int pos, const int* live,
        int per_slot = 0, int layer = 0, int layers = 0, bool cache_target = false) {
#if defined(STRATA_WMMA_GFX11)
        if (w.attn_tiles) {
            auto* tiles = static_cast<M5AttnTile*>(w.attn_tiles);
            const int window = per_slot ? per_slot : rows;
            const auto* table = per_slot ? d_batch_dsa_table_ : nullptr;
            M5HotPage* pages = nullptr;
            const bool hot = cache_target && hot_kv && ring >= 32 && window <= 8 &&
                (table || live || pos + 8 > ring) && !slots_.empty() && slots_[0].hot;
            if (hot) {
                if (!table) pages = slots_[active_slot_].hot + layer * kM5HotRows;
                k_m5_hot_fill<<<dim3(256, rows/window), 256, 0, st>>>(ids, counts, table,
                    d_batch_meta_, window, layer, layers, ring, pages, gk, gv, pos, live);
            }
            for (int off = 0; off < rows; off += kM5AttnRows) {
                const int r = compact_dsa && !per_slot ? ((rows-1-off)/kM5AttnRows)*kM5AttnRows : off;
                const int n = std::min(rows - r, kM5AttnRows);
                auto launch = [&]<bool Compact, bool Hot>() {
                    k_m5_attn_tile<Compact, Hot><<<dim3(32, n), 256, 0, st>>>(q, k, v, ids, counts, tiles, r,
                        gk, gv, ring, pos, live, window, table, d_batch_meta_, layer, layers, pages);
                };
                if (hot) launch.template operator()<true, true>();
                else if (compact_dsa) launch.template operator()<true, false>();
                else launch.template operator()<false, false>();
                k_m5_attn_merge<<<n * 16, 256, 0, st>>>(tiles, counts + r, out + r * 4096);
            }
            return true;
        }
#endif
        return false;
    }

    bool dev_wmma_ok(int dev) const {
        return dev == dev_list[0] ? wmma_dev0_ok : wmma_dev1_ok;
    }

    void launch_exl3_matvec_xrot(Workspace& w, cudaStream_t st, const MatW& m, const float* xrot, int rows) {
#ifdef STRATA_M5_TURBO
        if (mul1_wave && m.words == 80)
            return mul1_dense<5,4>(st,m,xrot,w.partial,rows,m.nj);
        if (mul1_wave && m.words == 96)
            return mul1_dense<6,4>(st,m,xrot,w.partial,rows,m.nj);
        if (mul1_wave && m.words == 128) {
            if (m.nj <= 192) return mul1_dense<8,8>(st,m,xrot,w.partial,rows,m.nj);
            return mul1_dense<8,4>(st,m,xrot,w.partial,rows,m.nj);
        }
        if (mul1_wave && m.words == 112) {
            if (m.nj <= 192) return mul1_dense<7,8>(st,m,xrot,w.partial,rows,m.nj);
            return mul1_dense<7,4>(st,m,xrot,w.partial,rows,m.nj);
        }
#endif
        const int Kpad = m.ki * 16;
        const int Npad = m.nj * 16;
        if (dense6 && m.words == 96 && rows >= 1 && rows <= 8 && (m.ki % 32) == 0) {
            auto launch = [&]<int R>() {
                if constexpr (R == 3) {
                    if (dense_native) {
                        if (m.nj <= 96 || (dense_p8 && m.nj <= 256))
                            k_m5_dense6<R, 8, true><<<m.nj, 256, 0, st>>>(m.tr, xrot, w.partial, m.ki, m.nj);
                        else
                            k_m5_dense6<R, 4, true><<<m.nj, 128, 0, st>>>(m.tr, xrot, w.partial, m.ki, m.nj);
                        return;
                    }
                }
                if (m.nj <= 96 || (dense_p8 && R >= 3 && m.nj <= 256))
                    k_m5_dense6<R, 8><<<m.nj, 256, 0, st>>>(m.tr, xrot, w.partial, m.ki, m.nj);
                else
                    k_m5_dense6<R, 4><<<m.nj, 128, 0, st>>>(m.tr, xrot, w.partial, m.ki, m.nj);
            };
            switch (rows) {
                case 1: launch.template operator()<1>(); break;
                case 2: launch.template operator()<2>(); break;
                case 3: launch.template operator()<3>(); break;
                case 4: launch.template operator()<4>(); break;
                case 5: launch.template operator()<5>(); break;
                case 6: launch.template operator()<6>(); break;
                case 7: launch.template operator()<7>(); break;
                default: launch.template operator()<8>(); break;
            }
        } else if (fast_w32 && rows >= 1 && rows <= 8 && (m.words == 48 || m.words == 56 || m.words == 96)) {
            auto launch_w32_t1 = [&](auto words_tag) {
                constexpr int W = decltype(words_tag)::value;
                if (m.nj <= 96) {
                    k_exl3_matvec_mul24_w32_t1_sk<W, 8><<<m.nj, 256, 0, st>>>(
                        m.tr, xrot, w.partial, Kpad, Npad, m.nj);
                } else {
                    k_exl3_matvec_mul24_w32_t1_sk<W, 4><<<m.nj, 128, 0, st>>>(
                        m.tr, xrot, w.partial, Kpad, Npad, m.nj);
                }
            };
            auto launch_w32_mr = [&](auto words_tag, auto rows_tag) {
                constexpr int W = decltype(words_tag)::value;
                constexpr int R = decltype(rows_tag)::value;
                if (m.nj <= 96) {
                    k_exl3_matvec_mul24_w32_mr<W, R, 8><<<m.nj, 256, 0, st>>>(
                        m.tr, xrot, w.partial, Kpad, Npad, m.nj);
                } else {
                    k_exl3_matvec_mul24_w32_mr<W, R, 4><<<m.nj, 128, 0, st>>>(
                        m.tr, xrot, w.partial, Kpad, Npad, m.nj);
                }
            };
            if (rows == 1) {
                if (m.words == 48) launch_w32_t1(std::integral_constant<int, 48>{});
                else if (m.words == 56) launch_w32_t1(std::integral_constant<int, 56>{});
                else launch_w32_t1(std::integral_constant<int, 96>{});
            } else if (m.words == 96) {
                switch (rows) {
                    case 2: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 2>{}); break;
                    case 3: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 3>{}); break;
                    case 4: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 4>{}); break;
                    case 5: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 5>{}); break;
                    case 6: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 6>{}); break;
                    case 7: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 7>{}); break;
                    default: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 8>{}); break;
                }
            } else {
                for (int r = 0; r < rows; ++r) {
                    if (m.words == 48)
                        k_exl3_matvec_mul24_w32_t1_sk<48, 4><<<m.nj, 128, 0, st>>>(
                            m.tr, xrot + (size_t)r * Kpad, w.partial + (size_t)r * Npad, Kpad, Npad, m.nj);
                    else
                        k_exl3_matvec_mul24_w32_t1_sk<56, 4><<<m.nj, 128, 0, st>>>(
                            m.tr, xrot + (size_t)r * Kpad, w.partial + (size_t)r * Npad, Kpad, Npad, m.nj);
                }
            }
        } else {
            switch (rows) {
                case 1: k_exl3_matvec_mul24_mr<1><<<m.nj, 256, 0, st>>>(m.tr, xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                case 2: k_exl3_matvec_mul24_mr<2><<<m.nj, 256, 0, st>>>(m.tr, xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                case 3: k_exl3_matvec_mul24_mr<3><<<m.nj, 256, 0, st>>>(m.tr, xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                case 4: k_exl3_matvec_mul24_mr<4><<<m.nj, 256, 0, st>>>(m.tr, xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                case 5: k_exl3_matvec_mul24_mr<5><<<m.nj, 256, 0, st>>>(m.tr, xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                case 6: k_exl3_matvec_mul24_mr<6><<<m.nj, 256, 0, st>>>(m.tr, xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                case 7: k_exl3_matvec_mul24_mr<7><<<m.nj, 256, 0, st>>>(m.tr, xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                default: k_exl3_matvec_mul24_mr<8><<<m.nj, 256, 0, st>>>(m.tr, xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
            }
        }
    }

    void launch_dense6_multi4(cudaStream_t st, int rows,
                              const MatW& m0, const float* x0, float* p0,
                              const MatW& m1, const float* x1, float* p1,
                              const MatW& m2, const float* x2, float* p2,
                              const MatW& m3, const float* x3, float* p3) {
        const dim3 grid((unsigned)(m0.nj + m1.nj + m2.nj + m3.nj));
        if (rows == 3 && dense_native) {
            k_m5_dense6_multi4<3, 4, true><<<grid, 128, 0, st>>>(
                m0.tr, x0, p0, m0.nj, m1.tr, x1, p1, m1.nj,
                m2.tr, x2, p2, m2.nj, m3.tr, x3, p3, m3.nj, m0.ki);
            return;
        }
        auto go = [&]<int R>() {
            if constexpr (R == 8) {
                if (dense_p8) {
                    k_m5_dense6_multi4<R, 8><<<grid, 256, 0, st>>>(
                        m0.tr, x0, p0, m0.nj,
                        m1.tr, x1, p1, m1.nj,
                        m2.tr, x2, p2, m2.nj,
                        m3.tr, x3, p3, m3.nj, m0.ki);
                    return;
                }
            }
            k_m5_dense6_multi4<R><<<grid, 128, 0, st>>>(
                m0.tr, x0, p0, m0.nj,
                m1.tr, x1, p1, m1.nj,
                m2.tr, x2, p2, m2.nj,
                m3.tr, x3, p3, m3.nj, m0.ki);
        };
        switch (rows) {
            case 1: go.template operator()<1>(); break;
            case 2: go.template operator()<2>(); break;
            case 3: go.template operator()<3>(); break;
            case 4: go.template operator()<4>(); break;
            case 5: go.template operator()<5>(); break;
            case 6: go.template operator()<6>(); break;
            case 7: go.template operator()<7>(); break;
            default: go.template operator()<8>(); break;
        }
    }

    void launch_dense6_multi3(cudaStream_t st, int rows,
                              const MatW& m0, const float* x0, float* p0,
                              const MatW& m1, const float* x1, float* p1,
                              const MatW& m2, const float* x2, float* p2) {
        const dim3 grid((unsigned)(m0.nj + m1.nj + m2.nj));
        if (rows == 3 && dense_native && dense_p8) {
            k_m5_dense6_multi3<3, 8, true><<<grid, 256, 0, st>>>(
                m0.tr, x0, p0, m0.nj, m1.tr, x1, p1, m1.nj, m2.tr, x2, p2, m2.nj, m0.ki);
            return;
        }
        auto go = [&]<int R>() {
            if constexpr (R >= 3) {
                if (dense_p8) {
                    k_m5_dense6_multi3<R, 8><<<grid, 256, 0, st>>>(
                        m0.tr, x0, p0, m0.nj,
                        m1.tr, x1, p1, m1.nj,
                        m2.tr, x2, p2, m2.nj, m0.ki);
                    return;
                }
            }
            k_m5_dense6_multi3<R><<<grid, 128, 0, st>>>(
                m0.tr, x0, p0, m0.nj,
                m1.tr, x1, p1, m1.nj,
                m2.tr, x2, p2, m2.nj, m0.ki);
        };
        switch (rows) {
            case 1: go.template operator()<1>(); break;
            case 2: go.template operator()<2>(); break;
            case 3: go.template operator()<3>(); break;
            case 4: go.template operator()<4>(); break;
            case 5: go.template operator()<5>(); break;
            case 6: go.template operator()<6>(); break;
            case 7: go.template operator()<7>(); break;
            default: go.template operator()<8>(); break;
        }
    }

    void linear_exl3_from_xrot(Workspace& w, cudaStream_t st, const MatW& m, const float* xrot, int rows, float* y) {
        const int Npad = m.nj * 16;
        launch_exl3_matvec_xrot(w, st, m, xrot, rows);
        k_exl3_out_h128<<<dim3(Npad / 128, rows), 128, 0, st>>>(
            w.partial, m.svh, y, rows, Npad, Npad, Npad, 1);
    }

    void linear_bf16_dual(Workspace& w, cudaStream_t st,
                          const BF16Mat& ma, int Na, float* ya, bool bf16_a,
                          const BF16Mat& mb, int Nb, float* yb, bool bf16_b,
                          int K, const float* x, int rows, int x_stride) {
        if (!fuse_kernels || rows > 8 || (K != 3072 && K != 768)) {
            linear_bf16(w, st, ma, K, Na, x, rows, x_stride, ya, Na, bf16_a);
            linear_bf16(w, st, mb, K, Nb, x, rows, x_stride, yb, Nb, bf16_b);
            return;
        }
        constexpr int RPB = 4;
        const dim3 grid((unsigned)((Na + RPB - 1) / RPB + (Nb + RPB - 1) / RPB));
        auto launch_bs = [&]<int BS>() {
            if (rows == 1)
                k_m5_bf16_mmvf_dual<BS, 1, RPB><<<grid, BS, 0, st>>>(
                    x, x_stride, ma.w, ya, Na, bf16_a, mb.w, yb, Nb, bf16_b, K, 1);
            else if (rows <= 4)
                k_m5_bf16_mmvf_dual<BS, 4, RPB><<<grid, BS, 0, st>>>(
                    x, x_stride, ma.w, ya, Na, bf16_a, mb.w, yb, Nb, bf16_b, K, rows);
            else
                k_m5_bf16_mmvf_dual<BS, 8, RPB><<<grid, BS, 0, st>>>(
                    x, x_stride, ma.w, ya, Na, bf16_a, mb.w, yb, Nb, bf16_b, K, rows);
        };
        if (K == 768) launch_bs.template operator()<192>();
        else launch_bs.template operator()<256>();
    }

    void linear_exl3(Workspace& w, cudaStream_t st, const MatW& m, const float* x, int rows,
                     int x_stride, float* y) {
        const int Kpad = m.ki * 16;
        const int Npad = m.nj * 16;
        if (rows > w.tmax) throw std::runtime_error("mistral5: rows exceed workspace");
        const size_t q16_bytes = (size_t)Npad * (size_t)Kpad * sizeof(uint16_t);
        const bool use_q16 = !row_invariant && pf_q16 && rows >= 64 && w.pf_q16_x && w.pf_q16_w &&
                             (m.words == 48 || m.words == 56 || m.words == 96) &&
                             q16_bytes <= w.pf_q16_w_bytes && Kpad <= w.pf_q16_x_stride && Npad <= 12288 &&
                             (Kpad & 127) == 0 && (Npad & 127) == 0;
#if defined(STRATA_WMMA_GFX11)
        const bool use_fast_pf = fast_pf && dev_wmma_ok(w.dev) && rows >= 32 &&
#ifdef STRATA_M5_TURBO
                                 (m.words == 80 || m.words == 96 || m.words == 112 || m.words == 128) &&
#else
                                 (m.words == 48 || m.words == 56 || m.words == 96) &&
#endif
                                 (Kpad & 127) == 0 && (Npad & 127) == 0 && (m.nj & 3) == 0;
#else
        const bool use_fast_pf = false;
#endif
        if (use_q16) {
            k_exl3_reconstruct_q16_mul24<<<dim3(m.nj, m.ki), 256, 0, st>>>(
                m.tr, w.pf_q16_w, Kpad, Npad, m.words, m.nj, w.mul24_lut);
            k_rotate_input_f16<<<dim3(Kpad / 128, rows), 128, 0, st>>>(
                x, m.suh, w.pf_q16_x, rows, Kpad, x_stride);
            auto& pf = w.dev == dev_list[0] ? pf0 : pf2;
            if (!pf) throw std::runtime_error("mistral5: prefill GEMM is not initialized");
            pf->f16(w.pf_q16_x, w.pf_q16_w, w.partial, rows, Npad, Kpad, Npad, 0.0f);
#if defined(STRATA_WMMA_GFX11)
        } else if (use_fast_pf) {
            uint16_t* x16 = reinterpret_cast<uint16_t*>(w.xrot);
            k_rotate_input_f16<<<dim3(Kpad / 128, rows), 128, 0, st>>>(
                x, m.suh, x16, rows, Kpad, x_stride);
            auto launch_pf = [&](auto words_tag) {
                constexpr int W = decltype(words_tag)::value;
                if (rows >= 64) {
                    strata::m5_pf::k_m5_exl3_wmma_direct<W, 64><<<dim3(m.nj / 4, (rows + 63) / 64), 128, 0, st>>>(
                        m.tr, x16, w.partial, rows, Kpad, Npad, m.nj);
                } else {
                    strata::m5_pf::k_m5_exl3_wmma_direct<W, 32><<<dim3(m.nj / 4, (rows + 31) / 32), 128, 0, st>>>(
                        m.tr, x16, w.partial, rows, Kpad, Npad, m.nj);
                }
            };
#ifdef STRATA_M5_TURBO
            if (m.words == 80) launch_pf(std::integral_constant<int, 80>{});
            else if (m.words == 96) launch_pf(std::integral_constant<int, 96>{});
            else if (m.words == 128) launch_pf(std::integral_constant<int, 128>{});
            else launch_pf(std::integral_constant<int, 112>{});
#else
            if (m.words == 48) launch_pf(std::integral_constant<int, 48>{});
            else if (m.words == 56) launch_pf(std::integral_constant<int, 56>{});
            else launch_pf(std::integral_constant<int, 96>{});
#endif
#endif
        } else {
            k_rotate_input<<<dim3(Kpad / 128, rows), 128, 0, st>>>(x, m.suh, w.xrot, rows, Kpad, x_stride);
#ifdef STRATA_M5_TURBO
            if (mul1_wave && rows <= 8) launch_exl3_matvec_xrot(w,st,m,w.xrot,rows);
            else
#endif
            if (dense6 && m.words == 96 && rows >= 1 && rows <= 8 && (m.ki % 32) == 0) {
                launch_exl3_matvec_xrot(w, st, m, w.xrot, rows);
            } else if (fast_w32 && rows >= 1 && rows <= 8 && (m.words == 48 || m.words == 56 || m.words == 96)) {
                auto launch_w32_t1 = [&](auto words_tag) {
                    constexpr int W = decltype(words_tag)::value;
                    if (m.nj <= 96) {
                        k_exl3_matvec_mul24_w32_t1_sk<W, 8><<<m.nj, 256, 0, st>>>(
                            m.tr, w.xrot, w.partial, Kpad, Npad, m.nj);
                    } else {
                        k_exl3_matvec_mul24_w32_t1_sk<W, 4><<<m.nj, 128, 0, st>>>(
                            m.tr, w.xrot, w.partial, Kpad, Npad, m.nj);
                    }
                };
                auto launch_w32_mr = [&](auto words_tag, auto rows_tag) {
                    constexpr int W = decltype(words_tag)::value;
                    constexpr int R = decltype(rows_tag)::value;
                    if (m.nj <= 96) {
                        k_exl3_matvec_mul24_w32_mr<W, R, 8><<<m.nj, 256, 0, st>>>(
                            m.tr, w.xrot, w.partial, Kpad, Npad, m.nj);
                    } else {
                        k_exl3_matvec_mul24_w32_mr<W, R, 4><<<m.nj, 128, 0, st>>>(
                            m.tr, w.xrot, w.partial, Kpad, Npad, m.nj);
                    }
                };
                if (rows == 1) {
                    if (m.words == 48) launch_w32_t1(std::integral_constant<int, 48>{});
                    else if (m.words == 56) launch_w32_t1(std::integral_constant<int, 56>{});
                    else launch_w32_t1(std::integral_constant<int, 96>{});
                } else if (m.words == 96) {
                    switch (rows) {
                        case 2: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 2>{}); break;
                        case 3: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 3>{}); break;
                        case 4: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 4>{}); break;
                        case 5: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 5>{}); break;
                        case 6: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 6>{}); break;
                        case 7: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 7>{}); break;
                        default: launch_w32_mr(std::integral_constant<int, 96>{}, std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    for (int r = 0; r < rows; ++r) {
                        if (m.words == 48)
                            k_exl3_matvec_mul24_w32_t1_sk<48, 4><<<m.nj, 128, 0, st>>>(
                                m.tr, w.xrot + (size_t)r * Kpad, w.partial + (size_t)r * Npad, Kpad, Npad, m.nj);
                        else
                            k_exl3_matvec_mul24_w32_t1_sk<56, 4><<<m.nj, 128, 0, st>>>(
                                m.tr, w.xrot + (size_t)r * Kpad, w.partial + (size_t)r * Npad, Kpad, Npad, m.nj);
                    }
                }
            } else if (row_invariant) {
                const int full32 = rows & ~31;
                const int full16 = (rows - full32) & ~15;
                const int tail = rows - full32 - full16;
                if (full32 > 0) {
                    if (n_dev == 2)
                        k_exl3_matvec_mul24_mr32_acc32<<<dim3(m.nj, full32 / 32), 256, 0, st>>>(
                            m.tr, w.xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut);
                    else
                        k_exl3_matvec_mul24_mr32_full<<<dim3(m.nj, full32 / 32), 512, 0, st>>>(
                            m.tr, w.xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut);
                }
                if (full16 > 0)
                    k_exl3_matvec_mul24_mr16_full<<<dim3(m.nj, 1), 256, 0, st>>>(
                        m.tr, w.xrot + (size_t)full32 * Kpad, w.partial + (size_t)full32 * Npad,
                        Kpad, Npad, m.words, m.nj, w.mul24_lut);
                if (tail > 0)
                    k_exl3_matvec_mul24_mr8_bounded<<<dim3(m.nj, (tail + 7) / 8), 256, 0, st>>>(
                        m.tr, w.xrot + (size_t)(full32 + full16) * Kpad,
                        w.partial + (size_t)(full32 + full16) * Npad,
                        tail, Kpad, Npad, m.words, m.nj, w.mul24_lut);
            } else if (rows <= 8) {
                switch (rows) {
                    case 1: k_exl3_matvec_mul24_mr<1><<<m.nj, 256, 0, st>>>(m.tr, w.xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                    case 2: k_exl3_matvec_mul24_mr<2><<<m.nj, 256, 0, st>>>(m.tr, w.xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                    case 3: k_exl3_matvec_mul24_mr<3><<<m.nj, 256, 0, st>>>(m.tr, w.xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                    case 4: k_exl3_matvec_mul24_mr<4><<<m.nj, 256, 0, st>>>(m.tr, w.xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                    case 5: k_exl3_matvec_mul24_mr<5><<<m.nj, 256, 0, st>>>(m.tr, w.xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                    case 6: k_exl3_matvec_mul24_mr<6><<<m.nj, 256, 0, st>>>(m.tr, w.xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                    case 7: k_exl3_matvec_mul24_mr<7><<<m.nj, 256, 0, st>>>(m.tr, w.xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                    default: k_exl3_matvec_mul24_mr<8><<<m.nj, 256, 0, st>>>(m.tr, w.xrot, w.partial, Kpad, Npad, m.words, m.nj, w.mul24_lut); break;
                }
            } else {
                k_exl3_gemm_mul24<<<dim3(m.nj, (rows + 63) / 64), 256, 0, st>>>(
                    m.tr, w.xrot, w.partial, rows, Kpad, Npad, m.words, m.nj, w.mul24_lut);
            }
        }
        k_exl3_out_h128<<<dim3(Npad / 128, rows), 128, 0, st>>>(
            w.partial, m.svh, y, rows, Npad, Npad, Npad, 1);
        if (Npad != m.nj * 16) throw std::runtime_error("mistral5: impossible padded dimension");
    }

    void linear_bf16(Workspace& w, cudaStream_t st, const BF16Mat& m, int K, int N,
                     const float* x, int rows, int x_stride, float* y, int y_stride, bool bf16_out) {
#if defined(STRATA_WMMA_GFX11)
        if (fast_pf && dev_wmma_ok(w.dev) && rows >= 32 && (N & 63) == 0 && (K & 15) == 0 && (x_stride & 3) == 0) {
#ifdef STRATA_M5_TURBO

            auto& handle = w.dev == dev_list[0] ? pf0 : pf2;
            if (lt_bf16 && rows >= 256 && rows <= 2048 && y_stride == N &&
                ((K == 3072 && (N == 128 || N == 512 || N == 768)) || (K == 768 && N == 3072)) &&
                handle && handle->stream() == st) {
                auto* x16 = reinterpret_cast<uint16_t*>(w.xrot);
                k_f32_to_bf16_rows<<<dim3(K / 256, rows), 256, 0, st>>>(x, x16, K, x_stride);
                CK(cudaGetLastError());
                handle->bf16(x16, m.w, y, rows, N, K, y_stride, 0.f, K);
                if (bf16_out) {
                    const int64_t n = int64_t(rows) * N;
                    k_bf16_round_inplace<<<(int)((n + 255) / 256), 256, 0, st>>>(y, n);
                }
                return;
            }
#endif
            const dim3 grid((unsigned)(N / 64), (unsigned)((rows + 63) / 64));
            strata::m5_pf::k_m5_bf16_wmma_f32in<<<grid, 128, 0, st>>>(
                x, x_stride, m.w, y, y_stride, rows, N, K);
            CK(cudaGetLastError());
            if (bf16_out) {
                const int64_t n = (int64_t)rows * N;
                k_bf16_round_inplace<<<(int)((n + 255) / 256), 256, 0, st>>>(y, n);
            }
            return;
        }
#endif
        if (fuse_kernels && rows >= 1 && rows <= 8 && (K == 3072 || K == 768)) {
            constexpr int RPB = 4;
            const dim3 grid((unsigned)((N + RPB - 1) / RPB));
            auto launch_bs = [&]<int BS>() {
                auto launch_nt = [&]<int NT>() {
                    if (bf16_out)
                        k_m5_bf16_mmvf_rows<BS, NT, RPB, true><<<grid, BS, 0, st>>>(x, x_stride, m.w, y, y_stride, K, N, rows);
                    else
                        k_m5_bf16_mmvf_rows<BS, NT, RPB, false><<<grid, BS, 0, st>>>(x, x_stride, m.w, y, y_stride, K, N, rows);
                };
                if (rows == 1) launch_nt.template operator()<1>();
                else if (rows <= 4) launch_nt.template operator()<4>();
                else launch_nt.template operator()<8>();
            };
            if (K == 768) launch_bs.template operator()<192>();
            else launch_bs.template operator()<256>();
            return;
        }
        if (row_invariant) {
            const int full32 = rows & ~31;
            const int full16 = (rows - full32) & ~15;
            const int block_size = m5_mmvf_block_size(K);
            if (full32 > 0) {
                const dim3 grid((unsigned)N, (unsigned)(full32 / 32));
                switch (block_size) {
                    case 32: k_m5_bf16_f32_mmvf_r32<32><<<grid, 32, 0, st>>>(x, x_stride, m.w, y, y_stride, K); break;
                    case 64: k_m5_bf16_f32_mmvf_r32<64><<<grid, 64, 0, st>>>(x, x_stride, m.w, y, y_stride, K); break;
                    case 96: k_m5_bf16_f32_mmvf_r32<96><<<grid, 96, 0, st>>>(x, x_stride, m.w, y, y_stride, K); break;
                    case 128: k_m5_bf16_f32_mmvf_r32<128><<<grid, 128, 0, st>>>(x, x_stride, m.w, y, y_stride, K); break;
                    case 160: k_m5_bf16_f32_mmvf_r32<160><<<grid, 160, 0, st>>>(x, x_stride, m.w, y, y_stride, K); break;
                    case 192: k_m5_bf16_f32_mmvf_r32<192><<<grid, 192, 0, st>>>(x, x_stride, m.w, y, y_stride, K); break;
                    case 224: k_m5_bf16_f32_mmvf_r32<224><<<grid, 224, 0, st>>>(x, x_stride, m.w, y, y_stride, K); break;
                    default: k_m5_bf16_f32_mmvf_r32<256><<<grid, 256, 0, st>>>(x, x_stride, m.w, y, y_stride, K); break;
                }
                CK(cudaGetLastError());
            }
            if (full16 > 0) {
                const dim3 grid((unsigned)N, 1);
                const float* x16 = x + (size_t)full32 * x_stride;
                float* y16 = y + (size_t)full32 * y_stride;
                switch (block_size) {
                    case 32: k_m5_bf16_f32_mmvf_r16<32><<<grid, 32, 0, st>>>(x16, x_stride, m.w, y16, y_stride, K); break;
                    case 64: k_m5_bf16_f32_mmvf_r16<64><<<grid, 64, 0, st>>>(x16, x_stride, m.w, y16, y_stride, K); break;
                    case 96: k_m5_bf16_f32_mmvf_r16<96><<<grid, 96, 0, st>>>(x16, x_stride, m.w, y16, y_stride, K); break;
                    case 128: k_m5_bf16_f32_mmvf_r16<128><<<grid, 128, 0, st>>>(x16, x_stride, m.w, y16, y_stride, K); break;
                    case 160: k_m5_bf16_f32_mmvf_r16<160><<<grid, 160, 0, st>>>(x16, x_stride, m.w, y16, y_stride, K); break;
                    case 192: k_m5_bf16_f32_mmvf_r16<192><<<grid, 192, 0, st>>>(x16, x_stride, m.w, y16, y_stride, K); break;
                    case 224: k_m5_bf16_f32_mmvf_r16<224><<<grid, 224, 0, st>>>(x16, x_stride, m.w, y16, y_stride, K); break;
                    default: k_m5_bf16_f32_mmvf_r16<256><<<grid, 256, 0, st>>>(x16, x_stride, m.w, y16, y_stride, K); break;
                }
                CK(cudaGetLastError());
            }
            for (int row0 = full32 + full16; row0 < rows; row0 += 8) {
                const int tile_rows = std::min(8, rows - row0);
                strata::kernels::bf16_gemv_fp32_mmvf_multi(
                    x + (size_t)row0 * x_stride, x_stride, m.w, y + (size_t)row0 * y_stride,
                    y_stride, K, N, tile_rows, st);
            }
        } else if (rows <= 8) {
            strata::kernels::bf16_gemv_fp32_mmvf_multi(x, x_stride, m.w, y, y_stride, K, N, rows, st);
        } else {

            uint16_t* x16 = reinterpret_cast<uint16_t*>(w.xrot);
            k_f32_to_bf16_rows<<<dim3((K + 255) / 256, rows), 256, 0, st>>>(x, x16, K, x_stride);
            auto& pf = w.dev == dev_list[0] ? pf0 : pf2;
            if (!pf) throw std::runtime_error("mistral5: prefill GEMM is not initialized");
            pf->bf16(x16, m.w, y, rows, N, K, y_stride, 0.0f, K);
        }
        if (bf16_out) {
            const int64_t n = (int64_t)rows * N;
            k_bf16_round_inplace<<<(int)((n + 255) / 256), 256, 0, st>>>(y, n);
        }
    }

    void linear_head(cudaStream_t st, const float* x, int rows, int x_stride, float* logits, int out_vocab = 0) {
        if (rows > 8) throw std::runtime_error("mistral5: lm_head rows > 8");
        const int nv = (out_vocab > 0 && out_vocab < cfg.n_vocab) ? out_vocab : cfg.n_vocab;
#ifdef STRATA_M5_TURBO
        const auto& m = turbo_head;
        k_rotate_input<<<dim3(cfg.dim/128,rows),128,0,st>>>(x,m.suh,head_rot,rows,cfg.dim,x_stride);
        const int groups = (nv + 127) / 128;
        if (mul1_wave && fast_head && cfg.turbo412) mul1_dense<5,1>(st,m,head_rot,head_part,rows,groups*8);
        else if (mul1_wave && fast_head) mul1_dense<4,1>(st,m,head_rot,head_part,rows,groups*8);
        else
        for (int r=0; r<rows; ++r)
            k_exl3_matvec_mul24_mr<1><<<groups*8,256,0,st>>>(
                m.tr,head_rot+r*cfg.dim,head_part+r*cfg.n_vocab,cfg.dim,cfg.n_vocab,m.words,m.nj,nullptr);
        k_exl3_out_h128<<<dim3(groups, rows),128,0,st>>>(head_part,m.svh,logits,rows,cfg.n_vocab,nv,nv,0);
        return;
#endif
        if (fast_head && !packed_head && cfg.dim % 512 == 0 && x_stride % 4 == 0) {
            const dim3 grid((nv + 31) / 32);
            switch (rows) {
                case 1: k_int8_head_vec_t<1><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 2: k_int8_head_vec_t<2><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 3: k_int8_head_vec_t<3><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 4: k_int8_head_vec_t<4><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 5: k_int8_head_vec_t<5><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 6: k_int8_head_vec_t<6><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 7: k_int8_head_vec_t<7><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                default: k_int8_head_vec_t<8><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
            }
            return;
        }
        if (packed_head && cfg.dim % 128 == 0 && x_stride % 4 == 0) {
            const dim3 grid((nv + 31) / 32);
            switch (rows) {
                case 1: k_int8_head_packed_t<1><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 2: k_int8_head_packed_t<2><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 3: k_int8_head_packed_t<3><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 4: k_int8_head_packed_t<4><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 5: k_int8_head_packed_t<5><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 6: k_int8_head_packed_t<6><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                case 7: k_int8_head_packed_t<7><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
                default: k_int8_head_packed_t<8><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
            }
            return;
        }
        const dim3 grid((nv + 7) / 8);
        switch (rows) {
            case 1: k_int8_head_t<1><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
            case 2: k_int8_head_t<2><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
            case 3: k_int8_head_t<3><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
            case 4: k_int8_head_t<4><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
            case 5: k_int8_head_t<5><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
            case 6: k_int8_head_t<6><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
            case 7: k_int8_head_t<7><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
            default: k_int8_head_t<8><<<grid, 256, 0, st>>>(out_codes, out_scales, x, logits, cfg.dim, nv, x_stride, nv); break;
        }
    }

    void cross_copy(Workspace& srcw, int srcd, Workspace& dstw, int dstd, size_t bytes) {
        cudaStream_t ss = stream_of_dev(srcd);
        cudaStream_t ds = stream_of_dev(dstd);
        const int src_slot = srcd == dev_list[0] ? 0 : 1;
        const int dst_slot = dstd == dev_list[0] ? 0 : 1;

        if (peer_ok) {
            CK(cudaSetDevice(srcd));
            CK(cudaEventRecord(ev[src_slot], ss));
            CK(cudaSetDevice(dstd));
            CK(cudaStreamWaitEvent(ds, ev[src_slot], 0));
            CK(cudaMemcpyPeerAsync(dstw.streams, dstd, srcw.streams, srcd, bytes, ds));
            CK(cudaEventRecord(ev[dst_slot], ds));
            CK(cudaSetDevice(srcd));
            CK(cudaStreamWaitEvent(ss, ev[dst_slot], 0));
        } else {
            CK(cudaSetDevice(srcd));
            CK(cudaMemcpyAsync(pinned_xfer, srcw.streams, bytes, cudaMemcpyDeviceToHost, ss));
            CK(cudaEventRecord(ev[src_slot], ss));
            CK(cudaSetDevice(dstd));
            CK(cudaStreamWaitEvent(ds, ev[src_slot], 0));
            CK(cudaMemcpyAsync(dstw.streams, pinned_xfer, bytes, cudaMemcpyHostToDevice, ds));
            CK(cudaEventRecord(ev[dst_slot], ds));
            CK(cudaSetDevice(srcd));
            CK(cudaStreamWaitEvent(ss, ev[dst_slot], 0));
        }
    }

    const void* mapped_host_source(const void* ptr) const {
        if (!expert_source_arena_ || !expert_source_arena_->mapped || !expert_source_arena_->host_base)
            throw std::runtime_error("mistral5: expert cache source is not a populated mapped/RAM arena");
        const void* h = expert_source_arena_->host_of(ptr);
        if (!h) throw std::runtime_error("mistral5: expert cache source pointer is outside the host arena");
        return h;
    }

    bool is_mapped_host_pointer(const void* ptr) const {
        return expert_source_arena_ && expert_source_arena_->host_of(ptr) != nullptr;
    }

    void lru_unlink(int s) {
        const int p = expert_lru_prev_[s];
        const int n = expert_lru_next_[s];
        if (p >= 0) expert_lru_next_[p] = n;
        else expert_lru_head_ = n;
        if (n >= 0) expert_lru_prev_[n] = p;
        else expert_lru_tail_ = p;
        expert_lru_prev_[s] = -1;
        expert_lru_next_[s] = -1;
    }

    void lru_push_front(int s) {
        expert_lru_prev_[s] = -1;
        expert_lru_next_[s] = expert_lru_head_;
        if (expert_lru_head_ >= 0) expert_lru_prev_[expert_lru_head_] = s;
        else expert_lru_tail_ = s;
        expert_lru_head_ = s;
    }

    void lru_touch(int s) {
        if (s == expert_lru_head_) return;
        lru_unlink(s);
        lru_push_front(s);
    }

    void invalidate_expert_slots() {
        const int N = (int)expert_slots_.size();
        for (int s = 0; s < N; ++s) {
            M5ExpertCacheSlot& slot = expert_slots_[s];
            if (slot.block >= 0 && slot.expert >= 0)
                expert_slot_of_key_[(size_t)slot.block * (size_t)cfg.num_experts + (size_t)slot.expert] = -1;
            slot.block = -1;
            slot.expert = -1;
            expert_lru_prev_[s] = -1;
            expert_lru_next_[s] = -1;
        }
        const int A = expert_active_slots_ > 0 ? expert_active_slots_ : N;
        for (int s = 0; s < A; ++s) {
            expert_lru_prev_[s] = s - 1;
            expert_lru_next_[s] = (s + 1 < A) ? s + 1 : -1;
        }
        expert_lru_head_ = A > 0 ? 0 : -1;
        expert_lru_tail_ = A > 0 ? A - 1 : -1;
        std::fill(expert_tmp_stamp_.begin(), expert_tmp_stamp_.end(), 0);
        expert_stamp_cur_ = 0;
        for (size_t bi = 0; bi < expert_blocks_.size(); ++bi) {
            if (!expert_blocks_[bi].active) continue;
            expert_blocks_[bi].host_w1 = expert_blocks_[bi].orig_w1;
            expert_blocks_[bi].host_w2 = expert_blocks_[bi].orig_w2;
            expert_blocks_[bi].desc_dirty = true;
        }
    }

    void reset_expert_cache() {
        if (!expert_cache_requested && !expert_cache_active) return;
        if (expert_cache_active) {
            restore_expert_cache_from_prefill();
            CK(cudaSetDevice(expert_cache_dev_));
            cudaStream_t st = stream_of_dev(expert_cache_dev_);
            CK(cudaStreamSynchronize(st));
            invalidate_expert_slots();
            for (size_t bi = 0; bi < blocks.size(); ++bi) {
                if (bi < expert_blocks_.size() && expert_blocks_[bi].active && expert_blocks_[bi].desc_dirty) {
                    CK(cudaMemcpyAsync(blocks[bi].moe.experts_w1, expert_blocks_[bi].host_w1.data(),
                                       (size_t)cfg.num_experts * sizeof(Exl3MatDev), cudaMemcpyHostToDevice, st));
                    CK(cudaMemcpyAsync(blocks[bi].moe.experts_w2, expert_blocks_[bi].host_w2.data(),
                                       (size_t)cfg.num_experts * sizeof(Exl3MatDev), cudaMemcpyHostToDevice, st));
                    expert_blocks_[bi].desc_dirty = false;
                }
            }
            CK(cudaStreamSynchronize(st));
        }
        routes_cache_hit_ = routes_cache_staged_ = routes_cache_direct_ = routes_cache_cpu_ = 0;
        cache_distinct_experts_ = cache_staged_experts_ = cache_bytes_staged_ = 0;
        cache_fallbacks_ = 0;
    }

    size_t borrow_need_bytes(int rows) const {
        const size_t sc_rows = (size_t)std::min(64, std::max(8, rows));
        const size_t sc_bytes = (sc_rows * (size_t)max_ctx * sizeof(float) + 255ull) & ~255ull;
        if (!ws0.borrow_prefill_ws) return sc_bytes;
        Workspace dummy;
        return strata::kernels::Exl3ArenaLayout::add(sc_bytes, carve_ws(dummy, nullptr, rows, true, false));
    }

    int max_borrow_prefill_rows() const {
        if (!expert_cache_active || !prefill_borrow_enabled) return prefill_chunk;
        const int avail_slots = std::max(0, expert_cache_num_slots_ - kM5MinExpertCacheSlots);
        const size_t avail_bytes = (size_t)avail_slots * expert_cache_layout_.total;
        int lo = 8, hi = std::max(8, prefill_chunk), best = 8;
        if (borrow_need_bytes(hi) <= avail_bytes) return prefill_chunk;
        while (lo <= hi) {
            const int mid = lo + (hi - lo) / 2;
            if (borrow_need_bytes(mid) <= avail_bytes) {
                best = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        if (best >= 64) best &= ~63;
        return std::max(8, std::min(prefill_chunk, best));
    }

    void borrow_expert_cache_for_prefill(int rows) {
        if (!expert_cache_active || !prefill_borrow_enabled || rows <= 8) return;
        const size_t slot_total = expert_cache_layout_.total;
        const size_t need_bytes = borrow_need_bytes(rows);
        if (!slot_total || slot_total % 256 || (size_t)expert_cache_num_slots_ > SIZE_MAX / slot_total)
            throw std::overflow_error("mistral5: invalid expert arena extent");
        int need_slots = (int)std::min<size_t>(expert_cache_num_slots_, 1 + (need_bytes-1)/slot_total);
        const int N = expert_cache_num_slots_;
        if (need_slots > N - kM5MinExpertCacheSlots) need_slots = std::max(0, N - kM5MinExpertCacheSlots);
        if (need_slots <= 0 || (size_t)need_slots * slot_total < need_bytes) {
            if (ws0.borrow_prefill_ws)
                throw std::runtime_error("mistral5: prefill rows exceed borrowable expert cache");
            return;
        }
        if (borrowed_slots_ >= need_slots && (!ws0.borrow_prefill_ws || ws0.borrowed_ws_rows >= rows)) return;
        sync_all_devs();
        const int new_active = N - need_slots;
        auto* base = expert_slots_[new_active].base;
        if ((uintptr_t)base % 256) throw std::runtime_error("mistral5: unaligned expert tail");
        for (int s = new_active; s < N; ++s)
            if (expert_slots_[s].base != base + (size_t)(s-new_active)*slot_total)
                throw std::runtime_error("mistral5: noncontiguous expert tail");
        borrowed_saved_.reserve(N);
        for (int s = new_active; s < expert_active_slots_; ++s) {
            M5ExpertCacheSlot& slot = expert_slots_[s];
            if (slot.block >= 0 && slot.expert >= 0) {
                borrowed_saved_.push_back({slot.block, slot.expert});
                M5ExpertCacheBlockInfo& bi = expert_blocks_[slot.block];
                bi.host_w1[slot.expert] = bi.orig_w1[slot.expert];
                bi.host_w2[slot.expert] = bi.orig_w2[slot.expert];
                bi.desc_dirty = true;
                expert_slot_of_key_[(size_t)slot.block * (size_t)cfg.num_experts + (size_t)slot.expert] = -1;
                slot.block = -1;
                slot.expert = -1;
            }
            lru_unlink(s);
        }
        expert_active_slots_ = new_active;
        borrowed_slots_ = need_slots;
        uint8_t* base_ptr = expert_slots_[new_active].base;
        const int sc_rows = std::min(64, rows);
        const size_t sc_bytes = ((size_t)sc_rows * (size_t)max_ctx * sizeof(float) + 255ull) & ~255ull;
        ws0.scores = (float*)base_ptr;
        ws0.score_rows_cap = sc_rows;
        if (ws0.borrow_prefill_ws) {
            carve_ws(ws0, base_ptr + sc_bytes, rows, true, false);
            ws0.borrowed_ws_rows = rows;
        }
        if (expert_cache_trace)
            std::fprintf(stderr, "M5BORROW lent=%d slots (%.1f MiB) for prefill rows=%d active=%d\n",
                         borrowed_slots_, (double)((size_t)borrowed_slots_ * slot_total) / (1 << 20),
                         rows, expert_active_slots_);
    }

    static void relocate_expert(Exl3MatDev& m, const uint8_t* src, uint8_t* dst) {
        m.trellis = reinterpret_cast<const uint32_t*>(dst + (reinterpret_cast<const uint8_t*>(m.trellis) - src));
        m.suh = reinterpret_cast<const uint16_t*>(dst + (reinterpret_cast<const uint8_t*>(m.suh) - src));
        m.svh = reinterpret_cast<const uint16_t*>(dst + (reinterpret_cast<const uint8_t*>(m.svh) - src));
    }

    void start_ep_prefill() {
        if (!ep_borrowed) {
            sync_all_devs();
            ep_borrowed = true;
            for (int d : {0, 1}) {
                auto& w = d ? ws2 : ws0;
                carve_ws(w, w.scratch_perm, w.tmax, !d, d);
            }
        }
        for (int d : {0, 1}) {
            CK(cudaSetDevice(dev_list[d]));
            ep_loan[d].stage(0);
            ep_loan[d].stage(1);
        }
    }

    void restore_expert_cache_from_prefill() {
        if (ep_borrowed) {

            sync_all_devs();
            for (int d : {0, 1}) {
                CK(cudaSetDevice(dev_list[d]));
                CK(cudaStreamSynchronize(ep_loan[d].dma));
                ep_loan[d].restore(stream_of_dev(dev_list[d]));
                auto& w = d ? ws2 : ws0;
                carve_ws(w, w.scratch_perm, ep_perm_rows, !d, d);
            }
            sync_all_devs();
            ep_borrowed = false;
            CK(cudaSetDevice(0));
        }
        if (!expert_cache_active || borrowed_slots_ <= 0) return;
        try {
            sync_all_devs();
            restore_tail();
            sync_all_devs();
        } catch (...) {
            borrowed_saved_.clear();
            borrowed_slots_ = 0;
            expert_active_slots_ = expert_cache_num_slots_;
            invalidate_expert_slots();
            throw;
        }
    }

    void restore_tail() {
        CK(cudaSetDevice(expert_cache_dev_));
        cudaStream_t st = stream_of_dev(expert_cache_dev_);
        CK(cudaStreamSynchronize(st));
        ws0.scores = ws0.scores_decode;
        ws0.score_rows_cap = 8;
        if (ws0.borrow_prefill_ws) {
            carve_ws(ws0, ws0.scratch_perm, 8, true, false);
            ws0.borrowed_ws_rows = 0;
        }
        const int N = expert_cache_num_slots_;
        const int old_active = expert_active_slots_;
        expert_active_slots_ = N;
        borrowed_slots_ = 0;
        for (int s = old_active; s < N; ++s) {
            expert_slots_[s].block = -1;
            expert_slots_[s].expert = -1;
            lru_push_front(s);
        }
        int s_idx = old_active;
        for (const auto& kv : borrowed_saved_) {
            if (s_idx >= N) break;
            const int bi = kv.first, exp_id = kv.second;
            if (bi < 0 || bi >= (int)expert_blocks_.size() || !expert_blocks_[bi].active) continue;
            if (!expert_blocks_[bi].peer.empty() && expert_blocks_[bi].peer[exp_id]) continue;
            if (expert_slot_of_key_[(size_t)bi * (size_t)cfg.num_experts + (size_t)exp_id] >= 0) continue;
            stage_expert_record(bi, exp_id, s_idx, st);
            M5ExpertCacheBlockInfo& binfo = expert_blocks_[bi];
            binfo.host_w1[exp_id] = expert_slots_[s_idx].w1.dev();
            binfo.host_w2[exp_id] = expert_slots_[s_idx].w2.dev();
            binfo.desc_dirty = true;
            ++s_idx;
        }
        borrowed_saved_.clear();
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            if (bi < expert_blocks_.size() && expert_blocks_[bi].active && expert_blocks_[bi].desc_dirty) {
                CK(cudaMemcpyAsync(blocks[bi].moe.experts_w1, expert_blocks_[bi].host_w1.data(),
                                   (size_t)cfg.num_experts * sizeof(Exl3MatDev), cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(blocks[bi].moe.experts_w2, expert_blocks_[bi].host_w2.data(),
                                   (size_t)cfg.num_experts * sizeof(Exl3MatDev), cudaMemcpyHostToDevice, st));
                expert_blocks_[bi].desc_dirty = false;
            }
        }
    }

    void report_expert_cache() const {
        if (!expert_cache_requested && !expert_cache_active) return;
        const uint64_t total = routes_cache_hit_ + routes_cache_staged_ + routes_cache_direct_ + routes_cache_cpu_;
        const double hit_pct = total ? 100.0 * (double)routes_cache_hit_ / (double)total : 0.0;
        std::fprintf(stderr,
            "M5EXPERTCACHE active=%d blocks=%d slots=%d hit=%llu (%.1f%%) staged=%llu direct=%llu "
            "distinct=%llu staged_experts=%llu bytes_staged=%llu (%.1f MiB) fallbacks=%llu cpu=%llu\n",
            expert_cache_active ? 1 : 0, expert_cache_num_blocks_, expert_cache_num_slots_,
            (unsigned long long)routes_cache_hit_, hit_pct,
            (unsigned long long)routes_cache_staged_, (unsigned long long)routes_cache_direct_,
            (unsigned long long)cache_distinct_experts_, (unsigned long long)cache_staged_experts_,
            (unsigned long long)cache_bytes_staged_, (double)cache_bytes_staged_ / (1 << 20),
            (unsigned long long)cache_fallbacks_, (unsigned long long)routes_cache_cpu_);
    }

    uint64_t stage_expert_record(int bi, int expert, int slot_index, cudaStream_t st) {
        M5ExpertCacheSlot& slot = expert_slots_[slot_index];
        const M5ExpertCacheBlockInfo& binfo = expert_blocks_[bi];
        const Exl3MatDev& src1 = binfo.orig_w1[expert];
        const Exl3MatDev& src2 = binfo.orig_w2[expert];
        const bool contig = binfo.contig[expert] != 0;

        const bool gpu_pinned = !expert_source_arena_ || expert_source_arena_->ptr_is_gpu_pinned(src1.trellis);
        const bool use_bounce = (expert_cache_copy_mode_ == M5ExpertCopyMode::Bounce) || !gpu_pinned;
        uint64_t bytes = 0;
        if (contig && !use_bounce && expert_cache_copy_mode_ == M5ExpertCopyMode::Gpu) {

            k_m5_copy_u4<<<96, 256, 0, st>>>(
                (uint4*)slot.base, (const uint4*)src1.trellis, expert_cache_layout_.total / 16);
            bytes = expert_cache_layout_.total;
        } else if (contig && !use_bounce && expert_cache_copy_mode_ == M5ExpertCopyMode::Dma) {

            const void* host = mapped_host_source(src1.trellis);
            CK(cudaMemcpyAsync(slot.base, host, expert_cache_layout_.total,
                               cudaMemcpyHostToDevice, st));
            bytes = expert_cache_layout_.total;
        } else if (!use_bounce) {
            const void* srcs[6] = {
                src1.trellis, src1.suh, src1.svh,
                src2.trellis, src2.suh, src2.svh,
            };
            for (int i = 0; i < 6; ++i) {
                const size_t n = expert_cache_layout_.bytes[i];
                if (expert_cache_copy_mode_ == M5ExpertCopyMode::Gpu) {
                    const int blocks = (i == 0 || i == 3) ? 96 : 4;
                    k_m5_copy_u4<<<blocks, 256, 0, st>>>(
                        (uint4*)(slot.base + expert_cache_layout_.offset[i]),
                        (const uint4*)srcs[i], n / 16);
                } else {
                    const void* host = mapped_host_source(srcs[i]);
                    CK(cudaMemcpyAsync(slot.base + expert_cache_layout_.offset[i], host, n,
                                       cudaMemcpyHostToDevice, st));
                }
                bytes += n;
            }
        } else {

            const void* srcs[6] = {
                src1.trellis, src1.suh, src1.svh,
                src2.trellis, src2.suh, src2.svh,
            };
            for (int i = 0; i < 6; ++i) {
                const size_t n = expert_cache_layout_.bytes[i];
                const void* host = mapped_host_source(srcs[i]);
                uint8_t* bounce = (uint8_t*)expert_pinned_bounce_ + expert_cache_layout_.offset[i];
                std::memcpy(bounce, host, n);
                CK(cudaMemcpyAsync(slot.base + expert_cache_layout_.offset[i], bounce, n,
                                   cudaMemcpyHostToDevice, st));
                bytes += n;
            }
            CK(cudaStreamSynchronize(st));
        }

        if (slot.block >= 0 && slot.expert >= 0) {
            M5ExpertCacheBlockInfo& old_bi = expert_blocks_[slot.block];
            old_bi.host_w1[slot.expert] = old_bi.orig_w1[slot.expert];
            old_bi.host_w2[slot.expert] = old_bi.orig_w2[slot.expert];
            old_bi.desc_dirty = true;
            expert_slot_of_key_[(size_t)slot.block * (size_t)cfg.num_experts + (size_t)slot.expert] = -1;
        }
        slot.w1.ki = src1.ki; slot.w1.nj = src1.nj; slot.w1.words = src1.words;
        slot.w2.ki = src2.ki; slot.w2.nj = src2.nj; slot.w2.words = src2.words;
        slot.block = bi;
        slot.expert = expert;
        expert_slot_of_key_[(size_t)bi * (size_t)cfg.num_experts + (size_t)expert] = slot_index;
        return bytes;
    }

    void adapt_peer_block(int bi, MoeW& m, cudaStream_t st) {
        auto& b = expert_blocks_[bi];
        const int E = cfg.num_experts;
        if (b.observed < 64) return;
        b.observed = 0;
        std::vector<int32_t> pri(E,-1), peer(E,-1);
        for (int e=0;e<E;++e) {
            if (e<ep_cut_lo || expert_slot_of_key_[(size_t)bi*E+e]>=0) pri[e]=e;
            if (b.peer[e]) peer[e]=e;
        }
        const auto plan = strata::core::peer_adapt_plan(b.usage.data(),pri.data(),peer.data(),1,E);
        for (auto& f : b.usage) f *= 0.5f;
        if (plan.empty()) return;
        const auto [gain,in_layer,in,out] = plan.front();
        const auto& a=b.orig_w1[in]; const auto& c=b.orig_w2[in];
        const auto& p=b.orig_w1[out]; const auto& q=b.orig_w2[out];
        if (a.words!=p.words || c.words!=q.words || a.ki!=p.ki || a.nj!=p.nj ||
            c.ki!=q.ki || c.nj!=q.nj) return;
        const void* ram[] = {a.trellis,a.suh,a.svh,c.trellis,c.suh,c.svh};
        const void* gpu[] = {p.trellis,p.suh,p.svh,q.trellis,q.suh,q.svh};
        std::vector<uint8_t> tmp(expert_cache_layout_.total);
        CK(cudaStreamSynchronize(st));
        CK(cudaSetDevice(dev_list[1]));
        CK(cudaStreamSynchronize(stream1));
        for (int j=0;j<6;++j) {
            auto* host = const_cast<void*>(mapped_host_source(ram[j]));
            const auto bytes = expert_cache_layout_.bytes[j];
            CK(cudaMemcpy(tmp.data(),gpu[j],bytes,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(const_cast<void*>(gpu[j]),host,bytes,cudaMemcpyHostToDevice));
            std::memcpy(host,tmp.data(),bytes);
        }
        std::swap(b.orig_w1[in],b.orig_w1[out]);
        std::swap(b.orig_w2[in],b.orig_w2[out]);
        std::swap(b.host_w1[in],b.host_w1[out]);
        std::swap(b.host_w2[in],b.host_w2[out]);
        std::swap(b.contig[in],b.contig[out]);
        std::swap(b.peer[in],b.peer[out]);

        if (b.pf_table) {
            std::swap(b.pf_table[in],b.pf_table[out]);
            std::swap(b.pf_table[E+in],b.pf_table[E+out]);
        }
        b.desc_dirty=true;
        CK(cudaMemcpy(m.peer_w1,b.orig_w1.data(),E*sizeof(Exl3MatDev),cudaMemcpyHostToDevice));
        CK(cudaMemcpy(m.peer_w2,b.orig_w2.data(),E*sizeof(Exl3MatDev),cudaMemcpyHostToDevice));
        CK(cudaSetDevice(dev_list[0]));
        CK(cudaMemcpyAsync(m.peer_mask,b.peer.data(),E,cudaMemcpyHostToDevice,st));
        if (expert_cache_trace)
            std::fprintf(stderr,"M5EP_ADAPT block=%d in=%d out=%d gain=%.1f\n",bi,in,out,gain);
    }

    bool prepare_expert_cache_window(int bi, BlockW& bw, Workspace& w, cudaStream_t st, int rows,
                                     M5ExpertCacheTokenInfo& info) {
        const int K = cfg.top_k;
        const int R = rows * K;
        const int E = cfg.num_experts;
        const int A = expert_active_slots_ > 0 ? expert_active_slots_ : (int)expert_slots_.size();
        M5ExpertCacheBlockInfo& binfo = expert_blocks_[bi];
        info = M5ExpertCacheTokenInfo{};
        const bool allow_cpu = cold_pool && rows <= 8 && moe_mr && R <= 80;
        if (allow_cpu)
            CK(cudaMemcpyAsync(cold_io,w.latent_in,rows*768*sizeof(float),cudaMemcpyDeviceToHost,st));
        if (binfo.peer.empty())
            CK(cudaMemcpyAsync(expert_pinned_router_, w.router_ids, (size_t)R * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        auto* ids = (int32_t*)expert_pinned_router_;
        const int first = binfo.peer.empty() ? binfo.min_expert_id : ep_cut_lo;
        if (!binfo.peer.empty()) {
            binfo.observed += rows;
            for (int r=0;r<R;++r) {
                const int e=ids[r];
                if (e<0 || e>=E) continue;
                ++binfo.usage[e];
                if (binfo.peer[e]) ids[r]=-1;
            }
        }
        bool cpu_started = false;
        try {
            expert_tmp_unique_.clear();
            expert_tmp_slot_of_u_.clear();
            expert_tmp_hit_of_u_.clear();
            for (int r = 0; r < R; ++r) {
                const int32_t id = ids[r];
                if (id < 0) continue;
                if (id >= E)
                    throw std::runtime_error("mistral5: router ID outside expert cache geometry");
                if (id < first) continue;
                bool dup = false;
                for (int u : expert_tmp_unique_) {
                    if (u == id) { dup = true; break; }
                }
                if (!dup) expert_tmp_unique_.push_back((int)id);
            }
            const size_t n_uniq = expert_tmp_unique_.size();
            info.distinct = n_uniq;
            expert_tmp_slot_of_u_.assign(n_uniq, -1);
            expert_tmp_hit_of_u_.assign(n_uniq, 0);

            const uint64_t stamp = ++expert_stamp_cur_;
            if (stamp == 0) {
                std::fill(expert_tmp_stamp_.begin(), expert_tmp_stamp_.end(), 0);
                expert_stamp_cur_ = 1;
            }
            const uint64_t pin_stamp = expert_stamp_cur_;
            const size_t key_base = (size_t)bi * (size_t)E;

            for (size_t u = 0; u < n_uniq; ++u) {
                const int expert = expert_tmp_unique_[u];
                const int s = expert_slot_of_key_[key_base + (size_t)expert];
                if (s >= 0 && s < A) {
                    expert_tmp_slot_of_u_[u] = s;
                    expert_tmp_hit_of_u_[u] = 1;
                    expert_tmp_stamp_[s] = pin_stamp;
                }
            }

            if (allow_cpu) {
                auto host_matrix = [&](Exl3MatDev m) -> m5cpu::Matrix {
                    return {(const uint32_t*)mapped_host_source(m.trellis),
                            (const uint16_t*)mapped_host_source(m.suh),
                            (const uint16_t*)mapped_host_source(m.svh),m.ki,m.nj,m.words};
                };

                const int misses=(int)std::count(expert_tmp_slot_of_u_.begin(),expert_tmp_slot_of_u_.end(),-1);
                const int budget=cpu_mode=="auto" ? std::min(cpu_limit,misses/cpu_divisor) : cpu_limit;
                for (int u=(int)n_uniq-1; u>=0 && info.cpu<budget; --u) {
                    if (expert_tmp_slot_of_u_[u]>=0) continue;
                    int e=expert_tmp_unique_[u];
                    if (std::count(ids,ids+R,e)!=1) continue;
                    const auto a=binfo.orig_w1[e], b=binfo.orig_w2[e];
                    if (a.ki!=48 || a.nj!=256 || b.ki!=256 || b.nj!=48 ||
                        (a.words!=48 && a.words!=56) || (b.words!=48 && b.words!=56)) continue;
                    int r=(int)(std::find(ids,ids+R,e)-ids);
                    cold_routes[info.cpu]=r;
                    cold_jobs[info.cpu]={host_matrix(a),host_matrix(b),cold_io+768*(r/K),
                                         cold_io+768*(8+info.cpu),clamp_scale};
                    expert_tmp_slot_of_u_[u]=-2;
                    ++info.cpu;
                }
                if (info.cpu) {
                    cold_pool->start(cold_jobs.data(),info.cpu);
                    cpu_started=true;
                }
            }

            for (size_t u = 0; u < n_uniq; ++u) {
                if (expert_tmp_slot_of_u_[u] != -1) continue;
                int victim = expert_lru_tail_;
                while (victim >= 0 && (victim >= A || expert_tmp_stamp_[victim] == pin_stamp))
                    victim = expert_lru_prev_[victim];
                if (victim < 0 || victim >= A) break;
                expert_tmp_stamp_[victim] = pin_stamp;
                expert_tmp_slot_of_u_[u] = victim;
                expert_tmp_hit_of_u_[u] = 0;
                const int exp_id = expert_tmp_unique_[u];
                info.bytes += stage_expert_record(bi, exp_id, victim, st);
                binfo.host_w1[exp_id] = expert_slots_[victim].w1.dev();
                binfo.host_w2[exp_id] = expert_slots_[victim].w2.dev();
                binfo.desc_dirty = true;
                ++info.staged_experts;
            }

            for (size_t u = 0; u < n_uniq; ++u) {
                const int s = expert_tmp_slot_of_u_[u];
                if (s >= 0) lru_touch(s);
            }

            for (int r = 0; r < R; ++r) {
                const int expert = ids[r];
                if (expert < 0) continue;
                if (expert < first) { ++info.hit; continue; }
                int s = -1;
                uint8_t hit = 0;
                for (size_t u = 0; u < n_uniq; ++u) {
                    if (expert_tmp_unique_[u] == expert) {
                        s = expert_tmp_slot_of_u_[u];
                        hit = expert_tmp_hit_of_u_[u];
                        break;
                    }
                }
                if (s == -2) continue;
                if (s < 0) ++info.direct;
                else if (hit) ++info.hit;
                else ++info.staged;
            }
            if (binfo.desc_dirty) {
                CK(cudaMemcpyAsync(bw.moe.experts_w1, binfo.host_w1.data(),
                                   (size_t)E * sizeof(Exl3MatDev), cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(bw.moe.experts_w2, binfo.host_w2.data(),
                                   (size_t)E * sizeof(Exl3MatDev), cudaMemcpyHostToDevice, st));
                binfo.desc_dirty = false;
            }
            if (info.cpu) {
                for (int i=0;i<info.cpu;++i) ids[cold_routes[i]]=-1;
                CK(cudaMemcpyAsync(w.router_ids,ids,R*sizeof(int32_t),cudaMemcpyHostToDevice,st));
            }
            return true;
        } catch (const std::exception& e) {
            if (cpu_started) cold_pool->wait();
            info.cpu=0;
            const cudaError_t sync_error = cudaStreamSynchronize(st);
            if (sync_error != cudaSuccess) {
                (void)cudaGetLastError();
                throw;
            }
            invalidate_expert_slots();
            CK(cudaMemcpyAsync(bw.moe.experts_w1,binfo.host_w1.data(),E*sizeof(Exl3MatDev),cudaMemcpyHostToDevice,st));
            CK(cudaMemcpyAsync(bw.moe.experts_w2,binfo.host_w2.data(),E*sizeof(Exl3MatDev),cudaMemcpyHostToDevice,st));
            binfo.desc_dirty=false;
            info.hit = info.staged = 0;
            info.direct = (uint64_t)R;
            info.fallback = true;
            std::fprintf(stderr, "mistral5: expert cache staging fallback: %s; using host-direct routes\n", e.what());
            return false;
        }
    }

    void account_expert_cache_routes(const M5ExpertCacheTokenInfo& info, int rows = 1) {
        if (!account_routes) return;
        const uint64_t gpu_routes = info.hit + info.staged + info.direct;
        const uint64_t total_r = (uint64_t)rows * (uint64_t)cfg.top_k;
        const uint64_t peer_r = (expert_parallel && total_r > gpu_routes) ? (total_r - gpu_routes) : 0;
        routes_total += total_r;
        routes_cache_hit_ += info.hit;
        routes_cache_staged_ += info.staged;
        routes_cache_direct_ += info.direct;
        routes_cache_cpu_ += info.cpu;
        cache_distinct_experts_ += info.distinct;
        cache_staged_experts_ += info.staged_experts;
        cache_bytes_staged_ += info.bytes;
        if (info.fallback) ++cache_fallbacks_;
        routes_main += info.hit;
        routes_peer += peer_r;
        routes_host += info.staged + info.direct + info.cpu;
    }

    void init_slots() {
        slots_.resize((size_t)parallel_slots);
        const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
        const size_t q_n = (size_t)cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
        const size_t k_n = q_n * cfg.gdp_nh;
        const size_t v_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1);
        const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx) ? kv_resident : 0;
        const size_t kv_rows = kv_ring > 0 ? (size_t)kv_ring : (size_t)max_ctx;
        const size_t kv_n = kv_rows * cfg.kv_heads * cfg.head_dim;
        const size_t idx_n = (size_t)max_ctx * cfg.idx_dim;
        const size_t gtt_per_dsa = ((size_t)max_ctx * cfg.kv_heads * cfg.head_dim / 64 * sizeof(M5Q8Group) + 255) & ~(size_t)255;
        gtt_kv_bytes_ = 0;
        size_t vram_ring_bytes = 0;
        for (int s = 0; s < parallel_slots; ++s) {
            M5SlotState& sl = slots_[s];
            sl.gdp.resize((size_t)gdp_total);
            sl.dsa.resize((size_t)dsa_total);
            if (kv_ring > 0 && dsa_total > 0) {
                if (hot_kv && kv_ring >= 32) {
                    CK(cudaSetDevice(dev_list[0]));
                    CK(cudaMalloc(&sl.hot, (size_t)dsa_total * kM5HotRows * sizeof(M5HotPage)));
                    invalidate_hot(s);
                }
                const size_t need = (size_t)dsa_total * 2 * gtt_per_dsa;
                sl.gtt_target.alloc(need, dev_list[0], gtt_kv_bytes_ + arena_host.gpu_reg_bytes +
                                    ep_loan[0].host.cap + ep_loan[1].host.cap);
                gtt_kv_bytes_ += need;
            }
            for (const auto& bw : blocks) {
                if (bw.spec.mixer == 1) {
                    const int gi = bw.gdp.gdp_idx;
                    auto& gb = sl.gdp[gi];
                    gb.dev = bw.dev;
                    if (s == 0) {
                        gb.ssm = bw.gdp.ssm_state; gb.cq = bw.gdp.conv_q;
                        gb.ck = bw.gdp.conv_k; gb.cv = bw.gdp.conv_v;
                    } else {
                        CK(cudaSetDevice(bw.dev));
                        cudaStream_t st = stream_of_dev(bw.dev);
                        gb.ssm = (float*)alloc_zero(st, bw.dev, ssm_n * 4);
                        gb.cq = (float*)alloc_zero(st, bw.dev, q_n * 4);
                        gb.ck = (float*)alloc_zero(st, bw.dev, k_n * 4);
                        gb.cv = (float*)alloc_zero(st, bw.dev, v_n * 4);
                    }
                } else if (bw.spec.mixer == 2) {
                    const int di = bw.dsa.dsa_idx;
                    auto& db = sl.dsa[di];
                    db.dev = bw.dev;
                    if (s == 0) {
                        db.q8_k = bw.dsa.q8_k; db.q8_v = bw.dsa.q8_v; db.q8_idx = bw.dsa.q8_idx;
                        db.kcache = bw.dsa.kcache; db.vcache = bw.dsa.vcache; db.idx_kcache = bw.dsa.idx_kcache;
                    } else {
                        CK(cudaSetDevice(bw.dev));
                        if (kv_q8) {
                            CK(cudaMalloc(&db.q8_k, kv_n / 64 * sizeof(M5Q8Group)));
                            CK(cudaMalloc(&db.q8_v, kv_n / 64 * sizeof(M5Q8Group)));
                            CK(cudaMalloc(&db.q8_idx, idx_n / 64 * sizeof(M5Q8Group)));
                        } else {
                            CK(cudaMalloc(&db.kcache, kv_n * 4));
                            CK(cudaMalloc(&db.vcache, kv_n * 4));
                            CK(cudaMalloc(&db.idx_kcache, idx_n * 4));
                        }
                    }
                    if (kv_ring > 0) {
                        uint8_t* gbase = (uint8_t*)sl.gtt_target.dev + (size_t)di * 2 * gtt_per_dsa;
                        uint8_t* hbase = (uint8_t*)sl.gtt_target.host + (size_t)di * 2 * gtt_per_dsa;
                        db.gtt_k = (M5Q8Group*)gbase;
                        db.gtt_v = (M5Q8Group*)(gbase + gtt_per_dsa);
                        db.gtt_k_host = hbase;
                        db.gtt_v_host = hbase + gtt_per_dsa;
                        vram_ring_bytes += 2 * (kv_n / 64 * sizeof(M5Q8Group));
                    }
                }
            }
            if (mtp.loaded) {
                if (kv_ring > 0) {
                    const size_t need = 2 * gtt_per_dsa;
                    sl.gtt_mtp.alloc(need, mtp.dev, gtt_kv_bytes_ + arena_host.gpu_reg_bytes +
                                     ep_loan[0].host.cap + ep_loan[1].host.cap);
                    gtt_kv_bytes_ += need;
                    uint8_t* gbase = (uint8_t*)sl.gtt_mtp.dev;
                    uint8_t* hbase = (uint8_t*)sl.gtt_mtp.host;
                    sl.mtp_gtt_k = (M5Q8Group*)gbase;
                    sl.mtp_gtt_v = (M5Q8Group*)(gbase + gtt_per_dsa);
                    sl.mtp_gtt_k_host = hbase;
                    sl.mtp_gtt_v_host = hbase + gtt_per_dsa;
                    vram_ring_bytes += 2 * (kv_n / 64 * sizeof(M5Q8Group));
                }
                if (s == 0) {
                    sl.mtp_q8_k = mtp.q8_k; sl.mtp_q8_v = mtp.q8_v; sl.mtp_q8_idx = mtp.q8_idx;
                    sl.mtp_kcache = mtp.dsa.kcache; sl.mtp_vcache = mtp.dsa.vcache; sl.mtp_idx_kcache = mtp.dsa.idx_kcache;
                    sl.mtp_last_h = mtp.last_target_h;
                } else {
                    CK(cudaSetDevice(mtp.dev));
                    if (kv_q8) {
                        CK(cudaMalloc(&sl.mtp_q8_k, kv_n / 64 * sizeof(M5Q8Group)));
                        CK(cudaMalloc(&sl.mtp_q8_v, kv_n / 64 * sizeof(M5Q8Group)));
                        CK(cudaMalloc(&sl.mtp_q8_idx, idx_n / 64 * sizeof(M5Q8Group)));
                    } else {
                        CK(cudaMalloc(&sl.mtp_kcache, kv_n * 4));
                        CK(cudaMalloc(&sl.mtp_vcache, kv_n * 4));
                        CK(cudaMalloc(&sl.mtp_idx_kcache, idx_n * 4));
                    }
                    CK(cudaMalloc(&sl.mtp_last_h, (size_t)cfg.dim * sizeof(float)));
                }
            }
            if (spec_max > 0) {
                if (s == 0) {
                    sl.snap_table[0] = gdp_snap_table_[0];
                    sl.snap_table[1] = gdp_snap_table_[1];
                } else {
                    for (int di = 0; di < n_dev; ++di) {
                        std::vector<M5GdpSnapPtrs> snaps;
                        for (auto& bw : blocks) {
                            if (bw.spec.mixer == 1 && bw.dev == dev_list[di]) {
                                const auto& gb = sl.gdp[bw.gdp.gdp_idx];
                                snaps.push_back(M5GdpSnapPtrs{
                                    gb.ssm, bw.gdp.snap_ssm,
                                    gb.cq, bw.gdp.snap_q,
                                    gb.ck, bw.gdp.snap_k,
                                    gb.cv, bw.gdp.snap_v,
                                });
                            }
                        }
                        if (!snaps.empty()) {
                            CK(cudaSetDevice(dev_list[di]));
                            CK(cudaMalloc(&sl.snap_table[di], snaps.size() * sizeof(M5GdpSnapPtrs)));
                            CK(cudaMemcpy(sl.snap_table[di], snaps.data(), snaps.size() * sizeof(M5GdpSnapPtrs),
                                          cudaMemcpyHostToDevice));
                        }
                    }
                }
            }
        }
        active_slot_ = -1;
        bind_slot(0);
        if (parallel_slots >= 2) {
            CK(cudaSetDevice(dev_list[0]));
            if (gdp_total > 0) {
                std::vector<M5BatchGdpPtrs> hg((size_t)parallel_slots * (size_t)gdp_total);
                for (int s = 0; s < parallel_slots; ++s) {
                    for (int gi = 0; gi < gdp_total; ++gi) {
                        const auto& gb = slots_[s].gdp[gi];
                        hg[(size_t)s * (size_t)gdp_total + (size_t)gi] = M5BatchGdpPtrs{gb.ssm, gb.cq, gb.ck, gb.cv};
                    }
                }
                CK(cudaMalloc(&d_batch_gdp_table_, hg.size() * sizeof(M5BatchGdpPtrs)));
                CK(cudaMemcpy(d_batch_gdp_table_, hg.data(), hg.size() * sizeof(M5BatchGdpPtrs), cudaMemcpyHostToDevice));
            }
            if (dsa_total > 0) {
                std::vector<M5BatchDsaPtrs> hd((size_t)parallel_slots * (size_t)dsa_total);
                for (int s = 0; s < parallel_slots; ++s) {
                    for (int di = 0; di < dsa_total; ++di) {
                        const auto& db = slots_[s].dsa[di];
                        hd[(size_t)s * (size_t)dsa_total + (size_t)di] = M5BatchDsaPtrs{
                            db.q8_k, db.q8_v, db.q8_idx, db.gtt_k, db.gtt_v,
                            db.kcache, db.vcache, db.idx_kcache,
                            slots_[s].hot ? slots_[s].hot + di*kM5HotRows : nullptr};
                    }
                }
                CK(cudaMalloc(&d_batch_dsa_table_, hd.size() * sizeof(M5BatchDsaPtrs)));
                CK(cudaMemcpy(d_batch_dsa_table_, hd.data(), hd.size() * sizeof(M5BatchDsaPtrs), cudaMemcpyHostToDevice));
            }
            CK(cudaMalloc(&d_batch_meta_, sizeof(M5BatchMeta)));
            CK(cudaHostAlloc((void**)&pinned_batch_meta_, sizeof(M5BatchMeta), cudaHostAllocPortable));
            std::memset(pinned_batch_meta_, 0, sizeof(M5BatchMeta));
        }
        if (kv_ring > 0) {
            std::fprintf(stderr,
                "M5KV_RESIDENT window=%d max_ctx=%d slots=%d vram_ring=%.2f GiB gtt_kv=%.2f GiB\n",
                kv_ring, max_ctx, parallel_slots,
                (double)vram_ring_bytes / (double)(1 << 30),
                (double)gtt_kv_bytes_ / (double)(1 << 30));
        }
    }

    void invalidate_hot(int slot) {
        if (!slots_[slot].hot) return;
        CK(cudaSetDevice(dev_list[0]));
        CK(cudaMemsetAsync(slots_[slot].hot, 0xff,
            (size_t)dsa_total * kM5HotRows * sizeof(M5HotPage), stream0));
    }

    void bind_slot(int s) {
        if (s < 0 || s >= (int)slots_.size()) return;
        if (active_slot_ == s) return;
        const M5SlotState& sl = slots_[s];
        for (auto& bw : blocks) {
            if (bw.spec.mixer == 1) {
                const auto& gb = sl.gdp[bw.gdp.gdp_idx];
                bw.gdp.ssm_state = gb.ssm; bw.gdp.conv_q = gb.cq;
                bw.gdp.conv_k = gb.ck; bw.gdp.conv_v = gb.cv;
            } else if (bw.spec.mixer == 2) {
                const auto& db = sl.dsa[bw.dsa.dsa_idx];
                bw.dsa.q8_k = db.q8_k; bw.dsa.q8_v = db.q8_v; bw.dsa.q8_idx = db.q8_idx;
                bw.dsa.gtt_k = db.gtt_k; bw.dsa.gtt_v = db.gtt_v;
                bw.dsa.kcache = db.kcache; bw.dsa.vcache = db.vcache; bw.dsa.idx_kcache = db.idx_kcache;
            }
        }
        if (mtp.loaded) {
            mtp.q8_k = sl.mtp_q8_k; mtp.q8_v = sl.mtp_q8_v; mtp.q8_idx = sl.mtp_q8_idx;
            mtp.gtt_k = sl.mtp_gtt_k; mtp.gtt_v = sl.mtp_gtt_v;
            mtp.dsa.kcache = sl.mtp_kcache; mtp.dsa.vcache = sl.mtp_vcache; mtp.dsa.idx_kcache = sl.mtp_idx_kcache;
            mtp.last_target_h = sl.mtp_last_h;
        }
        for (int di = 0; di < n_dev; ++di) gdp_snap_table_[di] = sl.snap_table[di];
        active_slot_ = s;
    }

    void copy_slot(int dst, int src, int n_tokens) {
        if (dst == src) return;
        invalidate_hot(dst);
        const M5SlotState& a = slots_[src];
        M5SlotState& b = slots_[dst];
        b.kv_generation = a.kv_generation;
        b.unchanged = std::min(a.unchanged,(size_t)n_tokens);
        const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
        const size_t q_n = (size_t)cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
        const size_t k_n = q_n * cfg.gdp_nh;
        const size_t v_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1);
        for (size_t gi = 0; gi < a.gdp.size(); ++gi) {
            CK(cudaSetDevice(a.gdp[gi].dev));
            cudaStream_t st = stream_of_dev(a.gdp[gi].dev);
            CK(cudaMemcpyAsync(b.gdp[gi].ssm, a.gdp[gi].ssm, ssm_n * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(b.gdp[gi].cq, a.gdp[gi].cq, q_n * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(b.gdp[gi].ck, a.gdp[gi].ck, k_n * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(b.gdp[gi].cv, a.gdp[gi].cv, v_n * 4, cudaMemcpyDeviceToDevice, st));
        }
        if (n_tokens > 0) {
            const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx) ? kv_resident : 0;
            const size_t ring_toks = kv_ring > 0 ? (size_t)std::min(n_tokens, kv_ring) : (size_t)n_tokens;
            const size_t kv_ring_t = ring_toks * cfg.kv_heads * cfg.head_dim;
            const size_t kv_t = (size_t)n_tokens * cfg.kv_heads * cfg.head_dim;
            const size_t idx_t = (size_t)n_tokens * cfg.idx_dim;
            for (size_t di = 0; di < a.dsa.size(); ++di) {
                CK(cudaSetDevice(a.dsa[di].dev));
                cudaStream_t st = stream_of_dev(a.dsa[di].dev);
                if (kv_q8) {
                    CK(cudaMemcpyAsync(b.dsa[di].q8_k, a.dsa[di].q8_k, kv_ring_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(b.dsa[di].q8_v, a.dsa[di].q8_v, kv_ring_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(b.dsa[di].q8_idx, a.dsa[di].q8_idx, idx_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, st));
                    if (kv_ring > 0 && a.dsa[di].gtt_k && b.dsa[di].gtt_k) {
                        CK(cudaMemcpyAsync(b.dsa[di].gtt_k, a.dsa[di].gtt_k, kv_t / 64 * sizeof(M5Q8Group), cudaMemcpyDefault, st));
                        CK(cudaMemcpyAsync(b.dsa[di].gtt_v, a.dsa[di].gtt_v, kv_t / 64 * sizeof(M5Q8Group), cudaMemcpyDefault, st));
                    }
                } else {
                    CK(cudaMemcpyAsync(b.dsa[di].kcache, a.dsa[di].kcache, kv_t * 4, cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(b.dsa[di].vcache, a.dsa[di].vcache, kv_t * 4, cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(b.dsa[di].idx_kcache, a.dsa[di].idx_kcache, idx_t * 4, cudaMemcpyDeviceToDevice, st));
                }
            }
            if (mtp.loaded) {
                CK(cudaSetDevice(mtp.dev));
                cudaStream_t hst = stream_of_dev(mtp.dev);
                if (kv_q8) {
                    CK(cudaMemcpyAsync(b.mtp_q8_k, a.mtp_q8_k, kv_ring_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, hst));
                    CK(cudaMemcpyAsync(b.mtp_q8_v, a.mtp_q8_v, kv_ring_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, hst));
                    CK(cudaMemcpyAsync(b.mtp_q8_idx, a.mtp_q8_idx, idx_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, hst));
                    if (kv_ring > 0 && a.mtp_gtt_k && b.mtp_gtt_k) {
                        CK(cudaMemcpyAsync(b.mtp_gtt_k, a.mtp_gtt_k, kv_t / 64 * sizeof(M5Q8Group), cudaMemcpyDefault, hst));
                        CK(cudaMemcpyAsync(b.mtp_gtt_v, a.mtp_gtt_v, kv_t / 64 * sizeof(M5Q8Group), cudaMemcpyDefault, hst));
                    }
                } else {
                    CK(cudaMemcpyAsync(b.mtp_kcache, a.mtp_kcache, kv_t * 4, cudaMemcpyDeviceToDevice, hst));
                    CK(cudaMemcpyAsync(b.mtp_vcache, a.mtp_vcache, kv_t * 4, cudaMemcpyDeviceToDevice, hst));
                    CK(cudaMemcpyAsync(b.mtp_idx_kcache, a.mtp_idx_kcache, idx_t * 4, cudaMemcpyDeviceToDevice, hst));
                }
                CK(cudaMemcpyAsync(b.mtp_last_h, a.mtp_last_h, (size_t)cfg.dim * sizeof(float), cudaMemcpyDeviceToDevice, hst));
            }
        }
        for (int i = 0; i < n_dev; ++i) {
            CK(cudaSetDevice(dev_list[i]));
            CK(cudaStreamSynchronize(stream_of_dev(dev_list[i])));
        }
        b.held_ids = a.held_ids;
        b.held_imgs = a.held_imgs;
        b.held_mtp_valid = a.held_mtp_valid;
        b.checks.clear();
        for (const auto& c : a.checks) {
            if ((int)c.ids.size() <= n_tokens) b.checks.push_back(c);
        }
    }

    static uint64_t m5_fnv1a64(const void* data, size_t n, uint64_t h = 14695981039346656037ull) {
        const uint8_t* p = (const uint8_t*)data;
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
        return h;
    }

    size_t gdp_pack_floats() const {
        const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
        const size_t q_n = (size_t)cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
        const size_t k_n = q_n * cfg.gdp_nh;
        const size_t v_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1);
        return (size_t)cfg.n_gdp * (ssm_n + q_n + k_n + v_n);
    }

    void sync_all_devs() {
        for (int i = 0; i < n_dev; ++i) {
            CK(cudaSetDevice(dev_list[i]));
            CK(cudaStreamSynchronize(stream_of_dev(dev_list[i])));
        }
    }

    void refresh_kv_ring(int slot, int n_tokens) {
        if (!kv_q8 || n_tokens <= 0) return;
        const int kv_ring = (kv_resident > 0 && kv_resident < max_ctx) ? kv_resident : 0;
        if (kv_ring <= 0) return;
        const M5SlotState& sl = slots_[slot];
        const int r0 = std::max(0, n_tokens - kv_ring);
        const int len = n_tokens - r0;
        const int ring_off = r0 % kv_ring;
        const int first = std::min(len, kv_ring - ring_off);
        const int second = len - first;
        const size_t row_bytes = (size_t)cfg.kv_heads * cfg.head_dim / 64 * sizeof(M5Q8Group);
        for (size_t di = 0; di < sl.dsa.size(); ++di) {
            const auto& db = sl.dsa[di];
            if (!db.gtt_k_host || !db.gtt_v_host) continue;
            CK(cudaSetDevice(db.dev));
            cudaStream_t st = stream_of_dev(db.dev);
            CK(cudaMemcpyAsync((uint8_t*)db.q8_k + (size_t)ring_off * row_bytes,
                               db.gtt_k_host + (size_t)r0 * row_bytes,
                               (size_t)first * row_bytes, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync((uint8_t*)db.q8_v + (size_t)ring_off * row_bytes,
                               db.gtt_v_host + (size_t)r0 * row_bytes,
                               (size_t)first * row_bytes, cudaMemcpyHostToDevice, st));
            if (second > 0) {
                CK(cudaMemcpyAsync(db.q8_k,
                                   db.gtt_k_host + (size_t)(r0 + first) * row_bytes,
                                   (size_t)second * row_bytes, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(db.q8_v,
                                   db.gtt_v_host + (size_t)(r0 + first) * row_bytes,
                                   (size_t)second * row_bytes, cudaMemcpyHostToDevice, st));
            }
        }
        if (mtp.loaded && sl.mtp_gtt_k_host && sl.mtp_gtt_v_host) {
            CK(cudaSetDevice(mtp.dev));
            cudaStream_t hst = stream_of_dev(mtp.dev);
            CK(cudaMemcpyAsync((uint8_t*)sl.mtp_q8_k + (size_t)ring_off * row_bytes,
                               sl.mtp_gtt_k_host + (size_t)r0 * row_bytes,
                               (size_t)first * row_bytes, cudaMemcpyHostToDevice, hst));
            CK(cudaMemcpyAsync((uint8_t*)sl.mtp_q8_v + (size_t)ring_off * row_bytes,
                               sl.mtp_gtt_v_host + (size_t)r0 * row_bytes,
                               (size_t)first * row_bytes, cudaMemcpyHostToDevice, hst));
            if (second > 0) {
                CK(cudaMemcpyAsync(sl.mtp_q8_k,
                                   sl.mtp_gtt_k_host + (size_t)(r0 + first) * row_bytes,
                                   (size_t)second * row_bytes, cudaMemcpyHostToDevice, hst));
                CK(cudaMemcpyAsync(sl.mtp_q8_v,
                                   sl.mtp_gtt_v_host + (size_t)(r0 + first) * row_bytes,
                                   (size_t)second * row_bytes, cudaMemcpyHostToDevice, hst));
            }
        }
    }

    M5Checkpoint capture_checkpoint(int slot, const std::vector<int32_t>& ids,
                                    const std::vector<std::pair<int32_t, uint64_t>>& imgs,
                                    bool mtp_valid, bool pinned) {
        sync_all_devs();
        M5Checkpoint c;
        c.ids = ids;
        c.imgs = imgs;
        c.mtp_valid = mtp_valid;
        c.pinned = pinned;
        c.used = ++ckpt_clock_;
        const M5SlotState& sl = slots_[slot];
        const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
        const size_t q_n = (size_t)cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
        const size_t k_n = q_n * cfg.gdp_nh;
        const size_t v_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1);
        c.gdp_data.resize(sl.gdp.size() * (ssm_n + q_n + k_n + v_n));
        float* dst = c.gdp_data.data();
        for (const auto& gb : sl.gdp) {
            CK(cudaSetDevice(gb.dev));
            cudaStream_t st = stream_of_dev(gb.dev);
            CK(cudaMemcpyAsync(dst, gb.ssm, ssm_n * 4, cudaMemcpyDeviceToHost, st)); dst += ssm_n;
            CK(cudaMemcpyAsync(dst, gb.cq, q_n * 4, cudaMemcpyDeviceToHost, st)); dst += q_n;
            CK(cudaMemcpyAsync(dst, gb.ck, k_n * 4, cudaMemcpyDeviceToHost, st)); dst += k_n;
            CK(cudaMemcpyAsync(dst, gb.cv, v_n * 4, cudaMemcpyDeviceToHost, st)); dst += v_n;
        }
        if (mtp_valid && mtp.loaded && sl.mtp_last_h) {
            c.mtp_last_h.resize((size_t)cfg.dim);
            CK(cudaSetDevice(mtp.dev));
            CK(cudaMemcpyAsync(c.mtp_last_h.data(), sl.mtp_last_h, (size_t)cfg.dim * 4,
                               cudaMemcpyDeviceToHost, stream_of_dev(mtp.dev)));
        }
        sync_all_devs();
        return c;
    }

    void save_slot_checkpoint(int slot, const std::vector<int32_t>& ids,
                              const std::vector<std::pair<int32_t, uint64_t>>& imgs,
                              bool mtp_valid, bool pinned) {
        if (prompt_cache_cap <= 0 || ids.empty()) return;
        if (!ram_fits(gdp_pack_floats()*sizeof(float) + cfg.dim*sizeof(float) +
                      ids.size()*sizeof(int32_t) + imgs.size()*sizeof(imgs[0]))) return;
        auto& checks = slots_[slot].checks;
        for (auto& c : checks) {
            if (c.ids.size() == ids.size() && c.ids == ids && c.imgs == imgs) {
                c.used = ++ckpt_clock_;
                c.pinned = c.pinned || pinned;
                if (mtp_valid && !c.mtp_valid) {
                    c = capture_checkpoint(slot, ids, imgs, mtp_valid, c.pinned);
                }
                return;
            }
        }
        M5Checkpoint ck = capture_checkpoint(slot, ids, imgs, mtp_valid, pinned);
        checks.push_back(std::move(ck));
        while ((int)checks.size() > prompt_cache_cap) {
            size_t victim = checks.size();
            uint64_t best_used = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0; i < checks.size(); ++i) {
                if (!checks[i].pinned && checks[i].used < best_used) {
                    best_used = checks[i].used;
                    victim = i;
                }
            }
            if (victim == checks.size()) {
                for (size_t i = 0; i < checks.size(); ++i) {
                    if (checks[i].used < best_used) { best_used = checks[i].used; victim = i; }
                }
            }
            checks.erase(checks.begin() + (ptrdiff_t)victim);
        }
    }

    void restore_gdp_from_checkpoint(int slot, const M5Checkpoint& c) {
        M5SlotState& sl = slots_[slot];
        const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
        const size_t q_n = (size_t)cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
        const size_t k_n = q_n * cfg.gdp_nh;
        const size_t v_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1);
        const float* src = c.gdp_data.data();
        for (auto& gb : sl.gdp) {
            CK(cudaSetDevice(gb.dev));
            cudaStream_t st = stream_of_dev(gb.dev);
            CK(cudaMemcpyAsync(gb.ssm, src, ssm_n * 4, cudaMemcpyHostToDevice, st)); src += ssm_n;
            CK(cudaMemcpyAsync(gb.cq, src, q_n * 4, cudaMemcpyHostToDevice, st)); src += q_n;
            CK(cudaMemcpyAsync(gb.ck, src, k_n * 4, cudaMemcpyHostToDevice, st)); src += k_n;
            CK(cudaMemcpyAsync(gb.cv, src, v_n * 4, cudaMemcpyHostToDevice, st)); src += v_n;
        }
        if (c.mtp_valid && mtp.loaded && sl.mtp_last_h && !c.mtp_last_h.empty()) {
            CK(cudaSetDevice(mtp.dev));
            CK(cudaMemcpyAsync(sl.mtp_last_h, c.mtp_last_h.data(), (size_t)cfg.dim * 4,
                               cudaMemcpyHostToDevice, stream_of_dev(mtp.dev)));
        }
    }

    void restore_slot_checkpoint_inplace(int slot, const M5Checkpoint& ck) {
        invalidate_hot(slot);
        M5SlotState& sl = slots_[slot];
        const int old_len = (int)sl.held_ids.size();
        const int new_len = (int)ck.ids.size();
        M5Checkpoint copy = ck;
        copy.used = ++ckpt_clock_;
        restore_gdp_from_checkpoint(slot, copy);
        const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx) ? kv_resident : 0;
        if (kv_ring > 0 && old_len > kv_ring && new_len < old_len) {
            refresh_kv_ring(slot, new_len);
        }
        if (kv_q8) {
            for (int i = 0; i < n_dev; ++i) {
                const int dev = dev_list[i];
                CK(cudaSetDevice(dev));
                CK(cudaMemsetAsync(ws_of_dev(dev).q8_status, 0, sizeof(int32_t), stream_of_dev(dev)));
            }
        }
        sync_all_devs();
        sl.held_ids = copy.ids;
        sl.unchanged = std::min(sl.unchanged,copy.ids.size());
        sl.held_imgs = copy.imgs;
        sl.held_mtp_valid = copy.mtp_valid;
        sl.checks.erase(std::remove_if(sl.checks.begin(), sl.checks.end(), [&](const M5Checkpoint& x) {
            return x.ids.size() > (size_t)new_len;
        }), sl.checks.end());
        for (auto& x : sl.checks) {
            if (x.ids.size() == copy.ids.size()) x.used = copy.used;
        }
    }

    void copy_slot_prefix(int dst, int src, int n_tokens, const M5Checkpoint* ck) {
        invalidate_hot(dst);
        if (dst == src) {
            if (ck) restore_slot_checkpoint_inplace(dst, *ck);
            return;
        }
        const M5SlotState& a = slots_[src];
        M5SlotState& b = slots_[dst];
        b.kv_generation = a.kv_generation;
        b.unchanged = std::min(a.unchanged,(size_t)n_tokens);
        const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx) ? kv_resident : 0;
        const size_t ring_toks = kv_ring > 0 ? (size_t)std::min(n_tokens, kv_ring) : (size_t)n_tokens;
        const size_t kv_ring_t = ring_toks * cfg.kv_heads * cfg.head_dim;
        const size_t kv_t = (size_t)n_tokens * cfg.kv_heads * cfg.head_dim;
        const size_t idx_t = (size_t)n_tokens * cfg.idx_dim;
        const bool need_ring_refresh = (kv_ring > 0 && (int)a.held_ids.size() > kv_ring && n_tokens < (int)a.held_ids.size());
        if (n_tokens > 0) {
            for (size_t di = 0; di < a.dsa.size(); ++di) {
                CK(cudaSetDevice(a.dsa[di].dev));
                cudaStream_t st = stream_of_dev(a.dsa[di].dev);
                if (kv_q8) {
                    CK(cudaMemcpyAsync(b.dsa[di].q8_idx, a.dsa[di].q8_idx,
                                       idx_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, st));
                    if (kv_ring > 0 && a.dsa[di].gtt_k_host && b.dsa[di].gtt_k_host) {
                        const size_t bytes = kv_t / 64 * sizeof(M5Q8Group);
                        std::memcpy(b.dsa[di].gtt_k_host, a.dsa[di].gtt_k_host, bytes);
                        std::memcpy(b.dsa[di].gtt_v_host, a.dsa[di].gtt_v_host, bytes);
                    }
                    if (!need_ring_refresh) {
                        CK(cudaMemcpyAsync(b.dsa[di].q8_k, a.dsa[di].q8_k,
                                           kv_ring_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, st));
                        CK(cudaMemcpyAsync(b.dsa[di].q8_v, a.dsa[di].q8_v,
                                           kv_ring_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, st));
                    }
                } else {
                    CK(cudaMemcpyAsync(b.dsa[di].kcache, a.dsa[di].kcache, kv_t * 4, cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(b.dsa[di].vcache, a.dsa[di].vcache, kv_t * 4, cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(b.dsa[di].idx_kcache, a.dsa[di].idx_kcache, idx_t * 4, cudaMemcpyDeviceToDevice, st));
                }
            }
            if (mtp.loaded && ((ck && ck->mtp_valid) || (!ck && a.held_mtp_valid))) {
                CK(cudaSetDevice(mtp.dev));
                cudaStream_t hst = stream_of_dev(mtp.dev);
                if (kv_q8) {
                    CK(cudaMemcpyAsync(b.mtp_q8_idx, a.mtp_q8_idx,
                                       idx_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, hst));
                    if (kv_ring > 0 && a.mtp_gtt_k_host && b.mtp_gtt_k_host) {
                        const size_t bytes = kv_t / 64 * sizeof(M5Q8Group);
                        std::memcpy(b.mtp_gtt_k_host, a.mtp_gtt_k_host, bytes);
                        std::memcpy(b.mtp_gtt_v_host, a.mtp_gtt_v_host, bytes);
                    }
                    if (!need_ring_refresh) {
                        CK(cudaMemcpyAsync(b.mtp_q8_k, a.mtp_q8_k,
                                           kv_ring_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, hst));
                        CK(cudaMemcpyAsync(b.mtp_q8_v, a.mtp_q8_v,
                                           kv_ring_t / 64 * sizeof(M5Q8Group), cudaMemcpyDeviceToDevice, hst));
                    }
                } else {
                    CK(cudaMemcpyAsync(b.mtp_kcache, a.mtp_kcache, kv_t * 4, cudaMemcpyDeviceToDevice, hst));
                    CK(cudaMemcpyAsync(b.mtp_vcache, a.mtp_vcache, kv_t * 4, cudaMemcpyDeviceToDevice, hst));
                    CK(cudaMemcpyAsync(b.mtp_idx_kcache, a.mtp_idx_kcache, idx_t * 4, cudaMemcpyDeviceToDevice, hst));
                }
            }
            if (need_ring_refresh) refresh_kv_ring(dst, n_tokens);
        }
        if (ck) {
            M5Checkpoint copy = *ck;
            restore_gdp_from_checkpoint(dst, copy);
            b.held_ids = copy.ids;
            b.held_imgs = copy.imgs;
            b.held_mtp_valid = copy.mtp_valid;
        } else {
            const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
            const size_t q_n = (size_t)cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
            const size_t k_n = q_n * cfg.gdp_nh;
            const size_t v_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1);
            for (size_t gi = 0; gi < a.gdp.size(); ++gi) {
                CK(cudaSetDevice(a.gdp[gi].dev));
                cudaStream_t st = stream_of_dev(a.gdp[gi].dev);
                CK(cudaMemcpyAsync(b.gdp[gi].ssm, a.gdp[gi].ssm, ssm_n * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(b.gdp[gi].cq, a.gdp[gi].cq, q_n * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(b.gdp[gi].ck, a.gdp[gi].ck, k_n * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(b.gdp[gi].cv, a.gdp[gi].cv, v_n * 4, cudaMemcpyDeviceToDevice, st));
            }
            if (mtp.loaded && a.held_mtp_valid) {
                CK(cudaSetDevice(mtp.dev));
                CK(cudaMemcpyAsync(b.mtp_last_h, a.mtp_last_h, (size_t)cfg.dim * 4,
                                   cudaMemcpyDeviceToDevice, stream_of_dev(mtp.dev)));
            }
            b.held_ids = a.held_ids;
            b.held_imgs = a.held_imgs;
            b.held_mtp_valid = a.held_mtp_valid;
        }
        b.checks.clear();
        for (const auto& c : a.checks) {
            if ((int)c.ids.size() <= n_tokens) b.checks.push_back(c);
        }
        if (kv_q8) {
            for (int i = 0; i < n_dev; ++i) {
                const int dev = dev_list[i];
                CK(cudaSetDevice(dev));
                CK(cudaMemsetAsync(ws_of_dev(dev).q8_status, 0, sizeof(int32_t), stream_of_dev(dev)));
            }
        }
        sync_all_devs();
    }

    void replay_mtp_edge(int slot, int pos, int32_t next_tok) {
        if (!mtp.loaded || pos <= 0) return;
        bind_slot(slot);
        CK(cudaSetDevice(mtp.dev));
        cudaStream_t hst = stream_of_dev(mtp.dev);
        mtp_lookup_embeds(&next_tok, 1, hst);
        mtp_forward_step(slots_[slot].mtp_last_h, 1, pos - 1, nullptr, hst);
    }

    size_t conv_kv_row_bytes() const {
        if (kv_q8) return (size_t)cfg.kv_heads * cfg.head_dim / 64 * sizeof(M5Q8Group);
        return (size_t)cfg.kv_heads * cfg.head_dim * sizeof(float);
    }
    size_t conv_idx_row_bytes() const {
        if (kv_q8) return (size_t)cfg.idx_dim / 64 * sizeof(M5Q8Group);
        return (size_t)cfg.idx_dim * sizeof(float);
    }

    size_t transfer_conv_layer(M5KvLayerImg& image, const M5KvLayerImg* source,
            size_t unchanged, size_t length, int dev, void* k, void* v, void* idx,
            bool streamed, bool save, bool draft) {
        const size_t kr=conv_kv_row_bytes(), ir=conv_idx_row_bytes();
        CK(cudaSetDevice(dev));
        auto st=stream_of_dev(dev);
        size_t row=0;
        if (save && source) {
            for (const auto& part : source->parts) {
                if (row+part.rows>unchanged) break;
                image.parts.push_back(part);
                row+=part.rows;
            }
        }
        const size_t reused=row;
        size_t next=save ? image.parts.size() : 0;
        while (row<length) {
            if (save) {

                const size_t end=draft && row+1<length ? length-1 : length;
                using Buffer = strata::core::ConversationBuffer;
                const size_t n = std::min(end-row, Buffer::segment_bytes / (2*kr+ir));
                auto data = std::make_shared<Buffer>();
                data->resize(n*(2*kr+ir));
                image.parts.push_back({n,std::move(data)});
            }
            const auto& part=image.parts.at(next++);
            const size_t n=std::min(part.rows,length-row);
            auto copy=[&](void* pool, size_t rb, size_t offset, bool host) {
                auto* p=static_cast<uint8_t*>(pool)+row*rb;
                if (!part.data->visit(offset, n*rb, [&](uint8_t* q, size_t bytes, size_t at) {
                    auto* target = p + (at-offset);
                    if (host) std::memcpy(save?q:target, save?target:q, bytes);
                    else CK(cudaMemcpyAsync(save?q:target, save?target:q, bytes,
                        save?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice,st));
                    return true;
                })) throw std::runtime_error("mistral5: truncated parked KV");
            };
            copy(k,kr,0,streamed);
            copy(v,kr,part.rows*kr,streamed);
            copy(idx,ir,part.rows*2*kr,false);
            row+=n;
        }
        return reused*(2*kr+ir);
    }

    size_t transfer_conv_kv(M5SlotState& sl, M5ParkedConv& pc, const M5ParkedConv* source,
                            size_t length, bool save, bool draft) {
        const bool ring=kv_q8 && kv_resident>0 && kv_resident<max_ctx;
        const size_t keep=source ? std::min({length,sl.unchanged,source->ids.size()}) : 0;
        size_t reused=0;
        if (save) pc.dsa_kv.resize(sl.dsa.size());
        for (size_t i=0;i<sl.dsa.size();++i) {
            auto& d=sl.dsa[i];
            const bool host=ring && d.gtt_k_host && d.gtt_v_host;
            reused+=transfer_conv_layer(pc.dsa_kv[i],source?&source->dsa_kv[i]:nullptr,keep,length,d.dev,
                host?(void*)d.gtt_k_host:kv_q8?(void*)d.q8_k:d.kcache,
                host?(void*)d.gtt_v_host:kv_q8?(void*)d.q8_v:d.vcache,
                kv_q8?(void*)d.q8_idx:d.idx_kcache,host,save,false);
        }
        if (draft && mtp.loaded && (save || !pc.mtp_kv.parts.empty())) {
            const bool host=ring && sl.mtp_gtt_k_host && sl.mtp_gtt_v_host;
            reused+=transfer_conv_layer(pc.mtp_kv,source && source->mtp_valid?&source->mtp_kv:nullptr,
                keep?keep-1:0,length,mtp.dev,
                host?(void*)sl.mtp_gtt_k_host:kv_q8?(void*)sl.mtp_q8_k:sl.mtp_kcache,
                host?(void*)sl.mtp_gtt_v_host:kv_q8?(void*)sl.mtp_q8_v:sl.mtp_vcache,
                kv_q8?(void*)sl.mtp_q8_idx:sl.mtp_idx_kcache,host,save,true);
        }
        return reused;
    }

    uint64_t ram_floor = 2560ull << 20;
    bool ram_fits(uint64_t bytes) const {
        return strata::core::conversation_memory_admit(strata::core::available_host_bytes(), bytes, ram_floor);
    }
    void park_slot_to_conv_cache(int slot, ssize_t protect_idx = -1) {
        try { park_checked(slot, protect_idx); }
        catch (const std::bad_alloc&) { std::fprintf(stderr, "mistral5: skipping parking (RAM)\n"); }
    }
    void park_checked(int slot, ssize_t protect_idx) {
        if (conv_cache_mib <= 0 || conv_cache_slots <= 0) return;
        M5SlotState& sl = slots_[slot];
        const size_t L = sl.held_ids.size();
        if (L < (size_t)conv_cache_min_tokens) return;

        for (size_t i = 0; i < conv_cache_.size(); ++i) {
            const auto& pc = conv_cache_[i];
            if (pc.ids.size() >= L && pc.imgs == sl.held_imgs &&
                std::equal(sl.held_ids.begin(), sl.held_ids.end(), pc.ids.begin()) &&
                std::all_of(sl.checks.begin(),sl.checks.end(),[&](const auto& c){return !c.pinned || pc.holds(c);})) {
                return;
            }
        }
        const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx) ? kv_resident : 0;
        if (kv_ring == 0 && L > (size_t)max_ctx) return;
        const size_t kv_rb = conv_kv_row_bytes();
        const size_t idx_rb = conv_idx_row_bytes();
        const size_t dsa_n = sl.dsa.size();
        const size_t kv_bytes = L * (dsa_n * (2 * kv_rb + idx_rb) +
            ((sl.held_mtp_valid && mtp.loaded) ? (2 * kv_rb + idx_rb) : 0));
        const size_t ck_bytes = gdp_pack_floats() * sizeof(float) + cfg.dim * sizeof(float);
        const size_t pins = std::count_if(sl.checks.begin(),sl.checks.end(),[](const auto& c){return c.pinned;});
        const size_t keep = std::max<size_t>(4,pins+1);
        const size_t est_bytes = kv_bytes + ck_bytes * std::min(sl.checks.size() + 1, keep);
        const size_t budget = (size_t)conv_cache_mib << 20;
        const size_t metadata = (keep+1) * (L * sizeof(int32_t) + sl.held_imgs.size() * sizeof(sl.held_imgs[0]));
        if (est_bytes + metadata > budget) return;
        const size_t peak = est_bytes + metadata + (16ull << 20);

        while (!ram_fits(peak)) {
            size_t victim = conv_cache_.size();
            for (size_t i = 0; i < conv_cache_.size(); ++i) {
                const auto& entry = conv_cache_[i];
                if ((ssize_t)i == protect_idx || entry.pinned()) continue;
                if (victim == conv_cache_.size() || entry.used < conv_cache_[victim].used) victim = i;
            }
            if (victim == conv_cache_.size()) return;
            conv_cache_bytes_ -= conv_cache_[victim].bytes;
            conv_cache_.erase(conv_cache_.begin() + (ptrdiff_t)victim);
            if (protect_idx > (ssize_t)victim) --protect_idx;
        }

        sync_all_devs();
        M5ParkedConv pc;
        pc.ids = sl.held_ids;
        pc.imgs = sl.held_imgs;
        pc.mtp_valid = sl.held_mtp_valid;
        pc.used = ++ckpt_clock_;
        pc.generation = pc.used;

        const M5Checkpoint* end = nullptr;
        for (const auto& c : sl.checks) {
            if (c.ids == sl.held_ids && c.imgs == sl.held_imgs && c.mtp_valid == sl.held_mtp_valid) end = &c;
        }
        if (end) pc.checks.push_back(*end);
        else pc.checks.push_back(capture_checkpoint(slot, sl.held_ids, sl.held_imgs, sl.held_mtp_valid, false));
        for (const auto& c : sl.checks)
            if (c.pinned && c.ids.size() < L) pc.checks.push_back(c);
        for (size_t i = sl.checks.size(); i > 0 && pc.checks.size() < keep; --i) {
            const auto& c = sl.checks[i - 1];
            if (!c.pinned && c.ids.size() < L) pc.checks.push_back(c);
        }

        const M5ParkedConv* source=nullptr;
        if (conv_reuse && sl.kv_generation && sl.unchanged) {
            for (const auto& old : conv_cache_) {
                if (old.generation==sl.kv_generation && old.imgs==sl.held_imgs &&
                    old.ids.size()<=L && std::equal(old.ids.begin(),old.ids.end(),pc.ids.begin())) {
                    source=&old;
                    break;
                }
            }
        }
        size_t reused;
        try { reused=transfer_conv_kv(sl,pc,source,L,true,pc.mtp_valid); }
        catch (...) { sync_all_devs(); throw; }
        sync_all_devs();

        pc.bytes = kv_bytes + metadata;
        for (const auto& c : pc.checks) pc.bytes += c.gdp_data.size() * 4 + c.mtp_last_h.size() * 4;

        size_t required = pc.bytes;
        int required_slots = 1;
        for (size_t i = 0; i < conv_cache_.size(); ++i) {
            const auto& old = conv_cache_[i];
            if ((ssize_t)i == protect_idx || (old.pinned() && !pc.supersedes(old))) {
                required += old.bytes;
                ++required_slots;
            }
        }
        if (required > budget || required_slots > conv_cache_slots) return;
        conv_cache_.reserve(conv_cache_.size()+1);

        for (size_t i = conv_cache_.size(); i > 0; --i) {
            const size_t idx = i - 1;
            if ((ssize_t)idx == protect_idx) continue;
            const auto& old = conv_cache_[idx];
            if (pc.supersedes(old)) {
                conv_cache_bytes_ -= old.bytes;
                conv_cache_.erase(conv_cache_.begin() + (ptrdiff_t)idx);
                if (protect_idx > (ssize_t)idx) --protect_idx;
            }
        }
        while ((conv_cache_bytes_ + pc.bytes > budget || (int)conv_cache_.size() >= conv_cache_slots) &&
               !conv_cache_.empty()) {
            size_t victim = conv_cache_.size();
            uint64_t oldest = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0; i < conv_cache_.size(); ++i) {
                if ((ssize_t)i == protect_idx || conv_cache_[i].pinned()) continue;
                if (conv_cache_[i].used < oldest) { oldest = conv_cache_[i].used; victim = i; }
            }
            if (victim == conv_cache_.size()) break;
            conv_cache_bytes_ -= conv_cache_[victim].bytes;
            conv_cache_.erase(conv_cache_.begin() + (ptrdiff_t)victim);
            if (protect_idx > (ssize_t)victim) --protect_idx;
        }
        if (conv_cache_bytes_ + pc.bytes <= budget && (int)conv_cache_.size() < conv_cache_slots) {
            conv_cache_bytes_ += pc.bytes;
            sl.kv_generation=pc.generation;
            sl.unchanged=L;
            conv_cache_.push_back(std::move(pc));
            if (cache_trace) {
                std::fprintf(stderr,"M5CACHE kv_reused_bytes=%zu copied_bytes=%zu\n",reused,kv_bytes-reused);
                std::fprintf(stderr, "M5CACHE parked slot=%d tokens=%zu size=%.1f MiB total=%.1f MiB entries=%zu\n",
                             slot, L, (double)conv_cache_.back().bytes / (1 << 20),
                             (double)conv_cache_bytes_ / (1 << 20), conv_cache_.size());
            }
        }
    }

    #include "m5_session.inc"

    void trace_state(int slot, const char* phase) {
        if (!std::getenv("STRATA_STATE_HASH")) return;
        const auto& sl = slots_[slot];
        if (sl.held_ids.empty()) return;
        const auto c = capture_checkpoint(slot,sl.held_ids,sl.held_imgs,sl.held_mtp_valid,false);
        strata::core::SessionHasher gdp, kv;
        gdp.update(c.gdp_data.data(),c.gdp_data.size()*sizeof(float));
        if (!c.mtp_last_h.empty()) gdp.update(c.mtp_last_h.data(),c.mtp_last_h.size()*sizeof(float));
        std::array<uint8_t,65536> tmp;
        for (const auto& layer : session_layers(c.ids.size(),c.mtp_valid,slot)) {
            for (const auto& p : layer) {
                if (!p.bytes) continue;
                if (p.dev < 0) { kv.update(p.ptr,p.bytes); continue; }
                CK(cudaSetDevice(p.dev));
                for (size_t off=0; off<p.bytes; off+=tmp.size()) {
                    const size_t n = std::min(tmp.size(),p.bytes-off);
                    CK(cudaMemcpy(tmp.data(),p.ptr+off,n,cudaMemcpyDeviceToHost));
                    kv.update(tmp.data(),n);
                }
            }
        }
        std::fprintf(stderr,"M5STATE phase=%s slot=%d tokens=%zu gdp=%016llx kv=%016llx\n",
                     phase,slot,c.ids.size(),(unsigned long long)gdp.digest(),(unsigned long long)kv.digest());
    }

    void restore_parked_conv(int dst, size_t cache_idx, const M5Checkpoint& ck) {
        invalidate_hot(dst);
        M5ParkedConv& pc = conv_cache_[cache_idx];
        pc.used = ++ckpt_clock_;
        M5SlotState& b = slots_[dst];
        const size_t L = ck.ids.size();
        const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx) ? kv_resident : 0;
        if (L > 0) {
            transfer_conv_kv(b,pc,nullptr,L,false,ck.mtp_valid);
            if (kv_ring > 0) refresh_kv_ring(dst, (int)L);
        }
        restore_gdp_from_checkpoint(dst, ck);
        b.held_ids = ck.ids;
        b.kv_generation=pc.generation;
        b.unchanged=L;
        b.held_imgs = ck.imgs;
        b.held_mtp_valid = ck.mtp_valid;
        b.checks.clear();
        for (const auto& c : pc.checks) {
            if (c.ids.size() <= L) b.checks.push_back(c);
        }
        if (kv_q8) {
            for (int i = 0; i < n_dev; ++i) {
                const int dev = dev_list[i];
                CK(cudaSetDevice(dev));
                CK(cudaMemsetAsync(ws_of_dev(dev).q8_status, 0, sizeof(int32_t), stream_of_dev(dev)));
            }
        }
        sync_all_devs();
    }

    void reset_slot_gdp_and_status() {
        if (kv_q8) {
            for (int i = 0; i < n_dev; ++i) {
                const int dev = dev_list[i];
                CK(cudaSetDevice(dev));
                CK(cudaMemsetAsync(ws_of_dev(dev).q8_status, 0, sizeof(int32_t), stream_of_dev(dev)));
            }
        }
        for (auto& bw : blocks) {
            const int d = bw.dev;
            cudaStream_t st = stream_of_dev(d);
            CK(cudaSetDevice(d));
            if (bw.spec.mixer == 1) {
                GdpW& g = bw.gdp;
                const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
                const size_t q_n = (size_t)cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
                CK(cudaMemsetAsync(g.ssm_state, 0, ssm_n * 4, st));
                CK(cudaMemsetAsync(g.conv_q, 0, q_n * 4, st));
                CK(cudaMemsetAsync(g.conv_k, 0, q_n * cfg.gdp_nh * 4, st));
                CK(cudaMemsetAsync(g.conv_v, 0, (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1) * 4, st));
            }
        }
    }

    void reset_slot(int s, bool clear_expert_cache = true) {
        invalidate_hot(s);
        bind_slot(s);
        slots_[s].unchanged=0;
        slots_[s].kv_generation=0;
        slots_[s].held_ids.clear();
        slots_[s].held_imgs.clear();
        slots_[s].held_mtp_valid = false;
        slots_[s].checks.clear();
        if (clear_expert_cache) reset_state();
        else reset_slot_gdp_and_status();
    }

    void reset_state() {
        reset_expert_cache();
        reset_slot_gdp_and_status();
    }

    void update_peer_placement(int bi, int rows, cudaStream_t st) {
        if (bi == expert_cache_block_) {
            if (ep_adapt_next < 0) ep_adapt_next = bi;
            ep_adapt_budget = std::min(64,ep_adapt_budget+rows);
        }
        if (bi == ep_adapt_next && ep_adapt_budget >= 64 && expert_blocks_[bi].observed >= 64) {
            adapt_peer_block(bi,blocks[bi].moe,st);
            ep_adapt_budget = 0;
            do {
                ep_adapt_next = (ep_adapt_next+1) % (int)expert_blocks_.size();
            } while (!expert_blocks_[ep_adapt_next].active);
        }
    }

    void prefetch_layer(int index, int rows) {
        if (index >= (int)pf_layers.size()) return;
        const int bank=index%2, E=cfg.num_experts, b=pf_layers[index];
        const auto& info=expert_blocks_[b];
        if (!info.peer.empty()) update_peer_placement(b,rows,stream0);
        const size_t bytes=expert_cache_layout_.total;
        CK(cudaEventRecord(pf_free[bank],stream0));
        CK(cudaStreamWaitEvent(pf_dma,pf_free[bank],0));
        const int first=info.peer.empty() ? info.min_expert_id : ep_cut_lo;
        for (int e=first;e<E;++e) {
            if (!info.peer.empty() && info.peer[e]) continue;
            auto* dst=const_cast<uint32_t*>(info.pf_table[e].trellis);
            const void* src=mapped_host_source(info.orig_w1[e].trellis);
            CK(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyHostToDevice,pf_dma));
        }
        auto& m=blocks[b].moe;
        CK(cudaMemcpyAsync(m.experts_w1,info.pf_table,E*sizeof(Exl3MatDev),cudaMemcpyHostToDevice,pf_dma));
        CK(cudaMemcpyAsync(m.experts_w2,info.pf_table+E,E*sizeof(Exl3MatDev),cudaMemcpyHostToDevice,pf_dma));
        CK(cudaEventRecord(pf_ready[bank],pf_dma));
    }

    void account_moe_routes(int bi, int rows) {
        if (!account_routes) return;
        const uint64_t n = (uint64_t)rows * (uint64_t)cfg.top_k;
        routes_total += n;
        const int sd = store_dev_of_block(bi);
        if (sd < 0) routes_host += n;
        else if (n_dev == 2 && sd == dev_list[1]) routes_peer += n;
        else routes_main += n;
    }

    void run_moe(Workspace& w, cudaStream_t st, BlockW& bw, int bi, int rows, int pos0, bool shared_w1_prerot = false) {
        MoeW& m = bw.moe;
        const int D = cfg.dim, LD = cfg.latent, K = cfg.top_k, R = rows * K;
        const bool fuse = fuse_kernels && rows >= 1 && rows <= 8 && D == 3072 && LD == 768;
        const bool cache_candidate = expert_cache_active &&
                                     bi < (int)expert_blocks_.size() &&
                                     expert_blocks_[bi].active;
        if (!cache_candidate && !graph_enabled) account_moe_routes(bi, rows);
        if (R > w.rmax) throw std::runtime_error("mistral5: MoE routes exceed workspace");
        const float* router_in = bw.spec.shortcut_moe ? w.shortcut : w.xn;
        const float* down_in = bw.spec.shortcut_moe ? w.shortcut : w.xn;
        if (fuse) {
            linear_bf16_dual(w, st, m.gate, cfg.num_experts, w.router_logits, false,
                             m.down_proj, LD, w.latent_in, true, D, router_in, rows, D);
        } else {
            linear_bf16(w, st, m.gate, D, cfg.num_experts, router_in, rows, D, w.router_logits, cfg.num_experts, false);
        }
        k_router_sigmoid_topk<<<rows, 256, 0, st>>>(w.router_logits, m.router_bias, w.router_ids, w.router_w,
                                                    rows, cfg.num_experts, K, cfg.routed_scale);
        if (rows == 1 && bi == route_override_block_ && !forced_router_windows_.empty()) {
            const size_t window = (size_t)pos0 % forced_router_windows_.size();
            const int32_t* src = (const int32_t*)((uint8_t*)forced_pinned_router_ +
                                                   window * (size_t)K * sizeof(int32_t));
            CK(cudaMemcpyAsync(w.router_ids, src, (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        }
        if (!fuse)
            linear_bf16(w, st, m.down_proj, D, LD, down_in, rows, D, w.latent_in, LD, true);
        const bool reduce = ep_reduce && expert_parallel && !ep_replay && rows >= 32 && LD == 768 && K <= 192;
        if (expert_parallel) {
            if (m.peer_mask) {

                if (pf_index<0) update_peer_placement(bi,rows,st);
                CK(cudaMemcpyAsync(expert_pinned_router_,w.router_ids,(size_t)R*sizeof(int32_t),
                                   cudaMemcpyDeviceToHost,st));
            }

            if (reduce) {
                k_m5_ep_send_bf16<<<rows, 192, 0, st>>>(w.router_ids, ws2.router_ids, w.router_w,
                    ws2.router_w, w.latent_in, reinterpret_cast<uint16_t*>(ws2.latent_in), R, ep_cut_lo, ep_cut_hi,m.peer_mask);
            } else {
                k_m5_ep_publish<<<(rows * LD / 4 + 255) / 256, 256, 0, st>>>(
                    w.router_ids, ws2.router_ids, w.latent_in, ws2.latent_in,
                    R, rows * LD, ep_cut_lo, ep_cut_hi, ep_replay ? &ep_main->routes : nullptr,m.peer_mask);
            }
            if (ep_replay) {
                k_m5_ep_signal<<<1, 32, 0, st>>>(ep_main, ep_peer, true);
            } else {
                CK(cudaEventRecord(ev[0], st));
                CK(cudaSetDevice(dev_list[1]));
                CK(cudaStreamWaitEvent(stream1, ev[0], 0));
                if (reduce) k_m5_ep_unpack<<<rows * 3, 256, 0, stream1>>>(
                    reinterpret_cast<const uint16_t*>(ws2.latent_in), ws2.latent_acc);
                if (ep_borrowed) {
                    auto* table = m.loan_tables[1];
                    CK(cudaStreamWaitEvent(stream1, ep_loan[1].ready[m.loan_layer & 1], 0));
                    run_routed(ws2, stream1, m, rows, table, table + cfg.num_experts, ws2.router_ids, reduce);
                    ep_loan[1].finish_layer(m.loan_layer, stream1);
                } else run_routed(ws2, stream1, m, rows, m.peer_w1, m.peer_w2, ws2.router_ids, reduce);
                if (reduce) k_m5_ep_reduce<false><<<dim3(3, rows), 256, 0, stream1>>>(
                    ws2.route_out, ws2.router_ids, ws2.router_w, w.latent_acc, K);
                CK(cudaEventRecord(ev[1], stream1));
                CK(cudaSetDevice(dev_list[0]));
            }
        }
        M5ExpertCacheTokenInfo cache_info;
        bool cache_token = false;
        const bool streaming=cache_candidate && pf_index>=0 && rows>=4096;
        if (streaming) {
            if (pf_layers.at(pf_index)!=bi) throw std::runtime_error("mistral5: unexpected DMA layer order");
            if (m.peer_mask) {
                CK(cudaStreamSynchronize(st));
                auto& info=expert_blocks_[bi];
                info.observed+=rows;
                const auto* ids=static_cast<const int32_t*>(expert_pinned_router_);
                for (int r=0;r<R;++r)
                    if (ids[r]>=0 && ids[r]<cfg.num_experts) ++info.usage[ids[r]];
            }
            CK(cudaStreamWaitEvent(st,pf_ready[pf_index%2],0));
        } else if (cache_candidate) {
            cache_token = prepare_expert_cache_window(bi, bw, w, st, rows, cache_info);
            account_expert_cache_routes(cache_info, rows);
        }

        if (ep_borrowed) {
            auto* table = m.loan_tables[0];
            CK(cudaStreamWaitEvent(st, ep_loan[0].ready[m.loan_layer & 1], 0));
            run_routed(w, st, m, rows, table, table + cfg.num_experts, w.router_ids);
            ep_loan[0].finish_layer(m.loan_layer, st);
        } else run_routed(w, st, m, rows, m.experts_w1, m.experts_w2, w.router_ids);
        if (streaming) {
            prefetch_layer(pf_index+2,rows);
            if (++pf_index==(int)pf_layers.size()) pf_index=-1;
        }
        if (cache_info.cpu) {
            cold_pool->wait();
            cold_count+=cache_info.cpu;
            for (int i=0;i<cache_info.cpu;++i)
                CK(cudaMemcpyAsync(w.route_out+LD*cold_routes[i],cold_jobs[i].output,
                                   LD*sizeof(float),cudaMemcpyHostToDevice,st));
        }
        const bool overlap_shared = ep_shared_overlap && fuse && ep_replay;
        if (expert_parallel && !reduce && !overlap_shared) {
            if (ep_replay) k_m5_ep_wait<<<1, 32, 0, st>>>(ep_main, true);
            else CK(cudaStreamWaitEvent(st, ev[1], 0));
        }
        if (cache_token) {
            if (expert_cache_copy_mode_ == M5ExpertCopyMode::Bounce)
                CK(cudaStreamSynchronize(st));
            if (expert_cache_trace && account_routes)
                std::fprintf(stderr,
                    "M5EXPERTCACHE_TOKEN block=%d pos=%d hit=%llu staged=%llu direct=%llu "
                    "distinct=%llu staged_experts=%llu bytes=%llu fallback=%d\n",
                    bi, pos0, (unsigned long long)cache_info.hit, (unsigned long long)cache_info.staged,
                    (unsigned long long)cache_info.direct, (unsigned long long)cache_info.distinct,
                    (unsigned long long)cache_info.staged_experts, (unsigned long long)cache_info.bytes,
                    cache_info.fallback ? 1 : 0);
        }
        if (fuse) {
            auto combine = [&] {
                k_m5_combine_rmsnorm<<<rows, 256, 0, st>>>(w.route_out, w.router_w, m.latent_norm, w.latent_normed, K, LD, cfg.eps);
                linear_bf16(w, st, m.up_proj, LD, D, w.latent_normed, rows, LD, w.routed_out, D, true);
            };
            if (!overlap_shared) combine();
            if (!shared_w1_prerot)
                k_rotate_input<<<dim3((m.shared_w1.ki * 16) / 128, rows), 128, 0, st>>>(
                    w.xn, m.shared_w1.suh, w.xrot, rows, m.shared_w1.ki * 16, D);
            launch_exl3_matvec_xrot(w, st, m.shared_w1, w.xrot, rows);
            k_m5_out_h128_act_rot<<<dim3((m.shared_w1.nj * 16) / 128, rows), 128, 0, st>>>(
                w.partial, m.shared_w1.svh, m.shared_w2.suh, w.xrot, m.shared_w1.nj * 16, clamp_scale);
            launch_exl3_matvec_xrot(w, st, m.shared_w2, w.xrot, rows);
            if (overlap_shared) {
                k_m5_ep_wait<<<1, 32, 0, st>>>(ep_main, true);
                combine();
            }
            k_m5_out_h128_wide_write<<<dim3(D / 128, rows), 128, 0, st>>>(
                w.partial, m.shared_w2.svh, w.routed_out, w.streams,
                bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg.max_forget, D, cfg.nstreams);
        } else {
            linear_exl3(w, st, m.shared_w1, w.xn, rows, D, w.shared_mid);
            k_clamped_relu2<<<(int)(((size_t)rows * 4096 + 255) / 256), 256, 0, st>>>(w.shared_mid, (int64_t)rows * 4096, clamp_scale);
            linear_exl3(w, st, m.shared_w2, w.shared_mid, rows, 4096, w.shared_out);
            if (reduce) {

                CK(cudaStreamWaitEvent(st, ev[1], 0));
                k_m5_ep_reduce<true><<<dim3(3, rows), 256, 0, st>>>(
                    w.route_out, w.router_ids, w.router_w, w.latent_acc, K);
            } else {
                k_combine_routes<<<rows, 256, 0, st>>>(w.route_out, w.router_w, w.latent_acc, rows, K, LD);
            }
            k_rmsnorm_out<<<rows, 256, 0, st>>>(w.latent_acc, m.latent_norm, w.latent_normed, LD, cfg.eps);
            linear_bf16(w, st, m.up_proj, LD, D, w.latent_normed, rows, LD, w.routed_out, D, true);
            k_wide_write<<<dim3((D + 255) / 256, rows), 256, 0, st>>>(
                w.streams, w.shared_out, w.routed_out, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit,
                cfg.max_forget, D, cfg.nstreams);
        }
    }

    void run_routed(Workspace& w, cudaStream_t st, const MoeW& m, int rows,
                    const Exl3MatDev* active_w1, const Exl3MatDev* active_w2,
                    const int32_t* active_router_ids, bool reduce_peer = false) {
        const int LD = cfg.latent, K = cfg.top_k, R = rows * K;
        const float* input = reduce_peer ? w.latent_acc : w.latent_in;
        float* route_out = expert_parallel && !reduce_peer ? ws0.route_out : w.route_out;
        const int kpad1 = m.ki1 * 16, npad1 = m.nj1 * 16;
        const int kpad2 = m.ki2 * 16, npad2 = m.nj2 * 16;
        if (moe_mr && rows >= 1 && rows <= 8 &&
            (m.words1 == 48 || m.words1 == 56 || m.words1 == 96) &&
            (m.words2 == 48 || m.words2 == 56 || m.words2 == 96)) {
            if (rows == 1) {
                k_rotate_input_expert<<<dim3(kpad1 / 128, R), 128, 0, st>>>(
                    input, active_w1, active_router_ids, nullptr, w.xrot1_r, R, kpad1, LD, K);
                auto launch_t1 = [&](const Exl3MatDev* mats_p, const float* xr, float* part, int kp, int np, int nj, int words) {
                    auto go = [&](auto wt) {
                        constexpr int W = decltype(wt)::value;
                        if (nj >= 128)
                            k_m5_moe_t1_pf<Exl3MatDev, W, 1, 4, 4><<<dim3((nj + 3) / 4, R), 128, 0, st>>>(
                                mats_p, active_router_ids, xr, part, kp, np, nj);
                        else
                            k_m5_moe_t1_pf<Exl3MatDev, W, 8, 1, 4><<<dim3(nj, R), 256, 0, st>>>(
                                mats_p, active_router_ids, xr, part, kp, np, nj);
                    };
                    if (words == 48) go(std::integral_constant<int, 48>{});
                    else if (words == 56) go(std::integral_constant<int, 56>{});
                    else go(std::integral_constant<int, 96>{});
                };
                launch_t1(active_w1, w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1, m.words1);
                if (fuse_kernels && npad1 == kpad2) {
                    k_m5_out_h128_expert_act_rot<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                        w.partial_r, active_w1, active_w2, active_router_ids, w.xrot_r, npad1, clamp_scale);
                } else {
                    k_exl3_out_h128_expert<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                        w.partial_r, active_w1, active_router_ids, nullptr, w.mid_r, R, npad1, npad1, npad1, 1, clamp_scale);
                    k_rotate_input_expert<<<dim3(kpad2 / 128, R), 128, 0, st>>>(
                        w.mid_r, active_w2, active_router_ids, nullptr, w.xrot_r, R, kpad2, npad1, 0);
                }
                launch_t1(active_w2, w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2, m.words2);
                k_exl3_out_h128_expert<<<dim3(npad2 / 128, R), 128, 0, st>>>(
                    w.partial2_r, active_w2, active_router_ids, nullptr, route_out, R, npad2, npad2, npad2, 0, clamp_scale);
            } else {
                k_m5_moe_plan_small<<<1, 128, 0, st>>>(
                    active_router_ids, R, K, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count,
                    w.sorted_expert, w.sorted_token, w.sorted_route_orig);
                k_rotate_input_expert<<<dim3(kpad1 / 128, R), 128, 0, st>>>(
                    input, active_w1, w.sorted_expert, w.sorted_token, w.xrot1_r, R, kpad1, LD, 0);
                auto launch_mr = [&](const Exl3MatDev* mats_p, const float* xr, float* part, int kp, int np, int nj, int words) {
                    auto go = [&](auto wt) {
                        constexpr int W = decltype(wt)::value;
                        if (nj >= 128)
                            k_m5_moe_grouped_mr4<Exl3MatDev, W, 1, 4, 4><<<dim3((nj + 3) / 4, R), 128, 0, st>>>(
                                mats_p, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count, xr, part, kp, np, nj);
                        else
                            k_m5_moe_grouped_mr4<Exl3MatDev, W, 8, 1, 4><<<dim3(nj, R), 256, 0, st>>>(
                                mats_p, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count, xr, part, kp, np, nj);
                    };
                    if (words == 48) go(std::integral_constant<int, 48>{});
                    else if (words == 56) go(std::integral_constant<int, 56>{});
                    else go(std::integral_constant<int, 96>{});
                };
                launch_mr(active_w1, w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1, m.words1);
                if (fuse_kernels && npad1 == kpad2) {
                    k_m5_out_h128_expert_act_rot<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                        w.partial_r, active_w1, active_w2, w.sorted_expert, w.xrot_r, npad1, clamp_scale);
                } else {
                    k_exl3_out_h128_expert<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                        w.partial_r, active_w1, w.sorted_expert, nullptr, w.mid_r, R, npad1, npad1, npad1, 1, clamp_scale);
                    k_rotate_input_expert<<<dim3(kpad2 / 128, R), 128, 0, st>>>(
                        w.mid_r, active_w2, w.sorted_expert, nullptr, w.xrot_r, R, kpad2, npad1, 0);
                }
                launch_mr(active_w2, w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2, m.words2);
                k_exl3_out_h128_expert<<<dim3(npad2 / 128, R), 128, 0, st>>>(
                    w.partial2_r, active_w2, w.sorted_expert, w.sorted_route_orig, route_out, R, npad2, npad2, npad2, 0, clamp_scale);
            }
        } else if (rows <= 8) {
            k_rotate_input_expert<<<dim3(kpad1 / 128, R), 128, 0, st>>>(
                input, active_w1, active_router_ids, nullptr, w.xrot1_r, R, kpad1, LD, K);
#ifdef STRATA_M5_TURBO
            if (mul1_wave) mul1_expert(st,active_w1,active_router_ids,w.xrot1_r,w.partial_r,R,m.ki1,m.nj1);
            else
#endif
            if (fast_w32 && (m.words1 == 48 || m.words1 == 56 || m.words1 == 96)) {
                auto launch_e1 = [&](auto words_tag) {
                    constexpr int W = decltype(words_tag)::value;
                    if (m.nj1 >= 128)
                        k_exl3_matvec_expert_mul24_w32<W, 1><<<dim3(m.nj1, R), 32, 0, st>>>(
                            active_w1, active_router_ids, w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1);
                    else
                        k_exl3_matvec_expert_mul24_w32<W, 8><<<dim3(m.nj1, R), 256, 0, st>>>(
                            active_w1, active_router_ids, w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1);
                };
                if (m.words1 == 48) launch_e1(std::integral_constant<int, 48>{});
                else if (m.words1 == 56) launch_e1(std::integral_constant<int, 56>{});
                else launch_e1(std::integral_constant<int, 96>{});
            } else {
                k_exl3_matvec_expert_mul24<<<dim3(m.nj1, R), 256, 0, st>>>(
                    active_w1, active_router_ids, w.xrot1_r, w.partial_r, R, kpad1, npad1, m.nj1, w.mul24_lut);
            }
#ifdef STRATA_M5_TURBO
            if (fuse_kernels && npad1 == kpad2) {
                k_m5_out_h128_expert_act_rot<<<dim3(npad1 / 128, R),128,0,st>>>(
                    w.partial_r,active_w1,active_w2,active_router_ids,w.xrot_r,npad1,clamp_scale);
            } else
#endif
            {
                k_exl3_out_h128_expert<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                    w.partial_r, active_w1, active_router_ids, nullptr, w.mid_r, R, npad1, npad1, npad1, 1, clamp_scale);
                k_rotate_input_expert<<<dim3(kpad2 / 128, R), 128, 0, st>>>(
                    w.mid_r, active_w2, active_router_ids, nullptr, w.xrot_r, R, kpad2, npad1, 0);
            }
#ifdef STRATA_M5_TURBO
            if (mul1_wave) mul1_expert(st,active_w2,active_router_ids,w.xrot_r,w.partial2_r,R,m.ki2,m.nj2);
            else
#endif
            if (fast_w32 && (m.words2 == 48 || m.words2 == 56 || m.words2 == 96)) {
                auto launch_e2 = [&](auto words_tag) {
                    constexpr int W = decltype(words_tag)::value;
                    if (m.nj2 >= 128)
                        k_exl3_matvec_expert_mul24_w32<W, 1><<<dim3(m.nj2, R), 32, 0, st>>>(
                            active_w2, active_router_ids, w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2);
                    else
                        k_exl3_matvec_expert_mul24_w32<W, 8><<<dim3(m.nj2, R), 256, 0, st>>>(
                            active_w2, active_router_ids, w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2);
                };
                if (m.words2 == 48) launch_e2(std::integral_constant<int, 48>{});
                else if (m.words2 == 56) launch_e2(std::integral_constant<int, 56>{});
                else launch_e2(std::integral_constant<int, 96>{});
            } else {
                k_exl3_matvec_expert_mul24<<<dim3(m.nj2, R), 256, 0, st>>>(
                    active_w2, active_router_ids, w.xrot_r, w.partial2_r, R, kpad2, npad2, m.nj2, w.mul24_lut);
            }
            k_exl3_out_h128_expert<<<dim3(npad2 / 128, R), 128, 0, st>>>(
                w.partial2_r, active_w2, active_router_ids, nullptr, route_out, R, npad2, npad2, npad2, 0, clamp_scale);
        } else {
            if (expert_parallel) CK(cudaMemsetAsync(w.sorted_expert, 0xff, R * sizeof(int32_t), st));
            CK(cudaMemsetAsync(w.route_counts, 0, (size_t)cfg.num_experts * 4, st));
            k_m5_route_count<<<(R + 255) / 256, 256, 0, st>>>(active_router_ids, R, w.route_counts);
            k_m5_route_scan<<<1, 32, 0, st>>>(w.route_counts, cfg.num_experts,
                                               w.sb_expert, w.sb_start, w.sb_rows, w.route_cur, w.sb_count);
            k_m5_route_scatter<<<(R + 255) / 256, 256, 0, st>>>(
                active_router_ids, R, K, w.route_cur, w.sorted_expert, w.sorted_token, w.sorted_route_orig);
            const int groups_cap = std::min(cfg.num_experts, R);
#if defined(STRATA_WMMA_GFX11)
            const bool use_fast_moe_pf = fast_pf && dev_wmma_ok(w.dev) &&
#ifdef STRATA_M5_TURBO
                                         (m.words1 == 48 || m.words1 == 64) && m.words1 == m.words2 &&
#else
                                         (m.words1 == 48 || m.words1 == 56 || m.words1 == 96) &&
                                         (m.words2 == 48 || m.words2 == 56 || m.words2 == 96) &&
#endif
                                         (kpad1 & 127) == 0 && (npad1 & 127) == 0 && (m.nj1 & 3) == 0 &&
                                         (kpad2 & 127) == 0 && (npad2 & 127) == 0 && (m.nj2 & 3) == 0;
#else
            const bool use_fast_moe_pf = false;
#endif
#if defined(STRATA_WMMA_GFX11)
            if (use_fast_moe_pf) {
                static_assert(sizeof(ExpertMatDev) == sizeof(strata::m5_pf::M5ExpertMatDev),
                              "ExpertMatDev layout mismatch with M5ExpertMatDev");
                const auto* aw1 = reinterpret_cast<const strata::m5_pf::M5ExpertMatDev*>(active_w1);
                const auto* aw2 = reinterpret_cast<const strata::m5_pf::M5ExpertMatDev*>(active_w2);
                uint16_t* xrot1_f16 = reinterpret_cast<uint16_t*>(w.xrot1_r);
                uint16_t* xrot2_f16 = reinterpret_cast<uint16_t*>(w.xrot_r);
                k_rotate_input_expert_f16<<<dim3(kpad1 / 128, R), 128, 0, st>>>(
                    input, active_w1, w.sorted_expert, w.sorted_token, xrot1_f16, R, kpad1, LD, 0);
                auto launch_g = [&](const strata::m5_pf::M5ExpertMatDev* mats_p, const uint16_t* xf16,
                                    float* part, int kp, int np, int nj, int words) {
                    auto go = [&](auto wt) {
                        constexpr int W = decltype(wt)::value;
#ifndef STRATA_M5_TURBO
                        if (wave_grouped)
                            strata::m5_pf::k_m5_wave_grouped<W><<<dim3(nj / 4, groups_cap), 128, 0, st>>>(
                                mats_p, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count, xf16, part, nj);
                        else
#endif
                            strata::m5_pf::k_m5_exl3_grouped_wmma_direct<W, 32><<<dim3(nj / 4, groups_cap), 128, 0, st>>>(
                                mats_p, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count, xf16, part, kp, np, nj);
                    };
                    if (words == 48) go(std::integral_constant<int, 48>{});
#ifdef STRATA_M5_TURBO
                    else go(std::integral_constant<int, 64>{});
#else
                    else if (words == 56) go(std::integral_constant<int, 56>{});
                    else go(std::integral_constant<int, 96>{});
#endif
                };
                launch_g(aw1, xrot1_f16, w.partial_r, kpad1, npad1, m.nj1, m.words1);
#ifdef STRATA_M5_TURBO
                if (fuse_kernels && npad1 == kpad2) {
#else
                if (wave_grouped && npad1 == kpad2) {
#endif
                    k_m5_out_h128_expert_act_rot<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                        w.partial_r, active_w1, active_w2, w.sorted_expert, xrot2_f16, npad1, clamp_scale);
                } else {
                    k_exl3_out_h128_expert<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                        w.partial_r, active_w1, w.sorted_expert, nullptr, w.mid_r, R, npad1, npad1, npad1, 1, clamp_scale);
                    k_rotate_input_expert_f16<<<dim3(kpad2 / 128, R), 128, 0, st>>>(
                        w.mid_r, active_w2, w.sorted_expert, nullptr, xrot2_f16, R, kpad2, npad1, 0);
                }
                launch_g(aw2, xrot2_f16, w.partial2_r, kpad2, npad2, m.nj2, m.words2);
                k_exl3_out_h128_expert<<<dim3(npad2 / 128, R), 128, 0, st>>>(
                    w.partial2_r, active_w2, w.sorted_expert, w.sorted_route_orig, route_out, R, npad2, npad2, npad2, 0, clamp_scale);
            } else
#endif
            {
            k_rotate_input_expert<<<dim3(kpad1 / 128, R), 128, 0, st>>>(
                input, active_w1, w.sorted_expert, w.sorted_token, w.xrot1_r, R, kpad1, LD, 0);
            if (row_invariant) {
                k_exl3_gemm_grouped_mul24_mr32_full<<<dim3(m.nj1, groups_cap), 256, 0, st>>>(
                    active_w1, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count,
                    w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1, w.mul24_lut);
                k_exl3_gemm_grouped_mul24_mr16_tail<<<dim3(m.nj1, groups_cap), 256, 0, st>>>(
                    active_w1, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count,
                    w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1, w.mul24_lut);
                k_exl3_gemm_grouped_mul24_mr8_tail<<<dim3(m.nj1, groups_cap), 256, 0, st>>>(
                    active_w1, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count,
                    w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1, w.mul24_lut);
            } else {
                k_exl3_gemm_grouped_mul24<<<dim3(m.nj1, groups_cap), 256, 0, st>>>(
                    active_w1, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count,
                    w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1, w.mul24_lut);
            }
            k_exl3_out_h128_expert<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                w.partial_r, active_w1, w.sorted_expert, nullptr, w.mid_r, R, npad1, npad1, npad1, 1, clamp_scale);
            k_rotate_input_expert<<<dim3(kpad2 / 128, R), 128, 0, st>>>(
                w.mid_r, active_w2, w.sorted_expert, nullptr, w.xrot_r, R, kpad2, npad1, 0);
            if (row_invariant) {
                k_exl3_gemm_grouped_mul24_mr32_full<<<dim3(m.nj2, groups_cap), 256, 0, st>>>(
                    active_w2, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count,
                    w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2, w.mul24_lut);
                k_exl3_gemm_grouped_mul24_mr16_tail<<<dim3(m.nj2, groups_cap), 256, 0, st>>>(
                    active_w2, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count,
                    w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2, w.mul24_lut);
                k_exl3_gemm_grouped_mul24_mr8_tail<<<dim3(m.nj2, groups_cap), 256, 0, st>>>(
                    active_w2, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count,
                    w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2, w.mul24_lut);
            } else {
                k_exl3_gemm_grouped_mul24<<<dim3(m.nj2, groups_cap), 256, 0, st>>>(
                    active_w2, w.sb_expert, w.sb_start, w.sb_rows, w.sb_count,
                    w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2, w.mul24_lut);
            }
            k_exl3_out_h128_expert<<<dim3(npad2 / 128, R), 128, 0, st>>>(
                w.partial2_r, active_w2, w.sorted_expert, w.sorted_route_orig, route_out, R, npad2, npad2, npad2, 0, clamp_scale);
            }
        }
    }

    void profile_report() {
        if (!profile_blocks) return;
        double total = 0.0;
        for (size_t i = 0; i < blocks.size(); ++i) {
            CK(cudaSetDevice(blocks[i].dev));
            CK(cudaEventSynchronize(prof_end[i]));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, prof_begin[i], prof_end[i]));
            total += ms;
            std::fprintf(stderr, "M5PROFILE block=%zu sublayer=%d mixer=%d ffn=%d dev=%d ms=%.3f\n",
                         i, blocks[i].spec.sublayer, blocks[i].spec.mixer, blocks[i].spec.ffn,
                         blocks[i].dev, ms);
        }
        CK(cudaSetDevice(ws_head_dev_));
        CK(cudaEventSynchronize(prof_head_end));
        float head_ms = 0.0f;
        CK(cudaEventElapsedTime(&head_ms, prof_head_begin, prof_head_end));
        std::fprintf(stderr, "M5PROFILE blocks_sum_ms=%.3f head_ms=%.3f total_ms=%.3f\n",
                     total, head_ms, total + head_ms);
    }

    struct PrefillPair {
        int slot[2], pos[2];
        const int32_t* tokens[2];
    };

    void forward_window(const int32_t* host_toks, int rows, int pos0, bool verify,
                        bool need_head = true, const Sampling* sampling = nullptr,
                        bool host_logits = false, uint64_t sample_counter = 0,
                        const float* host_img_embd = nullptr, const int32_t* host_img_rows = nullptr,
                        int n_img_rows = 0, const PrefillPair* pair = nullptr) {
        if (rows < 1 || rows > std::max(8, prefill_chunk)) throw std::runtime_error("mistral5: bad window rows");
        if (pair) {
            if (verify || need_head || host_img_rows || pos0 || rows < 64 || rows%2 ||
                pair->slot[0] == pair->slot[1]) throw std::runtime_error("mistral5: invalid paired window");
            for (int a : {0, 1})
                if (pair->slot[a] < 0 || pair->slot[a] >= parallel_slots ||
                    pair->pos[a] < 0 || pair->pos[a] > max_ctx - rows/2 - 1)
                    throw std::runtime_error("mistral5: paired prefill exceeds slot bounds");
        }
        if (ep_perm_rows && rows > ep_perm_rows)
            start_ep_prefill();
        else if (ep_borrowed || (rows <= 8 && expert_cache_active && borrowed_slots_ > 0))
            restore_expert_cache_from_prefill();
        if (rows > 8 && expert_cache_active && prefill_borrow_enabled)
            borrow_expert_cache_for_prefill(rows);
        const bool device_window = verify && graph_enabled && mtp.loaded && !host_toks;
        if (!host_toks && !device_window) throw std::runtime_error("mistral5: null token window");
        const int D = cfg.dim, S = cfg.nstreams;
        const bool prof = profile_blocks && rows <= 8;
        CK(cudaSetDevice(dev_list[0]));
        if (pos0 < 0) throw std::runtime_error("mistral5: negative model-state position");
        const size_t end = (size_t)pos0 + (size_t)rows;

        if (end > (size_t)max_ctx)
            throw std::runtime_error("mistral5: token window exceeds model context before state write");
        if (end > pinned_token_capacity)
            throw std::runtime_error("mistral5: token window exceeds independent pinned staging capacity");
        int32_t* pinned_toks = pinned_tokens + pos0;

        const bool draft_active = mtp.loaded && !host_logits;
        const int shifted = draft_active && !verify ? rows - (need_head ? 1 : 0) : 0;
        if (shifted && !pair)
            std::memcpy(pinned_toks + pinned_token_capacity, host_toks + 1, (size_t)shifted * sizeof(int32_t));
        bool embeds_ready = false;
        if (!device_window) {
            if (pair) {
                for (int a : {0, 1}) {
                    auto* dst = pinned_toks + a*(rows/2);
                    std::memcpy(dst, pair->tokens[a], (rows/2)*sizeof(int32_t));
                    if (shifted) std::memcpy(dst + pinned_token_capacity, pair->tokens[a]+1, (rows/2)*sizeof(int32_t));
                }
            } else std::memcpy(pinned_toks, host_toks, (size_t)rows * sizeof(int32_t));
            CK(cudaMemcpyAsync(ws0.tok_in, pinned_toks, (size_t)rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream0));
        }
        k_embed_i8w32<<<dim3((D + 255) / 256, rows), 256, 0, stream0>>>(
            embed_codes, embed_scales, ws0.tok_in, ws0.streams, D, S);
        if (host_img_embd && host_img_rows && n_img_rows > 0) {
            const int img_idx_rows = !need_head ? (rows + 1) : rows;
            std::memcpy(ws0.pinned_img_embd, host_img_embd, (size_t)n_img_rows * (size_t)D * sizeof(float));
            std::memcpy(ws0.pinned_img_row_idx, host_img_rows, (size_t)img_idx_rows * sizeof(int32_t));
            CK(cudaMemcpyAsync(ws0.img_embd, ws0.pinned_img_embd,
                               (size_t)n_img_rows * (size_t)D * sizeof(float), cudaMemcpyHostToDevice, stream0));
            CK(cudaMemcpyAsync(ws0.img_row_idx, ws0.pinned_img_row_idx,
                               (size_t)img_idx_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream0));
            k_m5_override_embeds<<<dim3((D + 255) / 256, rows), 256, 0, stream0>>>(
                ws0.img_embd, ws0.img_row_idx, ws0.streams, D, S);
        }
        if (dump_layer0) {
            k_copy_stream0<<<dim3((D + 255) / 256, rows), 256, 0, stream0>>>(ws0.streams, ws0.xn, rows, D, S);
            dump_f32("embed_out.f32", ws0.xn, (size_t)rows * D, dev_list[0]);
        }
        const bool replay = graph_enabled && account_routes && need_head && (verify || rows == 1);
        ep_replay = expert_parallel && replay;
        auto enqueue_block = [&](int bi, Workspace& w, cudaStream_t st) {
            BlockW& bw = blocks[bi];
            const int dev = bw.dev;
            const int* live_pos = replay ? w.graph_pos : nullptr;
            if (prof) CK(cudaEventRecord(prof_begin[bi], st));

            const bool fuse_blk = fuse_kernels && rows >= 1 && rows <= 8 && D == 3072 && S == 3 && !dump_layer0;
            const bool dual_moe_no_mixer = fuse_blk && bw.spec.mixer == 0 && bw.spec.ffn == 2 && bw.spec.shortcut_moe;
            const bool dual_shortcut_mixer = fuse_blk && bw.spec.mixer != 0 && bw.spec.ffn == 2 && bw.spec.shortcut_moe;
            if (bw.spec.ffn == 2 && bw.spec.shortcut_moe && !dual_moe_no_mixer && !dual_shortcut_mixer) {
                if (fuse_blk)
                    k_m5_wide_read_rms_fast<<<rows, 256, 0, st>>>(
                        w.streams, bw.shortcut_read, bw.shortcut_norm, w.shortcut, D, S, cfg.eps);
                else
                    k_wide_read_rms<<<rows, 256, 0, st>>>(
                        w.streams, bw.shortcut_read, bw.shortcut_norm, w.shortcut, D, S, cfg.eps);
            }
            auto mix = [&](int rows, int pos0) {
                const size_t base_pos = replay ? 0 : (size_t)pos0;
                if (dual_shortcut_mixer) {
                    k_m5_wide_read_rms_dual<<<rows, 256, 0, st>>>(
                        w.streams,
                        bw.shortcut_read, bw.shortcut_norm, w.shortcut,
                        bw.attn_conn.read_logit, bw.attn_conn.norm, w.xn,
                        D, cfg.eps);
                } else if (fuse_blk) {
                    k_m5_wide_read_rms_fast<<<rows, 256, 0, st>>>(
                        w.streams, bw.attn_conn.read_logit, bw.attn_conn.norm, w.xn, D, S, cfg.eps);
                } else {
                    k_wide_read_rms<<<rows, 256, 0, st>>>(
                        w.streams, bw.attn_conn.read_logit, bw.attn_conn.norm, w.xn, D, S, cfg.eps);
                }
                if (bi == 0 && dump_layer0) dump_f32("l0_attn_norm.f32", w.xn, (size_t)rows * D, dev);
                if (bw.spec.mixer == 1) {
                    GdpW& g = bw.gdp;
                    const int qdim = cfg.gdp_heads * cfg.gdp_dk;
                    const int kdim = qdim * cfg.gdp_nh;
                    const int odim = cfg.gdp_heads * cfg.gdp_dv;
                    const int vdim = odim * cfg.gdp_nh;
#if defined(STRATA_WMMA_GFX11)
                    const bool tiled_gdp = wave_gdp && fast_pf && dev_wmma_ok(dev) && gdp_reg && rows >= 32 && !verify &&
                                           cfg.gdp_dk == 128 && cfg.gdp_dv == 64 && cfg.gdp_nh == 3 &&
                                           (qdim & 127) == 0 && (kdim & 127) == 0 && (vdim & 3) == 0;
#endif
                    const bool fuse_gdp_qkvg = fuse_blk && dense6 && cfg.gdp_nh == 3 && !dump_layer0 &&
                                               g.wq.words == 96 && g.wk.words == 96 &&
                                               g.wv.words == 96 && g.wo_gate.words == 96 &&
                                               g.wq.ki == g.wk.ki && g.wq.ki == g.wv.ki && g.wq.ki == g.wo_gate.ki &&
                                               (g.wq.ki % 32) == 0 &&
                                               (qdim & 127) == 0 && (kdim & 127) == 0 &&
                                               (vdim & 127) == 0 && (odim & 127) == 0;
                    if (fuse_gdp_qkvg) {
                        k_m5_rotate_input_4<<<dim3(D / 128, rows), 128, 0, st>>>(
                            w.xn, D, D,
                            g.wq.suh, w.xrot,
                            g.wk.suh, w.xrot_b,
                            g.wv.suh, w.xrot_c,
                            g.wo_gate.suh, w.xrot_d);
                        float* pq = w.partial;
                        float* pk = pq + (size_t)rows * qdim;
                        float* pv = pk + (size_t)rows * kdim;
                        float* pg = pv + (size_t)rows * vdim;
                        const bool split_k = ep_replay && rows == 3 && g.peer_k.tr;
                        if (split_k) {
                            k_m5_ep_copy_k_input<<<9, 256, 0, st>>>(w.xrot_b, peer_k_input);
                            k_m5_ep_signal<<<1, 32, 0, st>>>(ep_main, ep_peer, true);
                            auto local = [&]<bool Native>() {
                                k_m5_dense6_multi3<3, 4, Native><<<576, 128, 0, st>>>(
                                    g.wq.tr, w.xrot, pq, 192, g.wv.tr, w.xrot_c, pv, 288,
                                    g.wo_gate.tr, w.xrot_d, pg, 96, 192);
                            };
                            if (dense_native) local.template operator()<true>();
                            else local.template operator()<false>();
                            pk = main_k_result;
                        } else launch_dense6_multi4(st, rows,
                                             g.wq, w.xrot, pq,
                                             g.wk, w.xrot_b, pk,
                                             g.wv, w.xrot_c, pv,
                                             g.wo_gate, w.xrot_d, pg);
                        auto launch_dbg = [&]<int NT>() {
                            k_m5_gdp_decay_beta_gates<256, NT><<<cfg.gdp_heads, 256, 0, st>>>(
                                w.xn, D, g.w_decay.w, g.w_beta.w, g.a_log, g.dt_bias,
                                w.logdec, w.beta, D, cfg.gdp_heads, rows);
                        };
                        if (rows == 1) launch_dbg.template operator()<1>();
                        else if (rows <= 4) launch_dbg.template operator()<4>();
                        else launch_dbg.template operator()<8>();
                        if (split_k) k_m5_ep_wait<<<1, 32, 0, st>>>(ep_main, true);
                        k_m5_gdp_out_h128_conv_qkvg<<<(qdim + kdim + vdim + odim) / 128, 128, 0, st>>>(
                            pq, g.wq.svh, g.conv_q, g.q_conv, w.gq_c, verify ? g.snap_q : nullptr,
                            pk, g.wk.svh, g.conv_k, g.k_conv, w.gk_c, verify ? g.snap_k : nullptr,
                            pv, g.wv.svh, g.conv_v, g.v_conv, w.gv_c, verify ? g.snap_v : nullptr,
                            pg, g.wo_gate.svh, w.gate,
                            rows, qdim, kdim, vdim, odim);
                    } else {
                        if (fuse_blk) {
                            k_m5_rotate_input_4<<<dim3(D / 128, rows), 128, 0, st>>>(
                                w.xn, D, D,
                                g.wq.suh, w.xrot,
                                g.wk.suh, w.xrot_b,
                                g.wv.suh, w.xrot_c,
                                g.wo_gate.suh, w.xrot_d);
                            linear_exl3_from_xrot(w, st, g.wq, w.xrot, rows, w.gq);
                            linear_exl3_from_xrot(w, st, g.wk, w.xrot_b, rows, w.gk);
                            linear_exl3_from_xrot(w, st, g.wv, w.xrot_c, rows, w.gv);
                            linear_exl3_from_xrot(w, st, g.wo_gate, w.xrot_d, rows, w.gate);
                        } else {
                            linear_exl3(w, st, g.wq, w.xn, rows, D, w.gq);
                            linear_exl3(w, st, g.wk, w.xn, rows, D, w.gk);
                            linear_exl3(w, st, g.wv, w.xn, rows, D, w.gv);
                            linear_exl3(w, st, g.wo_gate, w.xn, rows, D, w.gate);
                        }
                        if (bi == 0 && dump_layer0) {
                            dump_f32("l0_q_raw.f32", w.gq, (size_t)rows * qdim, dev);
                            dump_f32("l0_k_raw.f32", w.gk, (size_t)rows * kdim, dev);
                            dump_f32("l0_v_raw.f32", w.gv, (size_t)rows * vdim, dev);
                        }
                        if (fuse_blk && cfg.gdp_nh == 3) {
                            auto launch_dbg = [&]<int NT>() {
                                k_m5_gdp_decay_beta_gates<256, NT><<<cfg.gdp_heads, 256, 0, st>>>(
                                    w.xn, D, g.w_decay.w, g.w_beta.w, g.a_log, g.dt_bias,
                                    w.logdec, w.beta, D, cfg.gdp_heads, rows);
                            };
                            if (rows == 1) launch_dbg.template operator()<1>();
                            else if (rows <= 4) launch_dbg.template operator()<4>();
                            else launch_dbg.template operator()<8>();
                            k_m5_gdp_conv_qkv<<<(qdim + kdim + vdim + 255) / 256, 256, 0, st>>>(
                                g.conv_q, w.gq, g.q_conv, w.gq_c, verify ? g.snap_q : nullptr,
                                g.conv_k, w.gk, g.k_conv, w.gk_c, verify ? g.snap_k : nullptr,
                                g.conv_v, w.gv, g.v_conv, w.gv_c, verify ? g.snap_v : nullptr,
                                rows, qdim, kdim, vdim);
                        } else {
                            linear_bf16(w, st, g.w_decay, D, cfg.gdp_heads, w.xn, rows, D, w.dlog, cfg.gdp_heads, true);
                            linear_bf16(w, st, g.w_beta, D, cfg.gdp_heads * cfg.gdp_nh, w.xn, rows, D, w.blog, cfg.gdp_heads * cfg.gdp_nh, true);
#if defined(STRATA_WMMA_GFX11)
                            if (tiled_gdp) {
                                auto conv = [&](float* hist, float* x, float* weights, float* out, int dim,
                                                bool normalize, float scale) {
                                    strata::m5_pf::k_m5_gdp_conv_tiles<<<dim3((dim+511)/512, (rows+7)/8), 128, 0, st>>>(
                                        hist, x, weights, out, rows, dim, normalize, scale);
                                };
                                conv(g.conv_q, w.gq, g.q_conv, w.gq_c, qdim, true, 1.f / std::sqrt(128.f));
                                conv(g.conv_k, w.gk, g.k_conv, w.gk_c, kdim, true, 1.f);
                                conv(g.conv_v, w.gv, g.v_conv, w.gv_c, vdim, false, 1.f);
                            } else
#endif
                            {
                                k_gdp_conv_silu<<<(qdim + 255) / 256, 256, 0, st>>>(
                                    g.conv_q, w.gq, g.q_conv, w.gq_c, rows, qdim, verify ? g.snap_q : nullptr, qdim * 3);
                                k_gdp_conv_silu<<<(kdim + 255) / 256, 256, 0, st>>>(
                                    g.conv_k, w.gk, g.k_conv, w.gk_c, rows, kdim, verify ? g.snap_k : nullptr, kdim * 3);
                                k_gdp_conv_silu<<<(vdim + 255) / 256, 256, 0, st>>>(
                                    g.conv_v, w.gv, g.v_conv, w.gv_c, rows, vdim, verify ? g.snap_v : nullptr, vdim * 3);
                            }
                            k_gdp_gates<<<(rows * cfg.gdp_heads + 255) / 256, 256, 0, st>>>(
                                w.dlog, w.blog, g.a_log, g.dt_bias, w.logdec, w.beta, rows, cfg.gdp_heads, cfg.gdp_nh);
                        }
                    }
                    const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
#if defined(STRATA_WMMA_GFX11)
                    if (tiled_gdp && gdp_wy && rows >= 512) {

                        strata::m5_pf::k_m5_gdp_gram<<<dim3(cfg.gdp_heads,(rows+1)/2),128,0,st>>>(
                            w.gk_c,w.gq,rows,cfg.gdp_heads);
                        strata::m5_pf::k_m5_gdp_wy<<<dim3(cfg.gdp_heads, 8), 128, 0, st>>>(
                            w.gq_c, w.gk_c, w.gv_c, w.logdec, w.beta, g.ssm_state, w.rec, rows, cfg.gdp_heads,w.gq);
                    } else if (tiled_gdp && gdp_wave2) {

                        strata::m5_pf::k_m5_gdp_wave<2><<<dim3(cfg.gdp_heads, 8), 128, 0, st>>>(
                            w.gq_c, w.gk_c, w.gv_c, w.logdec, w.beta, g.ssm_state, w.rec, rows, cfg.gdp_heads);
                    } else if (tiled_gdp) {
                        strata::m5_pf::k_m5_gdp_wave<4><<<dim3(cfg.gdp_heads, 4), 128, 0, st>>>(
                            w.gq_c, w.gk_c, w.gv_c, w.logdec, w.beta, g.ssm_state, w.rec, rows, cfg.gdp_heads);
                    } else if (fast_pf && dev_wmma_ok(dev) && gdp_reg && rows >= 32 && !verify &&
                        cfg.gdp_dk == 128 && cfg.gdp_dv == 64 && cfg.gdp_nh == 3) {
                        strata::m5_pf::k_m5_gdp_recurrence_fast<128, 64, 3><<<cfg.gdp_heads, 256, 0, st>>>(
                            w.gq_c, w.gk_c, w.gv_c, w.logdec, w.beta, g.ssm_state, w.rec,
                            rows, cfg.gdp_heads);
                    } else
#endif
                    if (gdp_reg && cfg.gdp_dk == 128 && cfg.gdp_dv == 64 && cfg.gdp_nh == 3) {
                        k_gdp_recurrence_reg<128, 64, 3><<<cfg.gdp_heads, 256, 0, st>>>(
                            w.gq_c, w.gk_c, w.gv_c, w.logdec, w.beta, g.ssm_state, w.rec,
                            verify ? g.snap_ssm : nullptr, (int)ssm_n, rows, cfg.gdp_heads);
                    } else {
                        k_gdp_recurrence<<<cfg.gdp_heads, 256, 0, st>>>(
                            w.gq_c, w.gk_c, w.gv_c, w.logdec, w.beta, g.ssm_state, w.rec,
                            verify ? g.snap_ssm : nullptr, (int)ssm_n, rows, cfg.gdp_heads,
                            cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_nh);
                    }
                    if (fuse_blk && cfg.gdp_dv == 64 && (cfg.gdp_heads & 1) == 0 && g.wo.ki * 16 == odim && g.wo.nj * 16 == D) {
                        k_m5_gdp_onorm_rot<<<dim3(cfg.gdp_heads / 2, rows), 128, 0, st>>>(
                            w.rec, w.gate, g.o_norm, g.wo.suh, w.xrot, cfg.gdp_heads, cfg.eps);
                        launch_exl3_matvec_xrot(w, st, g.wo, w.xrot, rows);
                        k_m5_out_h128_wide_write<<<dim3(D / 128, rows), 128, 0, st>>>(
                            w.partial, g.wo.svh, nullptr, w.streams,
                            bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg.max_forget, D, S);
                    } else {
                        k_gdp_onorm<<<dim3(cfg.gdp_heads, rows), 64, 0, st>>>(w.rec, w.gate, g.o_norm, w.onorm,
                                                                              cfg.gdp_heads, cfg.gdp_dv, cfg.eps);
                        linear_exl3(w, st, g.wo, w.onorm, rows, odim, w.out_a);
                        if (bi == 0 && dump_layer0) {
                            dump_f32("l0_q_conv.f32", w.gq_c, (size_t)rows * qdim, dev);
                            dump_f32("l0_k_conv.f32", w.gk_c, (size_t)rows * kdim, dev);
                            dump_f32("l0_v_conv.f32", w.gv_c, (size_t)rows * vdim, dev);
                            dump_f32("l0_log_decay.f32", w.logdec, (size_t)rows * cfg.gdp_heads, dev);
                            dump_f32("l0_beta.f32", w.beta, (size_t)rows * cfg.gdp_heads * cfg.gdp_nh, dev);
                            dump_f32("l0_rec_out.f32", w.rec, (size_t)rows * odim, dev);
                            dump_f32("l0_normed_o.f32", w.onorm, (size_t)rows * odim, dev);
                            dump_f32("l0_attn_out.f32", w.out_a, (size_t)rows * D, dev);
                        }
                        k_wide_write<<<dim3((D + 255) / 256, rows), 256, 0, st>>>(
                            w.streams, w.out_a, nullptr, bw.attn_conn.write_logit, bw.attn_conn.retention_logit,
                            cfg.max_forget, D, S);
                        if (bi == 0 && dump_layer0) {
                            k_copy_stream0<<<dim3((D + 255) / 256, rows), 256, 0, st>>>(w.streams, w.xn, rows, D, S);
                            dump_f32("l0_hidden_out.f32", w.xn, (size_t)rows * D, dev);
                        }
                    }
                } else {
                    DsaW& d = bw.dsa;
                    const int qdim = cfg.n_heads * cfg.head_dim;
                    const int kvhd = cfg.kv_heads * cfg.head_dim;
                    const bool fuse_dsa_qkv_q8 = fuse_blk && dense6 && kv_q8 &&
                                                 d.wq.words == 96 && d.wk.words == 96 && d.wv.words == 96 &&
                                                 d.wq.ki == d.wk.ki && d.wq.ki == d.wv.ki &&
                                                 (d.wq.ki % 32) == 0 && (qdim & 127) == 0 && (kvhd & 127) == 0;
                    const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx && d.gtt_k && d.gtt_v) ? kv_resident : 0;
                    if (fuse_dsa_qkv_q8) {
                        k_m5_rotate_input_4<<<dim3(D / 128, rows), 128, 0, st>>>(
                            w.xn, D, D,
                            d.wq.suh, w.xrot,
                            d.wk.suh, w.xrot_b,
                            d.wv.suh, w.xrot_c,
                            nullptr, nullptr);
                        float* pq = w.partial;
                        float* pk = pq + (size_t)rows * qdim;
                        float* pv = pk + (size_t)rows * kvhd;
                        launch_dense6_multi3(st, rows, d.wq, w.xrot, pq, d.wk, w.xrot_b, pk, d.wv, w.xrot_c, pv);
                        const int groups = kvhd / 64;
                        k_m5_dsa_out_h128_qkv_q8<<<dim3((qdim + 2 * kvhd) / 128, rows), 128, 0, st>>>(
                            pq, d.wq.svh, w.dq_lin,
                            pk, d.wk.svh, kv_ring > 0 ? d.gtt_k : (d.q8_k + base_pos * groups),
                            pv, d.wv.svh, kv_ring > 0 ? d.gtt_v : (d.q8_v + base_pos * groups),
                            w.q8_status, live_pos, qdim, kvhd, groups,
                            kv_ring > 0 ? d.q8_k : nullptr, kv_ring > 0 ? d.q8_v : nullptr,
                            kv_ring, replay ? 0 : pos0);
                    } else {
                        if (fuse_blk) {
                            k_m5_rotate_input_4<<<dim3(D / 128, rows), 128, 0, st>>>(
                                w.xn, D, D,
                                d.wq.suh, w.xrot,
                                d.wk.suh, w.xrot_b,
                                d.wv.suh, w.xrot_c,
                                nullptr, nullptr);
                            linear_exl3_from_xrot(w, st, d.wq, w.xrot, rows, w.dq_lin);
                            linear_exl3_from_xrot(w, st, d.wk, w.xrot_b, rows, w.dk_lin);
                            linear_exl3_from_xrot(w, st, d.wv, w.xrot_c, rows, w.dv_lin);
                        } else {
                            linear_exl3(w, st, d.wq, w.xn, rows, D, w.dq_lin);
                            linear_exl3(w, st, d.wk, w.xn, rows, D, w.dk_lin);
                            linear_exl3(w, st, d.wv, w.xn, rows, D, w.dv_lin);
                        }
                        if (kv_q8) {
                            const int groups = kvhd / 64;
                            const int min_rp = (kv_ring > 0 && rows > kv_ring) ? (pos0 + rows - kv_ring) : 0;
                            k_m5_cache_q8<<<rows * groups, 32, 0, st>>>(
                                w.dk_lin, kv_ring > 0 ? d.gtt_k : (d.q8_k + base_pos * groups),
                                w.q8_status, live_pos, groups,
                                kv_ring > 0 ? d.q8_k : nullptr, kv_ring, replay ? 0 : pos0, min_rp);
                            k_m5_cache_q8<<<rows * groups, 32, 0, st>>>(
                                w.dv_lin, kv_ring > 0 ? d.gtt_v : (d.q8_v + base_pos * groups),
                                w.q8_status, live_pos, groups,
                                kv_ring > 0 ? d.q8_v : nullptr, kv_ring, replay ? 0 : pos0, min_rp);
                        } else {
                            k_copy_kv<<<dim3((cfg.head_dim + 255) / 256, rows), 256, 0, st>>>(
                                w.dk_lin, w.dv_lin, d.kcache, d.vcache, rows, pos0, cfg.head_dim, live_pos);
                        }
                    }
                    if (bw.spec.has_indexer) {
                        k_layernorm_out<<<rows, 256, 0, st>>>(
                            w.xn, d.idx_qnorm_w, d.idx_qnorm_b, w.qnorm, D, cfg.idx_eps);
                        linear_bf16(w, st, d.idx_wq_b, D, cfg.idx_heads * cfg.idx_dim, w.qnorm, rows, D,
                                    w.idx_dq, cfg.idx_heads * cfg.idx_dim, true);
                        linear_bf16(w, st, d.idx_wk, D, cfg.idx_dim, w.xn, rows, D, w.idx_dk, cfg.idx_dim, true);
                        if (index_append && rows >= 2 && kv_q8) {
                            k_m5_index_append<<<rows,256,0,st>>>(w.idx_dk,d.idx_knorm_w,d.idx_knorm_b,
                                cfg.idx_eps,d.q8_idx+base_pos*2,w.q8_status,live_pos);
                        } else if (kv_q8) {
                            k_layernorm_out<<<rows, 256, 0, st>>>(
                                w.idx_dk, d.idx_knorm_w, d.idx_knorm_b, w.idx_dk, cfg.idx_dim, cfg.idx_eps);
                            const int groups = cfg.idx_dim / 64;
                            k_m5_cache_q8<<<rows * groups, 32, 0, st>>>(
                                w.idx_dk, d.q8_idx + base_pos * groups, w.q8_status, live_pos, groups);
                        } else {
                            k_layernorm_out<<<rows,256,0,st>>>(w.idx_dk,d.idx_knorm_w,d.idx_knorm_b,
                                d.idx_kcache+base_pos*cfg.idx_dim,cfg.idx_dim,cfg.idx_eps,live_pos);
                        }
                        linear_bf16(w, st, d.idx_weigh, D, cfg.idx_heads, w.xn, rows, D,
                                    w.idx_dw, cfg.idx_heads, true);
                        if (kv_q8) k_m5_rotate64<false><<<rows * cfg.idx_heads * cfg.idx_dim / 64, 32, 0, st>>>(w.idx_dq);
                        const int sc_cap = std::max(1, w.score_rows_cap);
                        for (int sr = 0; sr < rows; sr += sc_cap) {
                            const int sc = std::min(sc_cap, rows - sr);
                            const int cur_pos0 = pos0 + sr;
                            const int max_valid = cur_pos0 + sc;
                            if (max_valid > cfg.dsa_topk) {
                                const int nblocks = replay ? 512 : (max_valid + 7) / 8;
#if defined(STRATA_WMMA_GFX11)
                                if (kv_q8 && fast_index && !live_pos && sc >= 16 && dev_wmma_ok(dev)) {
                                    k_m5_index_tile<<<dim3((max_valid + 63) / 64, (sc + 15) / 16), 128, 0, st>>>(
                                        w.idx_dq + (size_t)sr * 512, w.idx_dw + (size_t)sr * 4,
                                        d.q8_idx, w.scores, sc, cur_pos0, w.max_ctx);
                                } else
#endif
                                if (kv_q8) {
                                    k_dsa_scores<<<dim3(nblocks, sc), 256, 0, st>>>(
                                        w.idx_dq + (size_t)sr * cfg.idx_heads * cfg.idx_dim,
                                        w.idx_dw + (size_t)sr * cfg.idx_heads,
                                        d.q8_idx, w.scores, sc, cur_pos0,
                                        cfg.idx_heads, cfg.idx_dim, w.max_ctx, live_pos, fast_index);
                                } else {
                                    k_dsa_scores<<<dim3(nblocks, sc), 256, 0, st>>>(
                                        w.idx_dq + (size_t)sr * cfg.idx_heads * cfg.idx_dim,
                                        w.idx_dw + (size_t)sr * cfg.idx_heads,
                                        d.idx_kcache, w.scores, sc, cur_pos0,
                                        cfg.idx_heads, cfg.idx_dim, w.max_ctx, live_pos);
                                }
                            }
                            k_dsa_topk_select<<<dim3(1, sc), 256, 0, st>>>(
                                w.scores, w.topk_idx + (size_t)sr * cfg.dsa_topk, w.topk_cnt + sr,
                                sc, cur_pos0, cfg.dsa_topk, w.max_ctx, live_pos, fast_index);
                        }
                    } else {
                        k_dsa_topk_select<<<dim3(1, rows), 256, 0, st>>>(
                            w.scores, w.topk_idx, w.topk_cnt, rows, pos0, cfg.dsa_topk, w.max_ctx, live_pos, fast_index);
                    }
                    if (dump_layer0 && bi == dump_dsa_block) {
                        dump_i32("dsa_topk_idx.i32", w.topk_idx, (size_t)rows * cfg.dsa_topk, dev);
                        dump_i32("dsa_topk_cnt.i32", w.topk_cnt, (size_t)rows, dev);
                    }
                    const float scale = 1.0f / std::sqrt((float)cfg.head_dim);
                    if (kv_q8) {
                        if (!fuse_dsa_qkv_q8) k_m5_rotate64<false><<<rows * qdim / 64, 32, 0, st>>>(w.dq_lin);
                        if (!run_tiled_attention(w, st, w.dq_lin, d.q8_k, d.q8_v, w.topk_idx, w.topk_cnt,
                                w.attn_out, rows, d.gtt_k, d.gtt_v, kv_ring, replay ? 0 : pos0, live_pos,
                                0, d.dsa_idx, dsa_total, verify || (need_head && rows == 1)))
                            k_dsa_attention<<<dim3(rows, cfg.n_heads), 256, 0, st>>>(
                                w.dq_lin, d.q8_k, d.q8_v, w.topk_idx, w.topk_cnt, w.attn_out,
                                rows, cfg.n_heads, cfg.head_dim, cfg.dsa_topk, scale,
                                kv_ring > 0 ? d.gtt_k : nullptr, kv_ring > 0 ? d.gtt_v : nullptr,
                                kv_ring, replay ? 0 : pos0, live_pos);
                        k_m5_rotate64<true><<<rows * qdim / 64, 32, 0, st>>>(w.attn_out);
                    } else {
                        k_dsa_attention<<<dim3(rows, cfg.n_heads), 256, 0, st>>>(
                            w.dq_lin, d.kcache, d.vcache, w.topk_idx, w.topk_cnt, w.attn_out,
                            rows, cfg.n_heads, cfg.head_dim, cfg.dsa_topk, scale);
                    }
                    if (fuse_blk && d.wo.nj * 16 == D) {
                        k_rotate_input<<<dim3((d.wo.ki * 16) / 128, rows), 128, 0, st>>>(
                            w.attn_out, d.wo.suh, w.xrot, rows, d.wo.ki * 16, qdim);
                        launch_exl3_matvec_xrot(w, st, d.wo, w.xrot, rows);
                        k_m5_out_h128_wide_write<<<dim3(D / 128, rows), 128, 0, st>>>(
                            w.partial, d.wo.svh, nullptr, w.streams,
                            bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg.max_forget, D, S);
                    } else {
                        linear_exl3(w, st, d.wo, w.attn_out, rows, qdim, w.out_a);
                        k_wide_write<<<dim3((D + 255) / 256, rows), 256, 0, st>>>(
                            w.streams, w.out_a, nullptr, bw.attn_conn.write_logit, bw.attn_conn.retention_logit,
                            cfg.max_forget, D, S);
                    }
                }
            };
            if (bw.spec.mixer != 0) {
                if (!pair) mix(rows, pos0);
                else {

                    float* base = w.streams;
                    for (int a : {0, 1}) {
                        bind_slot(pair->slot[a]);
                        w.streams = base + (size_t)a*(rows/2)*S*D;
                        mix(rows/2, pair->pos[a]);
                    }
                    w.streams = base;
                    bind_slot(pair->slot[0]);
                }
            }
            if (bw.spec.ffn == 1) {
                if (fuse_blk && bw.dense.w1.ki * 16 == D && bw.dense.w1.nj * 16 == cfg.dense_ff &&
                    bw.dense.w2.ki * 16 == cfg.dense_ff && bw.dense.w2.nj * 16 == D) {
                    k_m5_wide_read_rms_fast<<<rows, 256, 0, st>>>(
                        w.streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm, w.xn, D, S, cfg.eps,
                        bw.dense.w1.suh, w.xrot);
                    launch_exl3_matvec_xrot(w, st, bw.dense.w1, w.xrot, rows);
                    k_m5_out_h128_act_rot<<<dim3(cfg.dense_ff / 128, rows), 128, 0, st>>>(
                        w.partial, bw.dense.w1.svh, bw.dense.w2.suh, w.xrot, cfg.dense_ff, clamp_scale);
                    launch_exl3_matvec_xrot(w, st, bw.dense.w2, w.xrot, rows);
                    k_m5_out_h128_wide_write<<<dim3(D / 128, rows), 128, 0, st>>>(
                        w.partial, bw.dense.w2.svh, nullptr, w.streams,
                        bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg.max_forget, D, S);
                } else {
                    k_wide_read_rms<<<rows, 256, 0, st>>>(
                        w.streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm, w.xn, D, S, cfg.eps);
                    linear_exl3(w, st, bw.dense.w1, w.xn, rows, D, w.mid);
                    k_clamped_relu2<<<(int)(((size_t)rows * cfg.dense_ff + 255) / 256), 256, 0, st>>>(
                        w.mid, (int64_t)rows * cfg.dense_ff, clamp_scale);
                    linear_exl3(w, st, bw.dense.w2, w.mid, rows, cfg.dense_ff, w.out_a);
                    k_wide_write<<<dim3((D + 255) / 256, rows), 256, 0, st>>>(
                        w.streams, w.out_a, nullptr, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit,
                        cfg.max_forget, D, S);
                }
            } else if (bw.spec.ffn == 2) {
                bool shared_prerot = false;
                if (dual_moe_no_mixer && bw.moe.shared_w1.ki * 16 == D) {
                    k_m5_wide_read_rms_dual<<<rows, 256, 0, st>>>(
                        w.streams,
                        bw.shortcut_read, bw.shortcut_norm, w.shortcut,
                        bw.ffn_conn.read_logit, bw.ffn_conn.norm, w.xn,
                        D, cfg.eps, bw.moe.shared_w1.suh, w.xrot);
                    shared_prerot = true;
                } else if (fuse_blk && bw.moe.shared_w1.ki * 16 == D) {
                    k_m5_wide_read_rms_fast<<<rows, 256, 0, st>>>(
                        w.streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm, w.xn, D, S, cfg.eps,
                        bw.moe.shared_w1.suh, w.xrot);
                    shared_prerot = true;
                } else {
                    k_wide_read_rms<<<rows, 256, 0, st>>>(
                        w.streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm, w.xn, D, S, cfg.eps);
                }
                run_moe(w, st, bw, bi, rows, pos0, shared_prerot);
            }
            if (prof) CK(cudaEventRecord(prof_end[bi], st));
        };

        int cur_dev = dev_list[0];
        for (int first = 0, last; first < (int)blocks.size(); first = last) {
            const int dev = blocks[first].dev;
            last = first + 1;
            while (last < (int)blocks.size() && blocks[last].dev == dev) ++last;
            Workspace& w = ws_of_dev(dev);
            cudaStream_t st = stream_of_dev(dev);
            if (dev != cur_dev) {
                cross_copy(ws_of_dev(cur_dev), cur_dev, w, dev, (size_t)rows * S * D * 4);
                cur_dev = dev;
                if (shifted && !pair && dev == mtp.dev) {
                    mtp_lookup_embeds(pinned_toks + pinned_token_capacity, shifted, st);
                    embeds_ready = true;
                }
            }
            CK(cudaSetDevice(dev));
            if (rows > w.tmax) throw std::runtime_error("mistral5: rows exceed workspace tmax");
            if (graph_enabled && account_routes)
                for (int bi = first; bi < last; ++bi)
                    if (blocks[bi].spec.ffn == 2) account_moe_routes(bi, rows);
            auto range = [&] {
                for (int bi = first; bi < last; ++bi) enqueue_block(bi, w, st);
            };
            if (replay) {
                k_m5_position<<<1, 32, 0, st>>>(w.graph_pos, pos0);
                if (ep_replay) {

                    submit_graph(dev, GraphPart::Target, rows, end > (size_t)cfg.dsa_topk, range, true);
                    CK(cudaMemsetAsync(&ep_main->routes, 0, sizeof(uint32_t), st));
                    CK(cudaSetDevice(dev_list[1]));
                    submit_graph(dev_list[1], GraphPart::Target, rows, false, [&] {
                        for (const auto& block : blocks) {
                            if (rows == 3 && block.spec.mixer == 1 && block.gdp.peer_k.tr) {
                                k_m5_ep_wait<<<1, 32, 0, stream1>>>(ep_peer, false);
                                k_m5_ep_copy_k_input<<<9, 256, 0, stream1>>>(peer_k_input, ws2.xrot_b);
                                auto remote = [&]<bool Native>() {
                                    k_m5_dense6<3, 4, Native><<<576, 128, 0, stream1>>>(
                                        block.gdp.peer_k.tr, ws2.xrot_b, main_k_result, 192, 576);
                                };
                                if (dense_native) remote.template operator()<true>();
                                else remote.template operator()<false>();
                                k_m5_ep_signal<<<1, 32, 0, stream1>>>(ep_peer, ep_main, false);
                            }
                            if (block.spec.ffn != 2) continue;
                            const MoeW& m = block.moe;
                            k_m5_ep_wait<<<1, 32, 0, stream1>>>(ep_peer, false);
                            run_routed(ws2, stream1, m, rows, m.peer_w1, m.peer_w2, ws2.router_ids);
                            k_m5_ep_signal<<<1, 32, 0, stream1>>>(ep_peer, ep_main, false);
                        }
                    });
                    CK(cudaMemcpyAsync(ep_host + 1, ep_peer, sizeof(M5EpBell), cudaMemcpyDeviceToHost, stream1));
                    CK(cudaSetDevice(dev));
                }
                submit_graph(dev, GraphPart::Target, rows, end > (size_t)cfg.dsa_topk, range);
                if (ep_replay)
                    CK(cudaMemcpyAsync(ep_host, ep_main, sizeof(M5EpBell), cudaMemcpyDeviceToHost, st));
            } else if (pf_dma && rows>=4096 && expert_active_slots_>=2*pf_width) {

                for (int i=0;i<2*pf_width;++i) {
                    auto& slot=expert_slots_[i];
                    if (slot.block<0) continue;
                    auto& info=expert_blocks_[slot.block];
                    info.host_w1[slot.expert]=info.orig_w1[slot.expert];
                    info.host_w2[slot.expert]=info.orig_w2[slot.expert];
                    expert_slot_of_key_[(size_t)slot.block*cfg.num_experts+slot.expert]=-1;
                    slot.block=slot.expert=-1;
                }
                for (int b:pf_layers) expert_blocks_[b].desc_dirty=true;
                pf_index=0;
                try {
                    prefetch_layer(0,rows);
                    prefetch_layer(1,rows);
                    range();
                    if (pf_index!=-1) throw std::runtime_error("mistral5: incomplete prefill DMA range");
                } catch (...) {

                    pf_index=-1;
                    CK(cudaStreamSynchronize(pf_dma));
                    throw;
                }
            } else range();

            if (kv_q8 && need_head)
                CK(cudaMemcpyAsync(pinned_q8_status + (dev != dev_list[0]), w.q8_status,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        }
        if (!need_head && !draft_active) return;

        const int hd = ws_head_dev_;
        if (cur_dev != hd) {
            Workspace& srcw = ws_of_dev(cur_dev);
            Workspace& dstw = ws_of_dev(hd);
            cross_copy(srcw, cur_dev, dstw, hd, (size_t)rows * S * D * 4);
            cur_dev = hd;
        }
        CK(cudaSetDevice(hd));
        cudaStream_t hst = stream_of_dev(hd);
        Workspace& wh = ws_of_dev(hd);
        if (prof) CK(cudaEventRecord(prof_head_begin, hst));
        if (pair) {
            const int span = rows/2;
            for (int a : {0, 1}) {
                bind_slot(pair->slot[a]);
                k_wide_read_rms<<<span,256,0,hst>>>(wh.streams + (size_t)a*span*S*D,
                    final_read, final_norm, wh.out_a, D, S, cfg.eps);
                CK(cudaMemcpyAsync(mtp.last_target_h, wh.out_a + (size_t)(span-1)*D,
                    D*sizeof(float), cudaMemcpyDeviceToDevice, hst));
                mtp_lookup_embeds(pinned_toks + pinned_token_capacity + a*span, span, hst);
                mtp_forward_step(wh.out_a, span, pair->pos[a], nullptr, hst);
            }
            bind_slot(pair->slot[0]);
            return;
        }
        if (verify || draft_active) {
            if (fuse_kernels && rows <= 8)
                k_m5_wide_read_rms_fast<<<rows, 256, 0, hst>>>(
                    wh.streams, final_read, final_norm, wh.out_a, D, S, cfg.eps);
            else
                k_wide_read_rms<<<rows, 256, 0, hst>>>(
                    wh.streams, final_read, final_norm, wh.out_a, D, S, cfg.eps);
        } else {
            if (fuse_kernels)
                k_m5_wide_read_rms_fast<<<1, 256, 0, hst>>>(
                    wh.streams + (size_t)(rows - 1) * S * D, final_read, final_norm,
                    wh.out_a + (size_t)(rows - 1) * D, D, S, cfg.eps);
            else
                k_wide_read_rms<<<1, 256, 0, hst>>>(
                    wh.streams + (size_t)(rows - 1) * S * D, final_read, final_norm,
                    wh.out_a + (size_t)(rows - 1) * D, D, S, cfg.eps);
        }
        const int n_head_rows = verify ? rows : 1;
        const float* head_in = verify ? wh.out_a : (wh.out_a + (size_t)(rows - 1) * D);
        if (draft_active) {
            if (verify) {
                mtp_verify_pos0 = pos0;
                CK(cudaMemcpyAsync(mtp.verify_h_buf, head_in, (size_t)n_head_rows * D * sizeof(float),
                                   cudaMemcpyDeviceToDevice, hst));
            } else {
                CK(cudaMemcpyAsync(mtp.last_target_h, head_in, (size_t)D * sizeof(float),
                                   cudaMemcpyDeviceToDevice, hst));
                if (shifted) {
                    if (!embeds_ready) mtp_lookup_embeds(pinned_toks + pinned_token_capacity, shifted, hst);
                    if (host_img_embd && host_img_rows && n_img_rows > 0) {

                        if (mtp.dev == dev_list[0]) {
                            k_m5_override_mtp_embeds<<<dim3((D + 255) / 256, shifted), 256, 0, hst>>>(
                                ws0.img_embd, ws0.img_row_idx + 1, mtp.e_buf, D);
                        } else {
                            if (ws2.img_embd == nullptr) {

                                for (int sr = 0; sr < shifted; ++sr) {
                                    const int idx = host_img_rows[1 + sr];
                                    if (idx >= 0) {
                                        CK(cudaMemcpyAsync(mtp.e_buf + (size_t)sr * D,
                                                           ws0.pinned_img_embd + (size_t)idx * D,
                                                           (size_t)D * sizeof(float), cudaMemcpyHostToDevice, hst));
                                    }
                                }
                            }
                        }
                    }
                    mtp_forward_step(wh.out_a, shifted, pos0, nullptr, hst);
                }
                if (!need_head) return;
            }
        }
        if (dump_layer0) dump_f32("final_hidden.f32", head_in, (size_t)n_head_rows * D, hd);
        const size_t logit_count = (size_t)n_head_rows * (size_t)cfg.n_vocab;
        const std::vector<float>& fixture = verify && !verify_logits_fixture.empty()
            ? verify_logits_fixture : logits_fixture;
        const bool graph_pick = replay && !host_logits && (!sampling || !sampling->needs_logits()) &&
                                wh.sampler_scratch && fixture.empty() && !inject_nonfinite;
        auto check_logits = [&] {
            CK(cudaMemsetAsync(wh.picked + kM5NonfinitePickSlot, 0, sizeof(int32_t), hst));
            k_logits_nonfinite<<<(unsigned int)((logit_count + 255) / 256), 256, 0, hst>>>(
                wh.logits, logit_count, wh.picked + kM5NonfinitePickSlot);
        };
        if (graph_pick) {

            if (!device_window) {
                auto& hp = *wh.pinned_sampler_params;
                hp = {};
                hp.greedy = hp.min_keep = hp.top_k = 1;
                hp.top_p = 1.0f;
                CK(cudaMemcpyAsync(wh.sampler_params, &hp, sizeof(hp), cudaMemcpyHostToDevice, hst));
            }
            submit_graph(hd, GraphPart::Head, n_head_rows, false, [&] {
                linear_head(hst, head_in, n_head_rows, D, wh.logits);
                check_logits();
                strata::kernels::sample_tokens_graph(wh.logits, n_head_rows, cfg.n_vocab,
                    wh.sampler_params, wh.sampler_scratch, wh.picked, hst);
            });
        } else linear_head(hst, head_in, n_head_rows, D, wh.logits);
        if (!fixture.empty()) {
            const int fixture_rows = (int)(fixture.size() / (size_t)cfg.n_vocab);

            std::memcpy(wh.pinned_logits, fixture.data(), fixture.size() * sizeof(float));
            for (int row = 0; row < n_head_rows; ++row) {
                const int fixture_row = fixture_rows == 1 ? 0 : row;
                CK(cudaMemcpyAsync(wh.logits + (size_t)row * cfg.n_vocab,
                                   (const float*)wh.pinned_logits + (size_t)fixture_row * cfg.n_vocab,
                                   (size_t)cfg.n_vocab * sizeof(float), cudaMemcpyHostToDevice, hst));
            }
        }
        if (inject_nonfinite) k_inject_nonfinite_logit<<<1, 32, 0, hst>>>(wh.logits);
        if (!final_logits_dump.empty()) {
            std::vector<float> host(logit_count);
            CK(cudaMemcpyAsync(host.data(), wh.logits, logit_count * sizeof(float), cudaMemcpyDeviceToHost, hst));
            CK(cudaStreamSynchronize(hst));
            std::ofstream file(final_logits_dump, std::ios::binary | std::ios::trunc);
            file.write(reinterpret_cast<const char*>(host.data()), (std::streamsize)(logit_count * sizeof(float)));
            if (!file) throw std::runtime_error("mistral5: cannot write final-logits capture");
        }

        if (!graph_pick) check_logits();
        auto finish_window = [&] {
            await_result(hst);
            if (ep_replay) {
                if (ep_host[0].failed || ep_host[1].failed || ep_host[0].seq != ep_host[1].seq)
                    throw std::runtime_error("mistral5: expert parallel doorbell timeout or sequence mismatch");
                routes_main -= ep_host[0].routes;
                routes_peer += ep_host[0].routes;
            }
            if (kv_q8 && (pinned_q8_status[0] || pinned_q8_status[1]))
                wh.pinned_picked[kM5NonfinitePickSlot] = 1;
            if (prof) profile_report();
        };
        if (dump_layer0) dump_f32("final_logits.f32", wh.logits, logit_count, hd);
        if (host_logits) {
            CK(cudaMemcpyAsync(wh.pinned_logits, wh.logits, logit_count * 4,
                               cudaMemcpyDeviceToHost, hst));
            CK(cudaMemcpyAsync(wh.pinned_picked + kM5NonfinitePickSlot,
                               wh.picked + kM5NonfinitePickSlot, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, hst));
            if (prof) CK(cudaEventRecord(prof_head_end, hst));
            finish_window();
            return;
        }
        if (sampling && sampling->temperature > 0.0f && sampling->top_k == 0 &&
            (sampling->top_p < 1.0f || sampling->has_penalties()))
            throw std::runtime_error("mistral5: top_k=0 nucleus/penalty sampling requires the host-logits fallback");
        const bool greedy = sampling == nullptr || sampling->temperature <= 0.0f;

        if (graph_pick) {

        } else if (!greedy && sampling && sampling->top_k == 0 && sampling->top_p == 1.0f) {
            if (verify && mtp.loaded && n_head_rows > 1) {
                const int q_vocab = mtp_draft_vocab > 0 ? mtp_draft_vocab : cfg.n_vocab;
                const int n_q = last_verify_used_mtp ? (n_head_rows - 1) : 0;
                k_m5_verify_topk_off<<<n_head_rows, 1024, 0, hst>>>(
                    wh.logits, mtp.draft_logits, mtp.draft_norm, mtp.tok_buf + 1,
                    n_head_rows, cfg.n_vocab, q_vocab, n_q,
                    sampling->min_p, sampling->temperature, sampling->seed, sample_counter,
                    wh.picked + kM5NonfinitePickSlot, wh.picked);
            } else {
                k_sample_topk_off_prefix<<<n_head_rows, 256, 0, hst>>>(
                    wh.logits, cfg.n_vocab, n_head_rows, sampling->min_p, sampling->temperature,
                    sampling->seed, sample_counter, wh.topk_off_scratch,
                    wh.picked + kM5NonfinitePickSlot, wh.picked);
            }
        } else if (!greedy && sampling && sampling->top_k > 0 && verify && mtp.loaded && n_head_rows > 1) {
            strata::kernels::SamplerParams sp;
            sp.greedy = false;
            sp.seed = sampling->seed;
            sp.counter = sample_counter;
            sp.top_k = sampling->top_k;
            sp.top_p = sampling->top_p;
            sp.min_p = sampling->min_p;
            sp.temperature = sampling->temperature;
            sp.min_keep = 1;
            const int n_q = last_verify_used_mtp ? (n_head_rows - 1) : 0;
            if (!strata::kernels::sample_tokens_spec(
                    wh.logits, n_head_rows, cfg.n_vocab, nullptr, 0, sp,
                    mtp.tok_buf + 1, mtp.q_buf, n_q, wh.picked, hst)) {
                strata::kernels::sample_tokens(wh.logits, n_head_rows, cfg.n_vocab, nullptr, 0,
                                               sp, wh.picked, hst);
            }
        } else if (wh.sampler_scratch) {
            strata::kernels::SamplerDeviceParams hp{};
            hp.seed = sampling ? sampling->seed : 0;
            hp.counter = sample_counter;
            hp.temperature = sampling ? sampling->temperature : 0.0f;
            hp.top_p = sampling ? sampling->top_p : 1.0f;
            hp.min_p = sampling ? sampling->min_p : 0.0f;
            hp.top_k = sampling ? sampling->top_k : 20;
            hp.min_keep = 1;
            hp.greedy = greedy ? 1 : 0;
            hp.gumbel = 0;
            *wh.pinned_sampler_params = hp;
            CK(cudaMemcpyAsync(wh.sampler_params, wh.pinned_sampler_params, sizeof(hp),
                               cudaMemcpyHostToDevice, hst));
            strata::kernels::sample_tokens_graph(wh.logits, n_head_rows, cfg.n_vocab,
                                                 wh.sampler_params, wh.sampler_scratch, wh.picked, hst);
        } else if (greedy) {
            strata::kernels::argmax_rows(wh.logits, n_head_rows, cfg.n_vocab,
                                         wh.argmax_scratch, wh.picked, hst);
        } else {
            strata::kernels::SamplerParams sp;
            sp.greedy = false;
            sp.seed = sampling->seed;
            sp.counter = sample_counter;
            sp.top_k = sampling->top_k;
            sp.top_p = sampling->top_p;
            sp.min_p = sampling->min_p;
            sp.temperature = sampling->temperature;
            strata::kernels::sample_tokens(wh.logits, n_head_rows, cfg.n_vocab, nullptr, 0,
                                           sp, wh.picked, hst);
        }
        if (sampling && sampling->logprobs >= 0) {
            k_logprobs_raw_rows<<<n_head_rows, 256, m5_logprob_shared_bytes(cfg.n_vocab), hst>>>(
                wh.logits, wh.picked, wh.picked + kM5NonfinitePickSlot,
                cfg.n_vocab, n_head_rows, sampling->logprobs, wh.logprob_rows);
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(wh.pinned_logprob_rows, wh.logprob_rows,
                               (size_t)n_head_rows * sizeof(M5LogprobRecord), cudaMemcpyDeviceToHost, hst));
        }
        CK(cudaMemcpyAsync(wh.pinned_picked, wh.picked, (size_t)n_head_rows * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, hst));
        CK(cudaMemcpyAsync(wh.pinned_picked + kM5NonfinitePickSlot,
                           wh.picked + kM5NonfinitePickSlot, sizeof(int32_t),
                           cudaMemcpyDeviceToHost, hst));
        if (prof) CK(cudaEventRecord(prof_head_end, hst));
        finish_window();
    }

    int verify_drafts(int32_t seed, int pos, int count, int32_t* drafts, const Sampling* sampling,
                      bool use_mtp_draft = true) {
        if (count < 1 || count > 7 || pos < 1 || (size_t)pos + count + 1 > (size_t)max_ctx)
            throw std::runtime_error("mistral5: invalid verify window");
        last_verify_used_mtp = mtp.loaded && use_mtp_draft;
        if (graph_enabled && mtp.loaded && use_mtp_draft) {
            if (count > mtp_max_drafts) throw std::runtime_error("mistral5: invalid MTP depth");
            CK(cudaSetDevice(mtp.dev));
            count = enqueue_mtp_graph(seed, pos, count, sampling);
            forward_window(nullptr, count + 1, pos, true, true, sampling, false, (uint64_t)pos);

            for (int k = 0; k < count; ++k) {
                const int32_t token = mtp.pinned_ids[k + 1];
                if (token < 0 || token >= cfg.n_vocab) throw std::runtime_error("mistral5: invalid MTP graph pick");
                drafts[k] = token;
                if (is_eos(token)) return k + 1;
            }
        } else {
            if (mtp.loaded && !use_mtp_draft) {
                CK(cudaSetDevice(mtp.dev));
                cudaStream_t hst = stream_of_dev(mtp.dev);
                mtp.pinned_ids[0] = seed;
                mtp_lookup_embeds(mtp.pinned_ids, 1, hst);
                mtp_forward_step(mtp.last_target_h, 1, pos - 1, nullptr, hst);
            }
            if (mtp.loaded && sampling && sampling->temperature > 0.0f) {
                CK(cudaSetDevice(mtp.dev));
                CK(cudaMemcpyAsync(mtp.tok_buf + 1, drafts, (size_t)count * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_of_dev(mtp.dev)));
            }
            int32_t win[8] = {seed};
            std::copy_n(drafts, count, win + 1);
            forward_window(win, count + 1, pos, true, true, sampling, false, (uint64_t)pos);
        }
        return count;
    }

    void commit_verify_state(int win_row, const int32_t* accepted_drafts = nullptr) {
        if (mtp.loaded) {
            CK(cudaSetDevice(mtp.dev));
            cudaStream_t hst = stream_of_dev(mtp.dev);
            CK(cudaMemcpyAsync(mtp.last_target_h,
                               mtp.verify_h_buf + (size_t)win_row * cfg.dim,
                               (size_t)cfg.dim * sizeof(float), cudaMemcpyDeviceToDevice, hst));
            if (win_row > 0 && accepted_drafts) {
                std::copy_n(accepted_drafts, win_row, mtp.pinned_ids + 4);
                mtp_lookup_embeds(mtp.pinned_ids + 4, win_row, hst);
                mtp_forward_step(mtp.verify_h_buf, win_row, mtp_verify_pos0, nullptr, hst);
            }
        }
        if (fuse_kernels && (gdp_snap_table_[0] || gdp_snap_table_[1])) {
            const int ssm_n = cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
            const int q_n = cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
            const int k_n = q_n * cfg.gdp_nh;
            const int v_n = cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1);
            const int total = ssm_n + q_n + k_n + v_n;
            for (int di = 0; di < n_dev; ++di) {
                if (gdp_snap_count_[di] <= 0 || !gdp_snap_table_[di]) continue;
                const int d = dev_list[di];
                CK(cudaSetDevice(d));
                k_m5_commit_gdp_snaps<<<dim3((total + 255) / 256, gdp_snap_count_[di]), 256, 0, stream_of_dev(d)>>>(
                    gdp_snap_table_[di], win_row, ssm_n, q_n, k_n, v_n);
            }
            return;
        }
        for (auto& bw : blocks) {
            if (bw.spec.mixer != 1) continue;
            GdpW& g = bw.gdp;
            const int d = bw.dev;
            cudaStream_t st = stream_of_dev(d);
            CK(cudaSetDevice(d));
            const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
            const size_t q_n = (size_t)cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
            const size_t k_n = q_n * cfg.gdp_nh;
            const size_t v_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1);
            if (win_row <= 0) {

            }
            CK(cudaMemcpyAsync(g.ssm_state, g.snap_ssm + (size_t)win_row * ssm_n, ssm_n * 4,
                               cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(g.conv_q, g.snap_q + (size_t)win_row * q_n, q_n * 4,
                               cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(g.conv_k, g.snap_k + (size_t)win_row * k_n, k_n * 4,
                               cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(g.conv_v, g.snap_v + (size_t)win_row * v_n, v_n * 4,
                               cudaMemcpyDeviceToDevice, st));
        }
    }

    void sample_greedy_rows(Workspace& wh, const float* logits, int n_rows, int n_vocab,
                            int32_t* out, cudaStream_t hst) {
        if (strata::kernels::argmax_rows_wanted() && wh.argmax_scratch) {
            strata::kernels::argmax_rows(logits, n_rows, n_vocab, wh.argmax_scratch, out, hst);
        } else if (wh.sampler_scratch) {
            strata::kernels::SamplerDeviceParams hp{};
            hp.greedy = 1; hp.min_keep = 1; hp.top_k = 1; hp.top_p = 1.0f;
            *wh.pinned_sampler_params = hp;
            CK(cudaMemcpyAsync(wh.sampler_params, wh.pinned_sampler_params, sizeof(hp),
                               cudaMemcpyHostToDevice, hst));
            strata::kernels::sample_tokens_graph(logits, n_rows, n_vocab,
                                                 wh.sampler_params, wh.sampler_scratch, out, hst);
        } else {
            strata::kernels::SamplerParams sp;
            sp.greedy = true;
            strata::kernels::sample_tokens(logits, n_rows, n_vocab, nullptr, 0, sp, out, hst);
        }
    }

    struct M5BatchReq {
        int logprobs = -1;
        bool greedy = true;
        bool host_logits = false;
        float temperature = 0.0f;
        float top_p = 1.0f;
        float min_p = 0.0f;
        int top_k = 0;
        uint64_t seed = 1;
        bool draft_has_q = false;
    };

    void mtp_forward_step_batch(int C, const int* slot_ids, const int32_t* kv_pos_arr,
                                const float* h_in, float* h_out, cudaStream_t st) {
        const int D = cfg.dim, LD = cfg.latent, K = cfg.top_k, R = C * K;
        Workspace& w = ws_of_dev(mtp.dev);
        DsaW& d = mtp.dsa;
        MoeW& m = mtp.moe;
        const bool fuse_mtp = fuse_kernels && C >= 1 && C <= 8 && D == 3072 && LD == 768;
        k_mtp_norm_concat_eh<<<dim3(2, C), 256, 0, st>>>(
            mtp.e_buf, h_in, mtp.norm_e, mtp.norm_h, mtp.eh_cat, D, cfg.eps);
        linear_exl3(w, st, mtp.mtp_linear, mtp.eh_cat, C, 2 * D, mtp.res_buf);
        k_rmsnorm_out<<<C, 256, 0, st>>>(mtp.res_buf, mtp.attn_norm, w.xn, D, cfg.eps);
        if (fuse_mtp && h_out) {
            k_m5_rotate_input_4<<<dim3(D / 128, C), 128, 0, st>>>(
                w.xn, D, D,
                d.wq.suh, w.xrot,
                d.wk.suh, w.xrot_b,
                d.wv.suh, w.xrot_c,
                nullptr, nullptr);
            linear_exl3_from_xrot(w, st, d.wk, w.xrot_b, C, w.dk_lin);
            linear_exl3_from_xrot(w, st, d.wv, w.xrot_c, C, w.dv_lin);
        } else {
            linear_exl3(w, st, d.wk, w.xn, C, D, w.dk_lin);
            linear_exl3(w, st, d.wv, w.xn, C, D, w.dv_lin);
        }
        linear_bf16(w, st, d.idx_wk, D, cfg.idx_dim, w.xn, C, D, w.idx_dk, cfg.idx_dim, true);
        if (kv_q8)
            k_layernorm_out<<<C, 256, 0, st>>>(w.idx_dk, d.idx_knorm_w, d.idx_knorm_b,
                                               w.idx_dk, cfg.idx_dim, cfg.idx_eps);
        const int kv_groups = cfg.head_dim / 64;
        const int idx_groups = cfg.idx_dim / 64;
        const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx && mtp.gtt_k && mtp.gtt_v) ? kv_resident : 0;
        for (int c = 0; c < C; ++c) {
            const M5SlotState& sl = slots_[slot_ids[c]];
            const int p = kv_pos_arr[c];
            if (kv_q8) {
                k_m5_cache_q8<<<kv_groups, 32, 0, st>>>(
                    w.dk_lin + (size_t)c * cfg.head_dim,
                    kv_ring > 0 ? sl.mtp_gtt_k : (sl.mtp_q8_k + (size_t)p * kv_groups),
                    w.q8_status, nullptr, kv_groups,
                    kv_ring > 0 ? sl.mtp_q8_k : nullptr, kv_ring, p);
                k_m5_cache_q8<<<kv_groups, 32, 0, st>>>(
                    w.dv_lin + (size_t)c * cfg.head_dim,
                    kv_ring > 0 ? sl.mtp_gtt_v : (sl.mtp_q8_v + (size_t)p * kv_groups),
                    w.q8_status, nullptr, kv_groups,
                    kv_ring > 0 ? sl.mtp_q8_v : nullptr, kv_ring, p);
                k_m5_cache_q8<<<idx_groups, 32, 0, st>>>(
                    w.idx_dk + (size_t)c * cfg.idx_dim, sl.mtp_q8_idx + (size_t)p * idx_groups, w.q8_status);
            } else {
                k_copy_kv<<<dim3((cfg.head_dim + 255) / 256, 1), 256, 0, st>>>(
                    w.dk_lin + (size_t)c * cfg.head_dim, w.dv_lin + (size_t)c * cfg.head_dim,
                    sl.mtp_kcache, sl.mtp_vcache, 1, p, cfg.head_dim);
                k_layernorm_out<<<1, 256, 0, st>>>(w.idx_dk + (size_t)c * cfg.idx_dim, d.idx_knorm_w, d.idx_knorm_b,
                    sl.mtp_idx_kcache + (size_t)p * cfg.idx_dim, cfg.idx_dim, cfg.idx_eps);
            }
        }
        if (!h_out) return;
        k_rmsnorm_out<<<C, 256, 0, st>>>(mtp.res_buf, mtp.shortcut_norm, w.shortcut, D, cfg.eps);
        const int qdim = cfg.n_heads * cfg.head_dim;
        if (fuse_mtp) linear_exl3_from_xrot(w, st, d.wq, w.xrot, C, w.dq_lin);
        else linear_exl3(w, st, d.wq, w.xn, C, D, w.dq_lin);
        k_layernorm_out<<<C, 256, 0, st>>>(w.xn, d.idx_qnorm_w, d.idx_qnorm_b, w.qnorm, D, cfg.idx_eps);
        linear_bf16(w, st, d.idx_wq_b, D, cfg.idx_heads * cfg.idx_dim, w.qnorm, C, D,
                    w.idx_dq, cfg.idx_heads * cfg.idx_dim, true);
        linear_bf16(w, st, d.idx_weigh, D, cfg.idx_heads, w.xn, C, D, w.idx_dw, cfg.idx_heads, true);
        if (kv_q8) {
            k_m5_rotate64<false><<<C * cfg.idx_heads * cfg.idx_dim / 64, 32, 0, st>>>(w.idx_dq);
            k_m5_rotate64<false><<<C * qdim / 64, 32, 0, st>>>(w.dq_lin);
        }
        const float scale = 1.0f / std::sqrt((float)cfg.head_dim);
        for (int c = 0; c < C; ++c) {
            const M5SlotState& sl = slots_[slot_ids[c]];
            const int p = kv_pos_arr[c];
            const int max_valid = p + 1;
            if (max_valid > cfg.dsa_topk) {
                const int nblocks = (max_valid + 7) / 8;
                if (kv_q8) {
                    k_dsa_scores<<<dim3(nblocks, 1), 256, 0, st>>>(
                        w.idx_dq + (size_t)c * cfg.idx_heads * cfg.idx_dim,
                        w.idx_dw + (size_t)c * cfg.idx_heads,
                        sl.mtp_q8_idx, w.scores + (size_t)c * w.max_ctx, 1, p,
                        cfg.idx_heads, cfg.idx_dim, w.max_ctx, nullptr, fast_index);
                } else {
                    k_dsa_scores<<<dim3(nblocks, 1), 256, 0, st>>>(
                        w.idx_dq + (size_t)c * cfg.idx_heads * cfg.idx_dim,
                        w.idx_dw + (size_t)c * cfg.idx_heads,
                        sl.mtp_idx_kcache, w.scores + (size_t)c * w.max_ctx, 1, p,
                        cfg.idx_heads, cfg.idx_dim, w.max_ctx);
                }
            }
            k_dsa_topk_select<<<dim3(1, 1), 256, 0, st>>>(
                w.scores + (size_t)c * w.max_ctx, w.topk_idx + (size_t)c * cfg.dsa_topk,
                w.topk_cnt + c, 1, p, cfg.dsa_topk, w.max_ctx, nullptr, fast_index);
            if (kv_q8) {
                if (!run_tiled_attention(w, st, w.dq_lin + (size_t)c * qdim, sl.mtp_q8_k, sl.mtp_q8_v,
                        w.topk_idx + (size_t)c * cfg.dsa_topk, w.topk_cnt + c, w.attn_out + (size_t)c * qdim,
                        1, sl.mtp_gtt_k, sl.mtp_gtt_v, kv_ring, p, nullptr))
                    k_dsa_attention<<<dim3(1, cfg.n_heads), 256, 0, st>>>(
                        w.dq_lin + (size_t)c * qdim, sl.mtp_q8_k, sl.mtp_q8_v,
                        w.topk_idx + (size_t)c * cfg.dsa_topk, w.topk_cnt + c,
                        w.attn_out + (size_t)c * qdim, 1, cfg.n_heads, cfg.head_dim, cfg.dsa_topk, scale,
                        kv_ring > 0 ? sl.mtp_gtt_k : nullptr, kv_ring > 0 ? sl.mtp_gtt_v : nullptr,
                        kv_ring, p, nullptr);
            } else {
                k_dsa_attention<<<dim3(1, cfg.n_heads), 256, 0, st>>>(
                    w.dq_lin + (size_t)c * qdim, sl.mtp_kcache, sl.mtp_vcache,
                    w.topk_idx + (size_t)c * cfg.dsa_topk, w.topk_cnt + c,
                    w.attn_out + (size_t)c * qdim, 1, cfg.n_heads, cfg.head_dim, cfg.dsa_topk, scale);
            }
        }
        if (kv_q8) k_m5_rotate64<true><<<C * qdim / 64, 32, 0, st>>>(w.attn_out);
        linear_exl3(w, st, d.wo, w.attn_out, C, qdim, w.out_a);
        k_mtp_add_rmsnorm<<<C, 256, 0, st>>>(
            w.out_a, nullptr, mtp.res_buf, mtp.ffn_norm, w.xn, mtp.res_buf, D, cfg.eps);
        if (fuse_mtp) {
            linear_bf16_dual(w, st, m.gate, cfg.num_experts, w.router_logits, false,
                             m.down_proj, LD, w.latent_in, true, D, w.shortcut, C, D);
            k_router_sigmoid_topk<<<C, 256, 0, st>>>(
                w.router_logits, m.router_bias, w.router_ids, w.router_w,
                C, cfg.num_experts, K, cfg.routed_scale);
            k_rotate_input<<<dim3((m.shared_w1.ki * 16) / 128, C), 128, 0, st>>>(
                w.xn, m.shared_w1.suh, w.xrot, C, m.shared_w1.ki * 16, D);
            launch_exl3_matvec_xrot(w, st, m.shared_w1, w.xrot, C);
            k_m5_out_h128_act_rot<<<dim3((m.shared_w1.nj * 16) / 128, C), 128, 0, st>>>(
                w.partial, m.shared_w1.svh, m.shared_w2.suh, w.xrot, m.shared_w1.nj * 16, clamp_scale);
            linear_exl3_from_xrot(w, st, m.shared_w2, w.xrot, C, w.shared_out);
        } else {
            linear_bf16(w, st, m.gate, D, cfg.num_experts, w.shortcut, C, D, w.router_logits, cfg.num_experts, false);
            k_router_sigmoid_topk<<<C, 256, 0, st>>>(
                w.router_logits, m.router_bias, w.router_ids, w.router_w,
                C, cfg.num_experts, K, cfg.routed_scale);
            linear_bf16(w, st, m.down_proj, D, LD, w.shortcut, C, D, w.latent_in, LD, true);
            linear_exl3(w, st, m.shared_w1, w.xn, C, D, w.shared_mid);
            k_clamped_relu2<<<(int)(((size_t)C * 4096 + 255) / 256), 256, 0, st>>>(
                w.shared_mid, (int64_t)C * 4096, clamp_scale);
            linear_exl3(w, st, m.shared_w2, w.shared_mid, C, 4096, w.shared_out);
        }
        const int kpad1 = m.ki1 * 16, npad1 = m.nj1 * 16;
        const int kpad2 = m.ki2 * 16, npad2 = m.nj2 * 16;
        k_rotate_input_expert<<<dim3(kpad1 / 128, R), 128, 0, st>>>(
            w.latent_in, m.experts_w1, w.router_ids, nullptr, w.xrot1_r, R, kpad1, LD, K);
#ifdef STRATA_M5_TURBO
        if (mul1_wave) mul1_expert(st,m.experts_w1,w.router_ids,w.xrot1_r,w.partial_r,R,m.ki1,m.nj1);
        else
#endif
        if (moe_mr && C == 1 && m.words1 == 48) {
            k_m5_moe_t1_pf<Exl3MatDev, 48, 1, 4, 4><<<dim3((m.nj1 + 3) / 4, R), 128, 0, st>>>(
                m.experts_w1, w.router_ids, w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1);
        } else if (fast_w32 && m.words1 == 48) {
            k_exl3_matvec_expert_mul24_w32<48, 1><<<dim3(m.nj1, R), 32, 0, st>>>(
                m.experts_w1, w.router_ids, w.xrot1_r, w.partial_r, kpad1, npad1, m.nj1);
        } else {
            k_exl3_matvec_expert_mul24<<<dim3(m.nj1, R), 256, 0, st>>>(
                m.experts_w1, w.router_ids, w.xrot1_r, w.partial_r, R, kpad1, npad1, m.nj1, w.mul24_lut);
        }
        if (fuse_mtp && npad1 == kpad2) {
            k_m5_out_h128_expert_act_rot<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                w.partial_r, m.experts_w1, m.experts_w2, w.router_ids, w.xrot_r, npad1, clamp_scale);
        } else {
            k_exl3_out_h128_expert<<<dim3(npad1 / 128, R), 128, 0, st>>>(
                w.partial_r, m.experts_w1, w.router_ids, nullptr, w.mid_r, R, npad1, npad1, npad1, 1, clamp_scale);
            k_rotate_input_expert<<<dim3(kpad2 / 128, R), 128, 0, st>>>(
                w.mid_r, m.experts_w2, w.router_ids, nullptr, w.xrot_r, R, kpad2, npad1, 0);
        }
#ifdef STRATA_M5_TURBO
        if (mul1_wave) mul1_expert(st,m.experts_w2,w.router_ids,w.xrot_r,w.partial2_r,R,m.ki2,m.nj2);
        else
#endif
        if (moe_mr && C == 1 && m.words2 == 56) {
            k_m5_moe_t1_pf<Exl3MatDev, 56, 8, 1, 4><<<dim3(m.nj2, R), 256, 0, st>>>(
                m.experts_w2, w.router_ids, w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2);
        } else if (fast_w32 && m.words2 == 56) {
            k_exl3_matvec_expert_mul24_w32<56, 8><<<dim3(m.nj2, R), 256, 0, st>>>(
                m.experts_w2, w.router_ids, w.xrot_r, w.partial2_r, kpad2, npad2, m.nj2);
        } else {
            k_exl3_matvec_expert_mul24<<<dim3(m.nj2, R), 256, 0, st>>>(
                m.experts_w2, w.router_ids, w.xrot_r, w.partial2_r, R, kpad2, npad2, m.nj2, w.mul24_lut);
        }
        k_exl3_out_h128_expert<<<dim3(npad2 / 128, R), 128, 0, st>>>(
            w.partial2_r, m.experts_w2, w.router_ids, nullptr, w.route_out, R, npad2, npad2, npad2, 0, clamp_scale);
        if (fuse_mtp) {
            k_m5_combine_rmsnorm<<<C, 256, 0, st>>>(w.route_out, w.router_w, m.latent_norm, w.latent_normed, K, LD, cfg.eps);
        } else {
            k_combine_routes<<<C, 256, 0, st>>>(w.route_out, w.router_w, w.latent_acc, C, K, LD);
            k_rmsnorm_out<<<C, 256, 0, st>>>(w.latent_acc, m.latent_norm, w.latent_normed, LD, cfg.eps);
        }
        linear_bf16(w, st, m.up_proj, LD, D, w.latent_normed, C, LD, w.routed_out, D, true);
        k_mtp_add_rmsnorm<<<C, 256, 0, st>>>(
            w.routed_out, w.shared_out, mtp.res_buf, mtp.norm, h_out, nullptr, D, cfg.eps);
    }

    void forward_window_batch(int A, const int* slot_ids, const int32_t* host_toks,
                              const int32_t* host_pos, int per_slot, int rows,
                              const M5BatchReq* reqs, int32_t* out_picks,
                              int* out_nonfinite, std::vector<std::vector<float>>* host_logits_out) {
        if (A < 1 || A > 4 || rows != A * per_slot || rows > 8)
            throw std::runtime_error("mistral5: bad batch window dimensions");
        restore_expert_cache_from_prefill();
        const int D = cfg.dim, S = cfg.nstreams;
        CK(cudaSetDevice(dev_list[0]));
        if (kv_q8) CK(cudaMemsetAsync(ws0.q8_status + 1, 0, sizeof(int32_t), stream0));
        std::memcpy(pinned_tokens, host_toks, (size_t)rows * sizeof(int32_t));
        CK(cudaMemcpyAsync(ws0.tok_in, pinned_tokens, (size_t)rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream0));
        for (int a = 0; a < A; ++a) {
            pinned_batch_meta_->slot_ids[a] = slot_ids[a];
            pinned_batch_meta_->pos[a] = host_pos[a * per_slot];
        }
        CK(cudaMemcpyAsync(d_batch_meta_, pinned_batch_meta_, sizeof(M5BatchMeta), cudaMemcpyHostToDevice, stream0));
        const bool replay = graph_enabled;
        ep_replay = expert_parallel && replay;
        bool any_sparse = false;
        for (int a = 0; a < A; ++a) {
            if (host_pos[a * per_slot] + per_slot > cfg.dsa_topk) { any_sparse = true; break; }
        }
        if (graph_enabled && account_routes) {
            for (int bi = 0; bi < (int)blocks.size(); ++bi)
                if (blocks[bi].spec.ffn == 2) account_moe_routes(bi, rows);
        }
        const int key_rows = (A << 4) | per_slot;
        auto run_dev0_blocks = [&] {
            k_embed_i8w32<<<dim3((D + 255) / 256, rows), 256, 0, stream0>>>(
                embed_codes, embed_scales, ws0.tok_in, ws0.streams, D, S);
            Workspace& w = ws0;
            cudaStream_t st = stream0;
            for (int bi = 0; bi < (int)blocks.size(); ++bi) {
                BlockW& bw = blocks[bi];
                const bool fuse_blk = fuse_kernels && D == 3072 && S == 3;
                const bool dual_moe_no_mixer = fuse_blk && bw.spec.mixer == 0 && bw.spec.ffn == 2 && bw.spec.shortcut_moe;
                const bool dual_shortcut_mixer = fuse_blk && bw.spec.mixer != 0 && bw.spec.ffn == 2 && bw.spec.shortcut_moe;
                if (bw.spec.ffn == 2 && bw.spec.shortcut_moe && !dual_moe_no_mixer && !dual_shortcut_mixer) {
                    if (fuse_blk) k_m5_wide_read_rms_fast<<<rows, 256, 0, st>>>(w.streams, bw.shortcut_read, bw.shortcut_norm, w.shortcut, D, S, cfg.eps);
                    else k_wide_read_rms<<<rows, 256, 0, st>>>(w.streams, bw.shortcut_read, bw.shortcut_norm, w.shortcut, D, S, cfg.eps);
                }
                if (bw.spec.mixer != 0) {
                    if (dual_shortcut_mixer) {
                        k_m5_wide_read_rms_dual<<<rows, 256, 0, st>>>(
                            w.streams, bw.shortcut_read, bw.shortcut_norm, w.shortcut,
                            bw.attn_conn.read_logit, bw.attn_conn.norm, w.xn, D, cfg.eps);
                    } else if (fuse_blk) {
                        k_m5_wide_read_rms_fast<<<rows, 256, 0, st>>>(
                            w.streams, bw.attn_conn.read_logit, bw.attn_conn.norm, w.xn, D, S, cfg.eps);
                    } else {
                        k_wide_read_rms<<<rows, 256, 0, st>>>(
                            w.streams, bw.attn_conn.read_logit, bw.attn_conn.norm, w.xn, D, S, cfg.eps);
                    }
                    if (bw.spec.mixer == 1) {
                        GdpW& g = bw.gdp;
                        const int qdim = cfg.gdp_heads * cfg.gdp_dk;
                        const int kdim = qdim * cfg.gdp_nh;
                        const int odim = cfg.gdp_heads * cfg.gdp_dv;
                        const int vdim = odim * cfg.gdp_nh;
                        const bool multi = batch_dense && fuse_blk && dense6 && g.wq.words == 96 &&
                            g.wk.words == 96 && g.wv.words == 96 && g.wo_gate.words == 96 &&
                            g.wq.ki == g.wk.ki && g.wq.ki == g.wv.ki && g.wq.ki == g.wo_gate.ki && g.wq.ki % 32 == 0;
                        if (multi) {
                            k_m5_rotate_input_4<<<dim3(D / 128, rows), 128, 0, st>>>(
                                w.xn, D, D, g.wq.suh, w.xrot, g.wk.suh, w.xrot_b,
                                g.wv.suh, w.xrot_c, g.wo_gate.suh, w.xrot_d);
                            float* pq = w.partial;
                            float* pk = pq + rows * qdim;
                            float* pv = pk + rows * kdim;
                            float* pg = pv + rows * vdim;
                            launch_dense6_multi4(st, rows, g.wq, w.xrot, pq, g.wk, w.xrot_b, pk,
                                                g.wv, w.xrot_c, pv, g.wo_gate, w.xrot_d, pg);
                            k_m5_gdp_out_h128_conv_qkvg<true><<<dim3((qdim + kdim + vdim + odim) / 128, A), 128, 0, st>>>(
                                pq, g.wq.svh, nullptr, g.q_conv, w.gq_c, g.snap_q,
                                pk, g.wk.svh, nullptr, g.k_conv, w.gk_c, g.snap_k,
                                pv, g.wv.svh, nullptr, g.v_conv, w.gv_c, g.snap_v,
                                pg, g.wo_gate.svh, w.gate, per_slot, qdim, kdim, vdim, odim,
                                d_batch_gdp_table_, d_batch_meta_, g.gdp_idx, gdp_total);
                        } else if (fuse_blk) {
                            k_m5_rotate_input_4<<<dim3(D / 128, rows), 128, 0, st>>>(
                                w.xn, D, D, g.wq.suh, w.xrot, g.wk.suh, w.xrot_b,
                                g.wv.suh, w.xrot_c, g.wo_gate.suh, w.xrot_d);
                            linear_exl3_from_xrot(w, st, g.wq, w.xrot, rows, w.gq);
                            linear_exl3_from_xrot(w, st, g.wk, w.xrot_b, rows, w.gk);
                            linear_exl3_from_xrot(w, st, g.wv, w.xrot_c, rows, w.gv);
                            linear_exl3_from_xrot(w, st, g.wo_gate, w.xrot_d, rows, w.gate);
                        } else {
                            linear_exl3(w, st, g.wq, w.xn, rows, D, w.gq);
                            linear_exl3(w, st, g.wk, w.xn, rows, D, w.gk);
                            linear_exl3(w, st, g.wv, w.xn, rows, D, w.gv);
                            linear_exl3(w, st, g.wo_gate, w.xn, rows, D, w.gate);
                        }
                        if (fuse_blk && cfg.gdp_nh == 3) {
                            auto launch_dbg = [&]<int NT>() {
                                k_m5_gdp_decay_beta_gates<256, NT><<<cfg.gdp_heads, 256, 0, st>>>(
                                    w.xn, D, g.w_decay.w, g.w_beta.w, g.a_log, g.dt_bias,
                                    w.logdec, w.beta, D, cfg.gdp_heads, rows);
                            };
                            if (rows <= 4) launch_dbg.template operator()<4>();
                            else launch_dbg.template operator()<8>();
                        } else {
                            linear_bf16(w, st, g.w_decay, D, cfg.gdp_heads, w.xn, rows, D, w.dlog, cfg.gdp_heads, true);
                            linear_bf16(w, st, g.w_beta, D, cfg.gdp_heads * cfg.gdp_nh, w.xn, rows, D, w.blog, cfg.gdp_heads * cfg.gdp_nh, true);
                            k_gdp_gates<<<(rows * cfg.gdp_heads + 255) / 256, 256, 0, st>>>(
                                w.dlog, w.blog, g.a_log, g.dt_bias, w.logdec, w.beta, rows, cfg.gdp_heads, cfg.gdp_nh);
                        }
                        const size_t ssm_n = (size_t)cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
                        if (!multi) k_m5_batch_gdp_conv_qkv<<<dim3((qdim + kdim + vdim + 255) / 256, A), 256, 0, st>>>(
                            d_batch_gdp_table_, d_batch_meta_, g.gdp_idx, gdp_total,
                            w.gq, g.q_conv, w.gq_c, g.snap_q,
                            w.gk, g.k_conv, w.gk_c, g.snap_k,
                            w.gv, g.v_conv, w.gv_c, g.snap_v,
                            per_slot, qdim, kdim, vdim);
                        if (gdp_reg && cfg.gdp_dk == 128 && cfg.gdp_dv == 64 && cfg.gdp_nh == 3) {
                            k_m5_batch_gdp_recurrence_reg<128, 64, 3><<<dim3(cfg.gdp_heads, A), 256, 0, st>>>(
                                w.gq_c, w.gk_c, w.gv_c, w.logdec, w.beta,
                                d_batch_gdp_table_, d_batch_meta_, g.gdp_idx, gdp_total,
                                w.rec, g.snap_ssm, (int)ssm_n, per_slot, cfg.gdp_heads);
                        } else {
                            k_m5_batch_gdp_recurrence<<<dim3(cfg.gdp_heads, A), 256, 0, st>>>(
                                w.gq_c, w.gk_c, w.gv_c, w.logdec, w.beta,
                                d_batch_gdp_table_, d_batch_meta_, g.gdp_idx, gdp_total,
                                w.rec, g.snap_ssm, (int)ssm_n, per_slot,
                                cfg.gdp_heads, cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_nh);
                        }
                        if (fuse_blk && cfg.gdp_dv == 64 && (cfg.gdp_heads & 1) == 0 && g.wo.ki * 16 == odim && g.wo.nj * 16 == D) {
                            k_m5_gdp_onorm_rot<<<dim3(cfg.gdp_heads / 2, rows), 128, 0, st>>>(
                                w.rec, w.gate, g.o_norm, g.wo.suh, w.xrot, cfg.gdp_heads, cfg.eps);
                            launch_exl3_matvec_xrot(w, st, g.wo, w.xrot, rows);
                            k_m5_out_h128_wide_write<<<dim3(D / 128, rows), 128, 0, st>>>(
                                w.partial, g.wo.svh, nullptr, w.streams,
                                bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg.max_forget, D, S);
                        } else {
                            k_gdp_onorm<<<dim3(cfg.gdp_heads, rows), 64, 0, st>>>(
                                w.rec, w.gate, g.o_norm, w.onorm, cfg.gdp_heads, cfg.gdp_dv, cfg.eps);
                            linear_exl3(w, st, g.wo, w.onorm, rows, odim, w.out_a);
                            k_wide_write<<<dim3((D + 255) / 256, rows), 256, 0, st>>>(
                                w.streams, w.out_a, nullptr, bw.attn_conn.write_logit, bw.attn_conn.retention_logit,
                                cfg.max_forget, D, S);
                        }
                    } else {
                        DsaW& d = bw.dsa;
                        const int qdim = cfg.n_heads * cfg.head_dim;
                        const int kvhd = cfg.kv_heads * cfg.head_dim;
                        if (fuse_blk) {
                            k_m5_rotate_input_4<<<dim3(D / 128, rows), 128, 0, st>>>(
                                w.xn, D, D, d.wq.suh, w.xrot, d.wk.suh, w.xrot_b, d.wv.suh, w.xrot_c, nullptr, nullptr);
                            if (batch_dense && dense6 && d.wq.words == 96 && d.wk.words == 96 && d.wv.words == 96 &&
                                d.wq.ki == d.wk.ki && d.wq.ki == d.wv.ki && d.wq.ki % 32 == 0) {
                                float* pq = w.partial;
                                float* pk = pq + rows * qdim;
                                float* pv = pk + rows * kvhd;
                                launch_dense6_multi3(st, rows, d.wq, w.xrot, pq, d.wk, w.xrot_b, pk, d.wv, w.xrot_c, pv);
                                auto output = [&](float* part, const MatW& m, float* dst, int width) {
                                    k_exl3_out_h128<<<dim3(width / 128, rows), 128, 0, st>>>(
                                        part, m.svh, dst, rows, width, width, width, 1);
                                };
                                output(pq, d.wq, w.dq_lin, qdim);
                                output(pk, d.wk, w.dk_lin, kvhd);
                                output(pv, d.wv, w.dv_lin, kvhd);
                            } else {
                                linear_exl3_from_xrot(w, st, d.wq, w.xrot, rows, w.dq_lin);
                                linear_exl3_from_xrot(w, st, d.wk, w.xrot_b, rows, w.dk_lin);
                                linear_exl3_from_xrot(w, st, d.wv, w.xrot_c, rows, w.dv_lin);
                            }
                        } else {
                            linear_exl3(w, st, d.wq, w.xn, rows, D, w.dq_lin);
                            linear_exl3(w, st, d.wk, w.xn, rows, D, w.dk_lin);
                            linear_exl3(w, st, d.wv, w.xn, rows, D, w.dv_lin);
                        }
                        k_layernorm_out<<<rows, 256, 0, st>>>(w.xn, d.idx_qnorm_w, d.idx_qnorm_b, w.qnorm, D, cfg.idx_eps);
                        linear_bf16(w, st, d.idx_wq_b, D, cfg.idx_heads * cfg.idx_dim, w.qnorm, rows, D,
                                    w.idx_dq, cfg.idx_heads * cfg.idx_dim, true);
                        linear_bf16(w, st, d.idx_wk, D, cfg.idx_dim, w.xn, rows, D, w.idx_dk, cfg.idx_dim, true);
                        k_layernorm_out<<<rows, 256, 0, st>>>(w.idx_dk, d.idx_knorm_w, d.idx_knorm_b, w.idx_dk, cfg.idx_dim, cfg.idx_eps);
                        linear_bf16(w, st, d.idx_weigh, D, cfg.idx_heads, w.xn, rows, D, w.idx_dw, cfg.idx_heads, true);
                        if (kv_q8) {
                            k_m5_rotate64<false><<<rows * cfg.idx_heads * cfg.idx_dim / 64, 32, 0, st>>>(w.idx_dq);
                            k_m5_rotate64<false><<<rows * qdim / 64, 32, 0, st>>>(w.dq_lin);
                        }
                        const int kv_groups = kvhd / 64;
                        const int idx_groups = cfg.idx_dim / 64;
                        const float scale = 1.0f / std::sqrt((float)cfg.head_dim);
                        const int kv_ring = (kv_q8 && kv_resident > 0 && kv_resident < max_ctx && d.gtt_k && d.gtt_v) ? kv_resident : 0;
                        if (kv_q8) {
                            k_m5_batch_dsa_cache_q8<<<dim3(rows * kv_groups, 2), 32, 0, st>>>(
                                w.dk_lin, w.dv_lin, d_batch_dsa_table_, d_batch_meta_,
                                d.dsa_idx, dsa_total, per_slot, kv_groups, kv_ring, w.q8_status + 1);
                            k_m5_batch_dsa_idx_q8<<<rows * idx_groups, 32, 0, st>>>(
                                w.idx_dk, d_batch_dsa_table_, d_batch_meta_,
                                d.dsa_idx, dsa_total, per_slot, idx_groups, w.q8_status + 1);
                            if (any_sparse) {
                                int max_p = 0;
                                if (!replay) {
                                    for (int a = 0; a < A; ++a)
                                        max_p = std::max(max_p, host_pos[a * per_slot] + per_slot);
                                }
                                const int nblocks = replay ? 512 : (max_p + 7) / 8;
                                k_m5_batch_dsa_scores<M5Q8Group><<<dim3(nblocks, rows), 256, 0, st>>>(
                                    w.idx_dq, w.idx_dw, d_batch_dsa_table_, d_batch_meta_,
                                    d.dsa_idx, dsa_total, per_slot, cfg.dsa_topk,
                                    w.scores, cfg.idx_heads, cfg.idx_dim, w.max_ctx, fast_index);
                            }
                            k_m5_batch_dsa_topk_select<<<dim3(1, rows), 256, 0, st>>>(
                                w.scores, w.topk_idx, w.topk_cnt, d_batch_meta_,
                                per_slot, cfg.dsa_topk, w.max_ctx, fast_index);
                            if (!run_tiled_attention(w, st, w.dq_lin, nullptr, nullptr, w.topk_idx, w.topk_cnt,
                                    w.attn_out, rows, nullptr, nullptr, kv_ring, 0, nullptr, per_slot, d.dsa_idx, dsa_total,
                                    any_sparse || kv_ring <= cfg.dsa_topk + 8))
                                k_m5_batch_dsa_attention<M5Q8Group><<<dim3(rows, cfg.n_heads), 256, 0, st>>>(
                                    w.dq_lin, d_batch_dsa_table_, d_batch_meta_,
                                    d.dsa_idx, dsa_total, per_slot, kv_ring,
                                    w.topk_idx, w.topk_cnt, w.attn_out,
                                    cfg.n_heads, cfg.head_dim, cfg.dsa_topk, scale);
                        } else {
                            k_m5_batch_copy_kv_idx<<<dim3((cfg.head_dim + 255) / 256, rows), 256, 0, st>>>(
                                w.dk_lin, w.dv_lin, w.idx_dk, d_batch_dsa_table_, d_batch_meta_,
                                d.dsa_idx, dsa_total, per_slot, cfg.head_dim, cfg.idx_dim);
                            if (any_sparse) {
                                int max_p = 0;
                                if (!replay) {
                                    for (int a = 0; a < A; ++a)
                                        max_p = std::max(max_p, host_pos[a * per_slot] + per_slot);
                                }
                                const int nblocks = replay ? 512 : (max_p + 7) / 8;
                                k_m5_batch_dsa_scores<float><<<dim3(nblocks, rows), 256, 0, st>>>(
                                    w.idx_dq, w.idx_dw, d_batch_dsa_table_, d_batch_meta_,
                                    d.dsa_idx, dsa_total, per_slot, cfg.dsa_topk,
                                    w.scores, cfg.idx_heads, cfg.idx_dim, w.max_ctx);
                            }
                            k_m5_batch_dsa_topk_select<<<dim3(1, rows), 256, 0, st>>>(
                                w.scores, w.topk_idx, w.topk_cnt, d_batch_meta_,
                                per_slot, cfg.dsa_topk, w.max_ctx, fast_index);
                            k_m5_batch_dsa_attention<float><<<dim3(rows, cfg.n_heads), 256, 0, st>>>(
                                w.dq_lin, d_batch_dsa_table_, d_batch_meta_,
                                d.dsa_idx, dsa_total, per_slot, 0,
                                w.topk_idx, w.topk_cnt, w.attn_out,
                                cfg.n_heads, cfg.head_dim, cfg.dsa_topk, scale);
                        }
                        if (kv_q8) k_m5_rotate64<true><<<rows * qdim / 64, 32, 0, st>>>(w.attn_out);
                        if (fuse_blk && d.wo.nj * 16 == D) {
                            k_rotate_input<<<dim3((d.wo.ki * 16) / 128, rows), 128, 0, st>>>(
                                w.attn_out, d.wo.suh, w.xrot, rows, d.wo.ki * 16, qdim);
                            launch_exl3_matvec_xrot(w, st, d.wo, w.xrot, rows);
                            k_m5_out_h128_wide_write<<<dim3(D / 128, rows), 128, 0, st>>>(
                                w.partial, d.wo.svh, nullptr, w.streams,
                                bw.attn_conn.write_logit, bw.attn_conn.retention_logit, cfg.max_forget, D, S);
                        } else {
                            linear_exl3(w, st, d.wo, w.attn_out, rows, qdim, w.out_a);
                            k_wide_write<<<dim3((D + 255) / 256, rows), 256, 0, st>>>(
                                w.streams, w.out_a, nullptr, bw.attn_conn.write_logit, bw.attn_conn.retention_logit,
                                cfg.max_forget, D, S);
                        }
                    }
                }
                if (bw.spec.ffn == 1) {
                    if (fuse_blk && bw.dense.w1.ki * 16 == D && bw.dense.w1.nj * 16 == cfg.dense_ff &&
                        bw.dense.w2.ki * 16 == cfg.dense_ff && bw.dense.w2.nj * 16 == D) {
                        k_m5_wide_read_rms_fast<<<rows, 256, 0, st>>>(
                            w.streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm, w.xn, D, S, cfg.eps,
                            bw.dense.w1.suh, w.xrot);
                        launch_exl3_matvec_xrot(w, st, bw.dense.w1, w.xrot, rows);
                        k_m5_out_h128_act_rot<<<dim3(cfg.dense_ff / 128, rows), 128, 0, st>>>(
                            w.partial, bw.dense.w1.svh, bw.dense.w2.suh, w.xrot, cfg.dense_ff, clamp_scale);
                        launch_exl3_matvec_xrot(w, st, bw.dense.w2, w.xrot, rows);
                        k_m5_out_h128_wide_write<<<dim3(D / 128, rows), 128, 0, st>>>(
                            w.partial, bw.dense.w2.svh, nullptr, w.streams,
                            bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, cfg.max_forget, D, S);
                    } else {
                        k_wide_read_rms<<<rows, 256, 0, st>>>(
                            w.streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm, w.xn, D, S, cfg.eps);
                        linear_exl3(w, st, bw.dense.w1, w.xn, rows, D, w.mid);
                        k_clamped_relu2<<<(int)(((size_t)rows * cfg.dense_ff + 255) / 256), 256, 0, st>>>(
                            w.mid, (int64_t)rows * cfg.dense_ff, clamp_scale);
                        linear_exl3(w, st, bw.dense.w2, w.mid, rows, cfg.dense_ff, w.out_a);
                        k_wide_write<<<dim3((D + 255) / 256, rows), 256, 0, st>>>(
                            w.streams, w.out_a, nullptr, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit,
                            cfg.max_forget, D, S);
                    }
                } else if (bw.spec.ffn == 2) {
                    bool shared_prerot = false;
                    if (dual_moe_no_mixer && bw.moe.shared_w1.ki * 16 == D) {
                        k_m5_wide_read_rms_dual<<<rows, 256, 0, st>>>(
                            w.streams, bw.shortcut_read, bw.shortcut_norm, w.shortcut,
                            bw.ffn_conn.read_logit, bw.ffn_conn.norm, w.xn, D, cfg.eps, bw.moe.shared_w1.suh, w.xrot);
                        shared_prerot = true;
                    } else if (fuse_blk && bw.moe.shared_w1.ki * 16 == D) {
                        k_m5_wide_read_rms_fast<<<rows, 256, 0, st>>>(
                            w.streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm, w.xn, D, S, cfg.eps,
                            bw.moe.shared_w1.suh, w.xrot);
                        shared_prerot = true;
                    } else {
                        k_wide_read_rms<<<rows, 256, 0, st>>>(
                            w.streams, bw.ffn_conn.read_logit, bw.ffn_conn.norm, w.xn, D, S, cfg.eps);
                    }
                    run_moe(w, st, bw, bi, rows, 0, shared_prerot);
                }
            }
        };
        if (replay) {
            if (ep_replay) {
                submit_graph(dev_list[0], GraphPart::BatchTarget, key_rows, any_sparse, run_dev0_blocks, true);
                CK(cudaMemsetAsync(&ep_main->routes, 0, sizeof(uint32_t), stream0));
                CK(cudaSetDevice(dev_list[1]));
                submit_graph(dev_list[1], GraphPart::BatchTarget, key_rows, false, [&] {
                    for (const auto& block : blocks) if (block.spec.ffn == 2) {
                        const MoeW& m = block.moe;
                        k_m5_ep_wait<<<1, 32, 0, stream1>>>(ep_peer, false);
                        run_routed(ws2, stream1, m, rows, m.peer_w1, m.peer_w2, ws2.router_ids);
                        k_m5_ep_signal<<<1, 32, 0, stream1>>>(ep_peer, ep_main, false);
                    }
                });
                CK(cudaMemcpyAsync(ep_host + 1, ep_peer, sizeof(M5EpBell), cudaMemcpyDeviceToHost, stream1));
                CK(cudaSetDevice(dev_list[0]));
            }
            submit_graph(dev_list[0], GraphPart::BatchTarget, key_rows, any_sparse, run_dev0_blocks);
            if (ep_replay)
                CK(cudaMemcpyAsync(ep_host, ep_main, sizeof(M5EpBell), cudaMemcpyDeviceToHost, stream0));
        } else {
            run_dev0_blocks();
        }
        if (kv_q8) {
            CK(cudaSetDevice(dev_list[0]));
            CK(cudaMemcpyAsync(pinned_q8_status, ws0.q8_status + 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream0));
        }
        const int hd = ws_head_dev_;
        if (dev_list[0] != hd) {
            cross_copy(ws0, dev_list[0], ws_of_dev(hd), hd, (size_t)rows * S * D * 4);
        }
        CK(cudaSetDevice(hd));
        cudaStream_t hst = stream_of_dev(hd);
        Workspace& wh = ws_of_dev(hd);
        const size_t logit_count = (size_t)rows * (size_t)cfg.n_vocab;
        auto run_head = [&] {
            if (fuse_kernels)
                k_m5_wide_read_rms_fast<<<rows, 256, 0, hst>>>(wh.streams, final_read, final_norm, wh.out_a, D, S, cfg.eps);
            else
                k_wide_read_rms<<<rows, 256, 0, hst>>>(wh.streams, final_read, final_norm, wh.out_a, D, S, cfg.eps);
            if (mtp.loaded) {
                CK(cudaMemcpyAsync(mtp.verify_h_buf, wh.out_a, (size_t)rows * D * sizeof(float),
                                   cudaMemcpyDeviceToDevice, hst));
            }
            linear_head(hst, wh.out_a, rows, D, wh.logits);
            if (inject_batch_slot >= 0) {
                for (int a = 0; a < A; ++a)
                    if (slot_ids[a] == inject_batch_slot)
                        k_inject_nonfinite_logit<<<1,32,0,hst>>>(wh.logits + (size_t)a*per_slot*cfg.n_vocab);
            }
            CK(cudaMemsetAsync(wh.picked + kM5NonfinitePickSlot, 0, sizeof(int32_t), hst));
            k_batch_finite<<<(unsigned int)((logit_count + 255) / 256), 256, 0, hst>>>(
                wh.logits, logit_count, per_slot * cfg.n_vocab, wh.picked + kM5NonfinitePickSlot);
        };
        if (replay && inject_batch_slot < 0) submit_graph(hd, GraphPart::BatchHead, key_rows, false, run_head);
        else run_head();
        const int draft_vocab = mtp_draft_vocab > 0 ? mtp_draft_vocab : cfg.n_vocab;
        bool any_host_logits = false;
        for (int a = 0; a < A; ++a) {
            const int b = slot_ids[a];
            const int r0 = a * per_slot;
            const M5BatchReq& rq = reqs[a];
            float* r_logits = wh.logits + (size_t)r0 * cfg.n_vocab;
            int32_t* r_picked = wh.picked + r0;
            if (rq.host_logits) {
                any_host_logits = true;
                continue;
            }
            if (rq.greedy) {
                sample_greedy_rows(wh, r_logits, per_slot, cfg.n_vocab, r_picked, hst);
            } else if (rq.top_k == 0 && rq.top_p == 1.0f) {
                if (per_slot == 2 && mtp.loaded && rq.draft_has_q) {
                    k_m5_verify_topk_off<<<2, 1024, 0, hst>>>(
                        r_logits, mtp.draft_logits + (size_t)b * draft_vocab,
                        mtp.draft_norm + b, mtp.tok_buf + b,
                        2, cfg.n_vocab, draft_vocab, 1,
                        rq.min_p, rq.temperature, rq.seed, (uint64_t)host_pos[r0],
                        nullptr, r_picked);
                } else {
                    k_sample_topk_off_prefix<<<per_slot, 256, 0, hst>>>(
                        r_logits, cfg.n_vocab, per_slot, rq.min_p, rq.temperature, rq.seed,
                        (uint64_t)host_pos[r0], wh.topk_off_scratch,
                        nullptr, r_picked);
                }
            } else {
                strata::kernels::SamplerParams sp;
                sp.greedy = false;
                sp.seed = rq.seed;
                sp.counter = (uint64_t)host_pos[r0];
                sp.top_k = rq.top_k;
                sp.top_p = rq.top_p;
                sp.min_p = rq.min_p;
                sp.temperature = rq.temperature;
                sp.min_keep = 1;
                if (per_slot == 2 && mtp.loaded && rq.draft_has_q) {
                    if (!strata::kernels::sample_tokens_spec(
                            r_logits, 2, cfg.n_vocab, nullptr, 0, sp,
                            mtp.tok_buf + b, mtp.q_buf + (size_t)b * strata::core::kSpecQStride,
                            1, r_picked, hst)) {
                        strata::kernels::sample_tokens(r_logits, 2, cfg.n_vocab, nullptr, 0, sp, r_picked, hst);
                    }
                } else {
                    strata::kernels::sample_tokens(r_logits, per_slot, cfg.n_vocab, nullptr, 0, sp, r_picked, hst);
                }
            }
        }
        for (int a = 0; a < A; ++a) {
            if (reqs[a].host_logits || reqs[a].logprobs < 0) continue;
            const int r = a * per_slot;
            k_logprobs_raw_rows<<<per_slot, 256, m5_logprob_shared_bytes(cfg.n_vocab), hst>>>(
                wh.logits + (size_t)r * cfg.n_vocab, wh.picked + r, nullptr, cfg.n_vocab,
                per_slot, reqs[a].logprobs, wh.logprob_rows + r);
            CK(cudaMemcpyAsync(wh.pinned_logprob_rows + r, wh.logprob_rows + r,
                per_slot*sizeof(M5LogprobRecord), cudaMemcpyDeviceToHost, hst));
        }
        CK(cudaMemcpyAsync(wh.pinned_picked, wh.picked, (size_t)rows * sizeof(int32_t), cudaMemcpyDeviceToHost, hst));
        CK(cudaMemcpyAsync(wh.pinned_picked + kM5NonfinitePickSlot,
                           wh.picked + kM5NonfinitePickSlot, sizeof(int32_t), cudaMemcpyDeviceToHost, hst));
        if (any_host_logits && host_logits_out) {
            host_logits_out->resize((size_t)A);
            for (int a = 0; a < A; ++a) {
                if (!reqs[a].host_logits) continue;
                const int r0 = a * per_slot;
                (*host_logits_out)[a].resize((size_t)cfg.n_vocab);
                CK(cudaMemcpyAsync(wh.pinned_logits, wh.logits + (size_t)r0 * cfg.n_vocab,
                                   (size_t)cfg.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, hst));
                CK(cudaStreamSynchronize(hst));
                std::memcpy((*host_logits_out)[a].data(), wh.pinned_logits, (size_t)cfg.n_vocab * sizeof(float));
            }
        }
        if (replay) await_result(hst);
        else CK(cudaStreamSynchronize(hst));
        if (kv_q8 && n_dev > 1) {
            CK(cudaSetDevice(dev_list[0]));
            CK(cudaStreamSynchronize(stream0));
            CK(cudaSetDevice(hd));
        }
        if (ep_replay) {
            if (ep_host[0].failed || ep_host[1].failed || ep_host[0].seq != ep_host[1].seq)
                throw std::runtime_error("mistral5: batch expert parallel doorbell timeout or sequence mismatch");
            if (account_routes) {
                routes_main -= ep_host[0].routes;
                routes_peer += ep_host[0].routes;
            }
        }

        for (int r = 0; r < rows; ++r) out_picks[r] = wh.pinned_picked[r];
        *out_nonfinite = wh.pinned_picked[kM5NonfinitePickSlot] | (kv_q8 ? pinned_q8_status[0] : 0);
    }

    void commit_batch_and_draft(int A, const int* slot_ids, const int* keep_arr,
                                const int32_t* host_pos, const int32_t* accepted_drafts,
                                int per_slot, int C, const int* cont_slots,
                                const int32_t* cont_nx, const int32_t* cont_pos,
                                const M5BatchReq* cont_reqs, int32_t* out_drafts,
                                bool* out_draft_has_q) {
        const int D = cfg.dim;

        const int ssm_n = cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
        const int q_n = cfg.gdp_heads * cfg.gdp_dk * (cfg.gdp_conv - 1);
        const int k_n = q_n * cfg.gdp_nh;
        const int v_n = cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_nh * (cfg.gdp_conv - 1);
        const int total = ssm_n + q_n + k_n + v_n;
        for (int a = 0; a < A; ++a) {
            const int b = slot_ids[a];
            const int snap_row = a * per_slot + keep_arr[a] - 1;
            for (int di = 0; di < n_dev; ++di) {
                if (gdp_snap_count_[di] <= 0 || !slots_[b].snap_table[di]) continue;
                const int d = dev_list[di];
                CK(cudaSetDevice(d));
                k_m5_commit_gdp_snaps<<<dim3((total + 255) / 256, gdp_snap_count_[di]), 256, 0, stream_of_dev(d)>>>(
                    slots_[b].snap_table[di], snap_row, ssm_n, q_n, k_n, v_n);
            }
        }
        if (!mtp.loaded) return;
        CK(cudaSetDevice(mtp.dev));
        cudaStream_t hst = stream_of_dev(mtp.dev);

        std::vector<int> replay_slots;
        std::vector<int32_t> replay_pos, replay_toks;
        std::vector<int> replay_rows;
        for (int a = 0; a < A; ++a) {
            const int b = slot_ids[a];
            const int r0 = a * per_slot;
            const int snap_row = r0 + keep_arr[a] - 1;
            CK(cudaMemcpyAsync(slots_[b].mtp_last_h,
                               mtp.verify_h_buf + (size_t)snap_row * D,
                               (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice, hst));
            if (keep_arr[a] == 2) {
                replay_slots.push_back(b);
                replay_pos.push_back(host_pos[r0]);
                replay_toks.push_back(accepted_drafts[a]);
                replay_rows.push_back(r0);
            }
        }
        if (!replay_slots.empty()) {
            const int R_rep = (int)replay_slots.size();
            for (int i = 0; i < R_rep; ++i) mtp.pinned_ids[i] = replay_toks[i];
            mtp_lookup_embeds(mtp.pinned_ids, R_rep, hst);

            for (int i = 0; i < R_rep; ++i) {
                CK(cudaMemcpyAsync(mtp.h_next_buf + (size_t)i * D,
                                   mtp.verify_h_buf + (size_t)replay_rows[i] * D,
                                   (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice, hst));
            }
            mtp_forward_step_batch(R_rep, replay_slots.data(), replay_pos.data(),
                                   mtp.h_next_buf, nullptr, hst);
        }
        if (!batch_mtp || C <= 0) return;

        for (int c = 0; c < C; ++c) mtp.pinned_ids[c] = cont_nx[c];
        mtp_lookup_embeds(mtp.pinned_ids, C, hst);
        for (int c = 0; c < C; ++c) {
            CK(cudaMemcpyAsync(mtp.verify_h_buf + (size_t)c * D,
                               slots_[cont_slots[c]].mtp_last_h,
                               (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice, hst));
        }
        std::vector<int32_t> kv_pos(C);
        for (int c = 0; c < C; ++c) kv_pos[c] = cont_pos[c] - 1;
        mtp_forward_step_batch(C, cont_slots, kv_pos.data(), mtp.verify_h_buf, mtp.h_next_buf, hst);
        const int draft_vocab = mtp_draft_vocab > 0 ? mtp_draft_vocab : cfg.n_vocab;
        Workspace& wh = ws_of_dev(mtp.dev);

        const bool grouped_head = batch_head && C > 1;
        bool contiguous = true;
        for (int c = 0; c < C; ++c) contiguous &= cont_slots[c] == c;
        if (grouped_head) linear_head(hst, mtp.h_next_buf, C, D,
                                      contiguous ? mtp.draft_logits : wh.logits, draft_vocab);
        for (int c = 0; c < C; ++c) {
            const int b = cont_slots[c];
            const M5BatchReq& rq = cont_reqs[c];
            float* dlogits = mtp.draft_logits + (size_t)b * draft_vocab;
            if (!grouped_head) linear_head(hst, mtp.h_next_buf + (size_t)c * D, 1, D, dlogits, draft_vocab);
            else if (!contiguous) CK(cudaMemcpyAsync(dlogits, wh.logits + (size_t)c * draft_vocab,
                (size_t)draft_vocab * sizeof(float), cudaMemcpyDeviceToDevice, hst));
            if (rq.greedy || rq.host_logits) {
                sample_greedy_rows(wh, dlogits, 1, draft_vocab, mtp.tok_buf + b, hst);
                out_draft_has_q[c] = false;
            } else if (rq.top_k == 0) {
                strata::kernels::SamplerDeviceParams hp{};
                hp.seed = rq.seed;
                hp.temperature = rq.temperature;
                hp.min_p = rq.min_p;
                hp.top_k = 0; hp.top_p = 1.0f; hp.min_keep = 1; hp.greedy = 0;
                *wh.pinned_sampler_params = hp;
                CK(cudaMemcpyAsync(wh.sampler_params, wh.pinned_sampler_params, sizeof(hp), cudaMemcpyHostToDevice, hst));
                k_m5_position<<<1, 32, 0, hst>>>(wh.graph_pos, kv_pos[c]);
                k_m5_draft_topk_off<<<1, 1024, 0, hst>>>(
                    dlogits, draft_vocab, wh.sampler_params, wh.graph_pos, b,
                    mtp.draft_norm, mtp.tok_buf + b);
                out_draft_has_q[c] = true;
            } else {
                auto& sp = *mtp.pinned_spec_params;
                sp = {};
                sp.top_k = rq.top_k; sp.top_p = rq.top_p; sp.min_p = rq.min_p;
                sp.temperature = rq.temperature; sp.min_keep = 1; sp.seed = rq.seed; sp.greedy = false;
                CK(cudaMemcpyAsync(mtp.spec_sampler_params, &sp, sizeof(sp), cudaMemcpyHostToDevice, hst));
                k_m5_position<<<1, 32, 0, hst>>>(wh.graph_pos, kv_pos[c]);
                strata::kernels::spec_draft_sample(
                    dlogits, draft_vocab, nullptr, nullptr, draft_vocab,
                    mtp.spec_sampler_params, mtp.spec_ring, 0, 0, wh.graph_pos,
                    wh.sampler_scratch, mtp.tok_buf + b, mtp.draft_prob_tmp,
                    mtp.q_buf + (size_t)b * strata::core::kSpecQStride, 1, 1.0f, hst);
                out_draft_has_q[c] = true;
            }
        }
        CK(cudaMemcpyAsync(mtp.pinned_ids, mtp.tok_buf, (size_t)parallel_slots * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, hst));
        CK(cudaStreamSynchronize(hst));
        for (int c = 0; c < C; ++c) out_drafts[c] = mtp.pinned_ids[cont_slots[c]];
    }
};

static uint32_t m5_host_philox_round(uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
                                     uint32_t k0, uint32_t k1) {
    const uint32_t hi0 = (uint32_t)(((uint64_t)0x9E3779B9u * c0) >> 32);
    const uint32_t hi1 = (uint32_t)(((uint64_t)0xBB67AE85u * c2) >> 32);
    const uint32_t lo0 = 0x9E3779B9u * c0;
    const uint32_t lo1 = 0xBB67AE85u * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    return 0;
}

static float m5_host_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t)counter, c1 = (uint32_t)(counter >> 32);
    uint32_t c2 = (uint32_t)seed, c3 = (uint32_t)(seed >> 32);
    for (int i = 0; i < 10; ++i) m5_host_philox_round(c0, c1, c2, c3, (uint32_t)i, 0u);
    return (float)(c0 >> 8) * (1.0f / 16777216.0f);
}

static int sample_topk_off_host(const std::vector<float>& vals, const Sampling& s,
                                uint64_t counter, int row) {
    const int V = (int)vals.size();
    std::vector<int> idx((size_t)V);
    for (int i = 0; i < V; ++i) idx[(size_t)i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        const float av = vals[(size_t)a], bv = vals[(size_t)b];
        return av > bv || (av == bv && a < b);
    });

    int keep = V;
    if (s.top_p < 1.0f) {
        const double mx = (double)vals[(size_t)idx[0]];
        std::vector<double> raw((size_t)V);
        double sum = 0.0;
        for (int i = 0; i < V; ++i) {
            raw[(size_t)i] = std::exp((double)vals[(size_t)idx[(size_t)i]] - mx);
            sum += raw[(size_t)i];
        }
        if (!std::isfinite(sum) || sum <= 0.0) throw std::runtime_error("mistral5: invalid top-p normalization");
        double cumulative = 0.0;
        for (int i = 0; i < V; ++i) {
            cumulative += raw[(size_t)i] / sum;
            if (cumulative >= (double)s.top_p) { keep = i + 1; break; }
        }
    }
    if (!s.bias.empty()) while (keep > 1 && !std::isfinite(vals[idx[keep-1]])) --keep;
    keep = std::max(1, keep);

    if (s.min_p > 0.0f) {
        const float threshold = vals[(size_t)idx[0]] + std::log(s.min_p);
        for (int i = 0; i < keep; ++i) {
            if (vals[(size_t)idx[(size_t)i]] < threshold) { keep = i; break; }
        }
        keep = std::max(1, keep);
    }

    const double scaled_max = (double)vals[(size_t)idx[0]] / (double)s.temperature;
    std::vector<double> weight((size_t)keep);
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        const double scaled = (double)vals[(size_t)idx[(size_t)i]] / (double)s.temperature;
        weight[(size_t)i] = std::exp(scaled - scaled_max);
        sum += weight[(size_t)i];
    }
    if (!std::isfinite(sum) || sum <= 0.0) throw std::runtime_error("mistral5: invalid temperature normalization");
    const float u = m5_host_philox_uniform(s.seed, counter + (uint64_t)row);
    double cumulative = 0.0;
    for (int i = 0; i < keep; ++i) {
        cumulative += weight[(size_t)i] / sum;
        if ((double)u < cumulative) return idx[(size_t)i];
    }
    return idx[(size_t)keep - 1];
}

static int sample_logits(const float* lg, int V, const Sampling& s, const std::vector<int32_t>& hist,
                         std::mt19937_64& rng, uint64_t counter = 0, int row = 0) {
    if (!lg || V <= 0) throw std::runtime_error("mistral5: empty logits");
    for (int i = 0; i < V; ++i)
        if (!std::isfinite(lg[i])) throw std::runtime_error("mistral5: nonfinite logits");
    if (s.bias.empty() && s.temperature <= 0.0f && s.repeat == 1.0f && s.freq == 0.0f && s.present == 0.0f) {
        int best = 0;
        float bv = lg[0];
        for (int i = 1; i < V; ++i) if (lg[i] > bv) { bv = lg[i]; best = i; }
        return best;
    }
    std::vector<float> vals(lg, lg + V);
    if (s.last_n != 0 && (s.repeat != 1.0f || s.freq != 0.0f || s.present != 0.0f)) {
        std::map<int, int> cnt;
        const size_t from = (s.last_n < 0 || (size_t)s.last_n >= hist.size()) ? 0 : hist.size() - (size_t)s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& kv : cnt) {
            float& v = vals[(size_t)kv.first];
            if (s.repeat != 1.0f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float)kv.second * s.freq + s.present;
        }
    }
    for (float v : vals)
        if (!std::isfinite(v)) throw std::runtime_error("mistral5: nonfinite adjusted logits");
    if (!s.bias.empty()) {
        for (int i = 0; i < V; ++i) vals[i] += s.bias[i];
    }
    if (s.temperature <= 0.0f) {
        int best = 0;
        float bv = vals[0];
        for (int i = 1; i < V; ++i) if (vals[i] > bv) { bv = vals[i]; best = i; }
        return best;
    }
    if (s.top_k == 0) return sample_topk_off_host(vals, s, counter, row);

    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, V));
    std::vector<int> idx((size_t)V);
    for (int i = 0; i < V; ++i) idx[(size_t)i] = i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return vals[(size_t)a] > vals[(size_t)b]; });
    idx.resize((size_t)kk);
    std::vector<double> p((size_t)kk);
    const double mx = vals[(size_t)idx[0]];
    double sum = 0.0;
    for (int i = 0; i < kk; ++i) { p[(size_t)i] = std::exp((vals[(size_t)idx[(size_t)i]] - mx) / s.temperature); sum += p[(size_t)i]; }
    int keep = kk;
    double cum = 0.0;
    for (int i = 0; i < kk; ++i) {
        const double pi = p[(size_t)i] / sum;
        if (s.min_p > 0.0f && pi < (double)s.min_p * (p[0] / sum)) { keep = std::max(1, i); break; }
        cum += pi;
        if (cum >= (double)s.top_p) { keep = i + 1; break; }
    }
    keep = std::max(1, std::min(keep, kk));
    if (!s.bias.empty()) while (keep > 1 && !std::isfinite(vals[idx[keep-1]])) --keep;
    double tot = 0.0;
    for (int i = 0; i < keep; ++i) tot += p[(size_t)i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (int i = 0; i < keep; ++i) if ((r -= p[(size_t)i]) <= 0.0) return idx[(size_t)i];
    return idx[(size_t)keep - 1];
}

static M5LogprobRecord make_host_logprob_record(const float* logits, int V, int chosen, int k) {
    M5LogprobRecord result{};
    result.id = chosen;
    result.count = std::max(0, std::min(k, V));
    if (!logits || V <= 0 || chosen < 0 || chosen >= V || k < 0 || k > kM5MaxLogprobs) {
        result.status = 1;
        return result;
    }
    double maximum = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < V; ++i) {
        if (!std::isfinite(logits[i])) { result.status = 1; return result; }
        maximum = std::max(maximum, (double)logits[i]);
    }
    double sum = 0.0;
    for (int i = 0; i < V; ++i) sum += std::exp((double)logits[i] - maximum);
    const double log_z = maximum + std::log(sum);
    result.chosen = (double)logits[chosen] - log_z;
    if (!(sum > 0.0) || !std::isfinite(sum) || !std::isfinite(log_z) || !std::isfinite(result.chosen)) {
        result.status = 1;
        return result;
    }
    if (result.count > 0) {
        std::vector<int> order((size_t)V);
        for (int i = 0; i < V; ++i) order[(size_t)i] = i;
        std::partial_sort(order.begin(), order.begin() + result.count, order.end(), [&](int a, int b) {
            const float av = logits[a], bv = logits[b];
            return av > bv || (av == bv && a < b);
        });
        for (int rank = 0; rank < result.count; ++rank) {
            const int id = order[(size_t)rank];
            result.top_ids[rank] = id;
            result.top[rank] = (double)logits[id] - log_z;
            if (!std::isfinite(result.top[rank])) { result.status = 1; return result; }
        }
    }
    return result;
}

static bool logprob_record_valid(const M5LogprobRecord& record, int V) {
    if (record.status != 0 || record.id < 0 || record.id >= V ||
        record.count < 0 || record.count > std::min(kM5MaxLogprobs, V) ||
        !std::isfinite(record.chosen)) return false;
    for (int rank = 0; rank < record.count; ++rank)
        if (record.top_ids[rank] < 0 || record.top_ids[rank] >= V || !std::isfinite(record.top[rank])) return false;
    return true;
}

static std::string format_logprob_record(const M5LogprobRecord& record, int V) {
    if (!logprob_record_valid(record, V))
        throw std::runtime_error("mistral5: refusing to emit a nonfinite or malformed LP record");
    std::ostringstream out;
    out << "LP " << record.id << ' ' << std::setprecision(17) << record.chosen;
    for (int rank = 0; rank < record.count; ++rank)
        out << ' ' << record.top_ids[rank] << ':' << std::setprecision(17) << record.top[rank];
    return out.str();
}

static int m5_sampler_case_runner(const char* path) {
    try {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("mistral5: cannot open sampler case file");
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty()) continue;
            std::istringstream in(line);
            std::string name, kind, history_text;
            int rows = 0, V = 0, top_k = 0, last_n = 0;
            float top_p = 1.0f, min_p = 0.0f, temperature = 1.0f;
            float repeat = 1.0f, freq = 0.0f, present = 0.0f;
            unsigned long long seed = 0, counter = 0;
            if (!(in >> name >> kind >> rows >> V >> top_k >> top_p >> min_p >> temperature >> seed >> counter >>
                  last_n >> repeat >> freq >> present >> history_text) || rows <= 0 || rows > 8 || V <= 0)
                throw std::runtime_error("mistral5: malformed sampler case header");
            std::vector<float> logits((size_t)rows * V);
            file.read(reinterpret_cast<char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
            if (!file) throw std::runtime_error("mistral5: truncated sampler case logits");
            std::vector<int32_t> history;
            if (history_text != "-") {
                size_t begin = 0;
                while (begin < history_text.size()) {
                    const size_t comma = history_text.find(',', begin);
                    const std::string item = history_text.substr(begin, comma == std::string::npos
                        ? std::string::npos : comma - begin);
                    history.push_back((int32_t)std::stol(item));
                    if (comma == std::string::npos) break;
                    begin = comma + 1;
                }
            }
            Sampling s;
            s.top_k = top_k; s.top_p = top_p; s.min_p = min_p; s.temperature = temperature;
            s.seed = (uint64_t)seed; s.last_n = last_n; s.repeat = repeat; s.freq = freq; s.present = present;

            if (kind == "host" || kind == "positive_host") {
                std::mt19937_64 rng(s.seed);
                for (int row = 0; row < rows; ++row) {
                    try {
                        const float* row_logits = logits.data() + (size_t)row * V;
                        const auto begin = std::chrono::steady_clock::now();
                        const int pick = sample_logits(row_logits, V, s, history, rng, (uint64_t)counter, row);
                        const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - begin).count();
                        std::printf("M5RESULT %s %d %d\n", name.c_str(), row, pick);
                        std::printf("M5TIME %s %d %.6f\n", name.c_str(), row, ms);
                    } catch (const std::exception& e) {
                        std::printf("M5ERROR %s %d %s\n", name.c_str(), row, e.what());
                    }
                }
                continue;
            }
            if (kind != "device" && kind != "positive_device")
                throw std::runtime_error("mistral5: unknown sampler case path");

            float* d_logits = nullptr;
            int* d_out = nullptr;
            int* d_flag = nullptr;
            void* scratch = nullptr;
            CK(cudaMalloc(&d_logits, logits.size() * sizeof(float)));
            CK(cudaMalloc(&d_out, (size_t)rows * sizeof(int)));
            CK(cudaMalloc(&d_flag, sizeof(int)));
            CK(cudaMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_flag, 0, sizeof(int)));
            const size_t count = logits.size();
            k_logits_nonfinite<<<(unsigned int)((count + 255) / 256), 256>>>(d_logits, count, d_flag);
            if (kind == "device") CK(cudaMalloc(&scratch, m5_topk_off_scratch_bytes(rows, V)));
            cudaEvent_t begin = nullptr, end = nullptr;
            CK(cudaEventCreate(&begin)); CK(cudaEventCreate(&end));
            CK(cudaEventRecord(begin));
            if (kind == "device") {
                k_sample_topk_off_prefix<<<rows, 256>>>(d_logits, V, rows, min_p, temperature,
                    (uint64_t)seed, (uint64_t)counter, scratch, d_flag, d_out);
            } else {
                strata::kernels::SamplerParams sp;
                sp.greedy = temperature <= 0.0f;
                sp.seed = (uint64_t)seed; sp.counter = (uint64_t)counter;
                sp.top_k = top_k; sp.top_p = top_p; sp.min_p = min_p; sp.temperature = temperature;
                strata::kernels::sample_tokens(d_logits, rows, V, nullptr, 0, sp, d_out, nullptr);
            }
            CK(cudaEventRecord(end));
            CK(cudaGetLastError());
            CK(cudaEventSynchronize(end));
            float elapsed_ms = 0.0f;
            CK(cudaEventElapsedTime(&elapsed_ms, begin, end));
            std::printf("M5TIME %s 0 %.6f\n", name.c_str(), (double)elapsed_ms);
            CK(cudaEventDestroy(begin)); CK(cudaEventDestroy(end));
            std::vector<int> picks((size_t)rows);
            int flag = 0;
            CK(cudaMemcpy(picks.data(), d_out, picks.size() * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost));
            for (int row = 0; row < rows; ++row)
                std::printf("M5RESULT %s %d %d\n", name.c_str(), row, picks[(size_t)row]);
            std::printf("M5FLAG %s %d\n", name.c_str(), flag);
            if (scratch) CK(cudaFree(scratch));
            CK(cudaFree(d_flag)); CK(cudaFree(d_out)); CK(cudaFree(d_logits));
        }
        std::fflush(stdout);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "M5FATAL %s\n", e.what());
        return 1;
    }
}

static bool parse_i64_text(const std::string& text, long long lo, long long hi, long long& out) {
    if (text.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const long long value = std::strtoll(text.c_str(), &end, 10);
    if (errno == ERANGE || end != text.c_str() + text.size() || end == text.c_str() ||
        value < lo || value > hi) return false;
    out = value;
    return true;
}

static bool parse_u64_text(const std::string& text, unsigned long long lo,
                           unsigned long long hi, unsigned long long& out) {
    if (text.empty() || text[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (errno == ERANGE || end != text.c_str() + text.size() || end == text.c_str() ||
        value < lo || value > hi) return false;
    out = value;
    return true;
}

static bool parse_f32_text(const std::string& text, float& out) {
    if (text.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const float value = std::strtof(text.c_str(), &end);
    if (errno == ERANGE || end != text.c_str() + text.size() || end == text.c_str() ||
        !std::isfinite(value)) return false;
    out = value;
    return true;
}

static bool token_id_separator(char c) {
    return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static bool parse_token_ids(const char* s, std::vector<int32_t>& out, std::string& error) {
    out.clear();
    error.clear();
    if (!s) return true;
    const char* p = s;
    while (*p) {
        while (token_id_separator(*p)) ++p;
        if (!*p) break;
        errno = 0;
        char* end = nullptr;
        const long long value = std::strtoll(p, &end, 10);
        if (end == p || errno == ERANGE || value < std::numeric_limits<int32_t>::min() ||
            value > std::numeric_limits<int32_t>::max() ||
            (*end && !token_id_separator(*end))) {
            error = "invalid token id list";
            out.clear();
            return false;
        }
        out.push_back((int32_t)value);
        p = end;
    }
    return true;
}

static uint64_t m5_random_seed() {
    static std::atomic<uint64_t> seq{0};
    static const uint64_t boot = []() -> uint64_t {
        std::random_device rd;
        uint64_t h = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
        h ^= (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
        return h ? h : 0x9E3779B97F4A7C15ull;
    }();
    uint64_t z = boot ^ ((uint64_t)std::chrono::steady_clock::now().time_since_epoch().count()) ^
                 ((seq.fetch_add(1, std::memory_order_relaxed) + 1) * 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return z ? z : 1ull;
}

static bool parse_gen_tail(const char* p, bool with_image_path, Sampling& smp,
                           std::string& sve_path, std::vector<int32_t>& ids, std::string& error) {
    smp = Sampling{};
    sve_path.clear();
    ids.clear();
    error.clear();
    std::set<std::string> seen;
    for (;;) {
        while (*p == ' ' || *p == '\t') ++p;
        const char* start = p;
        while (*p && *p != ' ' && *p != '\t') ++p;
        const std::string token(start, (size_t)(p - start));
        const size_t eq = token.find('=');
        if (token.empty() || eq == std::string::npos) {
            p = start;
            break;
        }
        const std::string key = token.substr(0, eq);
        const std::string value = token.substr(eq + 1);
        const bool known = key == "temperature" || key == "top_p" || key == "top_k" ||
                           key == "min_p" || key == "penalty_last_n" || key == "penalty_repeat" ||
                           key == "penalty_freq" || key == "penalty_present" || key == "seed" ||
                           key == "logprobs" || key == "logit_bias" || key == "img_keys" || key == "ckpt" || key == "pin";
        if (!known) {
            error = "unknown or unsupported GEN key '" + key + "'";
            return false;
        }
        if (!seen.insert(key).second) {
            error = "duplicate GEN key '" + key + "'";
            return false;
        }
        bool valid = false;
        long long i = 0;
        unsigned long long u = 0;
        float f = 0.0f;
        if (key == "temperature") {
            valid = parse_f32_text(value, f) && f >= 0.0f;
            if (valid) smp.temperature = f;
        } else if (key == "top_p") {
            valid = parse_f32_text(value, f) && f > 0.0f && f <= 1.0f;
            if (valid) smp.top_p = f;
        } else if (key == "top_k") {
            valid = parse_i64_text(value, 0, 64, i);
            if (valid) smp.top_k = (int)i;
        } else if (key == "min_p") {
            valid = parse_f32_text(value, f) && f >= 0.0f && f <= 1.0f;
            if (valid) smp.min_p = f;
        } else if (key == "penalty_last_n") {
            valid = parse_i64_text(value, 0, std::numeric_limits<int>::max(), i);
            if (valid) smp.last_n = (int)i;
        } else if (key == "penalty_repeat") {
            valid = parse_f32_text(value, f) && f > 0.0f;
            if (valid) smp.repeat = f;
        } else if (key == "penalty_freq") {
            valid = parse_f32_text(value, f) && f >= 0.0f;
            if (valid) smp.freq = f;
        } else if (key == "penalty_present") {
            valid = parse_f32_text(value, f) && f >= 0.0f;
            if (valid) smp.present = f;
        } else if (key == "seed") {
            valid = parse_u64_text(value, 1, std::numeric_limits<unsigned long long>::max(), u);
            if (valid) smp.seed = (uint64_t)u;
        } else if (key == "logprobs") {
            valid = parse_i64_text(value, -1, kM5MaxLogprobs, i);
            if (valid) smp.logprobs = (int)i;
        } else if (key == "logit_bias") {

            if (!strata::core::parse_logit_bias(value, 262144, smp.bias, error)) return false;
            valid = true;
        } else if (key == "img_keys") {
            valid = with_image_path && !value.empty() && value.back() != ',';
            std::istringstream keys(value);
            std::string hex;
            while (valid && std::getline(keys, hex, ',')) {
                valid = !hex.empty() && hex.size() <= 16 &&
                        hex.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos;
                if (valid) smp.img_keys.push_back(std::strtoull(hex.c_str(), nullptr, 16));
            }
        } else if (key == "ckpt") {
            valid = parse_i64_text(value, 0, 1, i);
            if (valid) smp.ckpt = (i != 0);
        } else if (key == "pin") {
            valid = parse_i64_text(value, 1, std::numeric_limits<int>::max(), i);
            if (valid) smp.pin = i;
        }
        if (!valid) {
            error = "invalid value for GEN key '" + key + "': '" + value + "'";
            return false;
        }
    }
    if (with_image_path) {
        while (*p == ' ' || *p == '\t') ++p;
        const char* s0 = p;
        while (*p && *p != ' ' && *p != '\t') ++p;
        if (p == s0) {
            error = "GENI/BGENI requires an embeddings file path";
            return false;
        }
        sve_path.assign(s0, (size_t)(p - s0));
    }
    if (!parse_token_ids(p, ids, error)) return false;
    if (smp.seed == 0) smp.seed = m5_random_seed();
    return true;
}

static bool parse_gen_request(const std::string& line, long long& max_new, Sampling& smp,
                              std::vector<int32_t>& ids, std::string& error,
                              bool with_image_path = false, std::string* sve_path_out = nullptr) {
    const char* p = line.c_str() + (with_image_path ? 5 : 4);
    while (*p == ' ' || *p == '\t') ++p;
    const char* first = p;
    while (*p && *p != ' ' && *p != '\t') ++p;
    if (!parse_i64_text(std::string(first, (size_t)(p - first)), 1,
                        std::numeric_limits<long long>::max(), max_new)) {
        error = "max_new must be an integer of at least 1";
        return false;
    }
    std::string sve;
    if (!parse_gen_tail(p, with_image_path, smp, sve, ids, error)) return false;
    if (sve_path_out) *sve_path_out = std::move(sve);
    return true;
}

class M5SelftestBuffer {
public:
    explicit M5SelftestBuffer(size_t bytes) {
        CK(cudaMalloc(&p_, bytes ? bytes : 1));
    }
    ~M5SelftestBuffer() { if (p_) (void)cudaFree(p_); }
    M5SelftestBuffer(const M5SelftestBuffer&) = delete;
    M5SelftestBuffer& operator=(const M5SelftestBuffer&) = delete;
    template <typename T> T* get() { return reinterpret_cast<T*>(p_); }
private:
    void* p_ = nullptr;
};

template <typename T>
static void m5_selftest_upload(M5SelftestBuffer& dst, const std::vector<T>& src) {
    CK(cudaMemcpy(dst.get<T>(), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <typename T>
static void m5_selftest_download(std::vector<T>& dst, M5SelftestBuffer& src) {
    CK(cudaMemcpy(dst.data(), src.get<T>(), dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
}

static int m5_logprob_case_runner(const char* path) {
    try {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("mistral5: cannot open logprob case file");
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty()) continue;
            std::istringstream in(line);
            std::string name, kind, chosen_text;
            int rows = 0, V = 0, k = -1;
            if (!(in >> name >> kind >> rows >> V >> k >> chosen_text) ||
                rows <= 0 || rows > 8 || V <= 0 || k < 0 || k > kM5MaxLogprobs ||
                (kind != "host" && kind != "device"))
                throw std::runtime_error("mistral5: malformed logprob case header");
            std::vector<int32_t> chosen32;
            std::string parse_err;
            if (!parse_token_ids(chosen_text.c_str(), chosen32, parse_err) || (int)chosen32.size() != rows)
                throw std::runtime_error("mistral5: logprob case needs one chosen ID per row");
            std::vector<int> chosen(chosen32.begin(), chosen32.end());
            std::vector<float> logits((size_t)rows * V);
            file.read(reinterpret_cast<char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
            if (!file) throw std::runtime_error("mistral5: truncated logprob case logits");

            if (kind == "host") {
                for (int row = 0; row < rows; ++row) {
                    try {
                        M5LogprobRecord record = make_host_logprob_record(
                            logits.data() + (size_t)row * V, V, chosen[row], k);
                        const std::string wire = format_logprob_record(record, V);
                        std::printf("M5LP %s %d %s\n", name.c_str(), row, wire.c_str() + 3);
                    } catch (const std::exception& e) {
                        std::printf("M5LPERR %s %d %s\n", name.c_str(), row, e.what());
                    }
                }
                continue;
            }

            M5SelftestBuffer d_logits(logits.size() * sizeof(float)), d_picks(rows * sizeof(int));
            M5SelftestBuffer d_flag(sizeof(int)), d_out(rows * sizeof(M5LogprobRecord));
            m5_selftest_upload(d_logits, logits);
            m5_selftest_upload(d_picks, chosen);
            CK(cudaMemset(d_flag.get<int>(), 0, sizeof(int)));
            const size_t count = logits.size();
            k_logits_nonfinite<<<(unsigned int)((count + 255) / 256), 256>>>(
                d_logits.get<float>(), count, d_flag.get<int>());
            k_logprobs_raw_rows<<<rows, 256, m5_logprob_shared_bytes(V)>>>(
                d_logits.get<float>(), d_picks.get<int>(), d_flag.get<int>(), V, rows, k, d_out.get<M5LogprobRecord>());
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            std::vector<M5LogprobRecord> records((size_t)rows);
            m5_selftest_download(records, d_out);
            for (int row = 0; row < rows; ++row) {
                try {
                    const std::string wire = format_logprob_record(records[row], V);
                    std::printf("M5LP %s %d %s\n", name.c_str(), row, wire.c_str() + 3);
                } catch (const std::exception& e) {
                    std::printf("M5LPERR %s %d %s\n", name.c_str(), row, e.what());
                }
            }
        }
        std::fflush(stdout);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "M5LPFATAL %s\n", e.what());
        return 1;
    }
}

static std::string request_context_error(size_t prompt_size, long long max_new, int max_ctx) {
    if (prompt_size == 0) return "prompt is empty; --tokens, --tokens-file or a serve GEN request is required";
    if (max_new < 1) return "max_new must be at least 1";
    if (max_ctx <= 0) return "max_context must be positive";
    if (prompt_size > (size_t)max_ctx ||
        (unsigned long long)max_new > (unsigned long long)((size_t)max_ctx - prompt_size)) {
        std::ostringstream msg;
        msg << "prompt (" << prompt_size << " tokens) + max_new (" << max_new
            << ") exceeds the context (" << max_ctx << ")";
        return msg.str();
    }
    return "";
}

static std::string request_error(const std::vector<int32_t>& prompt, long long max_new,
                                 int max_ctx, int n_vocab) {
    std::string error = request_context_error(prompt.size(), max_new, max_ctx);
    if (!error.empty()) return error;
    for (int32_t token : prompt)
        if (token < 0 || token >= n_vocab) return "a token id is outside the vocabulary";
    return "";
}

static const float* workspace_pinned_logits(Mistral5Engine& E, int* V = nullptr) {
    if (V) *V = E.cfg.n_vocab;
    return (const float*)E.ws_of_dev(E.ws_head_dev_).pinned_logits;
}

static const int32_t* workspace_pinned_picks(Mistral5Engine& E) {
    return (const int32_t*)E.ws_of_dev(E.ws_head_dev_).pinned_picked;
}

static const M5LogprobRecord* workspace_pinned_logprobs(Mistral5Engine& E) {
    return E.ws_of_dev(E.ws_head_dev_).pinned_logprob_rows;
}

static bool workspace_nonfinite_logits(Mistral5Engine& E) {
    const int32_t* picked = workspace_pinned_picks(E);
    return picked && picked[kM5NonfinitePickSlot] != 0;
}

static bool host_logits_finite(const float* logits, int count) {
    if (!logits || count < 1) return false;
    for (int i = 0; i < count; ++i)
        if (!std::isfinite(logits[i])) return false;
    return true;
}

struct ServeCommand {
    std::string line;
    uint64_t seq = 0;
};

#if !defined(_WIN32)
static volatile std::sig_atomic_t g_m5_serve_wake_fd = -1;
#else
static volatile std::sig_atomic_t g_m5_serve_signal = 0;
#endif

class ServeReader {
public:
    std::mutex mu;
    std::condition_variable cv;
    std::deque<ServeCommand> queue;
    bool eof = false;
    std::atomic<uint64_t> stop_seq{0};
    std::atomic<uint64_t> quit_seq{0};
    std::atomic<uint64_t> bstop_seq[4]{{0}, {0}, {0}, {0}};
    std::atomic<int> yield_slot{-1};

    ServeReader() {
        try {
            platform_init();
            reader_ = std::thread([this] { run(); });
        } catch (...) {
            shutdown();
            throw;
        }
    }
    ~ServeReader() { shutdown(); }
    ServeReader(const ServeReader&) = delete;
    ServeReader& operator=(const ServeReader&) = delete;

    bool cancelled(uint64_t gen_seq) const {
        return stop_seq.load(std::memory_order_acquire) > gen_seq ||
               quit_seq.load(std::memory_order_acquire) > gen_seq;
    }
    bool slot_cancelled(int slot, uint64_t adm_seq) const {
        if (slot < 0 || slot >= 4) return false;
        return bstop_seq[slot].load(std::memory_order_acquire) > adm_seq ||
               quit_seq.load(std::memory_order_acquire) > adm_seq;
    }
    int take_yield() { return yield_slot.exchange(-1, std::memory_order_acq_rel); }

private:
    std::thread reader_;
    std::atomic<bool> shutting_down_{false};
    uint64_t next_seq_ = 0;
#if !defined(_WIN32)
    int wake_pipe_[2] = {-1, -1};
    struct sigaction old_term_{};
    struct sigaction old_int_{};
    bool have_old_term_ = false, have_old_int_ = false;

    static void signal_handler(int) {
        const int fd = (int)g_m5_serve_wake_fd;
        if (fd >= 0) {
            const char byte = 1;
            (void)!write(fd, &byte, 1);
        }
    }

    void platform_init() {
        if (pipe(wake_pipe_) != 0)
            throw std::runtime_error("mistral5: cannot create the serve signal pipe");
        for (int fd : wake_pipe_) {
            const int flags = fcntl(fd, F_GETFL, 0);
            if (flags >= 0) (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        }
        g_m5_serve_wake_fd = (std::sig_atomic_t)wake_pipe_[1];
        struct sigaction sa {};
        sa.sa_handler = &ServeReader::signal_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        if (sigaction(SIGTERM, &sa, &old_term_) == 0) have_old_term_ = true;
        if (sigaction(SIGINT, &sa, &old_int_) == 0) have_old_int_ = true;
        if (!have_old_term_ || !have_old_int_)
            throw std::runtime_error("mistral5: cannot install serve signal handlers");
    }

    void platform_cleanup() noexcept {
        if (have_old_term_) (void)sigaction(SIGTERM, &old_term_, nullptr);
        if (have_old_int_) (void)sigaction(SIGINT, &old_int_, nullptr);
        have_old_term_ = have_old_int_ = false;
        g_m5_serve_wake_fd = -1;
        for (int& fd : wake_pipe_) {
            if (fd >= 0) (void)close(fd);
            fd = -1;
        }
    }

    void wake_reader() noexcept {
        if (wake_pipe_[1] >= 0) {
            const char byte = 1;
            (void)!write(wake_pipe_[1], &byte, 1);
        }
    }
#else
    void (*old_term_)(int) = nullptr;
    void (*old_int_)(int) = nullptr;

    static void signal_handler(int) { g_m5_serve_signal = 1; }

    void platform_init() {
        g_m5_serve_signal = 0;
        old_term_ = std::signal(SIGTERM, &ServeReader::signal_handler);
        old_int_ = std::signal(SIGINT, &ServeReader::signal_handler);
        if (old_term_ == SIG_ERR || old_int_ == SIG_ERR)
            throw std::runtime_error("mistral5: cannot install serve signal handlers");
    }

    void platform_cleanup() noexcept {
        if (old_term_ != nullptr && old_term_ != SIG_ERR) (void)std::signal(SIGTERM, old_term_);
        if (old_int_ != nullptr && old_int_ != SIG_ERR) (void)std::signal(SIGINT, old_int_);
        old_term_ = old_int_ = nullptr;
    }

    void wake_reader() noexcept { g_m5_serve_signal = 1; }
#endif

    void mark_eof() {
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_all();
    }

    bool handle_line(std::string line) {
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t seq = ++next_seq_;
        if (line == "STOP") {
            stop_seq.store(seq, std::memory_order_release);
            return true;
        }
        if (line.rfind("BSTOP ", 0) == 0) {
            long long s = -1;
            if (parse_i64_text(line.substr(6), 0, 3, s))
                bstop_seq[(int)s].store(seq, std::memory_order_release);
            return true;
        }
        if (line.rfind("BYIELD ", 0) == 0) {
            long long s = -1;
            if (parse_i64_text(line.substr(7), 0, 3, s))
                yield_slot.store((int)s, std::memory_order_release);
            return true;
        }
        if (line == "QUIT") quit_seq.store(seq, std::memory_order_release);
        queue.push_back(ServeCommand{std::move(line), seq});
        const bool quit = queue.back().line == "QUIT";
        if (quit) eof = true;
        cv.notify_one();
        return !quit;
    }

    void consume_bytes(const char* data, size_t bytes, std::string& pending, bool& quit) {
        pending.append(data, bytes);
        size_t start = 0;
        for (;;) {
            const size_t nl = pending.find('\n', start);
            if (nl == std::string::npos) break;
            std::string line = pending.substr(start, nl - start);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            start = nl + 1;
            if (!handle_line(std::move(line))) { quit = true; break; }
        }
        if (start) pending.erase(0, start);
    }

#if !defined(_WIN32)
    void run() {
        std::string pending;
        bool quit = false;
        while (!shutting_down_.load(std::memory_order_acquire) && !quit) {
            struct pollfd fds[2] = {{STDIN_FILENO, POLLIN, 0}, {wake_pipe_[0], POLLIN, 0}};
            const int ready = poll(fds, 2, -1);
            if (ready < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (fds[1].revents) {
                char drain[64];
                while (read(wake_pipe_[0], drain, sizeof(drain)) > 0) {}
                if (!shutting_down_.load(std::memory_order_acquire)) handle_line("QUIT");
                return;
            }
            if (!(fds[0].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            char buf[4096];
            const ssize_t got = read(STDIN_FILENO, buf, sizeof(buf));
            if (got > 0) {
                consume_bytes(buf, (size_t)got, pending, quit);
                continue;
            }
            if (got < 0 && errno == EINTR) continue;
            if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            if (got == 0 && !pending.empty()) {
                if (!pending.empty() && pending.back() == '\r') pending.pop_back();
                handle_line(std::move(pending));
                pending.clear();
            }
            mark_eof();
            return;
        }
        if (shutting_down_.load(std::memory_order_acquire)) mark_eof();
    }
#else
    void run() {
        HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
        if (input == nullptr || input == INVALID_HANDLE_VALUE) { mark_eof(); return; }
        std::string pending;
        bool quit = false;
        while (!shutting_down_.load(std::memory_order_acquire) && !g_m5_serve_signal && !quit) {
            DWORD available = 0;
            bool readable = false;
            const DWORD kind = GetFileType(input);
            if (kind == FILE_TYPE_PIPE) {
                if (!PeekNamedPipe(input, nullptr, 0, nullptr, &available, nullptr)) break;
                readable = available != 0;
            } else {
                const DWORD waited = WaitForSingleObject(input, 5);
                if (waited == WAIT_OBJECT_0) readable = true;
                else if (waited != WAIT_TIMEOUT) break;
            }
            if (!readable) {
                if (kind == FILE_TYPE_PIPE) Sleep(5);
                continue;
            }
            char buf[4096];
            DWORD got = 0;
            const DWORD request = kind == FILE_TYPE_PIPE && available < (DWORD)sizeof(buf)
                                      ? available : (DWORD)sizeof(buf);
            if (!ReadFile(input, buf, request, &got, nullptr)) break;
            if (got == 0) break;
            consume_bytes(buf, (size_t)got, pending, quit);
        }
        if (g_m5_serve_signal && !shutting_down_.load(std::memory_order_acquire)) {
            handle_line("QUIT");
            return;
        }
        if (!shutting_down_.load(std::memory_order_acquire) && !quit && !pending.empty()) {
            if (pending.back() == '\r') pending.pop_back();
            handle_line(std::move(pending));
        }
        mark_eof();
    }
#endif

    void shutdown() noexcept {
        shutting_down_.store(true, std::memory_order_release);
        wake_reader();
        if (reader_.joinable()) {
            try { reader_.join(); } catch (...) {}
        }
        platform_cleanup();
    }
};

static bool parse_bgen_request(const std::string& line, int parallel_slots, int& slot_out,
                               long long& max_new, Sampling& smp,
                               std::vector<int32_t>& ids, std::string& error,
                               bool with_image_path, std::string* sve_path_out) {
    const char* p = line.c_str() + (with_image_path ? 6 : 5);
    while (*p == ' ' || *p == '\t') ++p;
    const char* s0 = p;
    while (*p && *p != ' ' && *p != '\t') ++p;
    long long s_val = -1;
    if (!parse_i64_text(std::string(s0, (size_t)(p - s0)), 0, parallel_slots - 1, s_val)) {
        error = "BGEN: invalid slot index";
        return false;
    }
    slot_out = (int)s_val;
    while (*p == ' ' || *p == '\t') ++p;
    const char* m0 = p;
    while (*p && *p != ' ' && *p != '\t') ++p;
    if (!parse_i64_text(std::string(m0, (size_t)(p - m0)), 1,
                        std::numeric_limits<long long>::max(), max_new)) {
        error = "BGEN: max_new must be at least 1";
        return false;
    }
    std::string sve;
    if (!parse_gen_tail(p, with_image_path, smp, sve, ids, error)) return false;
    if (sve_path_out) *sve_path_out = std::move(sve);
    return true;
}

static int serve_loop(Mistral5Engine& E) {
    ServeReader reader;
    if (E.conv_cache_mib < 0 && E.conv_cache_slots > 0) {
        try {
            const int64_t avail_mib = (int64_t)(strata::core::available_host_bytes().value_or(0) >> 20);
            E.conv_cache_mib = avail_mib >= 8192 ? std::min<int64_t>(8192, avail_mib / 4) : 0;
        } catch (...) {
            E.conv_cache_mib = 0;
        }
    }
    {
        std::printf("INFO logit_bias=1 batch_bias=1");
        if (E.parallel_slots >= 2) std::printf(" batch_slots=%d slot_cache=1", E.parallel_slots);
        if (E.parallel_slots >= 2 && E.multi_prefill && E.prefill_chunk >= 64)
            std::printf(" m5_pair=1");
        if (E.kv_resident > 0) std::printf(" kv_resident=%d", E.kv_resident);
        if (E.prompt_cache_cap > 0) std::printf(" prompt_cache=%d", E.prompt_cache_cap);
        if (E.conv_cache_mib > 0)
            std::printf(" conversation_cache_mib=%lld conversation_cache_slots=%d",
                        (long long)E.conv_cache_mib, E.conv_cache_slots);
        std::printf("\n");
    }
    if (E.parallel_slots >= 2) {
        std::printf("READY %d stop serial_lp batch_lp\n", E.max_ctx);
    } else {
        std::printf("READY %d stop serial_lp\n", E.max_ctx);
    }
    std::fflush(stdout);
    const int V = E.cfg.n_vocab;
    auto print_error = [](const std::string& message) {
        std::printf("ERR %s\n", message.c_str());
        std::fflush(stdout);
    };
    double batch_decode_share = 0.5;
    if (const char* bds = std::getenv("STRATA_BATCH_DECODE_SHARE"); bds && *bds) {
        char* endp = nullptr;
        const double v = std::strtod(bds, &endp);
        if (endp && !*endp && v >= 0.0 && v <= 4.0) batch_decode_share = v;
    }

    struct BatchRuntime {
        bool active = false;
        std::vector<int32_t> image_rows;
        bool draft_has_q = false;
        int32_t x = 0;
        int32_t draft_tok = 0;
        int pos = 0;
        long long max_new = 0;
        long long produced = 0;
        Sampling smp;
        std::vector<int32_t> hist;
        std::mt19937_64 rng{1};
        uint64_t adm_seq = 0;
        std::chrono::steady_clock::time_point t0;
    };
    std::vector<BatchRuntime> bs((size_t)std::max(1, E.parallel_slots));
    using Clock = std::chrono::steady_clock;
    auto last_decode = Clock::now();
    double ms_per_row = 0.4;

    auto any_batch_active = [&]() -> bool {
        for (const auto& s : bs) if (s.active) return true;
        return false;
    };

    bool nan_flush = false;
    auto flush_invalid = [&] {
        if (!nan_flush) return;
        E.conv_cache_.clear();
        E.conv_cache_bytes_ = 0;
        for (int b = 0; b < E.parallel_slots; ++b) {
            if (!bs[b].active) E.reset_slot(b, false);
        }
        nan_flush = any_batch_active();
    };
    auto run_one_batch_step = [&]() {
        int slot_ids[4] = {};
        int A = 0;
        bool all_device_mtp = E.batch_mtp && E.mtp.loaded;
        for (int b = 0; b < E.parallel_slots && A < 4; ++b) {
            if (!bs[b].active) continue;
            slot_ids[A++] = b;
            const auto& sl = bs[b];
            const bool hl = sl.smp.has_penalties() ||
                            (sl.smp.top_k == 0 && sl.smp.temperature > 0.0f && sl.smp.top_p < 1.0f);
            if (hl || sl.produced + 2 > sl.max_new || sl.pos + 3 > E.max_ctx)
                all_device_mtp = false;
        }
        if (A == 0) return;
        const int per_slot = all_device_mtp ? 2 : 1;
        const int rows = A * per_slot;
        int32_t host_toks[8] = {}, host_pos[8] = {}, out_picks[8] = {};
        Mistral5Engine::M5BatchReq reqs[4];
        for (int a = 0; a < A; ++a) {
            const int b = slot_ids[a];
            const auto& sl = bs[b];
            const int r0 = a * per_slot;
            host_toks[r0] = sl.x;
            host_pos[r0] = sl.pos;
            if (per_slot == 2) {
                host_toks[r0 + 1] = sl.draft_tok;
                host_pos[r0 + 1] = sl.pos + 1;
            }
            const bool hl = sl.smp.has_penalties() ||
                            (sl.smp.top_k == 0 && sl.smp.temperature > 0.0f && sl.smp.top_p < 1.0f);
            reqs[a].greedy = !sl.smp.needs_logits();
            reqs[a].host_logits = hl;
            reqs[a].logprobs = sl.smp.logprobs;
            reqs[a].temperature = sl.smp.temperature;
            reqs[a].top_p = sl.smp.top_p;
            reqs[a].min_p = sl.smp.min_p;
            reqs[a].top_k = sl.smp.top_k;
            reqs[a].seed = sl.smp.seed;
            reqs[a].draft_has_q = (per_slot == 2) && sl.draft_has_q;
        }
        int nonfinite = 0;
        std::vector<std::vector<float>> hl_out;
        E.forward_window_batch(A, slot_ids, host_toks, host_pos, per_slot, rows, reqs,
                               out_picks, &nonfinite, &hl_out);
        int keep[4] = {};
        int32_t acc_drafts[4] = {};
        int cont_slots[4] = {};
        int32_t cont_nx[4] = {}, cont_pos[4] = {};
        Mistral5Engine::M5BatchReq cont_reqs[4];
        int C = 0;
        for (int a = 0; a < A; ++a) {
            const int b = slot_ids[a];
            auto& sl = bs[b];
            const int r0 = a * per_slot;
            if (nonfinite & (1 << a)) {
                nan_flush = true;
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - sl.t0).count();
                std::printf("BDONE %d %lld nonfinite %.1f\n", b, sl.produced, ms);
                std::fflush(stdout);
                sl.active = false;
                E.slots_[b].held_ids.clear();
                E.slots_[b].unchanged=0;
                E.slots_[b].held_imgs.clear();
                E.slots_[b].held_mtp_valid = false;
                E.slots_[b].checks.clear();
                keep[a] = 1;
                continue;
            }
            int32_t y0 = reqs[a].host_logits
                ? sample_logits(hl_out[a].data(), V, sl.smp, sl.hist, sl.rng, (uint64_t)sl.pos)
                : out_picks[r0];
            const bool eos0 = E.is_eos(y0);
            const bool cancelled = reader.slot_cancelled(b, sl.adm_seq);
            const bool acc = (per_slot == 2) && !reqs[a].host_logits &&
                             (y0 == sl.draft_tok) && !eos0 && !cancelled &&
                             sl.produced + 2 <= sl.max_new && sl.pos + 3 <= E.max_ctx;
            keep[a] = acc ? 2 : 1;
            acc_drafts[a] = sl.draft_tok;
            E.slots_[b].held_ids.push_back(sl.x);
            if (acc) E.slots_[b].held_ids.push_back(sl.draft_tok);
            sl.pos += keep[a];

            int lp_row = r0;
            auto emit_bt = [&](int32_t tok) -> bool {
                if (sl.smp.logprobs >= 0) {
                    const auto rec = reqs[a].host_logits
                        ? make_host_logprob_record(hl_out[a].data(), V, tok, sl.smp.logprobs)
                        : workspace_pinned_logprobs(E)[lp_row++];
                    if (rec.id != tok || !logprob_record_valid(rec,V)) {
                        nan_flush = true;
                        sl.active = false;
                        std::printf("BDONE %d %lld nonfinite 0.0\n", b, sl.produced);
                        std::fflush(stdout);
                        return false;
                    }
                    std::printf("BLP %d %s\n", b, format_logprob_record(rec,V).c_str()+3);
                }
                std::printf("BT %d %d\n", b, (int)tok);
                std::fflush(stdout);
                ++sl.produced;
                sl.hist.push_back(tok);
                const bool eos = E.is_eos(tok);
                const bool cnl = reader.slot_cancelled(b, sl.adm_seq);
                const char* fin = eos ? "stop" : cnl ? "cancel"
                                : sl.produced >= sl.max_new ? "length"
                                : sl.pos + 1 > E.max_ctx ? "length" : nullptr;
                if (fin != nullptr) {
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - sl.t0).count();
                    std::printf("BDONE %d %lld %s %.1f\n", b, sl.produced, fin, ms);
                    std::fflush(stdout);
                    sl.active = false;
                    return false;
                }
                return true;
            };

            if (!emit_bt(y0)) continue;
            if (acc) {
                const int32_t y1 = out_picks[r0 + 1];
                if (!emit_bt(y1)) continue;
                sl.x = y1;
            } else {
                sl.x = y0;
            }
            cont_slots[C] = b;
            cont_nx[C] = sl.x;
            cont_pos[C] = sl.pos;
            cont_reqs[C] = reqs[a];
            ++C;
        }
        int32_t new_drafts[4] = {};
        bool new_has_q[4] = {};
        E.commit_batch_and_draft(A, slot_ids, keep, host_pos, acc_drafts, per_slot,
                                 C, cont_slots, cont_nx, cont_pos, cont_reqs,
                                 new_drafts, new_has_q);
        for (int a=0; a<A; ++a)
            if (!bs[slot_ids[a]].active && !nan_flush) E.trace_state(slot_ids[a],"batch");
        last_decode = Clock::now();
        for (int c = 0; c < C; ++c) {
            const int b = cont_slots[c];
            bs[b].draft_tok = new_drafts[c];
            bs[b].draft_has_q = new_has_q[c];
        }
    };

    auto decode_due = [&](double predicted_ms) {
        if (!E.decode_deadline_ms || !any_batch_active()) return false;
        const double age = std::chrono::duration<double, std::milli>(Clock::now()-last_decode).count();
        return age >= E.decode_deadline_ms ||
            (age >= E.decode_deadline_ms * 0.25 && age + predicted_ms >= E.decode_deadline_ms);
    };
    while (true) {
        ServeCommand command;
        bool have_cmd = false;
        if (E.parallel_slots >= 2 && any_batch_active()) {
            {
                std::lock_guard<std::mutex> lk(reader.mu);
                if (!reader.queue.empty()) {
                    command = std::move(reader.queue.front());
                    reader.queue.pop_front();
                    have_cmd = true;
                } else if (reader.eof) {
                    break;
                }
            }
            if (!have_cmd) {
                run_one_batch_step();
                continue;
            }
        } else {
            std::unique_lock<std::mutex> lk(reader.mu);
            reader.cv.wait(lk, [&] { return reader.eof || !reader.queue.empty(); });
            if (reader.queue.empty() && reader.eof) break;
            command = std::move(reader.queue.front());
            reader.queue.pop_front();
            have_cmd = true;
        }

        std::string hint;
        if (E.multi_prefill && command.line.rfind("BGEN ", 0) == 0) {
            const auto delim = command.line.find("\tBGEN ");
            if (delim != std::string::npos) {
                hint = command.line.substr(delim+1);
                command.line.resize(delim);
            } else {
                std::lock_guard<std::mutex> lk(reader.mu);
                if (!reader.queue.empty() && reader.queue.front().line.rfind("BGEN ",0) == 0)
                    hint = reader.queue.front().line;
            }
        }
        const std::string& line = command.line;
        const uint64_t gen_seq = command.seq;
        if (line == "QUIT") break;
        if (decode_due(0)) run_one_batch_step();
        flush_invalid();
        if (line.rfind("SAVE ",0)==0 || line.rfind("RESTORE ",0)==0) {
            E.disk_session(line[0]=='S', line.substr(line.find(' ')+1));
            continue;
        }

        const bool is_gen = line.rfind("GEN ", 0) == 0;
        const bool is_geni = line.rfind("GENI ", 0) == 0;
        const bool is_bgen = line.rfind("BGEN ", 0) == 0;
        const bool is_bgeni = line.rfind("BGENI ", 0) == 0;
        if (!is_gen && !is_geni && !is_bgen && !is_bgeni) {
            print_error("expected: GEN, GENI, BGEN, BGENI, SAVE, RESTORE, STOP, BSTOP, BYIELD or QUIT");
            continue;
        }
        int adm_slot = 0;
        long long max_new = 0;
        Sampling smp;
        std::vector<int32_t> ids;
        std::string sve_path, parse_err;
        const bool has_img = is_geni || is_bgeni;
        if (is_bgen || is_bgeni) {
            if (!parse_bgen_request(line, E.parallel_slots, adm_slot, max_new, smp, ids,
                                    parse_err, has_img, &sve_path)) {
                if (E.parallel_slots < 2)
                    print_error("mistral5: BGEN/BGENI require --parallel 2..4");
                else
                    print_error(parse_err);
                continue;
            }
        } else {
            if (!parse_gen_request(line, max_new, smp, ids, parse_err, has_img, &sve_path)) {
                print_error(parse_err);
                continue;
            }
        }
        if (is_geni && smp.logprobs >= 0) {
            print_error("mistral5: serial GENI logprobs are unsupported");
            continue;
        }
        if ((is_bgen || is_bgeni) && E.parallel_slots < 2) {
            print_error("mistral5: BGEN/BGENI require --parallel 2..4");
            continue;
        }
        if ((is_bgen || is_bgeni) && bs[adm_slot].active) {
            print_error("BGEN: slot " + std::to_string(adm_slot) + " is busy");
            continue;
        }
        if (has_img && !E.vision_enabled) {
            print_error("mistral5: GENI/BGENI requires --vision");
            continue;
        }
        const std::string request_err = request_error(ids, max_new, E.max_ctx, V);
        if (!request_err.empty()) {
            print_error(request_err);
            continue;
        }
        std::vector<float> sve_embd;
        int sve_rows = 0;
        if (has_img) {
            std::string sve_err;
            if (!load_sve1_embeddings(sve_path, E.cfg.dim, sve_embd, sve_rows, sve_err)) {
                print_error(sve_err);
                continue;
            }
            int img_slots = 0;
            for (int32_t tok : ids) if (tok == E.cfg.image_token_id) ++img_slots;
            if (img_slots != sve_rows) {
                print_error("mistral5: image token count (" + std::to_string(img_slots) +
                            ") does not match SVE1 embeddings (" + std::to_string(sve_rows) + ")");
                continue;
            }
        }

        std::vector<std::pair<int32_t, uint64_t>> img_sigs;
        if (has_img) {
            size_t row = 0, image = 0;
            for (size_t p = 0; p < ids.size();) {
                if (ids[p] != E.cfg.image_token_id) { ++p; continue; }
                const size_t start = p;
                while (p < ids.size() && ids[p] == E.cfg.image_token_id) ++p;
                const uint64_t count = p - start;
                const uint64_t key = image < smp.img_keys.size()
                    ? Mistral5Engine::m5_fnv1a64(&smp.img_keys[image], sizeof(uint64_t))
                    : Mistral5Engine::m5_fnv1a64(sve_embd.data() + row * E.cfg.dim,
                                                 count * E.cfg.dim * sizeof(float));
                img_sigs.emplace_back((int32_t)start, Mistral5Engine::m5_fnv1a64(&count, sizeof(count), key));
                row += count;
                ++image;
            }
            if (!smp.img_keys.empty() && image != smp.img_keys.size()) {
                print_error("img_keys count does not match image runs");
                continue;
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto ms_since = [&](std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        };
        E.routes_main = E.routes_peer = E.routes_host = E.routes_total = 0;
        E.account_routes = false;
        size_t prompt_read = 0;
        long long produced = 0, offered = 0, accepted = 0;
        const bool is_batch_adm = (is_bgen || is_bgeni);
        auto is_adm_cancelled = [&]() {
            return is_batch_adm ? reader.slot_cancelled(adm_slot, gen_seq) : reader.cancelled(gen_seq);
        };
        const char* finish = is_adm_cancelled() ? "cancel" : "length";
        double prompt_ms = 0.0, decode_ms = 0.0;
        size_t start_pos = 0;
        bool read_complete = std::strcmp(finish, "cancel") != 0;
        bool yielded = false;
        int yielded_slot = -1;
        std::deque<M5LogprobRecord> lp_rows;
        std::vector<float> last_logits((size_t)V);
        const bool host_logits = smp.has_penalties() ||
            (smp.top_k == 0 && smp.temperature > 0.0f && smp.top_p < 1.0f);
        const bool greedy = !smp.needs_logits();

        if (read_complete) {
            const bool need_mtp_cache = E.mtp.loaded && !host_logits;
            auto prefix_match_len = [&](const std::vector<int32_t>& cand_ids,
                                        const std::vector<std::pair<int32_t, uint64_t>>& cand_imgs) -> size_t {
                if (ids.size() <= 1 || cand_ids.empty()) return 0;
                const size_t lim = std::min(cand_ids.size(), ids.size() - 1);
                size_t k = 0;
                while (k < lim && cand_ids[k] == ids[k]) ++k;
                size_t ci = 0, ri = 0;
                while (ci < cand_imgs.size() && (size_t)cand_imgs[ci].first < k &&
                       ri < img_sigs.size() && (size_t)img_sigs[ri].first < k &&
                       cand_imgs[ci] == img_sigs[ri]) {
                    ++ci; ++ri;
                }
                if (ci < cand_imgs.size() && (size_t)cand_imgs[ci].first < k)
                    k = std::min(k, (size_t)cand_imgs[ci].first);
                if (ri < img_sigs.size() && (size_t)img_sigs[ri].first < k)
                    k = std::min(k, (size_t)img_sigs[ri].first);

                while (k > 0 && ids[k] == E.cfg.image_token_id) --k;
                return k;
            };

            enum class ReuseKind { None, SameLive, SameCkpt, OtherLive, OtherCkpt, Parked };
            ReuseKind best_kind = ReuseKind::None;
            size_t best_len = 0;
            int best_slot = -1;
            const Mistral5Engine::M5Checkpoint* best_ck = nullptr;
            size_t best_park_idx = 0;

            auto consider_slot = [&](int s, bool is_same) {
                const auto& sl = E.slots_[s];
                if (!sl.held_ids.empty() && (!need_mtp_cache || sl.held_mtp_valid)) {
                    const size_t m = prefix_match_len(sl.held_ids, sl.held_imgs);
                    if (m == sl.held_ids.size() && m > best_len) {
                        best_len = m;
                        best_kind = is_same ? ReuseKind::SameLive : ReuseKind::OtherLive;
                        best_slot = s;
                        best_ck = nullptr;
                    }
                }
                for (const auto& c : sl.checks) {
                    if (need_mtp_cache && !c.mtp_valid) continue;
                    const size_t m = prefix_match_len(c.ids, c.imgs);
                    if (m == c.ids.size() && m > best_len) {
                        best_len = m;
                        best_kind = is_same ? ReuseKind::SameCkpt : ReuseKind::OtherCkpt;
                        best_slot = s;
                        best_ck = &c;
                    }
                }
            };

            consider_slot(adm_slot, true);
            for (int s = 0; s < E.parallel_slots; ++s) {
                if (s == adm_slot || bs[s].active) continue;
                consider_slot(s, false);
            }
            for (size_t pi = 0; pi < E.conv_cache_.size(); ++pi) {
                const auto& pc = E.conv_cache_[pi];
                for (const auto& c : pc.checks) {
                    if (need_mtp_cache && !c.mtp_valid) continue;
                    const size_t m = prefix_match_len(c.ids, c.imgs);
                    if (m == c.ids.size() && m > best_len) {
                        best_len = m;
                        best_kind = ReuseKind::Parked;
                        best_park_idx = pi;
                        best_ck = &c;
                    }
                }
            }

            const size_t reread_to = best_ck && std::getenv("STRATA_CKPT_REREAD") ? best_len : 0;
            if (reread_to) {
                std::fprintf(stderr,"M5CACHE STRATA_CKPT_REREAD slot=%d tokens=%zu\n",adm_slot,reread_to);
                best_kind = ReuseKind::None;
            }
            if (best_kind == ReuseKind::None) {
                if (smp.ckpt) E.park_slot_to_conv_cache(adm_slot);
                E.reset_slot(adm_slot, !any_batch_active());
                start_pos = 0;
            } else if (best_kind == ReuseKind::SameLive) {
                E.bind_slot(adm_slot);
                start_pos = best_len;
            } else if (best_kind == ReuseKind::SameCkpt) {
                E.bind_slot(adm_slot);
                E.restore_slot_checkpoint_inplace(adm_slot, *best_ck);
                start_pos = best_len;
            } else if (best_kind == ReuseKind::OtherLive || best_kind == ReuseKind::OtherCkpt) {
                if (smp.ckpt) E.park_slot_to_conv_cache(adm_slot);
                E.bind_slot(adm_slot);
                E.copy_slot_prefix(adm_slot, best_slot, (int)best_len, best_ck);
                start_pos = best_len;
            } else {

                const Mistral5Engine::M5Checkpoint ck_copy = *best_ck;
                const auto generation=E.conv_cache_[best_park_idx].generation;
                if (smp.ckpt) E.park_slot_to_conv_cache(adm_slot, (ssize_t)best_park_idx);

                size_t restore_idx = E.conv_cache_.size();
                for (size_t pi = 0; pi < E.conv_cache_.size(); ++pi) {
                    const auto& pc = E.conv_cache_[pi];
                    if (pc.generation==generation) {
                        restore_idx = pi;
                        break;
                    }
                }
                if (restore_idx < E.conv_cache_.size()) {
                    E.bind_slot(adm_slot);
                    E.restore_parked_conv(adm_slot, restore_idx, ck_copy);
                    start_pos = best_len;
                } else {
                    E.reset_slot(adm_slot, !any_batch_active());
                    start_pos = 0;
                }
            }
            auto& unchanged=E.slots_[adm_slot].unchanged;
            unchanged=std::min(unchanged,start_pos);
            if (start_pos > 0 && E.mtp.loaded && !host_logits) {
                E.replay_mtp_edge(adm_slot, (int)start_pos, ids[start_pos]);
            }
            if (start_pos > 0 && E.cache_trace) {
                std::fprintf(stderr, "M5CACHE reuse kind=%d slot=%d reused=%zu/%zu\n",
                             (int)best_kind, adm_slot, start_pos, ids.size());
            }
            prompt_read = start_pos;
            (void)reader.take_yield();

            auto append_device_lp = [&](int rows) {
                if (smp.logprobs < 0) return true;
                if (rows < 1 || rows > 8 || !lp_rows.empty()) return false;
                const M5LogprobRecord* records = workspace_pinned_logprobs(E);
                for (int row = 0; row < rows; ++row)
                    if (!logprob_record_valid(records[row], V)) return false;
                for (int row = 0; row < rows; ++row) lp_rows.push_back(records[row]);
                return true;
            };
            auto append_host_lp = [&](const float* raw, int chosen) {
                if (smp.logprobs < 0) return true;
                if (!lp_rows.empty()) return false;
                M5LogprobRecord record = make_host_logprob_record(raw, V, chosen, smp.logprobs);
                if (!logprob_record_valid(record, V)) return false;
                lp_rows.push_back(record);
                return true;
            };

            const int chunk_step = E.max_borrow_prefill_rows();
            int other = -1;
            size_t other_pos = 0;
            std::vector<int32_t> other_ids;
            if (!hint.empty() && !reread_to && !smp.pin && is_bgen && smp.ckpt && !host_logits && chunk_step >= 64 &&
                ids.size() >= start_pos + 64 && !E.dump_layer0 && E.forced_router_windows_.empty()) {
                Sampling next;
                long long limit = 0;
                int b = -1;
                std::string error;
                if (parse_bgen_request(hint, E.parallel_slots, b, limit, next, other_ids, error, false, nullptr) &&
                    b != adm_slot && !bs[b].active && next.ckpt && !next.has_penalties() &&
                    next.logprobs < 0 && !next.pin && request_error(other_ids, limit, E.max_ctx, V).empty()) {
                    const auto& sl = E.slots_[b];
                    const bool match_held = !sl.held_ids.empty() && sl.held_imgs.empty() &&
                        sl.held_ids.size() < other_ids.size() &&
                        (!E.mtp.loaded || sl.held_mtp_valid) &&
                        std::equal(sl.held_ids.begin(), sl.held_ids.end(), other_ids.begin());
                    other_pos = match_held ? sl.held_ids.size() : 0;
                    if (other_ids.size() >= other_pos + 64) {
                        other = b;
                    }
                }
            }
            bool paired = false;
            auto& image_rows = bs[adm_slot].image_rows;
            image_rows.clear();
            if (has_img) {
                image_rows.resize(ids.size(), -1);
                int row = 0;
                for (size_t p = 0; p < ids.size(); ++p)
                    if (ids[p] == E.cfg.image_token_id) image_rows[p] = row++;
            }
            std::vector<float> chunk_img_embd;
            std::vector<int32_t> chunk_img_rows;
            size_t next_ckpt = (E.prompt_cache_every > 0)
                ? start_pos + (size_t)E.prompt_cache_every : std::numeric_limits<size_t>::max();
            bool saved_root = start_pos >= 2048;
            bool saved_pin = (smp.pin <= 0) || (start_pos >= (size_t)smp.pin);
            const int32_t tail_tok = ids.back();
            const bool split_think_tail = E.prompt_cache_cap > 0 && smp.ckpt && !has_img &&
                ids.size() >= 256 && (tail_tok == 34 || tail_tok == 35) &&
                (ids.size() - 1 > start_pos + 16);
            for (size_t i = start_pos; i < ids.size();) {
                if (is_adm_cancelled()) { finish = "cancel"; read_complete = false; break; }
                const int ys = reader.take_yield();
                if (ys >= 0 && E.parallel_slots >= 2 && !has_img && i < ids.size()) {
                    yielded = true;
                    yielded_slot = ys;
                    finish = "cancel";
                    read_complete = false;
                    break;
                }
                int cap = chunk_step;
                if (E.adaptive_chunks && any_batch_active()) {
                    const double target = E.decode_deadline_ms ? E.decode_deadline_ms : 200;
                    cap = std::min(cap, ms_per_row * 512 > target * 1.15 ? 256 : 512);
                }
                if (decode_due(ms_per_row * std::min<size_t>(cap, ids.size()-i))) run_one_batch_step();
                if (!any_batch_active()) cap = chunk_step;
                const auto ch_t0 = Clock::now();
                int T = (int)std::min<size_t>((size_t)cap, ids.size() - i);
                if (i < reread_to) T = std::min(T,(int)(reread_to-i));
                if (!saved_pin && smp.pin > (int64_t)i && smp.pin < (int64_t)ids.size())
                    T = std::min(T,(int)(smp.pin-i));

                int span = 0;
                if (other >= 0 && ids.size()-i >= 64 && other_ids.size()-other_pos >= 64) {
                    const size_t avail = std::min({(size_t)cap/2, ids.size()-i-1, other_ids.size()-other_pos-1});
                    span = (int)(avail & ~(size_t)31);
                    if (span) T = span;
                }
                if (split_think_tail && i + (size_t)T == ids.size() && T >= 2) {
                    --T;
                }
                const bool final_chunk = i + (size_t)T == ids.size();
                int n_chunk_img = 0;
                if (has_img) {
                    chunk_img_embd.clear();
                    chunk_img_rows.assign((size_t)(final_chunk ? T : T + 1), -1);
                    for (int r = 0; r < T; ++r) {
                        if (ids[i + (size_t)r] == E.cfg.image_token_id) {
                            chunk_img_rows[(size_t)r] = n_chunk_img++;
                            const float* src = sve_embd.data() + (size_t)image_rows[i+r] * (size_t)E.cfg.dim;
                            chunk_img_embd.insert(chunk_img_embd.end(), src, src + E.cfg.dim);
                        }
                    }
                    if (!final_chunk && ids[i + (size_t)T] == E.cfg.image_token_id) {
                        chunk_img_rows[(size_t)T] = n_chunk_img++;
                        const float* src = sve_embd.data() + (size_t)image_rows[i+T] * (size_t)E.cfg.dim;
                        chunk_img_embd.insert(chunk_img_embd.end(), src, src + E.cfg.dim);
                    }
                }
                if (span) {
                    if (!paired) {
                        if (!other_pos) {
                            E.park_slot_to_conv_cache(other);
                            E.reset_slot(other, false);
                        } else if (E.mtp.loaded) E.replay_mtp_edge(other, (int)other_pos, other_ids[other_pos]);
                        paired = true;
                    }
                    E.bind_slot(adm_slot);
                    Mistral5Engine::PrefillPair pair{{adm_slot,other}, {(int)i,(int)other_pos},
                        {ids.data()+i,other_ids.data()+other_pos}};
                    E.forward_window(ids.data()+i, 2*span, 0, false, false, &smp, false, 0,
                                     nullptr, nullptr, 0, &pair);

                    CK(cudaSetDevice(E.dev_list[0]));
                    CK(cudaStreamSynchronize(E.stream0));
                    auto& sl = E.slots_[other];
                    sl.held_ids.insert(sl.held_ids.end(), other_ids.begin()+other_pos,
                                       other_ids.begin()+other_pos+span);
                    sl.held_mtp_valid = E.mtp.loaded;
                    other_pos += span;
                    std::printf("INFO m5_prefilled=%d:%zu\n", other, other_pos);
                    if (E.cache_trace) std::fprintf(stderr,"M5PAIR slots=%d,%d rows=%d+%d\n",
                        adm_slot,other,span,span);
                } else {
                    E.bind_slot(adm_slot);
                    E.forward_window(ids.data() + i, T, (int)i, false, final_chunk, &smp,
                                 host_logits, (uint64_t)(i + (size_t)T - 1),
                                 n_chunk_img > 0 ? chunk_img_embd.data() : nullptr,
                                 n_chunk_img > 0 ? chunk_img_rows.data() : nullptr,
                                 n_chunk_img);
                }
                if (E.adaptive_chunks && any_batch_active() && T >= 128) {
                    if (!final_chunk && !span) E.sync_all_devs();
                    const double cost = ms_since(ch_t0) / (T + span);
                    ms_per_row = 0.5 * (ms_per_row + cost);
                }
                i += (size_t)T;
                prompt_read = i;
                const double fresh_done = (double)(prompt_read - start_pos);
                const double ms = ms_since(t0);
                std::printf("PP %lld %lld %.0f %.1f\n", (long long)prompt_read, (long long)ids.size(), ms,
                            fresh_done / std::max(1e-9, ms / 1000.0));
                std::fflush(stdout);
                if (is_adm_cancelled()) { finish = "cancel"; read_complete = false; break; }
                if (final_chunk) {
                    if (host_logits) {
                        const float* pl = workspace_pinned_logits(E, nullptr);
                        std::memcpy(last_logits.data(), pl, (size_t)V * 4);
                    }
                    if (workspace_nonfinite_logits(E) ||
                        (host_logits && !host_logits_finite(last_logits.data(), V))) {
                        finish = "nonfinite";
                        read_complete = false;
                        break;
                    }
                }
                if (E.prompt_cache_cap > 0 && smp.ckpt) {
                    auto imgs_up_to = [&](size_t len) {
                        std::vector<std::pair<int32_t, uint64_t>> sub;
                        for (const auto& p : img_sigs) if ((size_t)p.first < len) sub.push_back(p);
                        return sub;
                    };
                    const bool want_root = !saved_root && !final_chunk && prompt_read >= 2048;
                    const bool want_pin = !saved_pin && prompt_read == (size_t)smp.pin;
                    const bool want_periodic = !final_chunk && E.prompt_cache_every > 0 && prompt_read >= next_ckpt;
                    const bool want_pre_think = split_think_tail && !final_chunk && prompt_read == ids.size() - 1;
                    const bool want_end = final_chunk && ids.size() >= 256 && (ids.size() - start_pos) >= 16;
                    if (want_root || want_pin || want_periodic || want_pre_think || want_end) {
                        std::vector<int32_t> p_ids(ids.begin(), ids.begin() + (ptrdiff_t)prompt_read);
                        E.save_slot_checkpoint(adm_slot, p_ids, imgs_up_to(prompt_read),
                                               !host_logits && E.mtp.loaded, want_pin);
                        if (want_root) saved_root = true;
                        if (want_pin) saved_pin = true;
                        if (want_periodic) next_ckpt = prompt_read + (size_t)E.prompt_cache_every;
                    }
                }
                if (!final_chunk && E.parallel_slots >= 2 && any_batch_active() && batch_decode_share > 0.0) {
                    const double chunk_ms = ms_since(ch_t0);
                    const double budget_ms = std::max(5.0, chunk_ms * batch_decode_share);
                    const auto b_t0 = std::chrono::steady_clock::now();
                    while (any_batch_active() && ms_since(b_t0) < budget_ms) {
                        run_one_batch_step();
                        const int ys2 = reader.take_yield();
                        if (ys2 >= 0 && !has_img) {
                            yielded = true;
                            yielded_slot = ys2;
                            finish = "cancel";
                            read_complete = false;
                            break;
                        }
                        if (is_adm_cancelled()) { finish = "cancel"; read_complete = false; break; }
                    }
                    if (!read_complete) break;
                }
            }
            E.restore_expert_cache_from_prefill();
            if (yielded && yielded_slot >= 0 && yielded_slot < E.parallel_slots) {
                if (yielded_slot != adm_slot) E.copy_slot(yielded_slot, adm_slot, (int)prompt_read);
                E.slots_[yielded_slot].held_ids.assign(ids.begin(), ids.begin() + (ptrdiff_t)prompt_read);
                E.slots_[yielded_slot].held_imgs.clear();
                for (const auto& p : img_sigs)
                    if ((size_t)p.first < prompt_read) E.slots_[yielded_slot].held_imgs.push_back(p);
                E.slots_[yielded_slot].held_mtp_valid = !host_logits && E.mtp.loaded;
                std::printf("YIELDED %d %zu\n", yielded_slot, prompt_read);
                std::fflush(stdout);
            }
            if (!read_complete && prompt_read && prompt_read < ids.size()) {
                for (int i = 0; i < E.n_dev; ++i) {
                    CK(cudaSetDevice(E.dev_list[i]));
                    CK(cudaStreamSynchronize(E.stream_of_dev(E.dev_list[i])));
                }
                if (std::strcmp(finish, "nonfinite") == 0 || !yielded) {
                    E.reset_slot(adm_slot, !any_batch_active());
                }
            }
            prompt_ms = ms_since(t0);
            if (read_complete && is_adm_cancelled()) {
                finish = "cancel";
                read_complete = false;
            }
            if (read_complete) {
                E.bind_slot(adm_slot);
                E.slots_[adm_slot].held_ids = ids;
                E.slots_[adm_slot].held_imgs = img_sigs;
                E.slots_[adm_slot].held_mtp_valid = !host_logits && E.mtp.loaded;
                E.trace_state(adm_slot,"prompt");
                if (E.conv_cache_mib > 0 && smp.ckpt && ids.size() >= (size_t)E.conv_cache_min_tokens &&
                    (ids.size() - start_pos) >= 1024) {
                    E.park_slot_to_conv_cache(adm_slot);
                }
                E.account_routes = true;
                std::mt19937_64 rng(smp.seed);
                std::vector<int32_t> hist = ids;
                int nx = host_logits
                    ? sample_logits(last_logits.data(), V, smp, hist, rng, (uint64_t)(ids.size() - 1))
                    : workspace_pinned_picks(E)[0];

                if (is_batch_adm) {

                    std::string first_lp;
                    if (smp.logprobs >= 0) {
                        const auto rec = host_logits
                            ? make_host_logprob_record(last_logits.data(),V,nx,smp.logprobs)
                            : workspace_pinned_logprobs(E)[0];
                        if (rec.id != nx || !logprob_record_valid(rec,V)) {
                            finish = "nonfinite";
                            nan_flush = true;
                        } else first_lp = format_logprob_record(rec,V);
                    }
                    {
                        std::lock_guard<std::mutex> lk(reader.mu);
                        if (reader.slot_cancelled(adm_slot, gen_seq)) finish = "cancel";
                        else if (std::strcmp(finish,"nonfinite") != 0) {
                            if (!first_lp.empty()) std::printf("%s\n",first_lp.c_str());
                            std::printf("T %d\n", nx);
                            std::fflush(stdout);
                            ++produced;
                        }
                    }
                    hist.push_back(nx);
                    const bool eos = produced && E.is_eos(nx);
                    const bool cont = produced && !eos &&
                                      produced < max_new && (int)ids.size() + 1 <= E.max_ctx;
                    if (eos) finish = "stop";
                    else if (produced && !cont) finish = "length";
                    if (cont) {
                        if (!any_batch_active()) last_decode = Clock::now();
                        auto& sl = bs[adm_slot];
                        sl.active = true;
                        sl.x = nx;
                        sl.pos = (int)ids.size();
                        sl.max_new = max_new;
                        sl.produced = 1;
                        sl.smp = smp;
                        sl.hist = std::move(hist);
                        sl.rng = rng;
                        sl.adm_seq = gen_seq;
                        sl.t0 = std::chrono::steady_clock::now();
                        sl.draft_tok = 0;
                        sl.draft_has_q = false;
                        if (E.batch_mtp && E.mtp.loaded && !host_logits && sl.pos + 3 <= E.max_ctx) {
                            Mistral5Engine::M5BatchReq r;
                            r.greedy = greedy; r.host_logits = false;
                            r.temperature = smp.temperature; r.top_p = smp.top_p;
                            r.min_p = smp.min_p; r.top_k = smp.top_k; r.seed = smp.seed;
                            int32_t dt = 0; bool hq = false;
                            E.commit_batch_and_draft(0, nullptr, nullptr, nullptr, nullptr, 1,
                                                     1, &adm_slot, &sl.x, &sl.pos, &r, &dt, &hq);
                            sl.draft_tok = dt;
                            sl.draft_has_q = hq;
                        }
                    }
                    const unsigned long long main_r = (unsigned long long)E.routes_main;
                    const unsigned long long peer_r = (unsigned long long)E.routes_peer;
                    const unsigned long long host_r = (unsigned long long)E.routes_host;
                    const unsigned long long tot_r = (unsigned long long)E.routes_total;
                    const unsigned long long vram_r = main_r + peer_r;
                    char vram[128];
                    if (E.n_dev == 2) std::snprintf(vram, sizeof(vram), "vram=%llu+%llu/%llu", main_r, peer_r, tot_r);
                    else std::snprintf(vram, sizeof(vram), "vram=%llu/%llu", main_r, tot_r);
                    std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu %llu %llu 0 0 0.0 %zu %llu %s\n",
                                produced, ids.size(), prompt_ms, 0.0, cont ? "length" : finish, accepted, offered,
                                start_pos, vram_r, tot_r, prompt_read, host_r, vram);
                    std::printf("BADM %d %d\n", adm_slot, cont ? 1 : 0);
                    std::fflush(stdout);
                    continue;
                }

                strata::spec::SuffixDrafter sfx(3, 32, (size_t)E.max_ctx + 4096);
                sfx.append(ids.data(), ids.size());
                strata::spec::DraftPolicy draft_policy(std::min(E.spec_max + 1, strata::spec::DraftPolicy::kMaxT));
                AdaptiveMtp policy(E.adaptive_mtp && E.mtp.loaded && !E.mtp_gate,
                                   std::min(E.spec_max, E.mtp_max_drafts));
                const auto d0 = std::chrono::steady_clock::now();
                int pos = (int)ids.size();
                bool done = false;
                if (smp.logprobs >= 0 &&
                    !(host_logits ? append_host_lp(last_logits.data(), nx) : append_device_lp(1))) {
                    finish = "nonfinite";
                    done = true;
                }
                auto emit = [&](int t) -> bool {
                    std::string lp_line;
                    if (smp.logprobs >= 0) {
                        if (lp_rows.empty() || lp_rows.front().id != t) {
                            finish = "error";
                            lp_rows.clear();
                            return false;
                        }
                        try {
                            lp_line = format_logprob_record(lp_rows.front(), V);
                        } catch (const std::exception&) {
                            finish = "nonfinite";
                            lp_rows.clear();
                            return false;
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(reader.mu);
                        if (reader.cancelled(gen_seq)) { finish = "cancel"; return false; }
                        if (smp.logprobs >= 0) std::printf("%s\n", lp_line.c_str());
                        std::printf("T %d\n", t);
                        std::fflush(stdout);
                    }
                    if (smp.logprobs >= 0) lp_rows.pop_front();
                    ++produced;
                    hist.push_back(t);
                    sfx.append(t);
                    if (E.is_eos(t)) { finish = "stop"; return false; }
                    if (produced >= max_new) { finish = "length"; return false; }
                    if (E.emit_delay_ms > 0)
                        std::this_thread::sleep_for(std::chrono::milliseconds(E.emit_delay_ms));
                    if (reader.cancelled(gen_seq)) { finish = "cancel"; return false; }
                    return true;
                };
                while (!done) {
                    if (!emit(nx)) break;
                    if (reader.cancelled(gen_seq)) { finish = "cancel"; break; }
                    if (pos >= E.max_ctx) { finish = "length"; break; }
                    const bool spec_sampled = !host_logits && E.mtp.loaded && smp.temperature > 0.0f;
                    if ((greedy || spec_sampled) && E.spec_max > 0 && pos + E.spec_max + 1 <= E.max_ctx) {
                        int32_t drafts[16];
                        bool use_mtp_draft = E.mtp.loaded;
                        int k = 0;
                        int sfx_match = 0;
                        int mtp_target_t = 1;
                        if (E.mtp.loaded && E.use_draft_policy && E.suffix_min_match > 0) {
                            const int ks = sfx.propose(E.spec_max, drafts);
                            sfx_match = sfx.last_match();
                            const int mtp_cap = std::min(E.spec_max, E.mtp_max_drafts);
                            mtp_target_t = policy.begin(mtp_cap) + 1;
                            const auto pick = draft_policy.choose(mtp_target_t, ks, sfx_match);
                            if (pick.lookup && ks > 0) {
                                k = std::min(ks, pick.t - 1);
                                use_mtp_draft = false;
                            }
                        } else if (E.mtp.loaded && E.suffix_min_match > 0) {
                            int ks = sfx.propose(E.spec_max, drafts);
                            if (ks > 0 && sfx.last_match() >= E.suffix_min_match) {
                                k = ks;
                                sfx_match = sfx.last_match();
                                use_mtp_draft = false;
                            }
                        }
                        if (k == 0) {
                            k = E.mtp.loaded ? E.draft_mtp_tokens(nx, pos, policy.begin(E.spec_max), drafts, &smp)
                                             : sfx.propose(E.spec_max, drafts);
                        }
                        if (k > 0) {
                            if (reader.cancelled(gen_seq)) { finish = "cancel"; break; }
                            const auto vr_t0 = std::chrono::steady_clock::now();
                            k = E.verify_drafts(nx, pos, k, drafts, &smp, use_mtp_draft);
                            const double vr_ms = ms_since(vr_t0);
                            if (reader.cancelled(gen_seq)) { finish = "cancel"; done = true; break; }
                            if (workspace_nonfinite_logits(E)) { finish = "nonfinite"; done = true; break; }
                            if (!append_device_lp(k + 1)) { finish = "nonfinite"; done = true; break; }
                            const int32_t* picks = workspace_pinned_picks(E);
                            int m = 0;
                            while (m < k && picks[m] == drafts[m]) ++m;
                            if (use_mtp_draft) policy.finish(k, m);
                            if (E.use_draft_policy)
                                draft_policy.observe(!use_mtp_draft, k + 1, m, sfx_match, vr_ms);
                            offered += k;
                            accepted += m;
                            E.commit_verify_state(m, drafts);
                            pos += m + 1;
                            E.slots_[adm_slot].held_ids.push_back(nx);
                            for (int j = 0; j < m; ++j) E.slots_[adm_slot].held_ids.push_back(drafts[j]);
                            for (int j = 0; j < m; ++j) {
                                if (!emit(drafts[j])) { done = true; break; }
                            }
                            if (done) { lp_rows.clear(); break; }
                            if (smp.logprobs >= 0) {
                                if (lp_rows.empty() || lp_rows.front().id != picks[m]) {
                                    finish = "error";
                                    lp_rows.clear();
                                    break;
                                }
                                while (lp_rows.size() > 1) lp_rows.pop_back();
                            }
                            nx = picks[m];
                            continue;
                        }
                    }
                    if (reader.cancelled(gen_seq)) { finish = "cancel"; break; }
                    if (pos + 1 > E.max_ctx) { finish = "length"; break; }
                    const int32_t one = nx;
                    E.forward_window(&one, 1, pos, false, true, &smp, host_logits, (uint64_t)pos);
                    E.slots_[adm_slot].held_ids.push_back(nx);
                    ++pos;
                    if (reader.cancelled(gen_seq)) { finish = "cancel"; break; }
                    if (workspace_nonfinite_logits(E)) { finish = "nonfinite"; break; }
                    if (host_logits) {
                        const float* pl = workspace_pinned_logits(E, nullptr);
                        if (!host_logits_finite(pl, V)) { finish = "nonfinite"; break; }
                        nx = sample_logits(pl, V, smp, hist, rng, (uint64_t)(pos - 1));
                    } else {
                        nx = workspace_pinned_picks(E)[0];
                    }
                    if (smp.logprobs >= 0 &&
                        !(host_logits ? append_host_lp(workspace_pinned_logits(E, nullptr), nx) : append_device_lp(1))) {
                        finish = "nonfinite";
                        break;
                    }
                }
                decode_ms = ms_since(d0);
                if (std::strcmp(finish, "nonfinite") == 0)
                    E.reset_slot(adm_slot, !any_batch_active());
            }
        } else {
            prompt_ms = ms_since(t0);
        }
        if (std::strcmp(finish, "nonfinite") == 0) nan_flush = true;
        else if (read_complete) E.trace_state(adm_slot,"decode");
        flush_invalid();
        E.report_expert_cache();
        const unsigned long long main_routes = (unsigned long long)E.routes_main;
        const unsigned long long peer_routes = (unsigned long long)E.routes_peer;
        const unsigned long long host_routes = (unsigned long long)E.routes_host;
        const unsigned long long total_routes = (unsigned long long)E.routes_total;
        const unsigned long long vram_routes = main_routes + peer_routes;
        const double hit_rate = total_routes ? 100.0 * (double)vram_routes / (double)total_routes : 0.0;
        std::printf("strata serve: decode VRAM hit rate: %.1f%% (main %llu + peer %llu / %llu routes, host %llu)\n",
                    hit_rate, main_routes, peer_routes, total_routes, host_routes);
        std::fflush(stdout);
        char vram[128];
        if (E.n_dev == 2)
            std::snprintf(vram, sizeof(vram), "vram=%llu+%llu/%llu", main_routes, peer_routes, total_routes);
        else
            std::snprintf(vram, sizeof(vram), "vram=%llu/%llu", main_routes, total_routes);
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu %llu %llu 0 0 0.0 %zu %llu %s\n",
                    produced, ids.size(), prompt_ms, decode_ms, finish, accepted, offered,
                    start_pos, vram_routes, total_routes, prompt_read, host_routes, vram);
        if (is_batch_adm) std::printf("BADM %d 0\n", adm_slot);
        std::fflush(stdout);
    }
    return 0;
}

static int run_cli(Mistral5Engine& E, const std::vector<int32_t>& prompt, int n_gen) {
    const std::string request_err = request_error(prompt, n_gen, E.max_ctx, E.cfg.n_vocab);
    if (!request_err.empty()) { std::fprintf(stderr, "mistral5: %s\n", request_err.c_str()); return 2; }
    E.reset_state();
    E.routes_main = E.routes_peer = E.routes_host = E.routes_total = 0;
    E.account_routes = false;
    auto t0 = std::chrono::steady_clock::now();
    auto ms_since = [&](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    const int cli_step = E.max_borrow_prefill_rows();
    for (size_t i = 0; i < prompt.size(); i += (size_t)cli_step) {
        const int T = (int)std::min<size_t>((size_t)cli_step, prompt.size() - i);
        const bool final_chunk = i + (size_t)T == prompt.size();
        E.forward_window(prompt.data() + i, T, (int)i, false, final_chunk);
    }
    E.restore_expert_cache_from_prefill();
    const double pp_ms = ms_since(t0);
    std::vector<int32_t> gen;
    int pos = (int)prompt.size();
    long long spec_offered = 0, spec_accepted = 0;
    AdaptiveMtp policy(E.adaptive_mtp && E.mtp.loaded && !E.mtp_gate,
                       std::min(E.spec_max, E.mtp_max_drafts));
    strata::spec::SuffixDrafter sfx(3, 32, (size_t)E.max_ctx + 4096);
    sfx.append(prompt.data(), prompt.size());
    strata::spec::DraftPolicy draft_policy(std::min(E.spec_max + 1, strata::spec::DraftPolicy::kMaxT));
    auto t1 = std::chrono::steady_clock::now();
    const char* finish = "length";
    bool done = workspace_nonfinite_logits(E);
    if (done) finish = "nonfinite";
    int nx = done ? 0 : workspace_pinned_picks(E)[0];
    E.account_routes = !done;
    auto emit = [&](int32_t token) -> bool {
        gen.push_back(token);
        sfx.append(token);
        if (E.is_eos(token)) { finish = "stop"; return false; }
        return (int)gen.size() < n_gen;
    };
    while (!done && (int)gen.size() < n_gen) {
        if (!emit(nx)) break;
        if (pos >= E.max_ctx) { finish = "length"; break; }
        bool used_spec = false;
        if (E.spec_max > 0 && pos + E.spec_max + 1 <= E.max_ctx) {
            int32_t drafts[16];
            bool use_mtp_draft = E.mtp.loaded;
            int k = 0;
            int sfx_match = 0;
            if (E.mtp.loaded && E.use_draft_policy && E.suffix_min_match > 0) {
                const int ks = sfx.propose(E.spec_max, drafts);
                sfx_match = sfx.last_match();
                const int mtp_cap = std::min(E.spec_max, E.mtp_max_drafts);
                const auto pick = draft_policy.choose(policy.begin(mtp_cap) + 1, ks, sfx_match);
                if (pick.lookup && ks > 0) {
                    k = std::min(ks, pick.t - 1);
                    use_mtp_draft = false;
                }
            } else if (E.mtp.loaded && E.suffix_min_match > 0) {
                int ks = sfx.propose(E.spec_max, drafts);
                if (ks > 0 && sfx.last_match() >= E.suffix_min_match) {
                    k = ks;
                    sfx_match = sfx.last_match();
                    use_mtp_draft = false;
                }
            }
            if (k == 0) {
                k = E.mtp.loaded ? E.draft_mtp_tokens(nx, pos, policy.begin(E.spec_max), drafts)
                                     : sfx.propose(E.spec_max, drafts);
            }
            if (k > 0) {
                const auto vr_t0 = std::chrono::steady_clock::now();
                k = E.verify_drafts(nx, pos, k, drafts, nullptr, use_mtp_draft);
                const double vr_ms = ms_since(vr_t0);
                if (workspace_nonfinite_logits(E)) { finish = "nonfinite"; done = true; break; }
                const int32_t* picks = workspace_pinned_picks(E);
                int m = 0;
                while (m < k && picks[m] == drafts[m]) ++m;
                if (use_mtp_draft) policy.finish(k, m);
                if (E.use_draft_policy)
                    draft_policy.observe(!use_mtp_draft, k + 1, m, sfx_match, vr_ms);
                spec_offered += k;
                spec_accepted += m;
                if (std::getenv("STRATA_SPEC_DEBUG")) {
                    std::fprintf(stderr, "SPEC pos=%d k=%d m=%d drafts=", pos, k, m);
                    for (int j = 0; j < k; ++j) std::fprintf(stderr, "%d,", drafts[j]);
                    std::fprintf(stderr, " picks=");
                    for (int j = 0; j <= k; ++j) std::fprintf(stderr, "%d,", picks[j]);
                    std::fprintf(stderr, "\n");
                }
                E.commit_verify_state(m, drafts);
                pos += m + 1;
                for (int j = 0; j < m && (int)gen.size() < n_gen; ++j) {
                    if (!emit(drafts[j])) { done = true; break; }
                }
                if (done) break;
                nx = picks[m];
                used_spec = true;
            }
        }
        if (!used_spec) {
            if (pos + 1 > E.max_ctx) { finish = "length"; break; }
            const int32_t one = nx;
            E.forward_window(&one, 1, pos, false);
            ++pos;
            if (workspace_nonfinite_logits(E)) { finish = "nonfinite"; done = true; break; }
            nx = workspace_pinned_picks(E)[0];
        }
    }
    E.report_expert_cache();
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "mistral5: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s), "
                 "drafts %lld/%lld accepted, finish=%s\n",
                 prompt.size(), pp_ms, prompt.size() / std::max(1e-9, pp_ms / 1000.0),
                 gen.size(), ms_since(t1), gen.size() / std::max(1e-9, ms_since(t1) / 1000.0),
                 spec_accepted, spec_offered, finish);
    return 0;
}

}

bool detect_config(const std::string& config_json_path) {
    std::ifstream f(config_json_path);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    if (text.find("\"mistral5\"") == std::string::npos && text.find("Mistral5ForCausalLM") == std::string::npos)
        return false;
    return text.find("hybrid_layer_pattern") != std::string::npos;
}

int run(int argc, char** argv) {
    if (const char* cases = std::getenv("STRATA_M5_SAMPLER_CASES"); cases && cases[0])
        return m5_sampler_case_runner(cases);
    if (const char* cases = std::getenv("STRATA_M5_LOGPROB_CASES"); cases && cases[0])
        return m5_logprob_case_runner(cases);
    bool reclaim = false;
    size_t floor_mib = 2560, disk_floor_mib = 4096;
    std::optional<size_t> limit_mib;
    std::string model_dir, tokens_str, dump_dir;
    int max_ctx = 16384, prefill = 512, spec = 4, n_gen = 16;
    int peer_dev = -1;
    size_t reserve_mib = 640, peer_reserve_mib = 1700;
    int peer_p2p_mode = 1;
    bool serve_mode = false;
    bool vision_mode = false;
    int parallel_slots = 1;
    int kv_resident_flag = -1;
    int cache_cap = -1, cache_every = -1;
    std::optional<bool> q8, mtp;
    bool peer_options = false;
    size_t gpu_count = 0;
    int batch_mtp_flag = -1;
    int prefill_borrow_flag = -1;
    std::string cpu_mode="auto";
    int cpu_threads=0, cpu_limit=0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        try {
            auto next = [&]() -> std::string {
                if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0)
                    throw std::runtime_error("mistral5: " + a + " needs a value");
                const std::string value = argv[++i];
                if (value.empty()) throw std::runtime_error("mistral5: " + a + " needs a non-empty value");
                return value;
            };
            auto int_option = [&](long long lo, long long hi) -> int {
                const std::string value = next();
                long long parsed = 0;
                if (!parse_i64_text(value, lo, hi, parsed))
                    throw std::runtime_error("mistral5: invalid value for " + a + ": '" + value +
                                             "'; use " + std::to_string(lo) + ".." + std::to_string(hi));
                return (int)parsed;
            };
            auto reserve_option = [&]() -> size_t {
                const std::string value = next();
                unsigned long long parsed = 0;
                if (!parse_u64_text(value, 0, (unsigned long long)std::numeric_limits<size_t>::max(), parsed))
                    throw std::runtime_error("mistral5: invalid value for " + a + ": '" + value + "'");
                if (parsed > (unsigned long long)(std::numeric_limits<size_t>::max() >> 20))
                    throw std::runtime_error("mistral5: " + a + " is too large");
                return (size_t)parsed;
            };
            if (a == "--exl3" || a == "--model" || a == "--model-dir") model_dir = next();
            else if (a == "--session-save-reclaim") reclaim = true;
            else if (a == "--cpu") {
                cpu_mode=next();
                if (cpu_mode!="auto" && cpu_mode!="on" && cpu_mode!="off")
                    throw std::runtime_error("mistral5: use --cpu auto, on or off");
            }
            else if (a == "--cpu-threads") cpu_threads=int_option(1,256);
            else if (a == "--cpu-experts") cpu_limit=int_option(1,80);
            else if (a == "--conversation-cache-min-free-mib") floor_mib = reserve_option();
            else if (a == "--session-min-free-mib") disk_floor_mib = reserve_option();
            else if (a == "--memory-limit-mib") limit_mib = reserve_option();
            else if (a == "--tokens") tokens_str = next();
            else if (a == "--tokens-file") {
                const std::string path = next();
                std::ifstream tf(path);
                if (!tf) throw std::runtime_error("mistral5: cannot read --tokens-file '" + path + "'");
                std::stringstream ss;
                ss << tf.rdbuf();
                tokens_str = ss.str();
            }
            else if (a == "--max-new" || a == "--n")
                n_gen = int_option(1, std::numeric_limits<int>::max());
            else if (a == "--max-context" || a == "--ctx")
                max_ctx = int_option(256, std::numeric_limits<int>::max());
            else if (a == "--prefill" || a == "--chunk") {
                if (i+1 < argc && std::string(argv[i+1]) == "auto") { ++i; prefill = 512; }
                else prefill = int_option(1, 8192);
            }
            else if (a == "--kv") {
                const auto fmt = next();
                if (fmt == "q8_0" || fmt == "q8") q8 = true;
                else if (fmt == "fp32") q8 = false;
                else throw std::runtime_error("mistral5: unsupported --kv " + fmt + "; use --kv q8_0 or --kv fp32");
            }
            else if (a == "--draft") {
                const auto mode = next();
                if (mode == "mtp") mtp = true;
                else if (mode == "suffix") mtp = false;
                else throw std::runtime_error("mistral5: unsupported --draft " + mode + "; use --draft mtp or --draft suffix");
            }
            else if (a == "--prompt-cache") cache_cap = int_option(0, 64);
            else if (a == "--prompt-cache-every") cache_every = int_option(0, 10000000);
            else if (a == "--spec") spec = int_option(0, 7);
            else if (a == "--peer-device") peer_dev = int_option(1, std::numeric_limits<int>::max());
            else if (a == "--reserve" || a == "--vram-reserve-mib") reserve_mib = reserve_option();
            else if (a == "--peer-reserve" || a == "--peer-reserve-mib") {
                peer_options = true;
                peer_reserve_mib = reserve_option();
            }
            else if (a == "--peer-p2p") {
                peer_options = true;
                const std::string mode = next();
                if (mode == "off") peer_p2p_mode = 0;
                else if (mode == "auto") peer_p2p_mode = 1;
                else if (mode == "on") peer_p2p_mode = 2;
                else throw std::runtime_error("mistral5: --peer-p2p expects off, auto or on");
            }
            else if (a == "--enable-p2p") { peer_options = true; peer_p2p_mode = 1; }
            else if (a == "--dump-layer0") dump_dir = next();
            else if (a == "--serve") serve_mode = true;
            else if (a == "--vision") vision_mode = true;
            else if (a == "--parallel" || a == "--batch" || a == "--slots")
                parallel_slots = int_option(1, 4);
            else if (a == "--kv-resident") {
                const int v = int_option(0, std::numeric_limits<int>::max());
                if (v > 0 && v < 256)
                    throw std::runtime_error("mistral5: --kv-resident must be 0 or >= 256");
                kv_resident_flag = v;
            }
            else if (a == "--batch-mtp") batch_mtp_flag = 1;
            else if (a == "--no-batch-mtp") batch_mtp_flag = 0;
            else if (a == "--prefill-borrow") prefill_borrow_flag = 1;
            else if (a == "--no-prefill-borrow") prefill_borrow_flag = 0;
            else if (a == "--gpu") {

                const std::string list = next();
                std::set<unsigned long long> devices;
                size_t begin = 0;
                for (;;) {
                    const size_t comma = list.find(',', begin);
                    const std::string item = list.substr(begin, comma == std::string::npos
                                                                     ? std::string::npos : comma - begin);
                    unsigned long long device = 0;
                    if (!parse_u64_text(item, 0, (unsigned long long)std::numeric_limits<int>::max(), device) ||
                        !devices.insert(device).second)
                        throw std::runtime_error("mistral5: --gpu expects distinct nonnegative device indices");
                    if (comma == std::string::npos) break;
                    begin = comma + 1;
                }
                gpu_count = devices.size();
            }
            else {
                std::string hint = "omit this option; see README.md (NemoChonk)";
                if (a == "--layer-split" || a == "--peer-slots" || a == "--peer-prefill-pipe")
                    hint = "use --gpu 0,1 --peer-device 1";
                else if (a == "--no-mtp" || a == "--mtp" || a == "--mtp-dir" || a == "--drafter" ||
                         a == "--draft-model" || a == "--dflash2-dir" || a == "--spec-min-p")
                    hint = "use --draft mtp, --draft suffix or --spec 0";
                else if (a == "--resident" || a == "--expert-cache" || a == "--expert-vram")
                    hint = "use --reserve and --peer-reserve for VRAM budgets";
                throw std::runtime_error("mistral5: unknown or unsupported option '" + a + "'; " + hint);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
    }
    if (model_dir.empty()) { std::fprintf(stderr, "mistral5: --exl3 DIR is required\n"); return 2; }
    if (cpu_limit && cpu_mode=="off") {
        std::fprintf(stderr,"mistral5: omit --cpu-experts or use --cpu on\n");
        return 2;
    }
    if ((cpu_limit || cpu_mode=="on") && peer_dev>=0) {
        std::fprintf(stderr,"mistral5: CPU experts require one GPU; use --cpu auto or off for peer mode\n");
        return 2;
    }
    auto legacy = [](std::optional<bool>& option, const char* name) {
        if (option.has_value()) return true;
        const char* raw = std::getenv(name);
        if (raw && *raw && std::strcmp(raw,"0") && std::strcmp(raw,"1")) {
            std::fprintf(stderr, "mistral5: %s must be 0 or 1\n", name);
            return false;
        }
        option = raw && *raw == '1';
        return true;
    };
    if (!legacy(q8, "STRATA_M5_KV_Q8") || !legacy(mtp, "STRATA_M5_MTP")) return 2;
    if (kv_resident_flag > 0 && !*q8) {
        std::fprintf(stderr, "mistral5: --kv-resident requires --kv q8_0; for fp32 use --kv-resident 0\n");
        return 2;
    }
    if (batch_mtp_flag == 1 && (!*mtp || !spec || parallel_slots < 2)) {
        std::fprintf(stderr, "mistral5: --batch-mtp needs --parallel 2..4 --draft mtp --spec 1..7; otherwise omit it\n");
        return 2;
    }
    if (peer_options && peer_dev < 0) {
        std::fprintf(stderr, "mistral5: peer options require --peer-device 1; omit them for one GPU\n");
        return 2;
    }
    if (gpu_count > 2 || (gpu_count == 2 && peer_dev != 1) || (gpu_count == 1 && peer_dev >= 0)) {
        std::fprintf(stderr, "mistral5: use --gpu 0 or --gpu 0,1 --peer-device 1\n");
        return 2;
    }
    if (peer_dev >= 0 && !peer_p2p_mode) {
        std::fprintf(stderr, "mistral5: two GPUs require peer access; use --peer-p2p auto or a single GPU\n");
        return 2;
    }
    std::vector<int32_t> prompt;
    if (!serve_mode) {
        std::string parse_err;
        if (!parse_token_ids(tokens_str.c_str(), prompt, parse_err)) {
            std::fprintf(stderr, "mistral5: %s\n", parse_err.c_str());
            return 2;
        }

        const std::string error = request_context_error(prompt.size(), n_gen, max_ctx);
        if (!error.empty()) { std::fprintf(stderr, "mistral5: %s\n", error.c_str()); return 2; }
    }
    try {
        strata::core::apply_exl3_defaults();
#ifndef STRATA_M5_TURBO
        if (read_text_file(model_dir + "/config.json").find("\"nemochonk_text\"") != std::string::npos) {
            return turbo::run(argc, argv);
        }
        std::fprintf(stderr, "mistral5: detected NemoChonk EXL3-INT8 3.25 bpw (mul24)\n");
#endif
        Mistral5Engine E(model_dir);
        E.cpu_mode=cpu_limit ? "on" : cpu_mode;
        E.cpu_threads=cpu_threads;
        E.cpu_limit=cpu_limit;
        E.session_reclaim = reclaim;
        E.ram_floor = floor_mib << 20;
        E.session_disk_floor = disk_floor_mib << 20;
        if (!limit_mib) {
            if (const char* cap = std::getenv("STRATA_MEMORY_LIMIT_MIB"); cap && *cap) {
                unsigned long long parsed = 0;
                if (!parse_u64_text(cap,0,SIZE_MAX>>20,parsed))
                    throw std::runtime_error("mistral5: invalid STRATA_MEMORY_LIMIT_MIB");
                limit_mib = parsed;
            }
        }
        strata::core::set_memory_limit_bytes(limit_mib.value_or(0) << 20);
        if (peer_dev >= 0) {
            int count = 0;
            CK(cudaGetDeviceCount(&count));
            if (peer_dev >= count)
                throw std::runtime_error("--peer-device names a device outside the visible GPU list");
        }
        if (!serve_mode) {
            const std::string error = request_error(prompt, n_gen, max_ctx, E.cfg.n_vocab);
            if (!error.empty()) { std::fprintf(stderr, "mistral5: %s\n", error.c_str()); return 2; }
        }
        E.peer_dev = peer_dev;
        E.max_ctx = max_ctx;
        E.prefill_chunk = prefill;
        E.spec_max = spec;
        E.kv_q8 = *q8;
        E.use_mtp = *mtp && spec > 0;
        E.reserve_mib = reserve_mib;
        E.peer_reserve_mib = peer_reserve_mib;
        E.peer_p2p_mode = peer_p2p_mode;
        E.vision_enabled = vision_mode;
        E.parallel_slots = parallel_slots;
        E.kv_resident_flag = kv_resident_flag;
        if (batch_mtp_flag >= 0) E.batch_mtp = (batch_mtp_flag == 1);
        if (prefill_borrow_flag >= 0) E.prefill_borrow_enabled = (prefill_borrow_flag == 1);
        const char* dd = std::getenv("STRATA_DUMP_LAYER0");
        if (dd && dd[0]) { E.dump_layer0 = true; E.dump_dir = dd; }
        if (!dump_dir.empty()) { E.dump_layer0 = true; E.dump_dir = dump_dir; }
        const char* inject = std::getenv("STRATA_M5_INJECT_NONFINITE");
        E.inject_nonfinite = inject && std::strcmp(inject, "1") == 0;
        E.load_all(cache_cap, cache_every);
        if (serve_mode) return serve_loop(E);
        return run_cli(E, prompt, n_gen);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mistral5: %s\n", e.what());
        return 1;
    }
}

#ifdef STRATA_M5_TURBO
}
#endif
}
