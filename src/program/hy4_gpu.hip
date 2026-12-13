// src/program/hy4_gpu.hip - the kernels of the GPU-resident Hy4 Flash forward (hy4_gpu.hpp).
//
// Everything here runs on one HIP device.  RDNA3 (gfx1100) is what the kernels are written for and
// measured on; the AMDGCN intrinsics sit in __device__ helpers guarded by __GFX11__ inside those
// helpers only, so a device pass for another target compiles them as scalar code and the host pass
// never sees the guard.
#include "hy4_gpu.hpp"
#include "hy4_kv_q8.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "strata/core/exl3_band8_permute.hpp"
#include "strata/kernels/cpu/exl3.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <immintrin.h>
#include "hy4_platform.hpp"
#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace strata::hy4g {
namespace {

using hy4::Group;
using hy4::I;
using hy4::IH;
using hy4::Kr;
using hy4::NL;
using hy4::NoR;
using hy4::Qr;
using hy4::R;
using hy4::V;
using hy4::Window;

constexpr int MaxT = MaxTokens;
constexpr int kMaxSplits = 8;
constexpr int kMaxTilesPerPart = 32;     // a partition is at most 512 input values: 8 KiB LDS at 8 rows, 16 raw VGPRs
constexpr int kRouterRing = 8;           // pinned slots for the router's downloads
constexpr int kEventRing = 8;
constexpr int kScoresCap = 262144;       // indexer groups scored at once: positions up to 1,048,576 (1M)
constexpr int kDenseWidth = 13824;       // layer 0's MLP
constexpr int kSparseLayers = 12;
constexpr float kUnit = 0.08838834764831845f;
constexpr float kMul1Inv = 0.00676727294921875f;
constexpr float kMul1Bias = -10.3828125f;

void check(hipError_t code, const char* op) {
    if (code != hipSuccess)
        throw std::runtime_error(std::string("Hy4 GPU: ") + op + ": " + hipGetErrorString(code));
}
struct Dev {
    explicit Dev(int d) { check(hipSetDevice(d), "select device"); }
};

// =====================================================================================================
//  device helpers
// =====================================================================================================
using Half2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ __forceinline__ uint16_t f16b(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    return uint32_t(f16b(lo)) | (uint32_t(f16b(hi)) << 16);
}
// The low 16 bits of src times 0x83DCD12D mod 2^32 (exl3.cu's rdna_hash16_lo): two full-rate ops.
__device__ __forceinline__ uint32_t hash16(uint32_t src) {
    uint32_t r = 0, p = 0;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(src), "s"(0x83DC0000u));
    asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(src), "s"(0xD12Du), "v"(r));
    return p;
}
// Two hashed windows -> the fp16 pair [0x6400 + bytes(h_second) | 0x6400 + bytes(h_first)]: the raw
// codebook values 1024 + byte sum, which v_dot2_f32_f16 accumulates (hy4_exl3_hip.hip's path).
__device__ __forceinline__ uint32_t mul1_pair(uint32_t first, uint32_t second) {
#if defined(__GFX11__)
    const uint32_t s = __builtin_amdgcn_sad_u8(first, 0u, 0x64006400u);
    return __builtin_amdgcn_sad_hi_u8(second, 0u, s);
#else
    auto bytes = [](uint32_t u) { return (u & 0xFFu) + ((u >> 8) & 0xFFu) + ((u >> 16) & 0xFFu) + (u >> 24); };
    return ((0x6400u + bytes(second)) << 16) | (0x6400u + bytes(first));
#endif
}
__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(Half2, a), __builtin_bit_cast(Half2, b), c, false);
#else
    return (c + h2f(uint16_t(a)) * h2f(uint16_t(b))) + h2f(uint16_t(a >> 16)) * h2f(uint16_t(b >> 16));
#endif
}
// ((hi << 32) | lo) >> s, the low 32 bits: one v_alignbit_b32.
__device__ __forceinline__ uint32_t funnel(uint32_t hi, uint32_t lo, uint32_t s) {
#if defined(__GFX11__)
    return __builtin_amdgcn_alignbit(hi, lo, s);
#else
    return uint32_t(((uint64_t(hi) << 32) | lo) >> (s & 31u));
#endif
}
__device__ __forceinline__ void sched_barrier() {
#if defined(__GFX11__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}
// Four signed byte products summed: on gfx11 the v_dot4_i32_iu8 form with both operands signed
// (rdna_bytesum's instruction), strata_hip.h's plain sdot4 on gfx10.
__device__ __forceinline__ int sdot4(uint32_t a, uint32_t b) {
#if defined(__GFX11__) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, 0, false);
#elif __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(int(a), int(b), 0, false);
#else
    int s = 0;
    for (int k = 0; k < 4; ++k) {
        const int p = int((a >> (8 * k)) & 255u) - 128, q = int((b >> (8 * k)) & 255u) - 128;
        s += p * q;
    }
    return s;
#endif
}
__device__ __forceinline__ float fast_exp(float x) {
#if defined(__GFX11__)
    return __builtin_amdgcn_exp2f(1.4426950408889634f * x);   // v_exp_f32, as __expf
#else
    return expf(x);
#endif
}
template <int STEP>
__device__ __forceinline__ float warp_xor_f32(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    const int x = __float_as_int(v);
    if constexpr (STEP == 16)
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    else
        return __int_as_float(__builtin_amdgcn_update_dpp(0, x, 0x160 + STEP, 0xf, 0xf, false));
#else
    return __shfl_xor(v, STEP, 32);
#endif
}
__device__ __forceinline__ float warp_sum(float v) {
    v += warp_xor_f32<1>(v);
    v += warp_xor_f32<2>(v);
    v += warp_xor_f32<4>(v);
    v += warp_xor_f32<8>(v);
    v += warp_xor_f32<16>(v);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, warp_xor_f32<1>(v));
    v = fmaxf(v, warp_xor_f32<2>(v));
    v = fmaxf(v, warp_xor_f32<4>(v));
    v = fmaxf(v, warp_xor_f32<8>(v));
    v = fmaxf(v, warp_xor_f32<16>(v));
    return v;
}
// Sum `N` per-thread values over the 256 threads of a block; every thread gets every total.
// `red` is 8 x N floats of shared memory, reusable after the trailing barrier.
template <int N>
__device__ __forceinline__ void block_sum(float (&v)[N], float* red) {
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
        v[k] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[k] += red[i * N + k];
    }
    __syncthreads();
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
// A Q8_0 code: x rounded half away from zero, as hy4.cpp's quantizer rounds.
__device__ __forceinline__ int8_t q8_code(float v) {
    const float a = fabsf(v);
    const int mag = __float2int_rz(a);
    const int code = mag + (a - float(mag) >= 0.5f ? 1 : 0);
    return int8_t(signbit(v) ? -code : code);
}

// =====================================================================================================
//  dense trellis products: RDNA3 fdot2, K3 and K5, 1..8 rows (the Stage 1 expert kernel's arithmetic)
// =====================================================================================================
// A 16x16 tile holds 256 weights at stored positions T; the weight of input row r and output column
// c sits at T = 32*(c&7) + 4*(c>>3) + 8*q + j with q = (r>>1)&3, j = (r&1) + 2*(r>>3) (build_perm
// of the CPU reference), so for a lane L the eight positions 8L..8L+7 are two runs of four
// consecutive windows: run 0 (bits [K(8L+1)-16, +3K+16)) holds output column c = L>>2 at the rows
// {2g, 2g+1, 2g+8, 2g+9} (g = L&3), run 1 the same rows of column c+8.  A run's four 16-bit windows
// span 3K+16 bits, at most 31 for K <= 5: one v_alignbit_b32 funnel of two tile words, window j=0
// at the top shift.  A wave owns one output tile: its 32 lanes cover the 16 columns x the 4 row
// pairs, and a quad shuffle (delta 1, 2) sums the four pairs of a column pair.
//
// The activation slice is this partition's K range, Hadamard-transformed (PRE: the 128-point
// butterfly in registers, steps below 32 as lane shuffles, the rest within a lane's four values),
// normalized to [-32, 32] fp16 by the slice's amax and packed as half2 pairs in LDS; v_dot2_f32_f16
// accumulates the raw codebook pair (1024 + byte sum) and the epilogue applies the mul1 scale/bias
// once per partial product.  The partitioning depends on the shape alone, so a row is the same
// bits whatever the token count of the call is.
template <int KB, int MAX_ROWS, bool PRE, bool Frac = false>
__global__ __launch_bounds__(256) void dense_gemv_kernel(const float* __restrict__ xa, int xa_stride, Lin a,
                                                         const float* __restrict__ xb, int xb_stride, Lin b,
                                                         float* __restrict__ za, float* __restrict__ zb, int rows) {
    constexpr int kWords = 8 * KB + (Frac ? 4 : 0);
    constexpr int shift1 = KB + int(Frac), shift2 = 2 * KB + int(Frac), shift3 = 3 * KB + 2 * int(Frac);
    __shared__ uint32_t slices[MAX_ROWS][kMaxTilesPerPart * 8];
    __shared__ float sh_scale[MAX_ROWS], sh_inv[MAX_ROWS], sh_xsum[MAX_ROWS];
    const int tid = int(threadIdx.x), lane = tid & 31, r = tid >> 5, sel = int(blockIdx.z);
    const Lin L = sel ? b : a;
    if (int(blockIdx.x) * 8 >= L.nj) return;
    const float* x = sel ? xb : xa;
    const int xs = sel ? xb_stride : xa_stride;
    float* zout = sel ? zb : za;
    const int part = int(blockIdx.y), kt0 = part * L.tiles_per_part;
    const int kt1 = min(kt0 + L.tiles_per_part, L.ki);
    const int elems = (kt1 - kt0) * 16, rounds = elems >> 7;
    float raw[4][4];
    float amax = 0.f;
    if (r < rows) {
        const float* xrow = x + size_t(r) * xs + kt0 * 16;
        const uint16_t* suh = L.suh + kt0 * 16;
#pragma unroll
        for (int rd = 0; rd < 4; ++rd) {
            if (rd >= rounds) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int pos = rd * 128 + lane + 32 * i;
                float v = xrow[pos];
                if constexpr (PRE) {
                    v *= h2f(suh[pos]);
#pragma unroll
                    for (int s = 1; s < 32; s <<= 1) {
                        const float d = __shfl_xor(v, s, 32);   // the partner at lane ^ s, same slot
                        v = (lane & s) ? d - v : v + d;         // the low lane sums, the high one takes low - high
                    }
                }
                raw[rd][i] = v;
            }
            if constexpr (PRE) {
                const float a0 = raw[rd][0], a1 = raw[rd][1], a2 = raw[rd][2], a3 = raw[rd][3];
                raw[rd][0] = a0 + a1;
                raw[rd][1] = a0 - a1;
                raw[rd][2] = a2 + a3;
                raw[rd][3] = a2 - a3;
                const float c0 = raw[rd][0], c1 = raw[rd][1], c2 = raw[rd][2], c3 = raw[rd][3];
                raw[rd][0] = (c0 + c2) * kUnit;
                raw[rd][1] = (c1 + c3) * kUnit;
                raw[rd][2] = (c0 - c2) * kUnit;
                raw[rd][3] = (c1 - c3) * kUnit;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(raw[rd][i]));
        }
    }
    amax = warp_max(amax);
    if (lane == 0 && r < rows) {
        sh_scale[r] = amax > 0.f ? amax * (1.f / 32.f) : 1.f;
        sh_inv[r] = amax > 0.f ? 32.f / amax : 0.f;
    }
    __syncthreads();
    float xsum = 0.f;
    if (r < rows) {
        const float inv = sh_inv[r];
#pragma unroll
        for (int rd = 0; rd < 4; ++rd) {
            if (rd >= rounds) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = raw[rd][i] * inv, nx = __shfl_down(v, 1, 32);   // the odd lane's slot i is position + 1
                if ((lane & 1) == 0) {
                    // this lane's slot i is position rd*128 + lane + 32*i: the pair's index is half of it
                    slices[r][rd * 64 + (lane >> 1) + 16 * i] = pack2(v, nx);
                    xsum += h2f(f16b(v)) + h2f(f16b(nx));
                }
            }
        }
        xsum = warp_sum(xsum);
        if (lane == 0) sh_xsum[r] = xsum;
    }
    __syncthreads();

    const int wave = tid >> 5, nt = int(blockIdx.x) * 8 + wave;
    const bool active = nt < L.nj;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(L.trellis);
    // Run geometry in the tile's ring: window 8L starts at K(8L+1)-16, window 8L+4 four windows on.
    const int bf0 = KB * (8 * lane + 1) + int(Frac) * 4 * lane - 16 + kWords * 32;
    const int bf1 = bf0 + 4 * KB + 2 * int(Frac);
    const int w0a = (bf0 >> 5) % kWords, w0b = ((bf0 + shift3 + 15) >> 5) % kWords;
    const int w1a = (bf1 >> 5) % kWords, w1b = ((bf1 + shift3 + 15) >> 5) % kWords;
    const uint32_t sh0 = uint32_t(32 * ((bf0 + shift3 + 15) >> 5) + 16 - (bf0 + shift3));
    const uint32_t sh1 = uint32_t(32 * ((bf1 + shift3 + 15) >> 5) + 16 - (bf1 + shift3));
    uint32_t pf[4][4]{};
    auto load = [&](int kt, int at) {
        pf[at][0] = pf[at][1] = pf[at][2] = pf[at][3] = 0u;
        if (kt >= kt1 || !active) return;
        const uint32_t* tw = tr + (size_t(kt) * L.nj + nt) * kWords;
        pf[at][0] = tw[w0a];
        pf[at][1] = tw[w0b];
        pf[at][2] = tw[w1a];
        pf[at][3] = tw[w1b];
    };
#pragma unroll
    for (int p = 0; p < 4; ++p) load(kt0 + p, p);
    float acc0[MAX_ROWS], acc1[MAX_ROWS];
#pragma unroll
    for (int mm = 0; mm < MAX_ROWS; ++mm) acc0[mm] = acc1[mm] = 0.f;
    for (int kt = kt0; kt < kt1; ++kt) {
        const int at = (kt - kt0) & 3;
        const uint32_t run0 = funnel(pf[at][0], pf[at][1], sh0);
        const uint32_t run1 = funnel(pf[at][2], pf[at][3], sh1);
        load(kt + 4, at);
        sched_barrier();
        const uint32_t w01 = mul1_pair(hash16(run0 >> shift3), hash16(run0 >> shift2));
        const uint32_t w89 = mul1_pair(hash16(run0 >> shift1), hash16(run0));
        const uint32_t w01b = mul1_pair(hash16(run1 >> shift3), hash16(run1 >> shift2));
        const uint32_t w89b = mul1_pair(hash16(run1 >> shift1), hash16(run1));
        const int p0 = (kt - kt0) * 8 + (lane & 3), p1 = p0 + 4;
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            const uint32_t x01 = slices[mm][p0], x89 = slices[mm][p1];
            acc0[mm] = dot2(x01, w01, acc0[mm]);
            acc0[mm] = dot2(x89, w89, acc0[mm]);
            acc1[mm] = dot2(x01, w01b, acc1[mm]);
            acc1[mm] = dot2(x89, w89b, acc1[mm]);
        }
    }
#pragma unroll
    for (int delta = 1; delta <= 2; delta <<= 1) {
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            acc0[mm] += __shfl_xor(acc0[mm], delta, 32);
            acc1[mm] += __shfl_xor(acc1[mm], delta, 32);
        }
    }
    if (active && (lane & 3) == 0) {
        const int col = nt * 16 + (lane >> 2), n = L.nj * 16;
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            const float common = sh_xsum[mm] * kMul1Bias, sc = sh_scale[mm];
            zout[(size_t(mm) * L.parts + part) * n + col] = fmaf(acc0[mm], kMul1Inv, common) * sc;
            zout[(size_t(mm) * L.parts + part) * n + col + 8] = fmaf(acc1[mm], kMul1Inv, common) * sc;
        }
    }
}

// The partial products of the K partitions, summed in order, through the output Hadamard and svh.
// Note: every stored tile participates in its 128-point output Hadamard block before L.out slices the tail
// (kv_a stores 640 outputs across five H128 blocks and keeps the first 576).
__global__ void dense_postscale_kernel(const float* __restrict__ za, const float* __restrict__ zb, Lin a, Lin b,
                                       float* __restrict__ ya, int ya_stride, float* __restrict__ yb, int yb_stride) {
    __shared__ float bf[128];
    const int t = int(threadIdx.x), sel = int(blockIdx.z), row = int(blockIdx.y);
    const Lin L = sel ? b : a;
    if (int(blockIdx.x) * 128 >= L.nj * 16) return;
    const float* z = sel ? zb : za;
    float* y = sel ? yb : ya;
    const int ys = sel ? yb_stride : ya_stride;
    const int n = L.nj * 16, idx = int(blockIdx.x) * 128 + t;
    float v = 0.f;
    if (idx < n)
        for (int p = 0; p < L.parts; ++p) v += z[(size_t(row) * L.parts + p) * n + idx];
    bf[t] = v;
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float d = bf[t ^ step];
        __syncthreads();
        v = (t & step) ? d - v : v + d;              // the low element sums, the high one takes low - high
        bf[t] = v;
        __syncthreads();
    }
    if (idx < L.out) y[size_t(row) * ys + idx] = v * kUnit * h2f(L.svh[idx]);
}

// xh[row][idx] = H128(x[row][idx] * suh[idx]) / sqrt(128): the input transform on its own, for a
// linear whose 944-block grid would redo a slice's butterfly a thousand times over.
__global__ void had_in_kernel(const float* __restrict__ x, int x_stride, const uint16_t* __restrict__ suh,
                              float* __restrict__ xh, int k) {
    __shared__ float b[128];
    const int t = int(threadIdx.x), idx = int(blockIdx.x) * 128 + t, row = int(blockIdx.y);
    float v = x[size_t(row) * x_stride + idx] * h2f(suh[idx]);
    b[t] = v;
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float d = b[t ^ step];
        __syncthreads();
        v = (t & step) ? d - v : v + d;              // the low element sums, the high one takes low - high
        b[t] = v;
        __syncthreads();
    }
    xh[size_t(row) * k + idx] = v * kUnit;
}

// Fused h_corr = a + b (and optional writeout to h_out) + H128((a + b) * suh) / sqrt(128) for DFly2's head call.
__global__ void add_had_in_kernel(const float* __restrict__ a, const float* __restrict__ b_add,
                                  const uint16_t* __restrict__ suh, float* __restrict__ xh,
                                  float* __restrict__ h_out) {
    __shared__ float b[128];
    const int t = int(threadIdx.x), idx = int(blockIdx.x) * 128 + t;
    const float sum = a[idx] + b_add[idx];
    if (h_out) h_out[idx] = sum;
    float v = sum * h2f(suh[idx]);
    b[t] = v;
    __syncthreads();
    for (int step = 1; step < 128; step <<= 1) {
        const float d = b[t ^ step];
        __syncthreads();
        v = (t & step) ? d - v : v + d;
        b[t] = v;
        __syncthreads();
    }
    xh[idx] = v * kUnit;
}

// =====================================================================================================
//  FP16 / BF16 row-major products (the routers, the indexer's key and head projections)
// =====================================================================================================
// y[t][r] = scale * sum_c w[r][c] x[t][c]: 4 waves (128 threads, 4 rows) per block so 512-row routers
// launch 128 blocks across all 96 CUs, staging 1024-float chunks of x in LDS once for all warps while
// preserving the exact c0 = lane*8 + 256*step accumulation order.
template <bool BF16, int MAX_ROWS>
__global__ void __launch_bounds__(128) f16_gemv_kernel(const uint16_t* __restrict__ w, int rows, int cols,
                                                       const float* __restrict__ x, int x_stride, float scale,
                                                       float* __restrict__ y, int y_stride, int T) {
    __shared__ float sx[MAX_ROWS][1024];
    const int tid = int(threadIdx.x), lane = tid & 31, row = int(blockIdx.x) * 4 + (tid >> 5);
    const uint16_t* wr = row < rows ? (w + size_t(row) * cols) : nullptr;
    float acc[MAX_ROWS];
#pragma unroll
    for (int t = 0; t < MAX_ROWS; ++t) acc[t] = 0.f;
    auto half = [](uint32_t u, int k) { return BF16 ? bf2f(uint16_t(u >> (16 * k))) : h2f(uint16_t(u >> (16 * k))); };
    for (int base_c = 0; base_c < cols; base_c += 1024) {
        const int chunk = min(1024, cols - base_c);
        for (int t = 0; t < T; ++t) {
            const float* xrow = x + size_t(t) * x_stride + base_c;
            for (int c = tid; c < chunk; c += 128) sx[t][c] = xrow[c];
        }
        __syncthreads();
        if (wr) {
            for (int off = lane * 8; off < chunk; off += 256) {
                const uint4 v = *reinterpret_cast<const uint4*>(wr + base_c + off);
                const float wv[8] = {half(v.x, 0), half(v.x, 1), half(v.y, 0), half(v.y, 1),
                                     half(v.z, 0), half(v.z, 1), half(v.w, 0), half(v.w, 1)};
#pragma unroll
                for (int t = 0; t < MAX_ROWS; ++t) {
                    if (t >= T) break;
                    const float* xr = &sx[t][off];
                    float s = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) s = fmaf(wv[k], xr[k], s);
                    acc[t] += s;
                }
            }
        }
        __syncthreads();
    }
    if (!wr) return;
#pragma unroll
    for (int t = 0; t < MAX_ROWS; ++t) acc[t] = warp_sum(acc[t]);
    if (lane == 0)
        for (int t = 0; t < T; ++t) y[size_t(t) * y_stride + row] = acc[t] * scale;
}

struct DoorbellCtrl {
    uint32_t seq[NL];
    uint32_t done[NL];
    uint32_t abort_flag;
};

constexpr uint32_t kHy4P2pProbeMaxSpins = 400000u;

// A word the other GPU writes while this kernel runs: a plain load from a `const __restrict__`
// pointer at a wave-uniform address can compile as a scalar load (s_load_b32), and a system-scope
// acquire on gfx11 invalidates vector caches rather than the scalar cache. A relaxed system-scope
// atomic load always compiles as a vector load.
__device__ __forceinline__ uint32_t hy4_p2p_load32_rlx(const uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ __launch_bounds__(256) void hy4_p2p_probe_ping_kernel(
        uint4* __restrict__ peer_buf_uncached, int act_vec4, uint32_t* __restrict__ peer_seq_uncached,
        const uint4* __restrict__ prim_ret_uncached, int ret_vec4, const uint32_t* __restrict__ prim_seq_uncached,
        uint32_t* __restrict__ prim_ok_uncached, uint32_t r_begin, uint32_t r_end) {
    __shared__ int s_abort;
    const int tid = int(threadIdx.x);
    for (uint32_t round = r_begin; round < r_end; ++round) {
        const uint32_t seed = 0x9E3779B9u ^ (round * 0x85EBCA6Bu);
        for (int i = tid; i < act_vec4; i += 256) {
            const uint32_t v = seed ^ uint32_t(i);
            peer_buf_uncached[i] = make_uint4(v, v ^ 1u, v ^ 2u, v ^ 3u);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            int ab = 0;
            __threadfence_system();
            __hip_atomic_store(peer_seq_uncached, round, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            uint32_t spins = 0;
            while (__hip_atomic_load(prim_seq_uncached, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != round) {
                if (++spins > kHy4P2pProbeMaxSpins) {
                    __hip_atomic_store(prim_ok_uncached, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    ab = 1;
                    break;
                }
#if defined(__GFX11__) || defined(__HIP_PLATFORM_AMD__)
                __builtin_amdgcn_s_sleep(2);
#endif
            }
            if (!ab) {
                __threadfence_system();
                const uint32_t u0 = hy4_p2p_load32_rlx(&prim_ret_uncached[0].x);
                const uint32_t u1 = hy4_p2p_load32_rlx(&prim_ret_uncached[ret_vec4 - 1].x);
                const uint32_t want0 = seed ^ 0xA5A55A5Au;
                const uint32_t want1 = (seed ^ uint32_t(ret_vec4 - 1)) ^ 0xA5A55A5Au;
                if (u0 != want0 || u1 != want1) {
                    __hip_atomic_store(prim_ok_uncached, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    ab = 1;
                }
            }
            s_abort = ab;
        }
        __syncthreads();
        if (s_abort) return;
    }
}

__global__ __launch_bounds__(256) void hy4_p2p_probe_pong_kernel(
        const uint4* __restrict__ peer_buf_uncached, int act_vec4, const uint32_t* __restrict__ peer_seq_uncached,
        uint4* __restrict__ prim_ret_uncached, int ret_vec4, uint32_t* __restrict__ prim_seq_uncached,
        uint32_t r_begin, uint32_t r_end) {
    __shared__ uint32_t s_seed;
    __shared__ int s_ok;
    const int tid = int(threadIdx.x);
    for (uint32_t round = r_begin; round < r_end; ++round) {
        if (tid == 0) {
            uint32_t spins = 0;
            int ok = 1;
            while (__hip_atomic_load(peer_seq_uncached, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != round) {
                if (++spins > kHy4P2pProbeMaxSpins) { ok = 0; break; }
#if defined(__GFX11__) || defined(__HIP_PLATFORM_AMD__)
                __builtin_amdgcn_s_sleep(2);
#endif
            }
            __threadfence_system();
            if (ok) {
                const uint32_t b0 = hy4_p2p_load32_rlx(&peer_buf_uncached[0].x);
                const uint32_t b1 = hy4_p2p_load32_rlx(&peer_buf_uncached[act_vec4 - 1].x);
                s_seed = (b1 == (b0 ^ uint32_t(act_vec4 - 1))) ? b0 : 0u;
            }
            s_ok = ok;
        }
        __syncthreads();
        if (!s_ok) return;
        const uint32_t base = s_seed;
        for (int i = tid; i < ret_vec4; i += 256) {
            const uint32_t v = (base ^ uint32_t(i)) ^ 0xA5A55A5Au;
            prim_ret_uncached[i] = make_uint4(v, v ^ 1u, v ^ 2u, v ^ 3u);
        }
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            __hip_atomic_store(prim_seq_uncached, round, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(32) void moe_wait_kernel(
        const uint32_t* __restrict__ done_ptr, const uint32_t* __restrict__ abort_ptr, uint32_t gen) {
    if (threadIdx.x != 0) return;
    uint32_t iter = 0;
    for (;;) {
        if (__hip_atomic_load(done_ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == gen) break;
        if (abort_ptr && (((++iter) & 4095u) == 0u) &&
            __hip_atomic_load(abort_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            break;
        }
#if defined(__GFX11__) || defined(__HIP_PLATFORM_AMD__)
        __builtin_amdgcn_s_sleep(2);
#endif
    }
    __threadfence_system();
}

__global__ __launch_bounds__(32) void moe_signal_done_kernel(
        uint32_t* __restrict__ done_ptr, uint32_t gen) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(done_ptr, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// The router's verdict on one token row: wave 0 computes p = sigmoid(logit), rank = p + bias, top-16
// with ties to lower expert, normalized weights, while waves 1..7 export latent row xr directly to
// mapped host ring memory and/or GPU 1 VRAM over BAR1; thread 0 then signals peer_xr_seq and seq_out.
__global__ void __launch_bounds__(256) router_post_kernel(
        const float* __restrict__ logits, const float* __restrict__ bias, float route_scale,
        int32_t* __restrict__ ids, float* __restrict__ w,
        const float* __restrict__ xr_src, int32_t* __restrict__ ids_mapped, float* __restrict__ xr_mapped,
        uint32_t* __restrict__ blk_cnt, uint32_t* __restrict__ seq_out, uint32_t step_gen,
        float* __restrict__ xr_peer = nullptr, uint32_t* __restrict__ peer_xr_seq = nullptr, uint32_t xr_gen = 0) {
    const int tid = int(threadIdx.x);
    const size_t row = size_t(blockIdx.x);
    if (xr_src && xr_peer && tid >= 32) {
        const int wtid = tid - 32; // 224 contiguous threads (waves 1..7) while wave 0 computes top-16
        const auto* src4 = reinterpret_cast<const uint4*>(xr_src + row * F);
        auto* peer4 = reinterpret_cast<uint4*>(xr_peer + row * F);
        for (int j = wtid; j < F / 4; j += 224) peer4[j] = src4[j];
        if (xr_mapped) {
            auto* map4 = reinterpret_cast<uint4*>(xr_mapped + row * F);
            for (int j = wtid; j < F / 4; j += 224) map4[j] = src4[j];
        }
    } else if (xr_src && xr_mapped && !xr_peer) {
        const float* src = xr_src + row * F;
        float* dst = xr_mapped + row * F;
        #pragma unroll
        for (int j = tid; j < F; j += 256) dst[j] = src[j];
    }
    if (tid < 32) {
        const int lane = tid;
        const float* lg = logits + row * E;
        float rank[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + 32 * i;
            rank[i] = sigmoid(lg[e]) + bias[e];
        }
        int32_t* idrow = ids + row * Top;
        int32_t* idmap = ids_mapped ? (ids_mapped + row * Top) : nullptr;
        float* wrow = w + row * Top;
        float sum = 0.f;
        for (int k = 0; k < Top; ++k) {
            float best = -INFINITY;
            int be = E;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int e = lane + 32 * i;
                if (rank[i] > best || (rank[i] == best && e < be)) {
                    best = rank[i];
                    be = e;
                }
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float rb = __shfl_xor(best, o, 32);
                const int eb = __shfl_xor(be, o, 32);
                if (rb > best || (rb == best && eb < be)) {
                    best = rb;
                    be = eb;
                }
            }
            const float pw = sigmoid(lg[be]);
            sum += pw;
            const int sel = be >> 5;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (i == sel && (be & 31) == lane) rank[i] = -INFINITY;
            if (lane == 0) {
                idrow[k] = be;
                if (idmap) idmap[k] = be;
                wrow[k] = pw;
            }
        }
        if (lane == 0) {
            const float norm = route_scale / fmaxf(sum, 6.103515625e-5f);
            for (int k = 0; k < Top; ++k) wrow[k] *= norm;
        }
    }
    if (!seq_out && !peer_xr_seq) return;
    if (peer_xr_seq) __threadfence_system(); // every writer must flush before publishing
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        bool last = true;
        if (gridDim.x > 1) {
            const uint32_t prev = atomicAdd(blk_cnt, 1u);
            if (prev + 1u == gridDim.x) {
                *blk_cnt = 0u;
            } else {
                last = false;
            }
        }
        if (last) {
            __threadfence_system();
            if (peer_xr_seq)
                __hip_atomic_store(peer_xr_seq, xr_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (seq_out)
                __hip_atomic_store(seq_out, step_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

// Single-launch fused Router GEMV + Top-16 + xr export (opt-in STRATA_ROUTER_FUSED=1):
// Eliminates the dispatch gap and global rt_logits round-trip between f16(L.router) and
// router_post_kernel on all 47 Hy4 MoE layers (256 threads x 2 experts = exact E = 512).
__global__ void __launch_bounds__(256) router_gemv_post_fused_kernel(
        const uint16_t* __restrict__ router_f16, const float* __restrict__ cur_x,
        const float* __restrict__ bias, float route_scale,
        int32_t* __restrict__ ids, float* __restrict__ w,
        const float* __restrict__ xr_src, int32_t* __restrict__ ids_mapped, float* __restrict__ xr_mapped,
        uint32_t* __restrict__ blk_cnt, uint32_t* __restrict__ seq_out, uint32_t step_gen,
        float* __restrict__ xr_peer = nullptr, uint32_t* __restrict__ peer_xr_seq = nullptr, uint32_t xr_gen = 0) {
    __shared__ float sh_x[H];
    __shared__ float sh_lg[E];
    const int tid = int(threadIdx.x);
    const size_t row = size_t(blockIdx.x);
    const float* xrow = cur_x + row * H;
    for (int i = tid; i < H; i += 256) sh_x[i] = xrow[i];
    __syncthreads();
    // Each thread computes 2 router logits (e0 = tid, e1 = tid + 256) via vectorized 4-half loads.
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int e = tid + pass * 256;
        const auto* w4 = reinterpret_cast<const uint2*>(router_f16 + size_t(e) * H);
        float acc = 0.f;
        for (int c = 0; c < H; c += 4) {
            const uint2 raw = w4[c >> 2];
            const __half2 h01 = __builtin_bit_cast(__half2, raw.x);
            const __half2 h23 = __builtin_bit_cast(__half2, raw.y);
            acc = fmaf(__low2float(h01), sh_x[c + 0], acc);
            acc = fmaf(__high2float(h01), sh_x[c + 1], acc);
            acc = fmaf(__low2float(h23), sh_x[c + 2], acc);
            acc = fmaf(__high2float(h23), sh_x[c + 3], acc);
        }
        sh_lg[e] = acc;
    }
    __syncthreads();
    if (xr_src && xr_peer && tid >= 32) {
        const int wtid = tid - 32;
        const auto* src4 = reinterpret_cast<const uint4*>(xr_src + row * F);
        auto* peer4 = reinterpret_cast<uint4*>(xr_peer + row * F);
        for (int j = wtid; j < F / 4; j += 224) peer4[j] = src4[j];
        if (xr_mapped) {
            auto* map4 = reinterpret_cast<uint4*>(xr_mapped + row * F);
            for (int j = wtid; j < F / 4; j += 224) map4[j] = src4[j];
        }
    } else if (xr_src && xr_mapped && !xr_peer) {
        const float* src = xr_src + row * F;
        float* dst = xr_mapped + row * F;
        #pragma unroll
        for (int j = tid; j < F; j += 256) dst[j] = src[j];
    }
    if (tid < 32) {
        const int lane = tid;
        float rank[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + 32 * i;
            rank[i] = sigmoid(sh_lg[e]) + bias[e];
        }
        int32_t* idrow = ids + row * Top;
        int32_t* idmap = ids_mapped ? (ids_mapped + row * Top) : nullptr;
        float* wrow = w + row * Top;
        float sum = 0.f;
        for (int k = 0; k < Top; ++k) {
            float best = -INFINITY;
            int be = E;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int e = lane + 32 * i;
                if (rank[i] > best || (rank[i] == best && e < be)) {
                    best = rank[i];
                    be = e;
                }
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float rb = __shfl_xor(best, o, 32);
                const int eb = __shfl_xor(be, o, 32);
                if (rb > best || (rb == best && eb < be)) {
                    best = rb;
                    be = eb;
                }
            }
            const float pw = sigmoid(sh_lg[be]);
            sum += pw;
            const int sel = be >> 5;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (i == sel && (be & 31) == lane) rank[i] = -INFINITY;
            if (lane == 0) {
                idrow[k] = be;
                if (idmap) idmap[k] = be;
                wrow[k] = pw;
            }
        }
        if (lane == 0) {
            const float norm = route_scale / fmaxf(sum, 6.103515625e-5f);
            for (int k = 0; k < Top; ++k) wrow[k] *= norm;
        }
    }
    if (!seq_out && !peer_xr_seq) return;
    if (peer_xr_seq) __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        bool last = true;
        if (gridDim.x > 1) {
            const uint32_t prev = atomicAdd(blk_cnt, 1u);
            if (prev + 1u == gridDim.x) *blk_cnt = 0u;
            else last = false;
        }
        if (last) {
            __threadfence_system();
            if (peer_xr_seq)
                __hip_atomic_store(peer_xr_seq, xr_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (seq_out)
                __hip_atomic_store(seq_out, step_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

// =====================================================================================================
//  planar Q8_0 products: kv_b's two halves and the Engram projections, v_dot4 (sdot4)
// =====================================================================================================
// y[t, g, r] = sum_c W[g][r][c] x[t, g, c], with the epilogues fused: GATE multiplies sigmoid(gate)
// and BIAS adds bias[r].  A block stages the (t, g) activation as Q8_0 once (a warp a 32-block:
// the fp16 scale amax/127, codes rounded half away from zero), then its eight waves take the
// matrix rows eight apart: a lane two sdot4 of eight codes, each 32-block weighted by its two scales.
template <int COLS, bool GATE, bool BIAS>
__global__ void __launch_bounds__(256) q8_gemv_kernel(const uint8_t* __restrict__ w, int groups, int rows,
                                                           const float* __restrict__ x, int x_group_stride,
                                                           const float* __restrict__ gate, int gate_stride,
                                                           const float* __restrict__ bias, float* __restrict__ y,
                                                           int y_stride, int T) {
    constexpr int NB = COLS / 32;
    const size_t MB = size_t(rows) * COLS + size_t(rows) * NB * 2;
    __shared__ int8_t xc[COLS];
    __shared__ float xs[NB];
    const int tid = int(threadIdx.x), lane = tid & 31, wave = tid >> 5;
    const int tg = int(blockIdx.y);                      // t * groups + g
    const int t = tg / groups, g = tg % groups;
    (void)T;
    const float* xr = x + size_t(tg) * x_group_stride;
    for (int b = wave; b < NB; b += 8) {
        const float v = xr[b * 32 + lane];
        const float amax = warp_max(fabsf(v));
        const float scale = amax / 127.f;
        const int8_t q = q8_code(v * (scale ? 1.f / scale : 0.f));
        xc[b * 32 + lane] = q;
        if (lane == 0) xs[b] = h2f(f16b(scale));
    }
    __syncthreads();
    const uint8_t* wm = w + size_t(g) * MB;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(wm + size_t(rows) * COLS);
    const int r0 = int(blockIdx.x) * 16, r1 = min(r0 + 16, rows);
    for (int row = r0 + wave; row < r1; row += 8) {
        const uint8_t* wr = wm + size_t(row) * COLS;
        const uint16_t* sr = scales + size_t(row) * NB;
        float acc = 0.f;
        for (int c0 = lane * 8; c0 < COLS; c0 += 256) {
            const int2 wp = *reinterpret_cast<const int2*>(wr + c0);
            const int b = c0 >> 5;
            const int dot = sdot4(uint32_t(wp.x), *reinterpret_cast<const int32_t*>(xc + c0)) +
                            sdot4(uint32_t(wp.y), *reinterpret_cast<const int32_t*>(xc + c0 + 4));
            acc = fmaf(h2f(sr[b]) * xs[b], float(dot), acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float val = acc;
            if constexpr (GATE) val *= sigmoid(gate[size_t(t) * gate_stride + size_t(g) * V + row]);
            if constexpr (BIAS) val += bias[row];
            y[size_t(tg) * y_stride + row] = val;
        }
    }
}

// =====================================================================================================
//  the KV row: kv_a's RMSNorm on the first 512, RoPE on the 64 tail, the fp16 cache row; and the
//  RoPE of every head's query tail.  `rope` is this layer's theta: per row 32 (cos, sin) pairs.
// =====================================================================================================
template<bool Q8 = false>
__global__ void kv_norm_rope_kernel(float* __restrict__ kv, const float* __restrict__ kv_n, float eps,
                                    const float* __restrict__ rope, uint16_t* __restrict__ swa,
                                    uint16_t* __restrict__ sparse, int sparse_cap, int swa_index, int sparse_index,
                                    int pos, float* __restrict__ q, int heads, int q_stride) {
    __shared__ float red[8];
    float* row = kv + size_t(blockIdx.x) * 640;
    const int i0 = int(threadIdx.x), i1 = i0 + 256;
    const int p = pos + int(blockIdx.x);               // this row's position
    const float* cs = rope + size_t(blockIdx.x) * (R * 2);
    float ss = fmaf(row[i0], row[i0], row[i1] * row[i1]);
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(Kr) + eps);
    row[i0] = row[i0] * d * kv_n[i0];
    row[i1] = row[i1] * d * kv_n[i1];
    __syncthreads();
    if (threadIdx.x < R / 2) {
        const int j = int(threadIdx.x);
        const float a = row[Kr + 2 * j], b = row[Kr + 2 * j + 1];
        row[Kr + 2 * j] = a * cs[2 * j] - b * cs[2 * j + 1];
        row[Kr + 2 * j + 1] = b * cs[2 * j] + a * cs[2 * j + 1];
    }
    __syncthreads();
    constexpr int words = Q8 ? kv8::Words : kv8::Fp16Words;
    uint16_t* cache = sparse_index >= 0
                          ? sparse + (size_t(sparse_index) * sparse_cap + p) * words
                          : swa + (size_t(swa_index) * kSwaRing + p % kSwaRing) * words;
    if constexpr (Q8) kv8::store(cache, row, i0);
    else for (int i = i0; i < Kr + R; i += 256) cache[i] = f16b(row[i]);
    for (int idx = i0; idx < heads * (R / 2); idx += 256) {
        const int h = idx >> 5, j = idx & 31;
        float* qh = q + size_t(blockIdx.x) * q_stride + size_t(h) * (NoR + R) + NoR + 2 * j;
        const float a = qh[0], b = qh[1];
        qh[0] = a * cs[2 * j] - b * cs[2 * j + 1];
        qh[1] = b * cs[2 * j] + a * cs[2 * j + 1];
    }
}

// =====================================================================================================
//  the sparse indexer's per-token step, the window's rows in order
// =====================================================================================================
// ik_n = norm(ik); slot p % 16 of the partial-group ring takes iv * ik_n and ig * ik_n; the row
// that completes a group of 4 pools the ring's four value slots (softmax over ig + iape), norms
// the pooled row and rotates its tail at the group's base.  One block: token t+1 reads what
// token t wrote.  The ring of 16 holds every live slot of an 8-row window: nothing is rolled back.
__global__ void indexer_post_kernel(const float* __restrict__ ik_raw, const float* __restrict__ ikn, float eps,
                                    const float* __restrict__ iv, const float* __restrict__ ig,
                                    const float* __restrict__ iape, const float* __restrict__ ipn,
                                    float* __restrict__ index_vg, float* __restrict__ pooled, int pos0, int rows,
                                    const float* __restrict__ rope) {
    __shared__ float xn[I], pv[I], red[4];
    const int t = int(threadIdx.x);
    for (int row = 0; row < rows; ++row) {
        const int p = pos0 + row;
        const float* x = ik_raw + size_t(row) * I;
        float ss = x[t] * x[t];
        ss = warp_sum(ss);
        if ((t & 31) == 0) red[t >> 5] = ss;
        __syncthreads();
        const float d = rsqrtf((red[0] + red[1] + red[2] + red[3]) / float(I) + eps);
        xn[t] = x[t] * d * ikn[t];
        __syncthreads();
        float* vrow = index_vg + (p & 15) * (2 * I);
        float* grow = vrow + I;
        float sv = 0.f, sg = 0.f;
#pragma unroll 8
        for (int k = 0; k < I; ++k) {
            sv = fmaf(iv[t * I + k], xn[k], sv);
            sg = fmaf(ig[t * I + k], xn[k], sg);
        }
        vrow[t] = sv;
        grow[t] = sg;
        __syncthreads();
        if ((p & 3) == 3) {
            const int base = (p - 3) & 15;
            float v[Group];
            float hi = -INFINITY;
            for (int c = 0; c < Group; ++c) {
                v[c] = index_vg[((base + c) & 15) * (2 * I) + I + t] + iape[c * I + t];
                hi = fmaxf(hi, v[c]);
            }
            float sum = 0.f, val = 0.f;
            for (int c = 0; c < Group; ++c) {
                const float a = expf(v[c] - hi);
                sum += a;
                val = fmaf(a, index_vg[((base + c) & 15) * (2 * I) + t], val);
            }
            pv[t] = val / sum;
            __syncthreads();
            float ss2 = pv[t] * pv[t];
            ss2 = warp_sum(ss2);
            if ((t & 31) == 0) red[t >> 5] = ss2;
            __syncthreads();
            const float dp = rsqrtf((red[0] + red[1] + red[2] + red[3]) / float(I) + eps);
            float* pr = pooled + size_t(p >> 2) * I;
            pr[t] = pv[t] * dp * ipn[t];
            __syncthreads();
            if (t < R / 2) {
                const float cs = rope[row * R + 2 * t], sn = rope[row * R + 2 * t + 1];
                const float a = pr[I - R + 2 * t], b = pr[I - R + 2 * t + 1];
                pr[I - R + 2 * t] = a * cs - b * sn;
                pr[I - R + 2 * t + 1] = b * cs + a * sn;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint32_t score_key(float s) {
    const uint32_t bits = __float_as_uint(s);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Beyond the indexer's window (pos / Group > max_groups): score every complete group
// sum_h relu(pooled[i] . q_h) w_h, keep the max_groups best by score with ties to the lower group,
// in index order, and append the partial group: hy4.cpp's select_tokens.  A block a row: the
// scores, a 4-pass radix select of the threshold, two ordered compactions, the expansion.
__global__ void __launch_bounds__(1024) sparse_select_kernel(float* __restrict__ q_idx,
                                                                  const float* __restrict__ w_idx,
                                                                  const float* __restrict__ rope,
                                                                  const float* __restrict__ pooled, int pos0,
                                                                  int max_groups, float* __restrict__ scores,
                                                                  int32_t* __restrict__ selected, int* __restrict__ n_sel,
                                                                  int q_stride) {
    __shared__ int hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ int sh_need, sh_count;
    __shared__ int flag[1024];
    __shared__ int selg[1024];
    const int tid = int(threadIdx.x), row = int(blockIdx.x), p = pos0 + row;
    const int g = p >> 2;                       // complete groups
    int32_t* sel_row = selected + size_t(row) * kMaxSelected;
    if (g <= max_groups) {
        for (int i = tid; i <= p; i += 1024)
            if (i < kMaxSelected) sel_row[i] = i;
        if (tid == 0) n_sel[row] = p + 1;
        return;
    }
    float* sc = scores + size_t(row) * kScoresCap;
    if (tid < IH * (R / 2)) {
        const int h = tid >> 5, j = tid & 31;
        float* qh = q_idx + size_t(row) * q_stride + h * I + I - R + 2 * j;
        const float cs = rope[size_t(row) * (R * 2) + 2 * j], sn = rope[size_t(row) * (R * 2) + 2 * j + 1];
        const float a = qh[0], b = qh[1];
        qh[0] = a * cs - b * sn;
        qh[1] = b * cs + a * sn;
    }
    __syncthreads();
    const float* qr = q_idx + size_t(row) * q_stride;
    const float* wr = w_idx + size_t(row) * IH;
    for (int i = tid; i < g; i += 1024) {
        const float* pr = pooled + size_t(i) * I;
        float s = 0.f;
#pragma unroll 4
        for (int h = 0; h < IH; ++h) {
            float d = 0.f;
#pragma unroll 16
            for (int k = 0; k < I; ++k) d = fmaf(pr[k], qr[h * I + k], d);
            s = fmaf(fmaxf(0.f, d), wr[h], s);
        }
        sc[i] = s;
    }
    __syncthreads();
    uint32_t prefix = 0u;
    int need = max_groups;
    if (tid == 0) {
        sh_prefix = 0u;
        sh_need = max_groups;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += 1024) hist[b] = 0;
        __syncthreads();
        for (int i = tid; i < g; i += 1024) {
            const uint32_t k = score_key(sc[i]);
            const uint32_t above = shift == 24 ? 0u : k >> (shift + 8);   // the bytes already fixed
            if (above == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int above = 0, chosen = 0, new_need = need;
            for (int b = 255; b >= 0; --b) {
                if (above + hist[b] >= need) {
                    chosen = b;
                    new_need = need - above;
                    break;
                }
                above += hist[b];
            }
            sh_prefix = (prefix << 8) | uint32_t(chosen);
            sh_need = new_need;
        }
        __syncthreads();
        prefix = sh_prefix;
        need = sh_need;
    }
    if (tid == 0) sh_count = 0;
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        for (int base = 0; base < g; base += 1024) {
            if (pass == 1 && sh_count >= max_groups) break;
            const int i = base + tid;
            const uint32_t k = i < g ? score_key(sc[i]) : 0u;
            const int f = i < g ? (pass == 0 ? k > prefix : k == prefix) : 0;
            flag[tid] = f;
            __syncthreads();
#pragma unroll
            for (int d = 1; d < 1024; d <<= 1) {
                const int v = tid >= d ? flag[tid - d] : 0;
                __syncthreads();
                flag[tid] += v;
                __syncthreads();
            }
            const int total = flag[1023];
            const int count0 = sh_count;
            if (f) {
                const int at = count0 + flag[tid] - 1;
                if (at < max_groups) selg[at] = i;
            }
            __syncthreads();
            if (tid == 0) sh_count = count0 + total;
            __syncthreads();
        }
    }
    // the selected groups ascending by index (the ties came last): a bitonic sort of 1024
    for (int i = max_groups + tid; i < 1024; i += 1024) selg[i] = INT_MAX;
    __syncthreads();
    for (int size = 2; size <= 1024; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            const int partner = tid ^ stride;
            if (partner > tid) {
                const int a = selg[tid], b = selg[partner];
                const bool ascending = (tid & size) == 0;
                if ((ascending && a > b) || (!ascending && a < b)) {
                    selg[partner] = a;
                    selg[tid] = b;
                }
            }
        }
    __syncthreads();
    const int total = max_groups * Group + (p & 3) + 1;
    for (int i = tid; i < total; i += 1024)
        sel_row[i] = i < max_groups * Group ? selg[i >> 2] * Group + (i & 3)
                                            : g * Group + (i - max_groups * Group);
    if (tid == 0) n_sel[row] = total;
}

// =====================================================================================================
//  MLA attention: split-K flash decoding over the fp16 KV rows, the sink in the merge
// =====================================================================================================
// score(k) = (k[0..512) . q_nope + k[512..576) . q_rope) / 16, an online softmax over the split's
// keys (eight waves, a key eight apart each, one 32-lane sum a key), the value part of each key
// accumulated in fp32.  The block's eight partials merge in LDS; the merge kernel folds the splits
// in order with the head's sink: out = sum_k a_k v_k / (exp(sink - m) + sum_k a_k).
__global__ void pack_kv_test_rows(const float* src, uint16_t* dst) {
    kv8::store(dst + size_t(blockIdx.x) * kv8::Words, src + size_t(blockIdx.x) * (Kr + R), int(threadIdx.x));
}

template <bool SWA, bool Q8 = false, bool Dfly = false>
__global__ void __launch_bounds__(256) attn_partial_kernel(const float* __restrict__ q, int q_stride,
                                                                 const float* __restrict__ qa, int qa_stride,
                                                                 const uint16_t* __restrict__ cache,
                                                                 const int32_t* __restrict__ selected,
                                                                 const int* __restrict__ plan, int pos0,
                                                                 float* __restrict__ ws, int heads, int max_splits,
                                                                 const kv8::Row* __restrict__ qa8 = nullptr,
                                                                 const uint16_t* __restrict__ dkv = nullptr, int n_hist = 0) {
    __shared__ float sm[8], sl[8], sacc[8][32][16];
    const int tid = int(threadIdx.x), lane = tid & 31, wave = tid >> 5;
    const int row = int(blockIdx.z), h = int(blockIdx.y), s = int(blockIdx.x);
    const int* rp = plan + row * 4;
    const int n_keys = rp[0], per = rp[1], splits = rp[2];
    const bool gather = rp[3] != 0;
    const int k0 = s * per, k1 = min(k0 + per, n_keys);
    float* out = ws + ((size_t(row) * heads + h) * max_splits + s) * (Kr + 2);
    if (s >= splits || k0 >= k1) {
        // nothing in this split for this row: a neutral partial, so the merge reads a clean slot
        if (tid < Kr / 2) reinterpret_cast<uint2*>(out)[tid] = make_uint2(0u, 0u);
        if (tid == 0) {
            out[Kr] = -INFINITY;
            out[Kr + 1] = 0.f;
        }
        return;
    }
    const float* qrow = q + size_t(row) * q_stride + size_t(h) * (NoR + R) + NoR;
    const float* arow = qa + size_t(row) * qa_stride + size_t(h) * Kr;
    const int32_t* sel_row = Dfly ? selected : selected ? selected + size_t(row) * kMaxSelected : nullptr;
    constexpr int words = Q8 ? kv8::Words : kv8::Fp16Words;
    uint32_t qn[8];
    float qscale = 0.f;
    if constexpr (Q8) {
        const kv8::Row& qr8 = qa8[size_t(row) * heads + h];
        const uint4 qv = reinterpret_cast<const uint4*>(qr8.codes)[lane];
        qn[0] = qv.x; qn[1] = qv.y; qn[2] = qv.z; qn[3] = qv.w;
        qscale = h2f(qr8.scales[lane >> 1]);
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) qn[j] = pack2(arow[16 * lane + 2 * j], arow[16 * lane + 2 * j + 1]);
    }
    const uint32_t qr = pack2(qrow[2 * lane], qrow[2 * lane + 1]);
    const int first = pos0 + row - n_keys + 1;    // the position of key 0
    int slot = 0;
    if constexpr (SWA) slot = (first + k0 + wave) % kSwaRing;
    float m = -INFINITY, l = 0.f, acc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.f;
    for (int i = k0 + wave; i < k1; i += 8) {
        uint16_t const* krow;
        if constexpr (Dfly) {
            krow = i < n_hist ? cache + size_t(gather ? sel_row[i] : i) * words
                              : dkv + size_t(i - n_hist) * words;
        } else if constexpr (SWA)
            krow = cache + size_t(slot) * words;
        else
            krow = cache + size_t(gather ? sel_row[i] : i) * words;
        uint32_t kv[8];
        float sc, kscale = 0.f;
        const uint16_t* rope = krow + Kr;
        if constexpr (Q8) {
            const auto& row8 = *reinterpret_cast<const kv8::Row*>(krow);
            const uint4 codes = reinterpret_cast<const uint4*>(row8.codes)[lane];
            kv[0] = codes.x; kv[1] = codes.y; kv[2] = codes.z; kv[3] = codes.w;
            kscale = h2f(row8.scales[lane >> 1]);
            int dot = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#if (defined(__GFX11__) && __has_builtin(__builtin_amdgcn_sudot4)) || __has_builtin(__builtin_amdgcn_sdot4)
                dot += sdot4(qn[j], kv[j]);
#else
                // The scalar sdot4 fallback used by the projection kernels expects offset-binary codes.
#pragma unroll
                for (int b = 0; b < 32; b += 8)
                    dot += int(int8_t(qn[j] >> b)) * int(int8_t(kv[j] >> b));
#endif
            }
            sc = float(dot) * (qscale * kscale);
            rope = row8.rope;
        } else {
            const uint4 lo = *reinterpret_cast<const uint4*>(krow + 16 * lane);
            const uint4 hi = *reinterpret_cast<const uint4*>(krow + 16 * lane + 8);
            kv[0] = lo.x; kv[1] = lo.y; kv[2] = lo.z; kv[3] = lo.w;
            kv[4] = hi.x; kv[5] = hi.y; kv[6] = hi.z; kv[7] = hi.w;
            sc = dot2(qn[0], kv[0], dot2(qn[1], kv[1], dot2(qn[2], kv[2], dot2(qn[3], kv[3], 0.f))));
            sc = dot2(qn[4], kv[4], dot2(qn[5], kv[5], dot2(qn[6], kv[6], dot2(qn[7], kv[7], sc))));
        }
        const uint32_t kr = *reinterpret_cast<const uint32_t*>(rope + 2 * lane);
        sc = dot2(qr, kr, sc);
        sc = warp_sum(sc) * (1.f / 16.f);
        const float m_new = fmaxf(m, sc);
        const float alpha = m == -INFINITY ? 0.f : fast_exp(m - m_new);
        const float a = fast_exp(sc - m_new);
        l = l * alpha + a;
        m = m_new;
        if constexpr (Q8) {
            const float weight = a * kscale;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                acc[j] = fmaf(acc[j], alpha, weight * float(int8_t(kv[j / 4] >> (8 * (j % 4)))));
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[2 * j] = fmaf(acc[2 * j], alpha, a * h2f(uint16_t(kv[j])));
                acc[2 * j + 1] = fmaf(acc[2 * j + 1], alpha, a * h2f(uint16_t(kv[j] >> 16)));
            }
        }
        if constexpr (SWA) {
            slot += 8;
            if (slot >= kSwaRing) slot -= kSwaRing;
        }
    }
    if (lane == 0) {
        sm[wave] = m;
        sl[wave] = l;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) sacc[wave][lane][j] = acc[j];
    __syncthreads();
    if (wave != 0) return;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) M = fmaxf(M, sm[w]);
    float fw[8], L = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        fw[w] = sm[w] == -INFINITY ? 0.f : fast_exp(sm[w] - M);
        L = fmaf(sl[w], fw[w], L);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v = fmaf(sacc[w][lane][j], fw[w], v);
        out[16 * lane + j] = v;
    }
    if (lane == 0) {
        out[Kr] = M;
        out[Kr + 1] = L;
    }
}

template<bool Q8 = false>
__global__ void __launch_bounds__(256) attn_merge_kernel(const float* __restrict__ ws, const int* __restrict__ plan,
                                                               int heads, int max_splits,
                                                               const float* __restrict__ sinks,
                                                               float* __restrict__ accum, int acc_stride) {
    const int d = int(threadIdx.x), h = int(blockIdx.x), row = int(blockIdx.y);
    const int splits = plan[row * 4 + 2];
    const float* base = ws + (size_t(row) * heads + h) * max_splits * (Kr + 2);
    float M = sinks[h];
    for (int s = 0; s < splits; ++s) M = fmaxf(M, base[s * (Kr + 2) + Kr]);
    float fw[kMaxSplits], L = expf(sinks[h] - M);
    for (int s = 0; s < splits; ++s) {
        fw[s] = fast_exp(base[s * (Kr + 2) + Kr] - M);
        L = fmaf(base[s * (Kr + 2) + Kr + 1], fw[s], L);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int dd = d + 256 * e;
        float v = 0.f;
        for (int s = 0; s < splits; ++s) v = fmaf(base[s * (Kr + 2) + dd], fw[s], v);
        if constexpr (Q8) v = kv8::rotate<true>(v, d % kv8::Block);
        accum[size_t(row) * acc_stride + size_t(h) * Kr + dd] = v / L;
    }
}

// =====================================================================================================
//  norms, hyper-connections, the Engram gate, the SwiGLU, the expert combine
// =====================================================================================================
// Replicate each token's embedding across the HC=4 hyper-connection residual streams at step start.
__global__ void embed_init_kernel(const Input* __restrict__ in, float* __restrict__ x) {
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x), row = int(blockIdx.y);
    if (j >= H) return;
    const float v = in->tok_rows[row][j];
    float* xt = x + size_t(row) * HC * H;
#pragma unroll
    for (int k = 0; k < HC; ++k) xt[size_t(k) * H + j] = v;
}

// v[k] = fn[k] . x over the 4 streams (12288), d = inv_rms(x), pre[k] = sigmoid(v[k] d scale0 +
// base[k]) + hc_eps (post likewise from v[4+k], when HAS_POST is true), cur = sum_k pre[k] x[k] normed by `an`.
// HeadIn's mix_fn holds only HC=4 rows, so HAS_POST=false must never read rows 4..7.
template <bool HAS_POST>
__global__ void __launch_bounds__(256) ihc_reduce_norm_kernel(const float* __restrict__ x,
                                                                   const float* __restrict__ fn,
                                                                   const float* __restrict__ base,
                                                                   const float* __restrict__ scale, float eps,
                                                                   float hc_eps, float mag,
                                                                   const float* __restrict__ an,
                                                                   float* __restrict__ cur, float* __restrict__ post) {
    constexpr int K = HAS_POST ? (2 * HC) : HC;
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
    block_sum<K + 1>(v, &red[0][0]);
    if (tid == 0) {
        const float d = rsqrtf(v[K] / float(HC * H) + eps);
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            sh[k] = sigmoid(v[k] * d * scale[0] + base[k]) + hc_eps;
            if constexpr (HAS_POST)
                post[size_t(row) * HC + k] = mag * sigmoid(v[HC + k] * d * scale[1] + base[HC + k]) + hc_eps;
        }
    }
    __syncthreads();
    float craw[12], ss = 0.f;
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        float c = 0.f;
#pragma unroll
        for (int k = 0; k < HC; ++k) c = fmaf(sh[k], xrow[size_t(k) * H + j], c);
        craw[i] = c;
        ss = fmaf(c, c, ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[0][tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[0][w];
        sh[0] = rsqrtf(s / float(H) + eps);
    }
    __syncthreads();
    const float d2 = sh[0];
    float* out = cur + size_t(row) * H;
    for (int i = 0; i < 12; ++i) out[tid + 256 * i] = craw[i] * d2 * an[tid + 256 * i];
}

// In place: x *= inv_rms(x) * w (a Qr-long row).
__global__ void norm_kernel(float* __restrict__ x, const float* __restrict__ w, int n, float eps) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x);
    float* row = x + size_t(blockIdx.x) * n;
    float vals[4], ss = 0.f;
    for (int i = 0; i < 4; ++i) {
        vals[i] = row[tid + 256 * i];
        ss = fmaf(vals[i], vals[i], ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(n) + eps);
    for (int i = 0; i < 4; ++i) row[tid + 256 * i] = vals[i] * d * w[tid + 256 * i];
}

// an = norm(att, an_post); x[k] += post[k] * an
__global__ void __launch_bounds__(256) norm_ihc_add_kernel(float* __restrict__ att,
                                                                const float* __restrict__ an_post, float eps,
                                                                float* __restrict__ x, const float* __restrict__ post) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    float* a = att + size_t(row) * H;
    float an[12], ss = 0.f;
    for (int i = 0; i < 12; ++i) {
        an[i] = a[tid + 256 * i];
        ss = fmaf(an[i], an[i], ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
    for (int i = 0; i < 12; ++i) an[i] *= d * an_post[tid + 256 * i];
    float* xt = x + size_t(row) * HC * H;
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        const float pk = post[size_t(row) * HC + k];
        for (int i = 0; i < 12; ++i)
            xt[size_t(k) * H + tid + 256 * i] = fmaf(pk, an[i], xt[size_t(k) * H + tid + 256 * i]);
    }
}

// yn = norm(y [+ sh], fn_post); x[k] += post[k] * yn
__global__ void __launch_bounds__(256) post_ffn_kernel(const float* __restrict__ y, const float* __restrict__ sh,
                                                             const float* __restrict__ fn_post, float eps,
                                                             float* __restrict__ x, const float* __restrict__ post) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    const float* yr = y + size_t(row) * H;
    const float* shr = sh ? sh + size_t(row) * H : nullptr;
    float yn[12], ss = 0.f;
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        const float v = shr ? yr[j] + shr[j] : yr[j];
        yn[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
    for (int i = 0; i < 12; ++i) yn[i] *= d * fn_post[tid + 256 * i];
    float* xt = x + size_t(row) * HC * H;
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        const float pk = post[size_t(row) * HC + k];
        for (int i = 0; i < 12; ++i)
            xt[size_t(k) * H + tid + 256 * i] = fmaf(pk, yn[i], xt[size_t(k) * H + tid + 256 * i]);
    }
}

// The Engram residual of one row (hy4.cpp's engram(), the tail): value = norm(kv[4], epg); for
// each stream k, score = (key_k . stream_k . eg[k]) * inv_rms(key_k) * inv_rms(stream_k) / sqrt(H),
// gate = sigmoid(copysign(sqrt(max(1e-6, |score|)), score)), stream_k += value * (gate + ehs[k]).
__global__ void __launch_bounds__(256) engram_gate_add_kernel(const float* __restrict__ kv,
                                                                   const float* __restrict__ epg,
                                                                   const float* __restrict__ eg,
                                                                   const float* __restrict__ ehs,
                                                                   const uint8_t* __restrict__ active,
                                                                   float* __restrict__ x) {
    constexpr float e_eps = FLT_EPSILON;
    __shared__ float red[8][3];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    if (!active[row]) return;
    const float* kvt = kv + size_t(row) * (HC + 1) * H;
    float* xt = x + size_t(row) * HC * H;
    float v[3] = {0.f, 0.f, 0.f};
    for (int i = 0; i < 12; ++i) {
        const float v0 = kvt[HC * H + tid + 256 * i];
        v[0] = fmaf(v0, v0, v[0]);
    }
    block_sum<3>(v, &red[0][0]);
    const float dv = rsqrtf(v[0] / float(H) + e_eps);
    float val[12];
    for (int i = 0; i < 12; ++i) val[i] = kvt[HC * H + tid + 256 * i] * dv * epg[tid + 256 * i];
    for (int k = 0; k < HC; ++k) {
        const float* key = kvt + size_t(k) * H;
        float* stream = xt + size_t(k) * H;
        v[0] = v[1] = v[2] = 0.f;
        for (int i = 0; i < 12; ++i) {
            const int j = tid + 256 * i;
            const float kj = key[j], sj = stream[j];
            v[0] = fmaf(kj, kj, v[0]);
            v[1] = fmaf(sj, sj, v[1]);
            v[2] = fmaf(kj * sj, eg[size_t(k) * H + j], v[2]);
        }
        block_sum<3>(v, &red[0][0]);
        const float d = rsqrtf(v[0] / float(H) + e_eps) * rsqrtf(v[1] / float(H) + e_eps) / sqrtf(float(H));
        const float score = v[2] * d;
        const float gate = sigmoid(copysign(sqrtf(fmaxf(1.e-6f, fabsf(score))), score));
        for (int i = 0; i < 12; ++i)
            stream[tid + 256 * i] = fmaf(val[i], gate + ehs[size_t(k) * H + tid + 256 * i], stream[tid + 256 * i]);
    }
}

// a = g * sigmoid(g) * u, the unclamped SwiGLU (the shared expert's and the dense MLP's)
__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ a,
                              int n) {
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x), row = int(blockIdx.y);
    if (j >= n) return;
    const float gv = g[size_t(row) * n + j];
    a[size_t(row) * n + j] = gv * sigmoid(gv) * u[size_t(row) * n + j];
}

// y[t] = sum_i w[t][i] parts[t*Top + i], the router weights in rank order
__global__ void combine_kernel(const float* __restrict__ parts, const float* __restrict__ w, float* __restrict__ y) {
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x), row = int(blockIdx.y);
    if (j >= F) return;
    float s = 0.f;
    for (int i = 0; i < Top; ++i) s = fmaf(w[size_t(row) * Top + i], parts[(size_t(row) * Top + i) * F + j], s);
    y[size_t(row) * F + j] = s;
}

// parts[slots[r]] = rows[r]: the peer's and the CPU tier's rows into the combine's buffer
__global__ void scatter_kernel(const float* __restrict__ rows, const int32_t* __restrict__ slots,
                               float* __restrict__ parts) {
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x), r = int(blockIdx.y);
    if (j < F) parts[size_t(slots[r]) * F + j] = rows[size_t(r) * F + j];
}

// Unpacks scaled FP16 rows from GPU 0 coherent VRAM directly into `parts` at full GDDR6 bandwidth
// after a single-wave `moe_wait_kernel` has confirmed Peer's BAR1 packet landed.
__global__ __launch_bounds__(256) void p2p_unpack_scatter_kernel(
        const uint8_t* __restrict__ pkt, float* __restrict__ parts) {
    const int tid = int(threadIdx.x);
    const int r = int(blockIdx.x);
    constexpr int MaxR = MaxT * Top;
    const auto* scales = reinterpret_cast<const float*>(pkt);
    const auto* dst_slots = reinterpret_cast<const int32_t*>(pkt + MaxR * sizeof(float));
    const auto* rows16 = reinterpret_cast<const uint16_t*>(pkt + MaxR * (sizeof(float) + sizeof(int32_t)));
    const float sc = scales[r];
    const int dst_r = dst_slots[r];
    if (dst_r < 0 || dst_r >= MaxR) return;
    float* dst = parts + size_t(dst_r) * F;
    if (tid < F / 8) {
        const uint4 u = reinterpret_cast<const uint4*>(rows16 + size_t(r) * F)[tid];
        const auto* h = reinterpret_cast<const uint16_t*>(&u);
        float4 a, b;
        a.x = __half2float(__ushort_as_half(h[0])) * sc;
        a.y = __half2float(__ushort_as_half(h[1])) * sc;
        a.z = __half2float(__ushort_as_half(h[2])) * sc;
        a.w = __half2float(__ushort_as_half(h[3])) * sc;
        b.x = __half2float(__ushort_as_half(h[4])) * sc;
        b.y = __half2float(__ushort_as_half(h[5])) * sc;
        b.z = __half2float(__ushort_as_half(h[6])) * sc;
        b.w = __half2float(__ushort_as_half(h[7])) * sc;
        auto* dst4 = reinterpret_cast<float4*>(dst);
        dst4[2 * tid + 0] = a;
        dst4[2 * tid + 1] = b;
    }
}

// The greedy pick of one logits row (the first maximum), and whether every value is finite.
__global__ void __launch_bounds__(1024) argmax_kernel(const float* __restrict__ logits, int n,
                                                           int32_t* __restrict__ out, uint8_t* __restrict__ finite) {
    __shared__ float sb[32];
    __shared__ int si[32];
    __shared__ int sf[32];
    const int lane = int(threadIdx.x) & 31;
    const float* row = logits + size_t(blockIdx.x) * n;
    float best = -INFINITY;
    int bi = n, ok = 1;
    for (int j = int(threadIdx.x); j < n; j += 1024) {
        const float v = row[j];
        if (isfinite(v)) {
            if (v > best || (v == best && j < bi)) {
                best = v;
                bi = j;
            }
        } else
            ok = 0;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float rb = __shfl_xor(best, o, 32);
        const int eb = __shfl_xor(bi, o, 32), ob = __shfl_xor(ok, o, 32);
        ok &= ob;
        if (rb > best || (rb == best && eb < bi)) {
            best = rb;
            bi = eb;
        }
    }
    if (lane == 0) {
        sb[threadIdx.x >> 5] = best;
        si[threadIdx.x >> 5] = bi;
        sf[threadIdx.x >> 5] = ok;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        best = sb[0];
        bi = si[0];
        int all = 1;
        for (int w = 0; w < 32; ++w) {
            all &= sf[w];
            if (sb[w] > best || (sb[w] == best && si[w] < bi)) {
                best = sb[w];
                bi = si[w];
            }
        }
        out[blockIdx.x] = bi;
        finite[blockIdx.x] = uint8_t(all);
    }
}

// =====================================================================================================
//  GPU-resident DFly2 drafter kernels (cross+causal MLA over target sparse KV + causal block KV)
// =====================================================================================================
constexpr int kDflyLayers = 5;
constexpr int kDflyHeads = 32;
constexpr int kDflyFfn = 9216;
constexpr double kDflyTheta = 1e7;

struct DflyRoundIn {
    float rope[MaxT][2][R / 2][2];   // matches Input::rope stride (R*2 per row) for kv_norm_rope_kernel
    int plan[MaxT][4];               // [n_keys, per, splits, gather]
    int n_hist = 0;
    int anchor_token = 0;
    int mask_token = 0;
    float anchor_embed[H];           // used only when tok_bf16_dev == nullptr
    float mask_embed[H];             // used only when tok_bf16_dev == nullptr
};

__global__ __launch_bounds__(256) void dfly_slot0_prep_kernel(
        const DflyRoundIn* __restrict__ in, const uint16_t* __restrict__ tok_bf16_dev,
        const float* __restrict__ committed_hidden, const float* __restrict__ enorm,
        const float* __restrict__ hnorm, float eps,
        float* __restrict__ dfly_a, float* __restrict__ dfly_b, float* __restrict__ dfly_cat) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    float* a_row = dfly_a + size_t(row) * H;
    float* b_row = dfly_b + size_t(row) * H;
    if (row > 0) {
        const int tok_id = in->mask_token;
        for (int i = 0; i < 12; ++i) {
            const int j = tid + 256 * i;
            a_row[j] = tok_bf16_dev ? bf2f(tok_bf16_dev[size_t(tok_id) * H + j]) : in->mask_embed[j];
            b_row[j] = 0.f;
        }
        return;
    }
    const int tok_id = in->anchor_token;
    float ea[12], eh[12], ssa = 0.f, ssh = 0.f;
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        const float va = tok_bf16_dev ? bf2f(tok_bf16_dev[size_t(tok_id) * H + j]) : in->anchor_embed[j];
        const float vh = committed_hidden[j];
        a_row[j] = va;
        b_row[j] = 0.f;
        ea[i] = va;
        eh[i] = vh;
        ssa = fmaf(va, va, ssa);
        ssh = fmaf(vh, vh, ssh);
    }
    ssa = warp_sum(ssa);
    if ((tid & 31) == 0) red[tid >> 5] = ssa;
    __syncthreads();
    const float da = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
    __syncthreads();
    ssh = warp_sum(ssh);
    if ((tid & 31) == 0) red[tid >> 5] = ssh;
    __syncthreads();
    const float dh = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        dfly_cat[j] = ea[i] * da * enorm[j];
        dfly_cat[H + j] = eh[i] * dh * hnorm[j];
    }
}

__global__ void dfly_fuse_slot0_kernel(float* __restrict__ dfly_a, const float* __restrict__ fused,
                                       const float* __restrict__ mtp_gate) {
    const int j = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (j < H) dfly_a[j] += mtp_gate[j] * fused[j];
}

// Phase A of DFly2 layer: S1 = A + B (raw sum kept for residual), XN = rmsnorm(S1, input_ln).
__global__ __launch_bounds__(256) void dfly_pre_attn_norm_kernel(
        const float* __restrict__ dfly_a, const float* __restrict__ dfly_b,
        float* __restrict__ dfly_s1, float* __restrict__ dfly_xn,
        const float* __restrict__ input_ln, float eps) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    const size_t off = size_t(row) * H;
    float s[12], ss = 0.f;
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        const float v = dfly_a[off + j] + dfly_b[off + j];
        s[i] = v;
        dfly_s1[off + j] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        dfly_xn[off + j] = s[i] * d * input_ln[j];
    }
}

// Cross+Causal MLA partial attention: keys [0 .. n_hist-1] come from target sparse_kv[target_il]
// (at tsel[i] when gather != 0, else i), and keys [n_hist .. n_hist + row] come from dkv[0 .. row].
__global__ __launch_bounds__(256) void dfly_attn_partial_kernel(
        const float* __restrict__ q, int q_stride,
        const float* __restrict__ qa, int qa_stride,
        const uint16_t* __restrict__ tcache,
        const int32_t* __restrict__ tsel,
        const uint16_t* __restrict__ dkv,
        const int* __restrict__ plan, int n_hist,
        float* __restrict__ ws, int heads, int max_splits) {
    __shared__ float sm[8], sl[8], sacc[8][32][16];
    const int tid = int(threadIdx.x), lane = tid & 31, wave = tid >> 5;
    const int row = int(blockIdx.z), h = int(blockIdx.y), s = int(blockIdx.x);
    const int* rp = plan + row * 4;
    const int n_keys = rp[0], per = rp[1], splits = rp[2];
    const bool gather = rp[3] != 0;
    const int k0 = s * per, k1 = min(k0 + per, n_keys);
    float* out = ws + ((size_t(row) * heads + h) * max_splits + s) * (Kr + 2);
    if (s >= splits || k0 >= k1) {
        if (tid < Kr / 2) reinterpret_cast<uint2*>(out)[tid] = make_uint2(0u, 0u);
        if (tid == 0) {
            out[Kr] = -INFINITY;
            out[Kr + 1] = 0.f;
        }
        return;
    }
    const float* qrow = q + size_t(row) * q_stride + size_t(h) * (NoR + R) + NoR;
    const float* arow = qa + size_t(row) * qa_stride + size_t(h) * Kr;
    uint32_t qn[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) qn[j] = pack2(arow[16 * lane + 2 * j], arow[16 * lane + 2 * j + 1]);
    const uint32_t qr = pack2(qrow[2 * lane], qrow[2 * lane + 1]);
    float m = -INFINITY, l = 0.f, acc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.f;
    for (int i = k0 + wave; i < k1; i += 8) {
        const uint16_t* krow = (i < n_hist)
                                   ? (tcache + size_t(gather ? tsel[i] : i) * (Kr + R))
                                   : (dkv + size_t(i - n_hist) * (Kr + R));
        const uint4 lo = *reinterpret_cast<const uint4*>(krow + 16 * lane);
        const uint4 hi = *reinterpret_cast<const uint4*>(krow + 16 * lane + 8);
        const uint32_t kv[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const uint32_t kr = *reinterpret_cast<const uint32_t*>(krow + Kr + 2 * lane);
        float sc = dot2(qn[0], kv[0], dot2(qn[1], kv[1], dot2(qn[2], kv[2], dot2(qn[3], kv[3], 0.f))));
        sc = dot2(qn[4], kv[4], dot2(qn[5], kv[5], dot2(qn[6], kv[6], dot2(qn[7], kv[7], sc))));
        sc = dot2(qr, kr, sc);
        sc = warp_sum(sc) * (1.f / 16.f);
        const float m_new = fmaxf(m, sc);
        const float alpha = m == -INFINITY ? 0.f : fast_exp(m - m_new);
        const float a = fast_exp(sc - m_new);
        l = l * alpha + a;
        m = m_new;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[2 * j] = fmaf(acc[2 * j], alpha, a * h2f(uint16_t(kv[j])));
            acc[2 * j + 1] = fmaf(acc[2 * j + 1], alpha, a * h2f(uint16_t(kv[j] >> 16)));
        }
    }
    if (lane == 0) {
        sm[wave] = m;
        sl[wave] = l;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) sacc[wave][lane][j] = acc[j];
    __syncthreads();
    if (wave != 0) return;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) M = fmaxf(M, sm[w]);
    float fw[8], L = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        fw[w] = sm[w] == -INFINITY ? 0.f : fast_exp(sm[w] - M);
        L = fmaf(sl[w], fw[w], L);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v = fmaf(sacc[w][lane][j], fw[w], v);
        out[16 * lane + j] = v;
    }
    if (lane == 0) {
        out[Kr] = M;
        out[Kr + 1] = L;
    }
}

// Phase C of DFly2 layer: O = rmsnorm(o_raw, post_proj_norm); B = S1 + O (RAW S1, NEVER XN!);
// mlp_in = rmsnorm(B, post_ln).
__global__ __launch_bounds__(256) void dfly_post_attn_kernel(
        const float* __restrict__ o_raw, const float* __restrict__ post_proj_norm,
        const float* __restrict__ dfly_s1, float* __restrict__ dfly_b,
        float* __restrict__ mlp_in, const float* __restrict__ post_ln, float eps) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    const size_t off = size_t(row) * H;
    float o[12], sso = 0.f;
    for (int i = 0; i < 12; ++i) {
        const float v = o_raw[off + tid + 256 * i];
        o[i] = v;
        sso = fmaf(v, v, sso);
    }
    sso = warp_sum(sso);
    if ((tid & 31) == 0) red[tid >> 5] = sso;
    __syncthreads();
    const float d_o = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
    __syncthreads();
    float b[12], ssb = 0.f;
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        // CRITICAL DFly2 residual rule: raw pre-norm sum S1 + normed O
        const float vb = dfly_s1[off + j] + o[i] * d_o * post_proj_norm[j];
        b[i] = vb;
        dfly_b[off + j] = vb;
        ssb = fmaf(vb, vb, ssb);
    }
    ssb = warp_sum(ssb);
    if ((tid & 31) == 0) red[tid >> 5] = ssb;
    __syncthreads();
    const float d_b = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        mlp_in[off + j] = b[i] * d_b * post_ln[j];
    }
}

__global__ __launch_bounds__(256) void dfly_final_norm_kernel(
        float* __restrict__ dfly_a, const float* __restrict__ dfly_b,
        const float* __restrict__ final_norm, float eps) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x), row = int(blockIdx.x);
    const size_t off = size_t(row) * H;
    float h[12], ss = 0.f;
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        const float v = dfly_a[off + j] + dfly_b[off + j];
        h[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float d = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        dfly_a[off + j] = h[i] * d * final_norm[j];
    }
}

// Builds S_hc = [rmsnorm(H_out[step + 1], hc_hidden_norm) | rmsnorm(embed(prev_id), hc_embed_norm)]
// directly on GPU (reading prev_id from prev_ptr in VRAM and BF16 embedding from mapped host memory).
__global__ __launch_bounds__(256) void dfly_hc_prep_kernel(
        const float* __restrict__ h_row, const uint16_t* __restrict__ tok_bf16_dev,
        const int32_t* __restrict__ prev_ptr, int anchor_token, const float* __restrict__ fallback_embed,
        const float* __restrict__ hc_hidden_norm, const float* __restrict__ hc_embed_norm,
        float eps, float* __restrict__ dfly_cat) {
    __shared__ float red[8];
    const int tid = int(threadIdx.x);
    const int prev_id = prev_ptr ? *prev_ptr : anchor_token;
    float hv[12], ev[12], ssh = 0.f, sse = 0.f;
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        const float vh = h_row[j];
        const float ve = tok_bf16_dev ? bf2f(tok_bf16_dev[size_t(prev_id) * H + j]) : fallback_embed[j];
        hv[i] = vh;
        ev[i] = ve;
        ssh = fmaf(vh, vh, ssh);
        sse = fmaf(ve, ve, sse);
    }
    ssh = warp_sum(ssh);
    if ((tid & 31) == 0) red[tid >> 5] = ssh;
    __syncthreads();
    const float dh = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
    __syncthreads();
    sse = warp_sum(sse);
    if ((tid & 31) == 0) red[tid >> 5] = sse;
    __syncthreads();
    const float de = rsqrtf((red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7]) / float(H) + eps);
    for (int i = 0; i < 12; ++i) {
        const int j = tid + 256 * i;
        dfly_cat[j] = hv[i] * dh * hc_hidden_norm[j];
        dfly_cat[H + j] = ev[i] * de * hc_embed_norm[j];
    }
}

// The attention plan of a row: at least 128 blocks over the heads, at most 256 keys a split.
void attention_plan(int n_keys, int min_splits, int& splits, int& per) {
    int s = std::clamp(n_keys / 128, min_splits, kMaxSplits);
    s = std::max(s, 1);
    per = (n_keys + s - 1) / s;
    splits = (n_keys + per - 1) / per;
}

template <int KB, int MAX_ROWS, bool PRE, bool Frac = false>
void launch_dense(const Lin& L, const float* x, int xs, float* z, int rows, hipStream_t st) {
    const dim3 grid(unsigned((L.nj + 7) / 8), unsigned(L.parts), 1);
    dense_gemv_kernel<KB, MAX_ROWS, PRE, Frac><<<grid, 256, 0, st>>>(x, xs, L, nullptr, 0, L, z, nullptr, rows);
    check(hipGetLastError(), "launch the dense product");
}
template <bool PRE>
void dispatch_dense(const Lin& L, const float* x, int xs, float* z, int rows, hipStream_t st) {
    const auto go = [&](auto kb, auto mr) {
        constexpr int k = decltype(kb)::value;
        launch_dense<k / 2, decltype(mr)::value, PRE, (k % 2 != 0)>(L, x, xs, z, rows, st);
    };
    const auto by_rows = [&](auto kb) {
        if (rows == 1)
            go(kb, std::integral_constant<int, 1>{});
        else if (rows == 2)
            go(kb, std::integral_constant<int, 2>{});
        else if (rows <= 4)
            go(kb, std::integral_constant<int, 4>{});
        else
            go(kb, std::integral_constant<int, 8>{});
    };
    if (L.bits == 3 && L.frac)
        by_rows(std::integral_constant<int, 7>{});
    else if (L.bits == 3)
        by_rows(std::integral_constant<int, 6>{});
    else if (L.bits == 5 && !L.frac)
        by_rows(std::integral_constant<int, 10>{});
    else
        throw std::runtime_error("Hy4 GPU: dense trellis needs K3, K3.5, or K5");
}

} // namespace

// =====================================================================================================
//  Engine
// =====================================================================================================
struct Engine::Impl {
    Params P;
    int dev = 0;
    bool mapped_router = true;
#if defined(_WIN32)
    // The mapped-doorbell wait stalled the first real Hy4 prompt on Windows HIP.
    // Keep the host-synchronized path by default; HY4_DOORBELL=1 is an explicit test override.
    bool doorbell_enabled = false;
#else
    bool doorbell_enabled = true;
#endif
    bool doorbell_active = false;
    hipStream_t main = nullptr, sh = nullptr, moe_st = nullptr;
    hipEvent_t step_ev = nullptr, dfly_ev = nullptr;
    std::array<hipEvent_t, kEventRing> attn_ev{}, gate_ev{}, ffn_ev{}, sh_ev{};
    std::array<hipEvent_t, kRouterRing> router_ev{};
    uint32_t attn_cursor = 0, ffn_cursor = 0;
    StepProfile prof{};
    std::vector<LayerIn> layers;
    std::vector<int> moe_layer_ids;
    HeadIn head;
    int nlayers = 0;
    std::vector<void*> blocks;             // uploaded weights
    size_t allocated = 0;                  // bytes of those
    size_t record = 0;                     // an expert record's bytes (0: no scratch)
    RecordLayout rec{};
    // ---- device scratch: one arena, plus the blocks that grow ----
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;
    size_t z_floats_cap = 0, z_sh_floats_cap = 0;
    float *x, *cur, *att, *moe_out, *sh_out, *y_ffn, *post, *post_ffn, *qr, *q, *gate, *v, *qa, *accum, *kv, *xh, *z,
        *z_sh, *a_sh, *b_sh, *a0, *b0, *xr, *logits, *parts, *w_rt, *ext_rows_d, *ws, *ekv_out, *ik_raw, *q_idx, *w_idx,
        *rt_logits, *index_vg, *scores;
    float* pooled = nullptr;
    int32_t *ids, *ext_slots_d, *selected, *argmax_d;
    int *n_sel;
    uint32_t* db_blk_cnt_d = nullptr;
    uint8_t *finite_d, *scratch_d = nullptr;
    uint16_t* swa = nullptr;
    int swa_layers = 0;
    uint16_t* sparse = nullptr;            // [12][cap][576], grown as the context grows
    size_t sparse_cap = 0;
    Input* in_d = nullptr;
    // ---- pinned host ----
    Input* in_h = nullptr;
    DoorbellCtrl *ctrl_h = nullptr, *ctrl_dev = nullptr;
    uint8_t *ring_h = nullptr, *ring_dev = nullptr;         // NL slots: ids [MaxT][Top], xr [MaxT][F]
    uint8_t *ext_ring_h = nullptr, *ext_ring_dev = nullptr; // NL slots: ext_rows [MaxT*Top][F], ext_slots [MaxT*Top]
    float *hidden_h = nullptr, *logits_h = nullptr, *parts_h = nullptr;
    int *argmax_h = nullptr, *nsel_h = nullptr;
    int32_t* sel_h = nullptr;
    uint16_t* kvrows_h = nullptr;
    uint8_t* scratch_h = nullptr;
    uint8_t* finite_h = nullptr;
    std::vector<hy4x::DeviceExpert> scratch_e, staged_e;
    int scratch_cursor = 0;
    Results res;
    int cur_n = 0;
    size_t ring_slot_bytes = 0, ext_slot_bytes = 0;
    uint32_t router_cursor = 0, ext_cursor = 0;

    // ---- Mapped-doorbell MoE worker & PCIe P2P ----
    static constexpr size_t kP2pPktBytes =
        MaxT * Top * (sizeof(float) + sizeof(int32_t)) + size_t(MaxT * Top) * F * sizeof(uint16_t);
    std::thread moe_worker;
    std::mutex worker_mu;
    std::condition_variable worker_cv;
    bool worker_stop = false;
    uint32_t step_gen = 0;
    uint32_t cur_step_gen = 0;
    uint32_t worker_req_gen = 0;
    std::atomic<uint32_t> worker_done_gen{0};
    int worker_n = 0;
    MoEHost worker_moe{};
    std::exception_ptr worker_exc = nullptr;
    uint32_t* p2p_peer_done_d = nullptr;
    uint32_t* p2p_main_done_d = nullptr;
    bool p2p_enabled = false;
    int p2p_peer_dev = -1;
    const uint32_t* p2p_peer_abort_d = nullptr;
    uint8_t* p2p_pkt_d = nullptr;          // [NL][kP2pPktBytes] on GPU 0
    float* p2p_peer_xr_d = nullptr;        // [NL][MaxT * F] on GPU 1
    uint32_t* p2p_peer_xr_seq_d = nullptr; // [NL] uncached on GPU 1
    std::array<int, NL> p2p_layer_count{};
    void run_moe_worker();

    // ---- GPU-resident DFly2 drafter ----
    bool dfly_ready = false;
    DflyIn dfly{};
    uint8_t* dfly_weight_block = nullptr;
    size_t dfly_weight_bytes = 0;
    uint8_t* dfly_state_d = nullptr;
    size_t dfly_state_bytes = 0;
    float *dfly_a = nullptr, *dfly_b = nullptr, *dfly_s1 = nullptr, *dfly_xn = nullptr, *dfly_cat = nullptr;
    float *committed_hidden_d = nullptr, *dfly_h0_d = nullptr;
    uint16_t* dfly_dkv = nullptr;          // [MaxT][kv_words]
    kv8::Row* qa8 = nullptr;               // [MaxT][64], only with quantized KV
    int32_t* committed_sel_d = nullptr;    // [kDflyLayers][kMaxSelected]
    int32_t* dfly_drafts_d = nullptr;      // [MaxT]
    DflyRoundIn* dfly_in_d = nullptr;
    DflyRoundIn* dfly_in_h = nullptr;
    int committed_source_pos = -1;
    void* tok_reg_base = nullptr;          // non-null when embed_bf16_host was hipHostRegister'd
    uint8_t* tok_pinned_h = nullptr;       // non-null when fallback hipHostMalloc'd
    const uint16_t* tok_bf16_dev = nullptr;
    const char* embed_mode = "none";
    void (*embed_fallback_fn)(void* ctx, int64_t token, float* out) = nullptr;
    void* embed_fallback_ctx = nullptr;

    ~Impl() {
        if (moe_worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(worker_mu);
                worker_stop = true;
            }
            worker_cv.notify_one();
            moe_worker.join();
        }
        if (dev < 0) return;
        if (p2p_peer_dev >= 0 && hipSetDevice(p2p_peer_dev) == hipSuccess) {
            (void)hipDeviceSynchronize();
            if (p2p_peer_xr_d) (void)hipFree(p2p_peer_xr_d);
            if (p2p_peer_xr_seq_d) (void)hipFree(p2p_peer_xr_seq_d);
        }
        (void)hipSetDevice(dev);
        if (main) (void)hipStreamSynchronize(main);
        if (sh) (void)hipStreamSynchronize(sh);
        if (moe_st) (void)hipStreamSynchronize(moe_st);
        if (tok_reg_base) (void)hipHostUnregister(tok_reg_base);
        for (auto* b : blocks) if (b) (void)hipFree(b);
        for (void* p : {static_cast<void*>(arena), static_cast<void*>(swa), static_cast<void*>(sparse),
                        static_cast<void*>(pooled), static_cast<void*>(scratch_d),
                        static_cast<void*>(dfly_weight_block), static_cast<void*>(dfly_state_d),
                        static_cast<void*>(p2p_peer_done_d), static_cast<void*>(p2p_pkt_d)})
            if (p) (void)hipFree(p);
        for (void* p : {static_cast<void*>(in_h), static_cast<void*>(ctrl_h),
                        static_cast<void*>(ring_h), static_cast<void*>(ext_ring_h),
                        static_cast<void*>(hidden_h), static_cast<void*>(logits_h), static_cast<void*>(parts_h),
                        static_cast<void*>(argmax_h), static_cast<void*>(nsel_h),
                        static_cast<void*>(sel_h), static_cast<void*>(kvrows_h), static_cast<void*>(scratch_h),
                        static_cast<void*>(finite_h), static_cast<void*>(dfly_in_h), static_cast<void*>(tok_pinned_h)})
            if (p) (void)hipHostFree(p);
        for (auto* ring : {&attn_ev, &gate_ev, &ffn_ev, &sh_ev, &router_ev})
            for (hipEvent_t e : *ring) if (e) (void)hipEventDestroy(e);
        if (step_ev) (void)hipEventDestroy(step_ev);
        if (dfly_ev) (void)hipEventDestroy(dfly_ev);
        if (main) (void)hipStreamDestroy(main);
        if (sh) (void)hipStreamDestroy(sh);
        if (moe_st) (void)hipStreamDestroy(moe_st);
    }
    void launch_dense(const Lin& L, const float* x, int xs, float* y, int ys, int rows, hipStream_t st, float* z) {
        hy4g::dispatch_dense<true>(L, x, xs, z, rows, st);
        dense_postscale_kernel<<<dim3(unsigned((L.nj * 16 + 127) / 128), unsigned(rows), 1), 128, 0, st>>>(
            z, nullptr, L, L, y, ys, nullptr, 0);
        check(hipGetLastError(), "launch the dense postscale");
    }
    // The input is already transformed (had_in_kernel): the vocabulary head.
    void launch_dense_pre(const Lin& L, const float* xh_in, int xs, float* y, int ys, int rows, hipStream_t st,
                          float* z) {
        hy4g::dispatch_dense<false>(L, xh_in, xs, z, rows, st);
        dense_postscale_kernel<<<dim3(unsigned((L.nj * 16 + 127) / 128), unsigned(rows), 1), 128, 0, st>>>(
            z, nullptr, L, L, y, ys, nullptr, 0);
        check(hipGetLastError(), "launch the dense postscale");
    }
    // Two linears sharing the same input, bitrate and K partitioning (gate|up or q_a|kv_a):
    // one launch for the products, one for the postscale.
    void launch_dense_pair(const Lin& A, const Lin& B, const float* x, int xs, float* za, float* zb, float* ya, int ysa,
                           float* yb, int ysb, int rows, hipStream_t st) {
        if (A.bits != B.bits || A.frac != B.frac || A.ki != B.ki || A.parts != B.parts || A.tiles_per_part != B.tiles_per_part)
            throw std::runtime_error("Hy4 GPU: paired linears have incompatible K partitioning");
        const int max_nj = std::max(A.nj, B.nj);
        const dim3 grid(unsigned((max_nj + 7) / 8), unsigned(A.parts), 2);
        const auto go = [&](auto kb, auto mr) {
            constexpr int k = decltype(kb)::value;
            dense_gemv_kernel<k / 2, decltype(mr)::value, true, (k % 2 != 0)>
                <<<grid, 256, 0, st>>>(x, xs, A, x, xs, B, za, zb, rows);
        };
        const auto by_rows = [&](auto rate) {
            if (rows == 1) go(rate, std::integral_constant<int, 1>{});
            else if (rows == 2) go(rate, std::integral_constant<int, 2>{});
            else if (rows <= 4) go(rate, std::integral_constant<int, 4>{});
            else go(rate, std::integral_constant<int, 8>{});
        };
        if (A.bits == 3 && A.frac)
            by_rows(std::integral_constant<int, 7>{});
        else if (A.bits == 3)
            by_rows(std::integral_constant<int, 6>{});
        else if (A.bits == 5 && !A.frac)
            by_rows(std::integral_constant<int, 10>{});
        else
            throw std::runtime_error("Hy4 GPU: paired dense trellises need K3, K3.5, or K5");
        check(hipGetLastError(), "launch the paired products");
        dense_postscale_kernel<<<dim3(unsigned((max_nj * 16 + 127) / 128), unsigned(rows), 2), 128, 0, st>>>(
            za, zb, A, B, ya, ysa, yb, ysb);
        check(hipGetLastError(), "launch the paired postscale");
    }
    void f16(const uint16_t* w, bool bf16, int rows, int cols, const float* x, int xs, float scale, float* y, int ys,
             int T, hipStream_t st) {
        const dim3 grid(unsigned((rows + 3) / 4), 1, 1);
        auto launch = [&](auto bf, auto mr) {
            f16_gemv_kernel<decltype(bf)::value, decltype(mr)::value><<<grid, 128, 0, st>>>(
                w, rows, cols, x, xs, scale, y, ys, T);
        };
        auto by_rows = [&](auto bf) {
            if (T <= 1) launch(bf, std::integral_constant<int, 1>{});
            else if (T <= 2) launch(bf, std::integral_constant<int, 2>{});
            else if (T <= 4) launch(bf, std::integral_constant<int, 4>{});
            else launch(bf, std::integral_constant<int, 8>{});
        };
        if (bf16) by_rows(std::true_type{});
        else by_rows(std::false_type{});
        check(hipGetLastError(), "launch the FP16 product");
    }
    template <int COLS, bool GATE, bool BIAS>
    void q8(const Q8& m, int groups, const float* x, int xgs, const float* gate, int gs, const float* bias, float* y,
            int ys, int T, hipStream_t st) {
        if (m.cols != COLS) throw std::runtime_error("Hy4 GPU: a Q8_0 matrix of the wrong width");
        const dim3 grid(unsigned((m.rows + 15) / 16), unsigned(T * groups), 1);
        q8_gemv_kernel<COLS, GATE, BIAS><<<grid, 256, 0, st>>>(m.base, groups, m.rows, x, xgs, gate, gs, bias, y, ys, T);
        check(hipGetLastError(), "launch the Q8_0 product");
    }
    void grow_sparse(size_t rows);
    void layer(int il, int n, int pos0, const MoEHost& moe, uint32_t doorbell_gen = 0);
    void run_head(const Request& req);
};

void Engine::Impl::run_moe_worker() {
    (void)hipSetDevice(dev);
    uint32_t seen_gen = 0;
    for (;;) {
        uint32_t gen = 0;
        int n = 0;
        MoEHost moe{};
        {
            std::unique_lock<std::mutex> lk(worker_mu);
            worker_cv.wait(lk, [&] { return worker_stop || worker_req_gen != seen_gen; });
            if (worker_stop) return;
            gen = worker_req_gen;
            n = worker_n;
            moe = worker_moe;
        }
        seen_gen = gen;
        double r_wait = 0.0, m_host = 0.0;
        try {
            for (const int il : moe_layer_ids) {
                const auto tw0 = std::chrono::steady_clock::now();
                while (__atomic_load_n(&ctrl_h->seq[il], __ATOMIC_ACQUIRE) != gen) {
                    if (__atomic_load_n(&ctrl_h->abort_flag, __ATOMIC_RELAXED) != 0u) break;
                    _mm_pause();
                }
                if (__atomic_load_n(&ctrl_h->abort_flag, __ATOMIC_RELAXED) != 0u) break;
                const auto tw1 = std::chrono::steady_clock::now();
                r_wait += std::chrono::duration<double, std::milli>(tw1 - tw0).count();

                uint8_t* slot = ring_h + size_t(il) * ring_slot_bytes;
                const int32_t* ids_h = reinterpret_cast<const int32_t*>(slot);
                const float* xr_h = reinterpret_cast<const float*>(slot + MaxT * Top * sizeof(int32_t));
                if (moe.dispatch) moe.dispatch(moe.ctx, il, n, ids_h, xr_h);
                check(hipSetDevice(dev), "select device on worker");

                uint8_t* eslot_h = ext_ring_h + size_t(il) * ext_slot_bytes;
                uint8_t* eslot_d = ext_ring_dev + size_t(il) * ext_slot_bytes;
                float* ext_rows_ptr = reinterpret_cast<float*>(eslot_h);
                int32_t* ext_slots_ptr = reinterpret_cast<int32_t*>(eslot_h + MaxT * Top * F * sizeof(float));
                int count = 0;
                if (moe.collect) count = moe.collect(moe.ctx, il, ext_rows_ptr, ext_slots_ptr);
                check(hipSetDevice(dev), "select device on worker");
                if (count < 0 || count > n * Top)
                    throw std::runtime_error("Hy4 GPU: the MoE hook returned a bad row count");
                if (count > 0) {
                    const float* rows_map = reinterpret_cast<const float*>(eslot_d);
                    const int32_t* slots_map = reinterpret_cast<const int32_t*>(eslot_d + MaxT * Top * F * sizeof(float));
                    scatter_kernel<<<dim3(unsigned(F / 256), unsigned(count)), 256, 0, moe_st>>>(
                        rows_map, slots_map, parts);
                    check(hipGetLastError(), "launch worker scatter");
                }
                const int p2p_cnt = p2p_layer_count[size_t(il)];
                if (p2p_cnt > 0) {
                    p2p_layer_count[size_t(il)] = 0;
                    moe_wait_kernel<<<1, 1, 0, moe_st>>>(&p2p_peer_done_d[il], &ctrl_dev->abort_flag, gen);
                    p2p_unpack_scatter_kernel<<<unsigned(p2p_cnt), 256, 0, moe_st>>>(
                        p2p_pkt_d + size_t(il) * kP2pPktBytes, parts);
                    check(hipGetLastError(), "launch worker P2P wait+scatter");
                }
                uint32_t* done_slot = p2p_enabled ? &p2p_main_done_d[il] : &ctrl_dev->done[il];
                moe_signal_done_kernel<<<1, 1, 0, moe_st>>>(done_slot, gen);
                check(hipGetLastError(), "launch worker done signal");
                m_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw1).count();
            }
        } catch (...) {
            worker_exc = std::current_exception();
            __atomic_store_n(&ctrl_h->abort_flag, 1u, __ATOMIC_RELEASE);
        }
        prof.router_wait_ms += r_wait;
        prof.moe_host_ms += m_host;
        worker_done_gen.store(gen, std::memory_order_release);
    }
}

void Engine::Impl::grow_sparse(size_t rows) {
    size_t cap = std::max(sparse_cap, size_t(1024));
    while (cap < rows) cap *= 2;
    uint16_t* fresh = nullptr;
    float* fresh_pooled = nullptr;
    const size_t words = kv8::row_words(P.kv_q8);
    check(hipMalloc(&fresh, size_t(kSparseLayers) * cap * words * sizeof(uint16_t)), "grow the sparse KV block");
    try {
        check(hipMalloc(&fresh_pooled, size_t(kSparseLayers) * (cap / Group) * I * sizeof(float)), "grow the indexer's pool");
        if (sparse) {
            for (size_t layer = 0; layer < kSparseLayers; ++layer) {
                check(hipMemcpyAsync(fresh + layer * cap * words, sparse + layer * sparse_cap * words,
                                     sparse_cap * words * sizeof(uint16_t), hipMemcpyDeviceToDevice, main),
                      "copy the sparse KV rows");
                check(hipMemcpyAsync(fresh_pooled + layer * (cap / Group) * I,
                                     pooled + layer * (sparse_cap / Group) * I,
                                     (sparse_cap / Group) * I * sizeof(float), hipMemcpyDeviceToDevice, main),
                      "copy the pooled rows");
            }
            check(hipStreamSynchronize(main), "complete the KV growth");
        }
    } catch (...) {
        (void)hipFree(fresh_pooled);
        (void)hipFree(fresh);
        throw;
    }
    if (sparse) check(hipFree(sparse), "release the old KV block");
    if (pooled) check(hipFree(pooled), "release the old pool");
    sparse = fresh;
    pooled = fresh_pooled;
    sparse_cap = cap;
}

void Engine::Impl::layer(int il, int n, int pos0, const MoEHost& moe, uint32_t doorbell_gen) {
    const LayerIn& L = layers[size_t(il)];
    const Input* in = in_d;
    hipStream_t st = main;
    const int heads = L.heads, hv = heads * V, hq = heads * (NoR + R), hk = heads * Kr;
    const float* rope = &in->rope[0][L.sliding ? 1 : 0][0][0];
    // --- Engram: the pre-gathered lookups through the projections, the gated residual onto the streams
    if (L.engram >= 0) {
        q8<F, false, true>(L.ekv, 1, &in->engram[L.engram][0][0], F, nullptr, 0, L.ekvb, ekv_out, (HC + 1) * H, n, st);
        engram_gate_add_kernel<<<unsigned(n), 256, 0, st>>>(ekv_out, L.epg, L.eg, L.ehs, in->active[L.engram], x);
        check(hipGetLastError(), "launch the Engram gate");
    }
    // --- attention input: the hyper-connection mix and its norm
    ihc_reduce_norm_kernel<true><<<unsigned(n), 256, 0, st>>>(x, L.attn_fn, L.attn_base, L.attn_scale, P.eps, P.hc_eps,
                                                              P.hc_mag, L.an, cur, post);
    check(hipGetLastError(), "launch the attention mix");
    // the output gate on the side stream, while q_a|kv_a, q_b, k_b and attention run on main
    const uint32_t e = attn_cursor++ % kEventRing;
    check(hipEventRecord(attn_ev[e], st), "record the attention norm");
    check(hipStreamWaitEvent(sh, attn_ev[e], 0), "order the output gate");
    launch_dense(L.gate, cur, H, gate, hv, n, sh, z_sh);
    check(hipEventRecord(gate_ev[e], sh), "record the output gate");
    if (L.q_a.parts == L.kv_a.parts && L.q_a.tiles_per_part == L.kv_a.tiles_per_part &&
        L.q_a.bits == L.kv_a.bits && L.q_a.frac == L.kv_a.frac) {
        launch_dense_pair(L.q_a, L.kv_a, cur, H, z, z + size_t(L.q_a.parts) * (L.q_a.nj * 16) * MaxT,
                          qr, Qr, kv, 640, n, st);
    } else {
        launch_dense(L.q_a, cur, H, qr, Qr, n, st, z);
        launch_dense(L.kv_a, cur, H, kv, 640, n, st, z);
    }
    norm_kernel<<<unsigned(n), 256, 0, st>>>(qr, L.q_n, Qr, P.eps);
    check(hipGetLastError(), "launch the query norm");
    launch_dense(L.q_b, qr, Qr, q, hq, n, st, z);
    // --- the KV row and the queries' RoPE
    if (P.kv_q8)
        kv_norm_rope_kernel<true><<<unsigned(n), 256, 0, st>>>(kv, L.kv_n, P.eps, rope, swa, sparse, int(sparse_cap),
                                                             L.swa_index, L.sparse_index, pos0, q, heads, hq);
    else
        kv_norm_rope_kernel<><<<unsigned(n), 256, 0, st>>>(kv, L.kv_n, P.eps, rope, swa, sparse, int(sparse_cap),
                                                         L.swa_index, L.sparse_index, pos0, q, heads, hq);
    check(hipGetLastError(), "launch the KV row");
    // --- k_b: the keys' unrotated projection, straight from the query rows at head stride
    q8<NoR, false, false>(L.k_b, heads, q, NoR + R, nullptr, 0, nullptr, qa, Kr, n, st);
    // --- the sparse indexer
    if (!L.sliding) {
        float* vg = index_vg + size_t(L.sparse_index) * 16 * 2 * I;
        float* pl = pooled + size_t(L.sparse_index) * (sparse_cap / Group) * I;
        f16(L.ik, true, I, H, cur, H, 1.f, ik_raw, I, n, st);
        indexer_post_kernel<<<1, 128, 0, st>>>(ik_raw, L.ikn, P.eps, L.iv, L.ig, L.iape, L.ipn, vg, pl, pos0, n,
                                               &in->rope_pooled[0][0][0]);
        check(hipGetLastError(), "launch the indexer");
        bool gather_any = false;
        for (int t = 0; t < n; ++t) gather_any |= in_h->sp_plan[t][3] != 0;
        if (gather_any) {
            launch_dense(L.iq, qr, Qr, q_idx, IH * I, n, st, z);
            f16(L.iw, true, IH, H, cur, H, 1.f / std::sqrt(float(I * IH)), w_idx, IH, n, st);
            sparse_select_kernel<<<unsigned(n), 1024, 0, st>>>(q_idx, w_idx, &in->rope[0][0][0][0], pl, pos0, P.max_groups,
                                                              scores, selected + size_t(L.sparse_index) * MaxT * kMaxSelected,
                                                              n_sel + size_t(L.sparse_index) * MaxT, IH * I);
            check(hipGetLastError(), "launch the sparse selection");
        }
    }
    // --- attention, the output gate applied in v_b's epilogue, o_proj, the residual
    const int* plan = L.sliding ? &in->swa_plan[0][0] : &in->sp_plan[0][0];
    const int* plan_h = L.sliding ? &in_h->swa_plan[0][0] : &in_h->sp_plan[0][0];
    int max_s = 0;
    for (int t = 0; t < n; ++t) max_s = std::max(max_s, plan_h[4 * t + 2]);
    const size_t words = kv8::row_words(P.kv_q8);
    const uint16_t* cache = L.sliding ? swa + size_t(L.swa_index) * kSwaRing * words
                                      : sparse + size_t(L.sparse_index) * sparse_cap * words;
    const int32_t* sel = L.sliding ? nullptr : selected + size_t(L.sparse_index) * MaxT * kMaxSelected;
    if (P.kv_q8) {
        kv8::pack_queries<<<dim3(unsigned(heads), unsigned(n)), 256, 0, st>>>(qa, hk, heads, qa8);
        if (L.sliding)
            attn_partial_kernel<true, true><<<dim3(unsigned(max_s), unsigned(heads), unsigned(n)), 256, 0, st>>>(
                q, hq, qa, hk, cache, nullptr, plan, pos0, ws, heads, kMaxSplits, qa8);
        else
            attn_partial_kernel<false, true><<<dim3(unsigned(max_s), unsigned(heads), unsigned(n)), 256, 0, st>>>(
                q, hq, qa, hk, cache, sel, plan, pos0, ws, heads, kMaxSplits, qa8);
    } else if (L.sliding)
        attn_partial_kernel<true><<<dim3(unsigned(max_s), unsigned(heads), unsigned(n)), 256, 0, st>>>(
            q, hq, qa, hk, cache, nullptr, plan, pos0, ws, heads, kMaxSplits);
    else
        attn_partial_kernel<false><<<dim3(unsigned(max_s), unsigned(heads), unsigned(n)), 256, 0, st>>>(
            q, hq, qa, hk, cache, sel, plan, pos0, ws, heads, kMaxSplits);
    check(hipGetLastError(), "launch the attention");
    if (P.kv_q8)
        attn_merge_kernel<true><<<dim3(unsigned(heads), unsigned(n)), 256, 0, st>>>(
            ws, plan, heads, kMaxSplits, L.sinks, accum, hk);
    else
        attn_merge_kernel<><<<dim3(unsigned(heads), unsigned(n)), 256, 0, st>>>(
            ws, plan, heads, kMaxSplits, L.sinks, accum, hk);
    check(hipGetLastError(), "launch the attention merge");
    check(hipStreamWaitEvent(st, gate_ev[e], 0), "wait for the output gate");
    q8<Kr, true, false>(L.v_b, heads, accum, Kr, gate, hv, nullptr, v, V, n, st);
    launch_dense(L.out, v, hv, att, H, n, st, z);
    norm_ihc_add_kernel<<<unsigned(n), 256, 0, st>>>(att, L.an_post, P.eps, x, post);
    check(hipGetLastError(), "launch the attention add");
    // --- FFN input
    ihc_reduce_norm_kernel<true><<<unsigned(n), 256, 0, st>>>(x, L.ffn_fn, L.ffn_base, L.ffn_scale, P.eps, P.hc_eps,
                                                              P.hc_mag, L.fn, cur, post_ffn);
    check(hipGetLastError(), "launch the FFN mix");
    const uint32_t f = ffn_cursor++ % kEventRing;
    check(hipEventRecord(ffn_ev[f], st), "record the FFN norm");
    if (L.moe) {
        // the shared expert on the side stream, over the whole MoE pipeline
        check(hipStreamWaitEvent(sh, ffn_ev[f], 0), "order the shared expert");
        launch_dense_pair(L.dense_gate, L.dense_up, cur, H, z_sh, z_sh + size_t(L.dense_gate.parts) * F * MaxT, a_sh, F,
                          b_sh, F, n, sh);
        swiglu_kernel<<<dim3(unsigned(F / 256), unsigned(n)), 256, 0, sh>>>(a_sh, b_sh, a_sh, F);
        check(hipGetLastError(), "launch the shared SwiGLU");
        launch_dense(L.dense_down, a_sh, F, sh_out, H, n, sh, z_sh);
        check(hipEventRecord(sh_ev[f], sh), "record the shared expert");
        // the latent rows and the router's verdict, then the host's placement
        launch_dense(L.latent_down, cur, H, xr, F, n, st, z);
        static const bool router_fused = [] {
            const char* e = std::getenv("STRATA_ROUTER_FUSED");
            return e && e[0] && std::atoi(e) != 0;
        }();
        const bool use_fused_rt = router_fused && L.router != nullptr;
        if (!use_fused_rt) f16(L.router, false, E, H, cur, H, 1.f, rt_logits, E, n, st);
        float* xr_peer = p2p_enabled ? (p2p_peer_xr_d + size_t(il) * MaxT * F) : nullptr;
        uint32_t* peer_xr_seq = p2p_enabled ? &p2p_peer_xr_seq_d[il] : nullptr;
        if (doorbell_gen != 0) {
            uint8_t* slot_dev = ring_dev + size_t(il) * ring_slot_bytes;
            int32_t* ids_map = reinterpret_cast<int32_t*>(slot_dev);
            float* xr_map = reinterpret_cast<float*>(slot_dev + MaxT * Top * sizeof(int32_t));
            if (use_fused_rt) {
                router_gemv_post_fused_kernel<<<unsigned(n), 256, 0, st>>>(
                    reinterpret_cast<const uint16_t*>(L.router), cur, L.bias, P.route_scale, ids, w_rt, xr,
                    ids_map, xr_map, &db_blk_cnt_d[il], &ctrl_dev->seq[il], doorbell_gen,
                    xr_peer, peer_xr_seq, cur_step_gen);
            } else {
                router_post_kernel<<<unsigned(n), 256, 0, st>>>(
                    rt_logits, L.bias, P.route_scale, ids, w_rt, xr, ids_map, xr_map,
                    &db_blk_cnt_d[il], &ctrl_dev->seq[il], doorbell_gen,
                    xr_peer, peer_xr_seq, cur_step_gen);
            }
            check(hipGetLastError(), "launch doorbell router");
            const uint32_t* done_slot = p2p_enabled ? &p2p_main_done_d[il] : &ctrl_dev->done[il];
            moe_wait_kernel<<<1, 1, 0, st>>>(done_slot, &ctrl_dev->abort_flag, doorbell_gen);
            check(hipGetLastError(), "launch doorbell wait");
        } else {
            const uint32_t rs = router_cursor++ % NL;
            uint8_t* slot = ring_h + rs * ring_slot_bytes;
            uint8_t* slot_dev = ring_dev + rs * ring_slot_bytes;
            int32_t* ids_h = reinterpret_cast<int32_t*>(slot);
            float* xr_h = reinterpret_cast<float*>(slot + MaxT * Top * sizeof(int32_t));
            int32_t* ids_map = mapped_router ? reinterpret_cast<int32_t*>(slot_dev) : nullptr;
            float* xr_map = mapped_router ? reinterpret_cast<float*>(slot_dev + MaxT * Top * sizeof(int32_t)) : nullptr;
            if (use_fused_rt) {
                router_gemv_post_fused_kernel<<<unsigned(n), 256, 0, st>>>(
                    reinterpret_cast<const uint16_t*>(L.router), cur, L.bias, P.route_scale, ids, w_rt,
                    (mapped_router || xr_peer) ? xr : nullptr, ids_map, xr_map,
                    peer_xr_seq ? &db_blk_cnt_d[il] : nullptr, nullptr, 0,
                    xr_peer, peer_xr_seq, cur_step_gen);
            } else {
                router_post_kernel<<<unsigned(n), 256, 0, st>>>(
                    rt_logits, L.bias, P.route_scale, ids, w_rt,
                    (mapped_router || xr_peer) ? xr : nullptr, ids_map, xr_map,
                    peer_xr_seq ? &db_blk_cnt_d[il] : nullptr, nullptr, 0,
                    xr_peer, peer_xr_seq, cur_step_gen);
            }
            check(hipGetLastError(), "launch the router");
            if (!mapped_router) {
                check(hipMemcpyAsync(ids_h, ids, size_t(n) * Top * sizeof(int32_t), hipMemcpyDeviceToHost, st),
                      "download the routes");
                check(hipMemcpyAsync(xr_h, xr, size_t(n) * F * sizeof(float), hipMemcpyDeviceToHost, st),
                      "download the latent rows");
            }
            const uint32_t ev_s = rs % kRouterRing;
            check(hipEventRecord(router_ev[ev_s], st), "record the routes");
            const auto tw0 = std::chrono::steady_clock::now();
            while (hipEventQuery(router_ev[ev_s]) == hipErrorNotReady) _mm_pause();
            check(hipEventQuery(router_ev[ev_s]), "the routes' download");
            const auto tw1 = std::chrono::steady_clock::now();
            prof.router_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            if (moe.dispatch) moe.dispatch(moe.ctx, il, n, ids_h, xr_h);
            check(hipSetDevice(dev), "select the device");   // the hook may have switched (the peer)
            const uint32_t es = ext_cursor++ % NL;
            uint8_t* eslot_h = ext_ring_h + es * ext_slot_bytes;
            uint8_t* eslot_d = ext_ring_dev + es * ext_slot_bytes;
            float* ext_rows_ptr = reinterpret_cast<float*>(eslot_h);
            int32_t* ext_slots_ptr = reinterpret_cast<int32_t*>(eslot_h + MaxT * Top * F * sizeof(float));
            int count = 0;
            if (moe.collect) count = moe.collect(moe.ctx, il, ext_rows_ptr, ext_slots_ptr);
            check(hipSetDevice(dev), "select the device");
            prof.moe_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw1).count();
            if (count < 0 || count > n * Top) throw std::runtime_error("Hy4 GPU: the MoE hook returned a bad row count");
            if (count > 0) {
                if (mapped_router) {
                    const float* rows_map = reinterpret_cast<const float*>(eslot_d);
                    const int32_t* slots_map = reinterpret_cast<const int32_t*>(eslot_d + MaxT * Top * F * sizeof(float));
                    scatter_kernel<<<dim3(unsigned(F / 256), unsigned(count)), 256, 0, st>>>(rows_map, slots_map, parts);
                } else {
                    check(hipMemcpyAsync(ext_rows_d, ext_rows_ptr, size_t(count) * F * sizeof(float), hipMemcpyHostToDevice, st),
                          "upload the external rows");
                    check(hipMemcpyAsync(ext_slots_d, ext_slots_ptr, size_t(count) * sizeof(int32_t), hipMemcpyHostToDevice, st),
                          "upload their slots");
                    scatter_kernel<<<dim3(unsigned(F / 256), unsigned(count)), 256, 0, st>>>(ext_rows_d, ext_slots_d, parts);
                }
                check(hipGetLastError(), "launch the scatter");
            }
            const int p2p_cnt = p2p_layer_count[size_t(il)];
            if (p2p_cnt > 0) {
                p2p_layer_count[size_t(il)] = 0;
                moe_wait_kernel<<<1, 1, 0, st>>>(&p2p_peer_done_d[il], nullptr, cur_step_gen);
                p2p_unpack_scatter_kernel<<<unsigned(p2p_cnt), 256, 0, st>>>(
                    p2p_pkt_d + size_t(il) * kP2pPktBytes, parts);
                check(hipGetLastError(), "launch P2P wait+scatter");
            }
        }
        combine_kernel<<<dim3(unsigned(F / 256), unsigned(n)), 256, 0, st>>>(parts, w_rt, y_ffn);
        check(hipGetLastError(), "launch the combine");
        launch_dense(L.latent_up, y_ffn, F, moe_out, H, n, st, z);
        check(hipStreamWaitEvent(st, sh_ev[f], 0), "wait for the shared expert");
        post_ffn_kernel<<<unsigned(n), 256, 0, st>>>(moe_out, sh_out, L.fn_post, P.eps, x, post_ffn);
    } else {
        const int width = L.dense_down.ki * 16;
        launch_dense_pair(L.dense_gate, L.dense_up, cur, H, z, z + size_t(L.dense_gate.parts) * width * MaxT, a0, width,
                          b0, width, n, st);
        swiglu_kernel<<<dim3(unsigned(width / 256), unsigned(n)), 256, 0, st>>>(a0, b0, a0, width);
        launch_dense(L.dense_down, a0, width, y_ffn, H, n, st, z);
        post_ffn_kernel<<<unsigned(n), 256, 0, st>>>(y_ffn, nullptr, L.fn_post, P.eps, x, post_ffn);
    }
    check(hipGetLastError(), "launch the FFN add");
}

void Engine::Impl::run_head(const Request& req) {
    const int n = cur_n;
    hipStream_t st = main;
    if (!req.head_all && !req.head_last && !req.want_hidden && !req.capture_taps) return;
    ihc_reduce_norm_kernel<false><<<unsigned(n), 256, 0, st>>>(x, head.mix_fn, head.mix_base, head.mix_scale, P.eps, P.hc_eps,
                                                               P.hc_mag, head.norm, cur, nullptr);
    check(hipGetLastError(), "launch the head mix");
    const int rows = req.head_all ? n : 1;
    if (req.head_all || req.head_last) {
        had_in_kernel<<<dim3(unsigned(H / 128), unsigned(rows)), 128, 0, st>>>(
            req.head_all ? cur : cur + size_t(n - 1) * H, H, head.lm_head.suh, xh, H);
        check(hipGetLastError(), "launch the head transform");
        launch_dense_pre(head.lm_head, xh, H, logits, Vocab, rows, st, z);
        argmax_kernel<<<unsigned(rows), 1024, 0, st>>>(logits, Vocab, argmax_d, finite_d);
        check(hipGetLastError(), "launch the argmax");
        check(hipMemcpyAsync(argmax_h, argmax_d, size_t(rows) * sizeof(int32_t), hipMemcpyDeviceToHost, st),
              "download the argmax");
        check(hipMemcpyAsync(finite_h, finite_d, size_t(rows), hipMemcpyDeviceToHost, st), "download the finiteness");
        if (req.full_logits)
            check(hipMemcpyAsync(logits_h, logits, size_t(rows) * Vocab * sizeof(float), hipMemcpyDeviceToHost, st),
                  "download the logits");
    }
    if (req.want_hidden)
        check(hipMemcpyAsync(hidden_h, cur, size_t(n) * H * sizeof(float), hipMemcpyDeviceToHost, st),
              "download the hidden rows");
    if (req.capture_taps) {
        check(hipMemcpyAsync(nsel_h, n_sel, size_t(kSparseLayers) * MaxT * sizeof(int), hipMemcpyDeviceToHost, st),
              "download the selections' sizes");
        bool any = false;
        for (int t = 0; t < n; ++t) any |= in_h->sp_plan[t][3] != 0;
        if (any)
            check(hipMemcpyAsync(sel_h, selected, size_t(kSparseLayers) * MaxT * kMaxSelected * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, st), "download the selections");
        const size_t words = kv8::row_words(P.kv_q8);
        for (int si = 0; si < kSparseLayers; ++si) {
            const uint16_t* source = sparse + (size_t(si) * sparse_cap + size_t(req.pos0)) * words;
            if (P.kv_q8) {
                kv8::unpack_rows<<<unsigned(n), 256, 0, st>>>(reinterpret_cast<const kv8::Row*>(source),
                                                             reinterpret_cast<uint16_t*>(kv));
                check(hipGetLastError(), "unpack the diagnostic KV rows");
                source = reinterpret_cast<const uint16_t*>(kv);
            }
            check(hipMemcpyAsync(kvrows_h + size_t(si) * n * (Kr + R),
                                 source, size_t(n) * (Kr + R) * sizeof(uint16_t), hipMemcpyDeviceToHost, st),
                  "download the KV rows");
        }
    }
}

// ------------------------------------------------------------------------------------------------------
//  Engine: the public face
// ------------------------------------------------------------------------------------------------------
void quantize_q8_row(const float* src, int cols, uint8_t* codes, uint16_t* scales) {
    int8_t* q = reinterpret_cast<int8_t*>(codes);
    for (int b = 0; b < cols / 32; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[size_t(b) * 32 + j]));
        const float scale = amax / 127.f, inv = scale ? 1.f / scale : 0.f;
        scales[b] = kernels::f16_from_f32(scale);
        for (int j = 0; j < 32; ++j) {
            const float v = src[size_t(b) * 32 + j] * inv, a = std::fabs(v);
            const int mag = int(a), code = mag + (a - float(mag) >= 0.5f ? 1 : 0);
            q[size_t(b) * 32 + j] = int8_t(std::signbit(v) ? -code : code);
        }
    }
}

size_t Engine::q8_bytes(int rows, int cols) { return size_t(rows) * cols + size_t(rows) * (cols / 32) * 2; }

void Engine::plan_linear(Lin& lin) {
    const int grid_x = (lin.nj + 7) / 8;
    const int occ = std::max(1, (192 + grid_x - 1) / grid_x);     // about 192 blocks a launch
    const int wanted = std::max((lin.ki + 63) / 64, occ);
    const int per = std::min(kMaxTilesPerPart, (((lin.ki + wanted - 1) / wanted) + 7) / 8 * 8);   // whole H128 blocks
    lin.tiles_per_part = per;
    lin.parts = (lin.ki + per - 1) / per;
}

Engine::Engine(const Params& params) : impl(std::make_unique<Impl>()) {
    auto& d = *impl;
    d.P = params;
    d.dev = params.device;
    if (const char* env_r = std::getenv("HY4_MAPPED_ROUTER"))
        d.mapped_router = std::strcmp(env_r, "0") != 0;
    if (const char* env_db = std::getenv("HY4_DOORBELL"))
        d.doorbell_enabled = std::strcmp(env_db, "0") != 0;
    Dev guard(d.dev);
    check(hipStreamCreateWithFlags(&d.main, hipStreamNonBlocking), "create the main stream");
    check(hipStreamCreateWithFlags(&d.sh, hipStreamNonBlocking), "create the side stream");
    check(hipStreamCreateWithFlags(&d.moe_st, hipStreamNonBlocking), "create the MoE stream");
    check(hipEventCreateWithFlags(&d.step_ev, hipEventDisableTiming), "create step event");
    check(hipEventCreateWithFlags(&d.dfly_ev, hipEventDisableTiming), "create dfly event");
    for (auto* ring : {&d.attn_ev, &d.gate_ev, &d.ffn_ev, &d.sh_ev, &d.router_ev})
        for (hipEvent_t& e : *ring) check(hipEventCreateWithFlags(&e, hipEventDisableTiming), "create an event");
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, d.dev), "device properties");
    if (prop.warpSize != 32) throw std::runtime_error("Hy4 GPU: the kernels need a wave32 device");
    std::cerr << "Hy4 GPU: device " << d.dev << " (PCI " << std::hex << prop.pciBusID << std::dec << ", "
              << prop.gcnArchName << "), GPU-resident forward, reserve " << (params.reserve_bytes >> 20) << " MiB\n";
}

Engine::~Engine() = default;

const uint8_t* Engine::upload(const void* host, size_t bytes) {
    auto& d = *impl;
    Dev guard(d.dev);
    void* p = nullptr;
    check(hipMalloc(&p, bytes), "allocate an upload");
    d.blocks.push_back(p);
    d.allocated += bytes;
    check(hipMemcpy(p, host, bytes, hipMemcpyHostToDevice), "upload");
    return static_cast<const uint8_t*>(p);
}

void Engine::set_layers(const std::vector<LayerIn>& layers, const HeadIn& head) {
    auto& d = *impl;
    Dev guard(d.dev);
    if (d.arena) throw std::runtime_error("Hy4 GPU: set_layers() called twice");
    d.layers = layers;
    d.head = head;
    d.nlayers = int(layers.size());
    if (d.nlayers < 1 || d.nlayers > NL) throw std::runtime_error("Hy4 GPU: the layer count is out of range");
    // What the partial-product scratch must hold: every linear's partitions x rows, doubled where
    // gate|up share a launch (the side stream's scratch is the output gate's and the shared expert's).
    size_t z_floats = 0, z_sh_floats = 0;
    auto take = [&](Lin& L) {
        if (!L.trellis) return;
        Engine::plan_linear(L);
        z_floats = std::max(z_floats, size_t(L.parts) * L.nj * 16 * MaxT);
    };
    d.moe_layer_ids.clear();
    for (int il = 0; il < d.nlayers; ++il)
        if (d.layers[size_t(il)].moe) d.moe_layer_ids.push_back(il);
    for (LayerIn& L : d.layers) {
        for (Lin* l : {&L.q_a, &L.q_b, &L.kv_a, &L.gate, &L.out, &L.iq, &L.dense_gate, &L.dense_up, &L.dense_down,
                       &L.latent_down, &L.latent_up})
            take(*l);
        if (L.q_a.trellis && L.kv_a.trellis)
            z_floats = std::max(z_floats, size_t(L.q_a.parts) * (L.q_a.nj + L.kv_a.nj) * 16 * MaxT);
        if (L.gate.trellis)
            z_sh_floats = std::max(z_sh_floats, size_t(L.gate.parts) * L.gate.nj * 16 * MaxT);
        if (L.moe && L.dense_gate.trellis)
            z_sh_floats = std::max({z_sh_floats, 2 * size_t(L.dense_gate.parts) * F * MaxT,
                                    size_t(L.dense_down.parts) * H * MaxT});
        if (!L.moe && L.dense_gate.trellis)
            z_floats = std::max(z_floats, 2 * size_t(L.dense_gate.parts) * L.dense_down.ki * 16 * MaxT);
    }
    take(d.head.lm_head);
    d.z_floats_cap = z_floats;
    d.z_sh_floats_cap = z_sh_floats;
    if (!d.head.lm_head.trellis) throw std::runtime_error("Hy4 GPU: the vocabulary head was not uploaded");
    // The arena, every fixed buffer of the forward in one block: sized in a first pass, placed in a second.
    const size_t xh_floats = H;                    // the head's input transform
    for (int pass = 0; pass < 2; ++pass) {
        size_t offset = 0;
        auto place = [&](void*& field, size_t bytes) {
            const size_t at = offset;
            offset += (bytes + 255) & ~size_t(255);
            if (pass == 1) field = d.arena + at;
        };
#define BUF(field, count)                                             \
    {                                                                 \
        void* p = nullptr;                                            \
        place(p, (count) * sizeof(*d.field));                         \
        if (pass == 1) d.field = reinterpret_cast<decltype(d.field)>(p); \
    }
        BUF(x, MaxT * HC * H);
        BUF(cur, MaxT * H);
        BUF(att, MaxT * H);
        BUF(moe_out, MaxT * H);
        BUF(sh_out, MaxT * H);
        BUF(y_ffn, MaxT * H);
        BUF(post, MaxT * HC);
        BUF(post_ffn, MaxT * HC);
        BUF(qr, MaxT * Qr);
        BUF(q, MaxT * 64 * (NoR + R));
        BUF(gate, MaxT * 64 * V);
        BUF(v, MaxT * 64 * V);
        BUF(qa, MaxT * 64 * Kr);
        if (d.P.kv_q8) BUF(qa8, MaxT * 64);
        BUF(accum, MaxT * 64 * Kr);
        BUF(kv, MaxT * 640);
        BUF(xh, xh_floats * MaxT);
        BUF(z, z_floats);
        BUF(z_sh, z_sh_floats);
        BUF(a_sh, MaxT * F);
        BUF(b_sh, MaxT * F);
        BUF(a0, MaxT * kDenseWidth);
        BUF(b0, MaxT * kDenseWidth);
        BUF(xr, MaxT * F);
        BUF(logits, MaxT * Vocab);
        BUF(parts, MaxT * Top * F);
        BUF(ext_rows_d, MaxT * Top * F);
        BUF(w_rt, MaxT * Top);
        BUF(ws, MaxT * 64 * kMaxSplits * (Kr + 2));
        BUF(ekv_out, MaxT * (HC + 1) * H);
        BUF(ik_raw, MaxT * I);
        BUF(q_idx, MaxT * IH * I);
        BUF(w_idx, MaxT * IH);
        BUF(rt_logits, MaxT * E);
        BUF(index_vg, kSparseLayers * 16 * 2 * I);
        BUF(scores, MaxT * kScoresCap);
        BUF(ids, MaxT * Top);
        BUF(ext_slots_d, MaxT * Top);
        BUF(selected, kSparseLayers * MaxT * kMaxSelected);
        BUF(argmax_d, MaxT);
        BUF(n_sel, kSparseLayers * MaxT);
        BUF(db_blk_cnt_d, NL);
        BUF(finite_d, MaxT);
        BUF(in_d, 1);
#undef BUF
        if (pass == 0) {
            d.arena_bytes = offset + 256;
            check(hipMalloc(&d.arena, d.arena_bytes), "allocate the forward's scratch");
        }
    }
    check(hipMemset(d.db_blk_cnt_d, 0, NL * sizeof(uint32_t)), "zero doorbell block counters");
    // the KV blocks
    d.swa_layers = 0;
    for (const LayerIn& L : d.layers)
        if (L.sliding) d.swa_layers = std::max(d.swa_layers, L.swa_index + 1);
    d.swa_layers = std::max(1, d.swa_layers);
    d.sparse_cap = size_t(std::max(16384, d.P.sparse_cap));
    const size_t words = kv8::row_words(d.P.kv_q8);
    check(hipMalloc(&d.swa, size_t(d.swa_layers) * kSwaRing * words * sizeof(uint16_t)), "allocate the sliding KV rings");
    check(hipMalloc(&d.sparse, kSparseLayers * d.sparse_cap * words * sizeof(uint16_t)), "allocate the sparse KV block");
    check(hipMalloc(&d.pooled, kSparseLayers * (d.sparse_cap / Group) * I * sizeof(float)), "allocate the indexer's pool");
    // pinned host
    check(hipHostMalloc(reinterpret_cast<void**>(&d.in_h), sizeof(Input), hipHostMallocPortable), "allocate the pinned input");
    std::memset(d.in_h, 0, sizeof(Input));
    {
        unsigned int ctrl_flags = hipHostMallocPortable | hipHostMallocMapped;
#ifdef hipHostMallocCoherent
        ctrl_flags |= hipHostMallocCoherent;
#endif
        if (hipHostMalloc(reinterpret_cast<void**>(&d.ctrl_h), sizeof(DoorbellCtrl), ctrl_flags) != hipSuccess) {
            (void)hipGetLastError();
            check(hipHostMalloc(reinterpret_cast<void**>(&d.ctrl_h), sizeof(DoorbellCtrl),
                                hipHostMallocPortable | hipHostMallocMapped), "allocate doorbell control");
        }
        std::memset(d.ctrl_h, 0, sizeof(DoorbellCtrl));
        check(hipHostGetDevicePointer(reinterpret_cast<void**>(&d.ctrl_dev), d.ctrl_h, 0), "map doorbell control");
    }
    d.ring_slot_bytes = (MaxT * Top * sizeof(int32_t) + MaxT * F * sizeof(float) + 255) & ~size_t(255);
    check(hipHostMalloc(reinterpret_cast<void**>(&d.ring_h), size_t(NL) * d.ring_slot_bytes,
                        hipHostMallocPortable | hipHostMallocMapped), "allocate the router ring");
    check(hipHostGetDevicePointer(reinterpret_cast<void**>(&d.ring_dev), d.ring_h, 0), "map the router ring");
    d.ext_slot_bytes = (MaxT * Top * F * sizeof(float) + MaxT * Top * sizeof(int32_t) + 255) & ~size_t(255);
    check(hipHostMalloc(reinterpret_cast<void**>(&d.ext_ring_h), size_t(NL) * d.ext_slot_bytes,
                        hipHostMallocPortable | hipHostMallocMapped), "allocate the external ring");
    check(hipHostGetDevicePointer(reinterpret_cast<void**>(&d.ext_ring_dev), d.ext_ring_h, 0), "map the external ring");
    check(hipHostMalloc(reinterpret_cast<void**>(&d.parts_h), MaxT * Top * F * sizeof(float), hipHostMallocPortable),
          "allocate the parts mirror");
    check(hipHostMalloc(reinterpret_cast<void**>(&d.hidden_h), MaxT * H * sizeof(float), hipHostMallocPortable),
          "allocate the hidden rows");
    check(hipHostMalloc(reinterpret_cast<void**>(&d.logits_h), MaxT * Vocab * sizeof(float), hipHostMallocPortable),
          "allocate the logits");
    check(hipHostMalloc(reinterpret_cast<void**>(&d.argmax_h), MaxT * sizeof(int), hipHostMallocPortable), "allocate the argmax");
    check(hipHostMalloc(reinterpret_cast<void**>(&d.nsel_h), kSparseLayers * MaxT * sizeof(int), hipHostMallocPortable),
          "allocate the selection sizes");
    check(hipHostMalloc(reinterpret_cast<void**>(&d.sel_h), kSparseLayers * MaxT * kMaxSelected * sizeof(int32_t),
                        hipHostMallocPortable), "allocate the selections");
    check(hipHostMalloc(reinterpret_cast<void**>(&d.kvrows_h), kSparseLayers * MaxT * (Kr + R) * sizeof(uint16_t),
                        hipHostMallocPortable), "allocate the KV rows");
    check(hipHostMalloc(reinterpret_cast<void**>(&d.finite_h), MaxT, hipHostMallocPortable), "allocate the finiteness");
    const size_t free = free_bytes();
    if (free < d.P.reserve_bytes)
        throw std::runtime_error("Hy4 GPU: device " + std::to_string(d.dev) + " has " + std::to_string(free >> 20) +
                                 " MiB free after the forward's scratch; the " +
                                 std::to_string(d.P.reserve_bytes >> 20) + " MiB VRAM reserve does not hold");
    if (d.doorbell_enabled && !d.moe_layer_ids.empty()) {
        d.moe_worker = std::thread([&d] { d.run_moe_worker(); });
    }
}

void Engine::set_record_layout(const RecordLayout& layout) {
    auto& d = *impl;
    Dev guard(d.dev);
    if (d.scratch_d) throw std::runtime_error("Hy4 GPU: the scratch slots are set twice");
    if (layout.bytes == 0 || layout.bits < 1 || layout.bits > 8) throw std::runtime_error("Hy4 GPU: a bad expert record");
    d.rec = layout;
    d.record = layout.bytes;
    check(hipMalloc(reinterpret_cast<void**>(&d.scratch_d), kScratchExperts * d.record), "allocate the scratch experts");
    check(hipHostMalloc(reinterpret_cast<void**>(&d.scratch_h), kScratchExperts * d.record, hipHostMallocPortable),
          "allocate the scratch staging");
    if (free_bytes() < d.P.reserve_bytes)
        throw std::runtime_error("Hy4 GPU: the " + std::to_string(kScratchExperts) + " scratch experts leave less than the " +
                                 std::to_string(d.P.reserve_bytes >> 20) + " MiB VRAM reserve");
    d.scratch_e.assign(kScratchExperts, hy4x::DeviceExpert{});
    for (int s = 0; s < kScratchExperts; ++s) {
        const auto* base = reinterpret_cast<const uint16_t*>(d.scratch_d + size_t(s) * d.record);
        hy4x::DeviceLinear* out[3] = {&d.scratch_e[size_t(s)].gate, &d.scratch_e[size_t(s)].up, &d.scratch_e[size_t(s)].down};
        for (int p = 0; p < 3; ++p)
            *out[p] = {base + layout.trellis[size_t(p)] / 2, base + layout.suh[size_t(p)] / 2,
                       base + layout.svh[size_t(p)] / 2, F / 16, F / 16, layout.bits, 2, layout.frac};
    }
}

size_t Engine::reserve_bytes() const { return impl->P.reserve_bytes; }

size_t Engine::free_bytes() const {
    auto& d = *impl;
    size_t free = 0, total = 0;
    if (hipSetDevice(d.dev) != hipSuccess || hipMemGetInfo(&free, &total) != hipSuccess) return 0;
    return free;
}
size_t Engine::device_bytes() const {
    const auto& d = *impl;
    const size_t words = kv8::row_words(d.P.kv_q8);
    size_t n = d.allocated + d.arena_bytes + size_t(d.swa_layers) * kSwaRing * words * sizeof(uint16_t) +
               kSparseLayers * d.sparse_cap * words * sizeof(uint16_t) +
               kSparseLayers * (d.sparse_cap / Group) * I * sizeof(float) + kScratchExperts * d.record +
               d.dfly_weight_bytes + d.dfly_state_bytes;
    return n;
}

Input& Engine::input() { return *impl->in_h; }

int Engine::stage_scratch(const void* const* records, int count) {
    auto& d = *impl;
    if (!d.scratch_d) throw std::runtime_error("Hy4 GPU: stage_scratch() before set_record_layout()");
    if (count < 1 || count > kScratchExperts) throw std::runtime_error("Hy4 GPU: too many scratch experts");
    Dev guard(d.dev);
    const int first = d.scratch_cursor;
    for (int i = 0; i < count; ++i) {
        const int slot = (first + i) % kScratchExperts;
        uint8_t* dst_rec = d.scratch_h + size_t(slot) * d.record;
        const auto* src_rec = static_cast<const uint8_t*>(records[size_t(i)]);
        if (d.rec.avx2_swz2) {
            constexpr size_t scale_n = size_t(F) * sizeof(uint16_t);
            for (int p = 0; p < 3; ++p) {
                strata::exl3_avx2_swz2_unpermute(
                    reinterpret_cast<const uint16_t*>(src_rec + d.rec.trellis[size_t(p)]),
                    reinterpret_cast<uint16_t*>(dst_rec + d.rec.trellis[size_t(p)]),
                    uint32_t(F / 16), uint32_t(F / 16), d.rec.bits);
                std::memcpy(dst_rec + d.rec.suh[size_t(p)], src_rec + d.rec.suh[size_t(p)], scale_n);
                std::memcpy(dst_rec + d.rec.svh[size_t(p)], src_rec + d.rec.svh[size_t(p)], scale_n);
            }
        } else {
            std::memcpy(dst_rec, src_rec, d.record);
        }
    }
    hipStream_t dst_st = d.doorbell_active ? d.moe_st : d.main;
    for (int i = 0; i < count;) {
        const int slot = (first + i) % kScratchExperts;
        const int run = std::min(count - i, kScratchExperts - slot);
        check(hipMemcpyAsync(d.scratch_d + size_t(slot) * d.record, d.scratch_h + size_t(slot) * d.record,
                             size_t(run) * d.record, hipMemcpyHostToDevice, dst_st), "stream the scratch experts");
        i += run;
    }
    d.staged_e.assign(count, hy4x::DeviceExpert{});
    for (int i = 0; i < count; ++i) d.staged_e[size_t(i)] = d.scratch_e[size_t((first + i) % kScratchExperts)];
    d.scratch_cursor = (first + count) % kScratchExperts;
    return first;
}
const hy4x::DeviceExpert* Engine::scratch_experts() const { return impl->staged_e.data(); }
int Engine::scratch_room() const { return impl->scratch_d ? kScratchExperts : 0; }

void* Engine::stream() { return impl->doorbell_active ? impl->moe_st : impl->main; }
const float* Engine::latent_dev() { return impl->xr; }
float* Engine::parts_dev() { return impl->parts; }

bool Engine::enable_peer_p2p(int peer_device, size_t peer_reserve_bytes, bool force_on) {
    static constexpr const char* kBiosHint =
#if defined(_WIN32)
        "direct peer access is unavailable on this Windows GPU/runtime configuration";
#else
        "optional: enable Above 4G Decoding / Resizable BAR in BIOS and boot Linux with amd_iommu=pt to unlock PCIe BAR1 P2P";
#endif
    auto& d = *impl;
    if (d.p2p_enabled) return true;
    if (peer_device < 0 || peer_device == d.dev) {
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): invalid peer GPU ordinal\n";
        return false;
    }
    if (hipSetDevice(d.dev) != hipSuccess) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): main device switch failed\n";
        return false;
    }
    struct Setup {
        Impl& d;
        int peer;
        ~Setup() {
            if (!d.p2p_enabled && hipSetDevice(peer) == hipSuccess) {
                if (d.p2p_peer_xr_d) (void)hipFree(d.p2p_peer_xr_d);
                if (d.p2p_peer_xr_seq_d) (void)hipFree(d.p2p_peer_xr_seq_d);
                d.p2p_peer_xr_d = nullptr;
                d.p2p_peer_xr_seq_d = nullptr;
            }
            if (hipSetDevice(d.dev) == hipSuccess && !d.p2p_enabled) {
                if (d.p2p_pkt_d) (void)hipFree(d.p2p_pkt_d);
                if (d.p2p_peer_done_d) (void)hipFree(d.p2p_peer_done_d);
                d.p2p_pkt_d = nullptr;
                d.p2p_peer_done_d = nullptr;
                d.p2p_main_done_d = nullptr;
            }
        }
    } setup{d, peer_device};
    int can01 = 0, can10 = 0;
    if (hipDeviceCanAccessPeer(&can01, d.dev, peer_device) != hipSuccess ||
        hipDeviceCanAccessPeer(&can10, peer_device, d.dev) != hipSuccess || !can01 || !can10) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): bidirectional PCIe P2P unavailable between GPU "
                  << d.dev << " and GPU " << peer_device << " (" << kBiosHint << ")\n";
        return false;
    }
    hipError_t e0 = hipDeviceEnablePeerAccess(peer_device, 0);
    if (e0 == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
    else if (e0 != hipSuccess) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): hipDeviceEnablePeerAccess GPU "
                  << d.dev << " -> " << peer_device << " failed (" << kBiosHint << ")\n";
        return false;
    }

    if (hipSetDevice(peer_device) != hipSuccess) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): peer device switch failed\n";
        return false;
    }
    hipError_t e1 = hipDeviceEnablePeerAccess(d.dev, 0);
    if (e1 == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
    else if (e1 != hipSuccess) {
        (void)hipGetLastError();
        (void)hipSetDevice(d.dev);
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): hipDeviceEnablePeerAccess GPU "
                  << peer_device << " -> " << d.dev << " failed (" << kBiosHint << ")\n";
        return false;
    }

    const size_t main_need = size_t(NL) * Impl::kP2pPktBytes;
    const size_t peer_need = size_t(NL) * MaxT * F * sizeof(float) + 4096;
    size_t peer_free = 0, peer_total = 0;
    if (hipMemGetInfo(&peer_free, &peer_total) != hipSuccess || peer_free < peer_reserve_bytes + peer_need + (16u << 20)) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): insufficient free VRAM on peer GPU " << peer_device << '\n';
        return false;
    }
    auto alloc_coherent_vram = [](void** ptr, size_t bytes) -> bool {
        if (hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocUncached) == hipSuccess) return true;
        (void)hipGetLastError();
#ifdef hipDeviceMallocFinegrained
        if (hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocFinegrained) == hipSuccess) return true;
        (void)hipGetLastError();
#endif
        *ptr = nullptr;
        return false;
    };
    size_t main_free = 0, main_total = 0;
    if (hipSetDevice(d.dev) != hipSuccess || hipMemGetInfo(&main_free, &main_total) != hipSuccess ||
        main_free < d.P.reserve_bytes + main_need + (16u << 20)) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): insufficient free VRAM on main GPU " << d.dev << '\n';
        return false;
    }
    if (!alloc_coherent_vram(reinterpret_cast<void**>(&d.p2p_pkt_d), main_need) ||
        !alloc_coherent_vram(reinterpret_cast<void**>(&d.p2p_peer_done_d), 4096)) {
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): main coherent VRAM allocation failed\n";
        return false;
    }
    if (hipMemset(d.p2p_pkt_d, 0, main_need) != hipSuccess ||
        hipMemset(d.p2p_peer_done_d, 0, 4096) != hipSuccess ||
        hipSetDevice(peer_device) != hipSuccess) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): main coherent VRAM init failed\n";
        return false;
    }
    d.p2p_main_done_d = d.p2p_peer_done_d + 64;
    DoorbellCtrl* peer_ctrl = nullptr;
    if (hipHostGetDevicePointer(reinterpret_cast<void**>(&peer_ctrl), d.ctrl_h, 0) != hipSuccess) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): peer doorbell mapping failed\n";
        return false;
    }
    if (!alloc_coherent_vram(reinterpret_cast<void**>(&d.p2p_peer_xr_d), size_t(NL) * MaxT * F * sizeof(float)) ||
        !alloc_coherent_vram(reinterpret_cast<void**>(&d.p2p_peer_xr_seq_d), 4096) ||
        hipMemset(d.p2p_peer_xr_seq_d, 0, 4096) != hipSuccess) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): peer coherent VRAM allocation failed\n";
        return false;
    }

    // ---- Automatic startup BAR1 RTT & sentinel integrity probe vs blocking host bounce ----
    hipStream_t peer_probe_st = nullptr;
    uint8_t* h_probe = nullptr;
    constexpr size_t kActBytes = 4 * F * sizeof(float);       // 24 KiB (4-token latent activation)
    constexpr size_t kRetBytes = 24 * F * sizeof(uint16_t);   // 72 KiB (24 peer route FP16 rows)
    constexpr int kActVec4 = int(kActBytes / sizeof(uint4));
    constexpr int kRetVec4 = int(kRetBytes / sizeof(uint4));

    if (hipStreamCreateWithFlags(&peer_probe_st, hipStreamNonBlocking) != hipSuccess ||
        hipSetDevice(d.dev) != hipSuccess ||
        hipHostMalloc(reinterpret_cast<void**>(&h_probe), std::max(kActBytes, kRetBytes), hipHostMallocPortable) != hipSuccess) {
        (void)hipGetLastError();
        if (peer_probe_st && hipSetDevice(peer_device) == hipSuccess) (void)hipStreamDestroy(peer_probe_st);
        if (h_probe) (void)hipHostFree(h_probe);
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): startup probe setup failed\n";
        return false;
    }
    struct ProbeClean {
        int main_dev, peer_dev;
        hipStream_t peer_st;
        uint8_t* h_buf;
        ~ProbeClean() {
            if (h_buf) (void)hipHostFree(h_buf);
            if (peer_st && hipSetDevice(peer_dev) == hipSuccess) (void)hipStreamDestroy(peer_st);
            (void)hipSetDevice(main_dev);
        }
    } probe_clean{d.dev, peer_device, peer_probe_st, h_probe};

    uint32_t* d_prim_seq = d.p2p_peer_done_d;
    uint32_t* d_probe_ok = d.p2p_main_done_d;
    uint32_t h_ok_init = 1u, h_ok_out = 0u;
    (void)hipMemcpy(d_probe_ok, &h_ok_init, sizeof(uint32_t), hipMemcpyHostToDevice);
    (void)hipDeviceSynchronize();
    if (hipSetDevice(peer_device) == hipSuccess) (void)hipDeviceSynchronize();

    auto run_bar1_batch = [&](uint32_t r_begin, uint32_t r_end, double* out_us) -> bool {
        if (hipSetDevice(peer_device) != hipSuccess) return false;
        hy4_p2p_probe_pong_kernel<<<1, 256, 0, peer_probe_st>>>(
            reinterpret_cast<const uint4*>(d.p2p_peer_xr_d), kActVec4, d.p2p_peer_xr_seq_d,
            reinterpret_cast<uint4*>(d.p2p_pkt_d), kRetVec4, d_prim_seq, r_begin, r_end);
        (void)hipStreamQuery(peer_probe_st);
        if (hipSetDevice(d.dev) != hipSuccess) return false;
        const auto t0 = std::chrono::steady_clock::now();
        hy4_p2p_probe_ping_kernel<<<1, 256, 0, d.moe_st>>>(
            reinterpret_cast<uint4*>(d.p2p_peer_xr_d), kActVec4, d.p2p_peer_xr_seq_d,
            reinterpret_cast<const uint4*>(d.p2p_pkt_d), kRetVec4, d_prim_seq, d_probe_ok, r_begin, r_end);
        (void)hipStreamQuery(d.moe_st);
        if (hipStreamSynchronize(d.moe_st) != hipSuccess) return false;
        const auto t1 = std::chrono::steady_clock::now();
        if (out_us) *out_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(r_end - r_begin);
        if (hipSetDevice(peer_device) != hipSuccess || hipStreamSynchronize(peer_probe_st) != hipSuccess) return false;
        if (hipSetDevice(d.dev) != hipSuccess) return false;
        return hipMemcpy(&h_ok_out, d_probe_ok, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess &&
               h_ok_out == 1u;
    };

    using Clock = std::chrono::steady_clock;
    constexpr uint32_t kWarmup = 8, kBar1Rounds = 64;
    double bar1_us = 0.0;
    bool bar1_ok = run_bar1_batch(1, 1 + kWarmup, nullptr) &&
                   run_bar1_batch(1 + kWarmup, 1 + kWarmup + kBar1Rounds, &bar1_us);
    if (!bar1_ok) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): BAR1 round-trip probe failed or timed out between GPU "
                  << d.dev << " and GPU " << peer_device << " (" << kBiosHint << ")\n";
        return false;
    }

    auto run_host_round = [&]() -> bool {
        if (hipSetDevice(d.dev) != hipSuccess ||
            hipMemcpyAsync(h_probe, d.xr, kActBytes, hipMemcpyDeviceToHost, d.moe_st) != hipSuccess ||
            hipStreamSynchronize(d.moe_st) != hipSuccess) return false;
        if (hipSetDevice(peer_device) != hipSuccess ||
            hipMemcpyAsync(d.p2p_peer_xr_d, h_probe, kActBytes, hipMemcpyHostToDevice, peer_probe_st) != hipSuccess ||
            hipMemcpyAsync(h_probe, d.p2p_peer_xr_d, kRetBytes, hipMemcpyDeviceToHost, peer_probe_st) != hipSuccess ||
            hipStreamSynchronize(peer_probe_st) != hipSuccess) return false;
        if (hipSetDevice(d.dev) != hipSuccess ||
            hipMemcpyAsync(d.p2p_pkt_d, h_probe, kRetBytes, hipMemcpyHostToDevice, d.moe_st) != hipSuccess ||
            hipStreamSynchronize(d.moe_st) != hipSuccess) return false;
        return true;
    };
    double host_us = 0.0;
    bool host_ok = true;
    for (int i = 0; i < 4 && host_ok; ++i) host_ok = run_host_round();
    if (host_ok) {
        constexpr int kHostRounds = 24;
        const auto t2 = Clock::now();
        for (int i = 0; i < kHostRounds && host_ok; ++i) host_ok = run_host_round();
        const auto t3 = Clock::now();
        host_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / double(kHostRounds);
    }

    if (hipSetDevice(peer_device) != hipSuccess ||
        hipMemset(d.p2p_peer_xr_seq_d, 0, 4096) != hipSuccess ||
        hipSetDevice(d.dev) != hipSuccess ||
        hipMemset(d.p2p_peer_done_d, 0, 4096) != hipSuccess ||
        hipMemset(d.p2p_pkt_d, 0, main_need) != hipSuccess) {
        (void)hipGetLastError();
        std::cerr << "Hy4 GPU: P2P disabled (fallback to host): post-probe coherent state reset failed\n";
        return false;
    }

    if (!force_on && host_ok && !(bar1_us < host_us * 0.90)) {
        std::fprintf(stderr,
                     "Hy4 GPU: P2P disabled (fallback to host): BAR1 RTT %.1f us vs host %.1f us on GPU %d <-> GPU %d "
                     "(host staging faster on this PCIe topology; pass --peer-p2p on to force)\n",
                     bar1_us, host_us, d.dev, peer_device);
        return false;
    }

    d.p2p_peer_abort_d = &peer_ctrl->abort_flag;
    d.p2p_peer_dev = peer_device;
    d.p2p_enabled = true;
    d.p2p_layer_count.fill(0);
    std::fprintf(stderr,
                 "Hy4 GPU: P2P active: BAR1 RTT %.1f us vs host %.1f us "
                 "(GPU %d <-> GPU %d%s, bidirectional PCIe P2P, BAR1 shader write + uncached VRAM doorbell; "
                 "%zu MiB main / %zu MiB peer)\n",
                 bar1_us, host_us, d.dev, peer_device,
                 (force_on && host_ok && !(bar1_us < host_us * 0.90)) ? ", forced --peer-p2p on" : "",
                 main_need >> 20, peer_need >> 20);
    return true;
}

void Engine::dispatch_peer_p2p(int il, hy4x::HipExl3Experts& peer_experts,
                               const hy4x::DeviceExpert* routes, const int* rows, const int* dst_slots,
                               int tokens, int count, float clamp) {
    auto& d = *impl;
    if (count < 1) return;
    if (!d.p2p_enabled || il < 0 || il >= NL)
        throw std::runtime_error("Hy4 GPU: invalid P2P dispatch");
    d.p2p_layer_count[size_t(il)] = count;
    peer_experts.enqueue_p2p(
        routes, rows, dst_slots,
        d.p2p_peer_xr_d + size_t(il) * MaxT * F, &d.p2p_peer_xr_seq_d[il], d.cur_step_gen,
        d.p2p_peer_abort_d,
        tokens, count, clamp,
        d.p2p_pkt_d + size_t(il) * Impl::kP2pPktBytes, &d.p2p_peer_done_d[il], d.cur_step_gen);
}
void Engine::sync() {
    auto& d = *impl;
    Dev guard(d.dev);
    check(hipStreamSynchronize(d.main), "complete the stream");
}
void Engine::download_parts(float* host, int count) {
    auto& d = *impl;
    Dev guard(d.dev);
    if (count < 0 || count > MaxT * Top) throw std::runtime_error("Hy4 GPU: download_parts() count");
    check(hipMemcpy(host, d.parts, size_t(count) * F * sizeof(float), hipMemcpyDeviceToHost), "download the parts");
}
void Engine::download_weights(float* host, int rows) {
    auto& d = *impl;
    Dev guard(d.dev);
    if (rows < 0 || rows > MaxT) throw std::runtime_error("Hy4 GPU: download_weights() rows");
    check(hipMemcpy(host, d.w_rt, size_t(rows) * Top * sizeof(float), hipMemcpyDeviceToHost), "download the router weights");
}

void Engine::forward(const Request& req, const MoEHost& moe) {
    auto& d = *impl;
    Dev guard(d.dev);
    const int n = req.n, pos0 = req.pos0;
    if (n < 1 || n > MaxTokens || d.nlayers == 0 || pos0 < 0)
        throw std::runtime_error("Hy4 GPU: forward() before set_layers(), or a bad step");
    if (size_t(pos0 + n) > d.sparse_cap) d.grow_sparse(size_t(pos0 + n));
    if ((pos0 + n) / Group > kScoresCap)
        throw std::runtime_error("Hy4 GPU: position " + std::to_string(pos0) + " is beyond the indexer's " +
                                 std::to_string(kScoresCap * Group) + " tokens");
    d.cur_n = n;
    for (int t = 0; t < n; ++t) {
        const int p = pos0 + t;
        int* swa = d.in_h->swa_plan[t];
        swa[0] = std::min(Window, p + 1);
        attention_plan(swa[0], 2, swa[2], swa[1]);
        swa[3] = 0;
        int* sp = d.in_h->sp_plan[t];
        const int g = p / Group;
        const bool gather = g > d.P.max_groups;
        sp[0] = gather ? d.P.max_groups * Group + (p % Group) + 1 : p + 1;
        attention_plan(sp[0], 4, sp[2], sp[1]);
        sp[3] = gather ? 1 : 0;
    }
    const bool use_db = d.doorbell_enabled && req.allow_doorbell && d.moe_worker.joinable() &&
                        (moe.dispatch || moe.collect);
    uint32_t gen = 0;
    struct DoorbellScope {
        Impl& d;
        uint32_t gen;
        bool settled = false;
        ~DoorbellScope() {
            if (!gen) return;
            if (!settled) {
                __atomic_store_n(&d.ctrl_h->abort_flag, 1u, __ATOMIC_RELEASE);
                while (d.worker_done_gen.load(std::memory_order_acquire) != gen) _mm_pause();
                (void)hipSetDevice(d.dev);
                (void)hipStreamSynchronize(d.main);
                (void)hipStreamSynchronize(d.moe_st);
                if (d.p2p_enabled && hipSetDevice(d.p2p_peer_dev) == hipSuccess) {
                    (void)hipDeviceSynchronize();
                    (void)hipSetDevice(d.dev);
                }
            }
            d.doorbell_active = false;
        }
    } db_scope{d, 0};

    uint32_t step_id = ++d.step_gen;
    if (step_id == 0) step_id = ++d.step_gen;
    d.cur_step_gen = step_id;
    d.p2p_layer_count.fill(0);
    if (use_db) {
        gen = step_id;
        __atomic_store_n(&d.ctrl_h->abort_flag, 0u, __ATOMIC_RELEASE);
        d.doorbell_active = true;
        db_scope.gen = gen;
        {
            std::lock_guard<std::mutex> lk(d.worker_mu);
            d.worker_n = n;
            d.worker_moe = moe;
            d.worker_exc = nullptr;
            d.worker_req_gen = gen;
        }
        d.worker_cv.notify_one();
    }

    check(hipMemcpyAsync(d.in_d, d.in_h, sizeof(Input), hipMemcpyHostToDevice, d.main), "copy the step's input");
    embed_init_kernel<<<dim3(unsigned(H / 256), unsigned(n)), 256, 0, d.main>>>(d.in_d, d.x);
    check(hipGetLastError(), "launch the embedding stream init");
    for (int il = 0; il < d.nlayers; ++il) d.layer(il, n, pos0, moe, gen);
    d.run_head(req);
    check(hipEventRecord(d.step_ev, d.main), "record step completion");
    if (use_db) {
        while (d.worker_done_gen.load(std::memory_order_acquire) != gen) _mm_pause();
    }
    const auto tt0 = std::chrono::steady_clock::now();
    while (hipEventQuery(d.step_ev) == hipErrorNotReady) _mm_pause();
    check(hipEventQuery(d.step_ev), "complete the step");
    if (use_db) {
        if (d.worker_exc) std::rethrow_exception(d.worker_exc);
        db_scope.settled = true;
        d.doorbell_active = false;
    }
    d.prof.tail_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
    ++d.prof.steps;
    Results& r = d.res;
    r = Results{};
    r.row_argmax = d.argmax_h;
    r.last_argmax = d.argmax_h;
    r.finite = d.finite_h;
    r.hidden = d.hidden_h;
    r.logits = d.logits_h;
    r.n_sel = d.nsel_h;
    r.sel = d.sel_h;
    r.kv_rows = d.kvrows_h;
}

const Results& Engine::results() const { return impl->res; }
Engine::StepProfile Engine::step_profile() const { return impl->prof; }
void Engine::reset_profile() { impl->prof = StepProfile{}; }

Engine::PrefillBind Engine::bind_prefill(size_t ensure_sparse_rows) {
    auto& d = *impl;
    Dev guard(d.dev);
    if (!d.arena || d.nlayers == 0) throw std::runtime_error("Hy4 GPU: bind_prefill() before set_layers()");
    if (ensure_sparse_rows > d.sparse_cap) d.grow_sparse(ensure_sparse_rows);
    if (ensure_sparse_rows / Group > kScoresCap)
        throw std::runtime_error("Hy4 GPU: prompt exceeds sparse indexer capacity");
    PrefillBind b;
    b.device = d.dev;
    b.eps = d.P.eps;
    b.hc_eps = d.P.hc_eps;
    b.hc_mag = d.P.hc_mag;
    b.route_scale = d.P.route_scale;
    b.max_groups = d.P.max_groups;
    b.layers = d.layers.data();
    b.nlayers = d.nlayers;
    b.head = d.head;
    b.swa = d.swa;
    b.sparse = d.sparse;
    b.kv_q8 = d.P.kv_q8;
    b.sparse_cap = d.sparse_cap;
    b.pooled = d.pooled;
    b.index_vg = d.index_vg;
    b.main_stream = d.main;
    b.side_stream = d.sh;
    return b;
}

void Engine::reset_kv() {
    auto& d = *impl;
    Dev guard(d.dev);
    if (d.index_vg) {
        check(hipMemsetAsync(d.index_vg, 0, kSparseLayers * 16 * 2 * I * sizeof(float), d.main),
              "reset GPU sparse indexer conv ring");
    }
    d.committed_source_pos = -1;
}

void Engine::finish_prefill_tail(const float* last_x_streams_dev, int last_pos,
                                 const int32_t* const* dfly_sel_dev, bool want_full_logits,
                                 int* out_argmax, float* out_logits, float* out_host_hidden) {
    auto& d = *impl;
    Dev guard(d.dev);
    hipStream_t st = d.main;
    check(hipMemcpyAsync(d.x, last_x_streams_dev, HC * H * sizeof(float), hipMemcpyDeviceToDevice, st),
          "copy final prefill stream state");
    ihc_reduce_norm_kernel<false><<<1, 256, 0, st>>>(
        d.x, d.head.mix_fn, d.head.mix_base, d.head.mix_scale, d.P.eps, d.P.hc_eps, d.P.hc_mag, d.head.norm, d.cur, nullptr);
    check(hipGetLastError(), "launch prefill head mix");
    if (d.dfly_ready) {
        check(hipMemcpyAsync(d.committed_hidden_d, d.cur, H * sizeof(float), hipMemcpyDeviceToDevice, st),
              "latch prefill committed hidden");
        const bool gather = (last_pos / Group) > d.P.max_groups;
        if (gather && dfly_sel_dev) {
            const int count = d.P.max_groups * Group + (last_pos % Group) + 1;
            for (int i = 0; i < kDflyLayers; ++i) {
                if (!dfly_sel_dev[i]) throw std::runtime_error("Hy4 GPU: missing DFly2 sparse selection at long prefill");
                check(hipMemcpyAsync(d.committed_sel_d + size_t(i) * kMaxSelected, dfly_sel_dev[i],
                                     size_t(count) * sizeof(int32_t), hipMemcpyDeviceToDevice, st),
                      "latch prefill committed sparse selection");
            }
        }
        d.committed_source_pos = last_pos;
    }
    if (out_host_hidden)
        check(hipMemcpyAsync(d.hidden_h, d.cur, H * sizeof(float), hipMemcpyDeviceToHost, st),
              "download prefill final hidden");
    had_in_kernel<<<dim3(unsigned(H / 128), 1), 128, 0, st>>>(d.cur, H, d.head.lm_head.suh, d.xh, H);
    check(hipGetLastError(), "launch prefill head transform");
    d.launch_dense_pre(d.head.lm_head, d.xh, H, d.logits, Vocab, 1, st, d.z);
    argmax_kernel<<<1, 1024, 0, st>>>(d.logits, Vocab, d.argmax_d, d.finite_d);
    check(hipGetLastError(), "launch prefill argmax");
    check(hipMemcpyAsync(d.argmax_h, d.argmax_d, sizeof(int32_t), hipMemcpyDeviceToHost, st), "download prefill argmax");
    check(hipMemcpyAsync(d.finite_h, d.finite_d, 1, hipMemcpyDeviceToHost, st), "download prefill finiteness");
    if (want_full_logits && out_logits)
        check(hipMemcpyAsync(d.logits_h, d.logits, Vocab * sizeof(float), hipMemcpyDeviceToHost, st),
              "download prefill logits");
    check(hipStreamSynchronize(st), "complete prefill tail");
    if (!d.finite_h[0]) throw std::runtime_error("Hy4 GPU: non-finite prefill logits");
    if (out_argmax) *out_argmax = d.argmax_h[0];
    if (want_full_logits && out_logits) std::memcpy(out_logits, d.logits_h, Vocab * sizeof(float));
    if (out_host_hidden) std::memcpy(out_host_hidden, d.hidden_h, H * sizeof(float));
}

int Engine::head_argmax(const float* hidden) {
    auto& d = *impl;
    Dev guard(d.dev);
    check(hipMemcpyAsync(d.cur, hidden, H * sizeof(float), hipMemcpyHostToDevice, d.main), "upload the hidden");
    had_in_kernel<<<dim3(unsigned(H / 128), 1), 128, 0, d.main>>>(d.cur, H, d.head.lm_head.suh, d.xh, H);
    check(hipGetLastError(), "launch the head transform");
    d.launch_dense_pre(d.head.lm_head, d.xh, H, d.logits, Vocab, 1, d.main, d.z);
    argmax_kernel<<<1, 1024, 0, d.main>>>(d.logits, Vocab, d.argmax_d, d.finite_d);
    check(hipGetLastError(), "launch the argmax");
    check(hipMemcpyAsync(d.argmax_h, d.argmax_d, sizeof(int), hipMemcpyDeviceToHost, d.main), "download the argmax");
    check(hipStreamSynchronize(d.main), "complete the head");
    return d.argmax_h[0];
}

uint8_t* Engine::alloc_dfly_block(size_t bytes, size_t min_free_after) {
    auto& d = *impl;
    Dev guard(d.dev);
    if (d.dfly_weight_block) throw std::runtime_error("Hy4 GPU: DFly2 weights allocated twice");
    const size_t free0 = free_bytes();
    if (bytes + min_free_after > free0)
        throw std::runtime_error("Hy4 GPU: DFly2 weights (" + std::to_string(bytes >> 20) +
                                 " MiB) do not fit on device " + std::to_string(d.dev) + " above the " +
                                 std::to_string(min_free_after >> 20) + " MiB VRAM reserve (" +
                                 std::to_string(free0 >> 20) + " MiB free)");
    check(hipMalloc(reinterpret_cast<void**>(&d.dfly_weight_block), bytes), "allocate DFly2 weights");
    d.dfly_weight_bytes = bytes;
    return d.dfly_weight_block;
}

const uint8_t* Engine::upload_dfly_slice(uint8_t*& cursor, size_t& left, const void* host, size_t bytes) {
    auto& d = *impl;
    Dev guard(d.dev);
    const size_t aligned = (bytes + 255u) & ~size_t(255u);
    if (!cursor || aligned > left)
        throw std::runtime_error("Hy4 GPU: DFly2 weight block overflow");
    uint8_t* dst = cursor;
    cursor += aligned;
    left -= aligned;
    check(hipMemcpy(dst, host, bytes, hipMemcpyHostToDevice), "upload DFly2 slice");
    return dst;
}

void Engine::set_dfly(const DflyIn& dfly_in, const uint8_t* embed_bf16_host, size_t embed_bytes,
                      void (*embed_fallback)(void* ctx, int64_t token, float* out), void* embed_ctx,
                      size_t min_free_after) {
    auto& d = *impl;
    Dev guard(d.dev);
    if (!d.arena) throw std::runtime_error("Hy4 GPU: set_dfly() before set_layers()");
    if (d.dfly_ready) throw std::runtime_error("Hy4 GPU: set_dfly() called twice");
    d.dfly = dfly_in;
    d.embed_fallback_fn = embed_fallback;
    d.embed_fallback_ctx = embed_ctx;

    auto plan_check = [&](Lin& L, bool side) {
        if (!L.trellis) throw std::runtime_error("Hy4 GPU: missing DFly2 linear");
        Engine::plan_linear(L);
        const size_t need = size_t(L.parts) * L.nj * 16 * MaxT;
        if (side ? (need > d.z_sh_floats_cap) : (need > d.z_floats_cap))
            throw std::runtime_error("Hy4 GPU: DFly2 linear exceeds Engine scratch capacity");
    };
    for (int i = 0; i < kDflyLayers; ++i) {
        DflyLayerIn& L = d.dfly.layers[size_t(i)];
        if (L.target_sparse_index < 0 || L.target_sparse_index >= kSparseLayers)
            throw std::runtime_error("Hy4 GPU: invalid DFly2 target sparse layer index");
        plan_check(L.q_a, false);
        plan_check(L.q_b, false);
        plan_check(L.kv_a, false);
        plan_check(L.gate, true);
        plan_check(L.out, false);
        plan_check(L.mlp_gate, false);
        plan_check(L.mlp_up, false);
        plan_check(L.mlp_down, false);
        if (size_t(L.q_a.parts) * (L.q_a.nj + L.kv_a.nj) * 16 * MaxT > d.z_floats_cap ||
            2 * size_t(L.mlp_gate.parts) * kDflyFfn * MaxT > d.z_floats_cap)
            throw std::runtime_error("Hy4 GPU: DFly2 paired linears exceed Engine scratch capacity");
    }
    plan_check(d.dfly.eh_proj, false);
    plan_check(d.dfly.hc_gate, false);
    plan_check(d.dfly.hc_up, false);
    plan_check(d.dfly.hc_down, false);
    if (2 * size_t(d.dfly.hc_gate.parts) * H > d.z_floats_cap)
        throw std::runtime_error("Hy4 GPU: DFly2 hidden_correction exceeds Engine scratch capacity");

    for (int pass = 0; pass < 2; ++pass) {
        size_t offset = 0;
        auto place = [&](void*& field, size_t bytes) {
            const size_t at = offset;
            offset += (bytes + 255u) & ~size_t(255u);
            if (pass == 1) field = d.dfly_state_d + at;
        };
#define DBUF(field, count)                                              \
    {                                                                   \
        void* p = nullptr;                                              \
        place(p, (count) * sizeof(*d.field));                           \
        if (pass == 1) d.field = reinterpret_cast<decltype(d.field)>(p); \
    }
        DBUF(dfly_a, MaxT * H);
        DBUF(dfly_b, MaxT * H);
        DBUF(dfly_s1, MaxT * H);
        DBUF(dfly_xn, MaxT * H);
        DBUF(dfly_cat, 2 * H);
        DBUF(committed_hidden_d, H);
        DBUF(dfly_h0_d, H);
        DBUF(dfly_dkv, MaxT * kv8::row_words(d.P.kv_q8));
        DBUF(committed_sel_d, kDflyLayers * kMaxSelected);
        DBUF(dfly_drafts_d, MaxT);
        DBUF(dfly_in_d, 1);
#undef DBUF
        if (pass == 0) {
            d.dfly_state_bytes = offset + 256;
            check(hipMalloc(reinterpret_cast<void**>(&d.dfly_state_d), d.dfly_state_bytes), "allocate DFly2 state");
        }
    }
    check(hipHostMalloc(reinterpret_cast<void**>(&d.dfly_in_h), sizeof(DflyRoundIn), hipHostMallocPortable),
          "allocate DFly2 pinned round input");
    std::memset(d.dfly_in_h, 0, sizeof(DflyRoundIn));

    // Map token embeddings for zero-VRAM GPU gather (0 host syncs across the entire draft round).
    d.tok_bf16_dev = nullptr;
    d.embed_mode = "host-fallback";
    if (embed_bf16_host && embed_bytes == size_t(Vocab) * H * sizeof(uint16_t)) {
        const long pg = hy4_platform::page_size();
        const size_t page = pg > 0 ? size_t(pg) : 4096u;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(embed_bf16_host);
        const uintptr_t base = addr & ~(page - 1u);
        const size_t reg_len = ((addr + embed_bytes + page - 1u) & ~(page - 1u)) - base;
        unsigned int flags = hipHostRegisterPortable | hipHostRegisterMapped;
#ifdef hipHostRegisterReadOnly
        flags |= hipHostRegisterReadOnly;
#endif
        if (hipHostRegister(reinterpret_cast<void*>(base), reg_len, flags) == hipSuccess) {
            void* dev_base = nullptr;
            if (hipHostGetDevicePointer(&dev_base, reinterpret_cast<void*>(base), 0) == hipSuccess) {
                d.tok_reg_base = reinterpret_cast<void*>(base);
                d.tok_bf16_dev = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(dev_base) + (addr - base));
                d.embed_mode = "mapped-mmap";
            } else {
                (void)hipGetLastError();
                (void)hipHostUnregister(reinterpret_cast<void*>(base));
            }
        } else {
            (void)hipGetLastError();
        }
        if (!d.tok_bf16_dev) {
            if (hipHostMalloc(reinterpret_cast<void**>(&d.tok_pinned_h), embed_bytes,
                              hipHostMallocPortable | hipHostMallocMapped) == hipSuccess) {
                void* dev_ptr = nullptr;
                if (hipHostGetDevicePointer(&dev_ptr, d.tok_pinned_h, 0) == hipSuccess) {
                    constexpr size_t kChunk = 1u << 20;
                    const size_t chunks = (embed_bytes + kChunk - 1u) / kChunk;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                    for (size_t c = 0; c < chunks; ++c) {
                        const size_t off = c * kChunk;
                        const size_t len = std::min(kChunk, embed_bytes - off);
                        std::memcpy(d.tok_pinned_h + off, embed_bf16_host + off, len);
                    }
                    d.tok_bf16_dev = static_cast<const uint16_t*>(dev_ptr);
                    d.embed_mode = "mapped-pinned";
                } else {
                    (void)hipGetLastError();
                    (void)hipHostFree(d.tok_pinned_h);
                    d.tok_pinned_h = nullptr;
                }
            } else {
                (void)hipGetLastError();
            }
        }
    }

    const size_t free_after = free_bytes();
    if (free_after < min_free_after)
        throw std::runtime_error("Hy4 GPU: DFly2 left " + std::to_string(free_after >> 20) +
                                 " MiB free on device " + std::to_string(d.dev) + ", below the " +
                                 std::to_string(min_free_after >> 20) + " MiB reserve");
    d.dfly_ready = true;
}

bool Engine::has_dfly() const { return impl->dfly_ready; }
size_t Engine::dfly_device_bytes() const { return impl->dfly_weight_bytes + impl->dfly_state_bytes; }
const char* Engine::dfly_embed_mode() const { return impl->embed_mode; }

void Engine::commit_draft_source(int pos0, int source_row) {
    auto& d = *impl;
    if (!d.dfly_ready) return;
    if (source_row < 0 || source_row >= d.cur_n)
        throw std::runtime_error("Hy4 GPU: commit_draft_source() source_row out of range");
    Dev guard(d.dev);
    const int source_pos = pos0 + source_row;
    check(hipMemcpyAsync(d.committed_hidden_d, d.cur + size_t(source_row) * H, H * sizeof(float),
                         hipMemcpyDeviceToDevice, d.main), "latch committed target hidden");
    const bool gather = (source_pos / Group) > d.P.max_groups;
    if (gather) {
        const int count = d.P.max_groups * Group + (source_pos % Group) + 1;
        for (int i = 0; i < kDflyLayers; ++i) {
            const int si = d.dfly.layers[size_t(i)].target_sparse_index;
            const int32_t* src = d.selected + (size_t(si) * MaxT + size_t(source_row)) * kMaxSelected;
            check(hipMemcpyAsync(d.committed_sel_d + size_t(i) * kMaxSelected, src, size_t(count) * sizeof(int32_t),
                                 hipMemcpyDeviceToDevice, d.main), "latch committed sparse selection");
        }
    }
    d.committed_source_pos = source_pos;
}

void Engine::propose_dfly(int anchor_token, int pos0, int width, int64_t* out_drafts,
                          float* debug_step0_hidden,
                          void (*on_launched)(void*), void* on_launched_ctx) {
    auto& d = *impl;
    if (!d.dfly_ready) throw std::runtime_error("Hy4 GPU: propose_dfly() before set_dfly()");
    if (width < 2 || width > MaxTokens || anchor_token < 0 || anchor_token >= Vocab)
        throw std::runtime_error("Hy4 GPU: invalid propose_dfly() arguments");
    if (pos0 < 1 || d.committed_source_pos != pos0 - 1)
        throw std::runtime_error("Hy4 GPU: propose_dfly() committed target tap is missing or stale");
    Dev guard(d.dev);
    hipStream_t st = d.main;

    const int source_pos = pos0 - 1;
    const bool gather = (source_pos / Group) > d.P.max_groups;
    const int n_hist = gather ? (d.P.max_groups * Group + (source_pos % Group) + 1) : (source_pos + 1);

    d.dfly_in_h->n_hist = n_hist;
    d.dfly_in_h->anchor_token = anchor_token;
    d.dfly_in_h->mask_token = int(d.dfly.mask_token);
    int max_s = 1;
    for (int j = 0; j < width; ++j) {
        const double p = double(pos0 + j);
        for (int r = 0; r < R / 2; ++r) {
            const double ang = p * std::pow(kDflyTheta, -double(r) / double(R / 2));
            d.dfly_in_h->rope[j][0][r][0] = float(std::cos(ang));
            d.dfly_in_h->rope[j][0][r][1] = float(std::sin(ang));
        }
        const int n_keys = n_hist + j + 1;
        int splits = 1, per = n_keys;
        attention_plan(n_keys, 4, splits, per);
        d.dfly_in_h->plan[j][0] = n_keys;
        d.dfly_in_h->plan[j][1] = per;
        d.dfly_in_h->plan[j][2] = splits;
        d.dfly_in_h->plan[j][3] = gather ? 1 : 0;
        max_s = std::max(max_s, splits);
    }
    size_t upload_in_bytes = offsetof(DflyRoundIn, anchor_embed);
    if (!d.tok_bf16_dev) {
        if (!d.embed_fallback_fn) throw std::runtime_error("Hy4 GPU: missing DFly2 embedding fallback");
        d.embed_fallback_fn(d.embed_fallback_ctx, anchor_token, d.dfly_in_h->anchor_embed);
        d.embed_fallback_fn(d.embed_fallback_ctx, d.dfly.mask_token, d.dfly_in_h->mask_embed);
        upload_in_bytes = sizeof(DflyRoundIn);
    }
    check(hipMemcpyAsync(d.dfly_in_d, d.dfly_in_h, upload_in_bytes, hipMemcpyHostToDevice, st),
          "upload DFly2 round input");

    // Slot 0 fusion + mask slots
    dfly_slot0_prep_kernel<<<unsigned(width), 256, 0, st>>>(
        d.dfly_in_d, d.tok_bf16_dev, d.committed_hidden_d, d.dfly.enorm, d.dfly.hnorm, d.dfly.eps,
        d.dfly_a, d.dfly_b, d.dfly_cat);
    check(hipGetLastError(), "launch DFly2 slot0 prep");
    d.launch_dense(d.dfly.eh_proj, d.dfly_cat, 2 * H, d.att, H, 1, st, d.z);
    dfly_fuse_slot0_kernel<<<unsigned(H / 256), 256, 0, st>>>(d.dfly_a, d.att, d.dfly.mtp_gate);
    check(hipGetLastError(), "launch DFly2 slot0 fuse");

    // 5 gated-MLA + dense-MLP layers
    constexpr int hq = kDflyHeads * (NoR + R);
    constexpr int hk = kDflyHeads * Kr;
    constexpr int hv = kDflyHeads * V;
    for (int il = 0; il < kDflyLayers; ++il) {
        const DflyLayerIn& L = d.dfly.layers[size_t(il)];
        dfly_pre_attn_norm_kernel<<<unsigned(width), 256, 0, st>>>(
            d.dfly_a, d.dfly_b, d.dfly_s1, d.dfly_xn, L.input_ln, d.dfly.eps);
        check(hipGetLastError(), "launch DFly2 pre-attn norm");

        const uint32_t e = d.attn_cursor++ % kEventRing;
        check(hipEventRecord(d.attn_ev[e], st), "record DFly2 attn norm");
        check(hipStreamWaitEvent(d.sh, d.attn_ev[e], 0), "order DFly2 output gate");
        d.launch_dense(L.gate, d.dfly_xn, H, d.gate, hv, width, d.sh, d.z_sh);
        check(hipEventRecord(d.gate_ev[e], d.sh), "record DFly2 output gate");

        if (L.q_a.parts == L.kv_a.parts && L.q_a.tiles_per_part == L.kv_a.tiles_per_part &&
            L.q_a.bits == L.kv_a.bits && L.q_a.frac == L.kv_a.frac) {
            d.launch_dense_pair(L.q_a, L.kv_a, d.dfly_xn, H, d.z,
                                d.z + size_t(L.q_a.parts) * (L.q_a.nj * 16) * MaxT,
                                d.qr, Qr, d.kv, 640, width, st);
        } else {
            d.launch_dense(L.q_a, d.dfly_xn, H, d.qr, Qr, width, st, d.z);
            d.launch_dense(L.kv_a, d.dfly_xn, H, d.kv, 640, width, st, d.z);
        }
        norm_kernel<<<unsigned(width), 256, 0, st>>>(d.qr, L.q_ln, Qr, d.dfly.eps);
        check(hipGetLastError(), "launch DFly2 q_ln");
        d.launch_dense(L.q_b, d.qr, Qr, d.q, hq, width, st, d.z);

        if (d.P.kv_q8)
            kv_norm_rope_kernel<true><<<unsigned(width), 256, 0, st>>>(
                d.kv, L.kv_ln, d.dfly.eps, &d.dfly_in_d->rope[0][0][0][0], nullptr, d.dfly_dkv, MaxT,
                -1, 0, 0, d.q, kDflyHeads, hq);
        else
            kv_norm_rope_kernel<><<<unsigned(width), 256, 0, st>>>(
                d.kv, L.kv_ln, d.dfly.eps, &d.dfly_in_d->rope[0][0][0][0], nullptr, d.dfly_dkv, MaxT,
                -1, 0, 0, d.q, kDflyHeads, hq);
        check(hipGetLastError(), "launch DFly2 kv/q rope");

        d.q8<NoR, false, false>(L.k_b, kDflyHeads, d.q, NoR + R, nullptr, 0, nullptr, d.qa, Kr, width, st);

        const uint16_t* tcache = d.sparse + size_t(L.target_sparse_index) * d.sparse_cap * kv8::row_words(d.P.kv_q8);
        const int32_t* tsel = gather ? (d.committed_sel_d + size_t(il) * kMaxSelected) : nullptr;
        if (d.P.kv_q8) {
            kv8::pack_queries<<<dim3(unsigned(kDflyHeads), unsigned(width)), 256, 0, st>>>(d.qa, hk, kDflyHeads, d.qa8);
            attn_partial_kernel<false, true, true>
                <<<dim3(unsigned(max_s), unsigned(kDflyHeads), unsigned(width)), 256, 0, st>>>(
                    d.q, hq, d.qa, hk, tcache, tsel, &d.dfly_in_d->plan[0][0], 0, d.ws, kDflyHeads, kMaxSplits,
                    d.qa8, d.dfly_dkv, n_hist);
        } else
            dfly_attn_partial_kernel<<<dim3(unsigned(max_s), unsigned(kDflyHeads), unsigned(width)), 256, 0, st>>>(
                d.q, hq, d.qa, hk, tcache, tsel, d.dfly_dkv, &d.dfly_in_d->plan[0][0], n_hist, d.ws, kDflyHeads, kMaxSplits);
        check(hipGetLastError(), "launch DFly2 attention");
        if (d.P.kv_q8)
            attn_merge_kernel<true><<<dim3(unsigned(kDflyHeads), unsigned(width)), 256, 0, st>>>(
                d.ws, &d.dfly_in_d->plan[0][0], kDflyHeads, kMaxSplits, L.sinks, d.accum, hk);
        else
            attn_merge_kernel<><<<dim3(unsigned(kDflyHeads), unsigned(width)), 256, 0, st>>>(
                d.ws, &d.dfly_in_d->plan[0][0], kDflyHeads, kMaxSplits, L.sinks, d.accum, hk);
        check(hipGetLastError(), "launch DFly2 attention merge");

        check(hipStreamWaitEvent(st, d.gate_ev[e], 0), "wait for DFly2 output gate");
        d.q8<Kr, true, false>(L.v_b, kDflyHeads, d.accum, Kr, d.gate, hv, nullptr, d.v, V, width, st);
        d.launch_dense(L.out, d.v, hv, d.att, H, width, st, d.z);

        dfly_post_attn_kernel<<<unsigned(width), 256, 0, st>>>(
            d.att, L.post_proj_norm, d.dfly_s1, d.dfly_b, d.cur, L.post_ln, d.dfly.eps);
        check(hipGetLastError(), "launch DFly2 post-attn");

        d.launch_dense_pair(L.mlp_gate, L.mlp_up, d.cur, H, d.z,
                            d.z + size_t(L.mlp_gate.parts) * kDflyFfn * MaxT,
                            d.a0, kDflyFfn, d.b0, kDflyFfn, width, st);
        swiglu_kernel<<<dim3(unsigned(kDflyFfn / 256), unsigned(width)), 256, 0, st>>>(d.a0, d.b0, d.a0, kDflyFfn);
        check(hipGetLastError(), "launch DFly2 SwiGLU");
        d.launch_dense(L.mlp_down, d.a0, kDflyFfn, d.dfly_a, H, width, st, d.z);
    }

    // Final norm across the block
    dfly_final_norm_kernel<<<unsigned(width), 256, 0, st>>>(d.dfly_a, d.dfly_b, d.dfly.final_norm, d.dfly.eps);
    check(hipGetLastError(), "launch DFly2 final norm");

    // Left-to-right greedy walk with hidden_correction and Target's lm_head (zero host syncs when mapped)
    for (int step = 0; step < width - 1; ++step) {
        if (!d.tok_bf16_dev && step > 0) {
            int32_t prev = 0;
            check(hipMemcpyAsync(&prev, d.dfly_drafts_d + (step - 1), sizeof(int32_t), hipMemcpyDeviceToHost, st),
                  "read fallback draft id");
            check(hipStreamSynchronize(st), "sync fallback draft id");
            d.embed_fallback_fn(d.embed_fallback_ctx, prev, d.dfly_in_h->anchor_embed);
            check(hipMemcpyAsync(d.dfly_in_d->anchor_embed, d.dfly_in_h->anchor_embed, H * sizeof(float),
                                 hipMemcpyHostToDevice, st), "upload fallback embed");
        }
        dfly_hc_prep_kernel<<<1, 256, 0, st>>>(
            d.dfly_a + size_t(step + 1) * H, d.tok_bf16_dev,
            step == 0 ? nullptr : (d.dfly_drafts_d + (step - 1)), anchor_token, d.dfly_in_d->anchor_embed,
            d.dfly.hc_hidden_norm, d.dfly.hc_embed_norm, d.dfly.eps, d.dfly_cat);
        check(hipGetLastError(), "launch DFly2 hc prep");

        d.launch_dense_pair(d.dfly.hc_gate, d.dfly.hc_up, d.dfly_cat, 2 * H, d.z,
                            d.z + size_t(d.dfly.hc_gate.parts) * H, d.a0, H, d.b0, H, 1, st);
        swiglu_kernel<<<dim3(unsigned(H / 256), 1), 256, 0, st>>>(d.a0, d.b0, d.a0, H);
        check(hipGetLastError(), "launch DFly2 hc SwiGLU");
        d.launch_dense(d.dfly.hc_down, d.a0, H, d.att, H, 1, st, d.z);

        add_had_in_kernel<<<dim3(unsigned(H / 128), 1), 128, 0, st>>>(
            d.dfly_a + size_t(step + 1) * H, d.att, d.head.lm_head.suh, d.xh,
            (step == 0 && debug_step0_hidden) ? d.dfly_h0_d : nullptr);
        check(hipGetLastError(), "launch DFly2 hc add+had");

        d.launch_dense_pre(d.head.lm_head, d.xh, H, d.logits, Vocab, 1, st, d.z);
        argmax_kernel<<<1, 1024, 0, st>>>(d.logits, Vocab, d.dfly_drafts_d + step, d.finite_d + step);
        check(hipGetLastError(), "launch DFly2 argmax");
    }

    check(hipMemcpyAsync(d.argmax_h, d.dfly_drafts_d, size_t(width - 1) * sizeof(int32_t), hipMemcpyDeviceToHost, st),
          "download DFly2 drafts");
    check(hipMemcpyAsync(d.finite_h, d.finite_d, size_t(width - 1), hipMemcpyDeviceToHost, st),
          "download DFly2 finiteness");
    if (debug_step0_hidden)
        check(hipMemcpyAsync(d.hidden_h, d.dfly_h0_d, H * sizeof(float), hipMemcpyDeviceToHost, st),
              "download DFly2 step0 hidden");
    check(hipEventRecord(d.dfly_ev, st), "record DFly2 completion");
    if (on_launched) {
        on_launched(on_launched_ctx);
        check(hipSetDevice(d.dev), "select device after DFly2 callback");
    }
    while (hipEventQuery(d.dfly_ev) == hipErrorNotReady) _mm_pause();
    check(hipEventQuery(d.dfly_ev), "complete DFly2 round");

    for (int s = 0; s < width - 1; ++s) {
        if (!d.finite_h[s]) throw std::runtime_error("Hy4 GPU: DFly2 produced non-finite logits");
        out_drafts[s] = d.argmax_h[s];
    }
    if (debug_step0_hidden) std::memcpy(debug_step0_hidden, d.hidden_h, H * sizeof(float));
}

// =====================================================================================================
//  --self-test-hip
// =====================================================================================================
bool self_test(int device) {
    try {
        Dev guard(device);
        hipStream_t st = nullptr;
        check(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "create a stream");
        struct Stream {
            hipStream_t s;
            ~Stream() { (void)hipStreamDestroy(s); }
        } stream{st};
        uint64_t seed = 0x243F6A8885A308D3ull;
        auto next = [&] { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return seed >> 11; };
        struct Block {
            void* p = nullptr;
            Block() = default;
            Block(Block&& o) noexcept : p(o.p) { o.p = nullptr; }
            Block& operator=(Block&& o) noexcept {
                if (this != &o) {
                    if (p) (void)hipFree(p);
                    p = o.p;
                    o.p = nullptr;
                }
                return *this;
            }
            ~Block() {
                if (p) (void)hipFree(p);
            }
        };
        std::deque<Block> blocks;
        auto alloc = [&](size_t bytes) {
            Block b;
            check(hipMalloc(&b.p, bytes), "self-test allocation");
            blocks.emplace_back(std::move(b));
            return blocks.back().p;
        };
        auto upload = [&](const void* host, size_t bytes) {
            void* p = alloc(bytes);
            check(hipMemcpy(p, host, bytes, hipMemcpyHostToDevice), "self-test upload");
            return p;
        };
        const auto rel_error = [](const float* a, const float* b, size_t n) {
            double err = 0, nrm = 0;
            for (size_t i = 0; i < n; ++i) {
                const double d = double(a[i]) - double(b[i]);
                err += d * d;
                nrm += double(b[i]) * double(b[i]);
            }
            return std::sqrt(err / std::max(nrm, 1e-300));
        };

        // ---- dense fdot2: K5, K3 and K3.5 against the scalar CPU decode ----
        double worst_dense = 0;
        for (const int twice_rate : {10, 6, 7}) {
            const int bits = twice_rate / 2, frac = twice_rate % 2;
            const int ki = bits == 5 ? 40 : 56, nj = 40, k = ki * 16, n = nj * 16, out = bits == 5 ? 576 : n;
            std::vector<uint16_t> trellis(size_t(ki) * nj * 8 * twice_rate), suh(size_t(ki) * 16), svh(size_t(nj) * 16);
            for (auto& w : trellis) w = uint16_t(next());
            for (auto& v : suh) v = kernels::f16_from_f32(float(int(next() % 49) + 8) / 32.f);
            for (auto& v : svh) v = kernels::f16_from_f32(float(int(next() % 49) + 8) / 32.f);
            Lin L;
            L.ki = ki;
            L.nj = nj;
            L.bits = bits;
            L.frac = frac;
            L.out = out;
            Engine::plan_linear(L);
            L.trellis = static_cast<const uint16_t*>(upload(trellis.data(), trellis.size() * 2));
            L.suh = static_cast<const uint16_t*>(upload(suh.data(), suh.size() * 2));
            L.svh = static_cast<const uint16_t*>(upload(svh.data(), svh.size() * 2));
            std::vector<float> x(size_t(MaxT) * k), ref(size_t(MaxT) * n), y(size_t(MaxT) * n), first(size_t(out), 0.f);
            std::vector<uint16_t> x16(x.size());
            for (float& v : x) v = float(int(next() % 1025) - 512) / 256.f;
            for (size_t i = 0; i < x.size(); ++i) x16[i] = kernels::f16_from_f32(x[i]);
            kernels::cpu::exl3_folded_gemv(trellis.data(), ki, nj, bits, kernels::cpu::Exl3Codebook::Mul1, suh.data(),
                                           svh.data(), x16.data(), MaxT, ref.data(), frac);
            const float* x_d = static_cast<const float*>(upload(x.data(), x.size() * sizeof(float)));
            float* zb = static_cast<float*>(alloc(size_t(L.parts) * MaxT * n * sizeof(float)));
            float* yb = static_cast<float*>(alloc(size_t(MaxT) * n * sizeof(float)));
            double worst = 0;
            for (const int tokens : {1, 2, 4, 8}) {
                dispatch_dense<true>(L, x_d, k, zb, tokens, st);
                dense_postscale_kernel<<<dim3(unsigned((nj * 16 + 127) / 128), unsigned(tokens)), 128, 0, st>>>(
                    zb, nullptr, L, L, yb, n, nullptr, 0);
                check(hipGetLastError(), "self-test dense launch");
                check(hipStreamSynchronize(st), "self-test dense");
                check(hipMemcpy(y.data(), yb, size_t(tokens) * n * sizeof(float), hipMemcpyDeviceToHost), "self-test read");
                for (int t = 0; t < tokens; ++t)
                    worst = std::max(worst, rel_error(y.data() + size_t(t) * n, ref.data() + size_t(t) * n, size_t(out)));
                if (tokens == 1) std::copy_n(y.begin(), out, first.begin());
                if (tokens == 8 && std::memcmp(y.data(), first.data(), size_t(out) * sizeof(float)) != 0)
                    throw std::runtime_error("self-test: a dense row depends on the token count of its call");
            }
            // the pre-transformed path (the vocabulary head's) against the same reference
            float* xh_d = static_cast<float*>(alloc(sizeof(float) * k));
            had_in_kernel<<<dim3(unsigned(k / 128), 1), 128, 0, st>>>(x_d, k, L.suh, xh_d, k);
            dispatch_dense<false>(L, xh_d, k, zb, 1, st);
            dense_postscale_kernel<<<dim3(unsigned((nj * 16 + 127) / 128), 1), 128, 0, st>>>(
                zb, nullptr, L, L, yb, n, nullptr, 0);
            check(hipGetLastError(), "self-test dense launch");
            check(hipStreamSynchronize(st), "self-test dense");
            check(hipMemcpy(y.data(), yb, size_t(n) * sizeof(float), hipMemcpyDeviceToHost), "self-test read");
            worst = std::max(worst, rel_error(y.data(), ref.data(), size_t(out)));
            std::cerr << "Hy4 GPU self-test: dense fdot2 K" << bits + 0.5 * frac << " " << k << "x" << out << " (stored " << n << ", "
                      << L.parts << " partitions), 1/2/4/8 rows against the scalar CPU decode: worst relative L2 " << worst
                      << "; row 0 of the 1-row call and of the 8-row call are the same bits\n";
            worst_dense = std::max(worst_dense, worst);
        }

        // ---- the planar Q8_0 sdot4 kernel against a scalar reference (the gate and bias epilogues too) ----
        double worst_q8 = 0;
        auto q8_case = [&](int rows, int cols, bool gate, bool bias, const char* name) {
            const int nb = cols / 32, T = 3;
            std::vector<uint8_t> planar(Engine::q8_bytes(rows, cols));
            std::vector<int8_t> codes(size_t(rows) * cols);
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < nb; ++b) {
                    const uint16_t sc = kernels::f16_from_f32(float(int(next() % 49) + 8) / 32.f);
                    std::memcpy(planar.data() + size_t(rows) * cols + (size_t(r) * nb + b) * 2, &sc, 2);
                    for (int j = 0; j < 32; ++j) {
                        const int8_t c = int8_t(int(next() % 255) - 127);
                        codes[size_t(r) * cols + size_t(b) * 32 + j] = c;
                        planar[size_t(r) * cols + size_t(b) * 32 + j] = uint8_t(c);
                    }
                }
            }
            std::vector<float> x(size_t(T) * cols), gatev(gate ? size_t(T) * rows : 0), biasv(bias ? size_t(rows) : 0);
            for (float& v : x) v = float(int(next() % 1201) - 600) / 200.f;
            for (float& v : gatev) v = float(int(next() % 801) - 400) / 50.f;
            for (float& v : biasv) v = float(int(next() % 801) - 400) / 100.f;
            std::vector<uint8_t> xq(size_t(T) * (cols + nb * 2));
            for (int t = 0; t < T; ++t)
                quantize_q8_row(x.data() + size_t(t) * cols, cols, xq.data() + size_t(t) * (cols + nb * 2),
                                 reinterpret_cast<uint16_t*>(xq.data() + size_t(t) * (cols + nb * 2) + cols));
            std::vector<float> ref(size_t(T) * rows);
            for (int t = 0; t < T; ++t) {
                const int8_t* xc = reinterpret_cast<const int8_t*>(xq.data() + size_t(t) * (cols + nb * 2));
                const uint16_t* xs = reinterpret_cast<const uint16_t*>(xq.data() + size_t(t) * (cols + nb * 2) + cols);
                for (int r = 0; r < rows; ++r) {
                    float acc = 0.f;
                    for (int b = 0; b < nb; ++b) {
                        const uint16_t ws = *reinterpret_cast<const uint16_t*>(planar.data() + size_t(rows) * cols + (size_t(r) * nb + b) * 2);
                        int dot = 0;                                  // the kernel's: two scales x the int8 dot of the block
                        for (int j = 0; j < 32; ++j)
                            dot += int(codes[size_t(r) * cols + size_t(b) * 32 + j]) * int(xc[size_t(b) * 32 + j]);
                        acc = std::fma(kernels::f32_from_f16(ws) * kernels::f32_from_f16(xs[b]), float(dot), acc);
                    }
                    if (gate) acc *= 1.f / (1.f + std::exp(-gatev[size_t(t) * rows + r]));
                    if (bias) acc += biasv[size_t(r)];
                    ref[size_t(t) * rows + r] = acc;
                }
            }
            const uint8_t* w_d = static_cast<const uint8_t*>(upload(planar.data(), planar.size()));
            const float* x_d = static_cast<const float*>(upload(x.data(), x.size() * 4));
            const float* g_d = gate ? static_cast<const float*>(upload(gatev.data(), gatev.size() * 4)) : nullptr;
            const float* b_d = bias ? static_cast<const float*>(upload(biasv.data(), biasv.size() * 4)) : nullptr;
            float* y_d = static_cast<float*>(alloc(ref.size() * 4));
            const dim3 grid(unsigned((rows + 15) / 16), unsigned(T), 1);
            if (cols == 192)
                q8_gemv_kernel<192, false, false><<<grid, 256, 0, st>>>(w_d, 1, rows, x_d, cols, nullptr, 0, nullptr, y_d, rows, T);
            else if (gate)
                q8_gemv_kernel<512, true, false><<<grid, 256, 0, st>>>(w_d, 1, rows, x_d, cols, g_d, rows, nullptr, y_d, rows, T);
            else
                q8_gemv_kernel<1536, false, true><<<grid, 256, 0, st>>>(w_d, 1, rows, x_d, cols, nullptr, 0, b_d, y_d, rows, T);
            check(hipGetLastError(), "self-test Q8_0 launch");
            check(hipStreamSynchronize(st), "self-test Q8_0");
            std::vector<float> y(ref.size());
            check(hipMemcpy(y.data(), y_d, ref.size() * 4, hipMemcpyDeviceToHost), "self-test read");
            const double rel = rel_error(y.data(), ref.data(), ref.size());
            std::cerr << "Hy4 GPU self-test: planar Q8_0 sdot4 [" << rows << " x " << cols << "]" << (gate ? ", gated" : "")
                      << (bias ? ", biased" : "") << " (" << name << "), 3 rows against the scalar reference: relative L2 "
                      << rel << '\n';
            worst_q8 = std::max(worst_q8, rel);
        };
        q8_case(64, 192, false, false, "k_b");
        q8_case(48, 512, true, false, "v_b");
        q8_case(96, 1536, false, true, "ekv");

        // ---- the MLA attention against a scalar online softmax with the sink ----
        double worst_attn = 0;
        auto attn_case = [&](bool swa, const char* name) {
            const int heads = 4, nk = swa ? 512 : 300, pos = swa ? 1000 : nk - 1;
            std::vector<float> q(size_t(heads) * (NoR + R)), qa(size_t(heads) * Kr), sinks(size_t(heads), 0.f);
            for (float& v : q) v = float(int(next() % 2001) - 1000) / 250.f;
            for (float& v : qa) v = float(int(next() % 2001) - 1000) / 250.f;
            for (float& v : sinks) v = float(int(next() % 401) - 200) / 100.f;
            std::vector<uint16_t> kv(size_t(swa ? kSwaRing : nk) * (Kr + R));
            for (auto& v : kv) v = kernels::f16_from_f32(float(int(next() % 2001) - 1000) / 1000.f);
            auto f16 = [](float v) { return kernels::f32_from_f16(kernels::f16_from_f32(v)); };
            std::vector<float> ref(size_t(heads) * Kr);
            for (int h = 0; h < heads; ++h) {
                float hi = sinks[size_t(h)];
                std::vector<float> sc(size_t(nk), 0.f);
                for (int i = 0; i < nk; ++i) {
                    const int slot = swa ? (pos - nk + 1 + i) % kSwaRing : i;
                    const uint16_t* krow = kv.data() + size_t(slot) * (Kr + R);
                    float s = 0.f;
                    for (int d = 0; d < Kr; ++d) s += kernels::f32_from_f16(krow[d]) * f16(qa[size_t(h) * Kr + d]);
                    for (int d = 0; d < R; ++d) s += kernels::f32_from_f16(krow[Kr + d]) * f16(q[size_t(h) * (NoR + R) + NoR + d]);
                    sc[size_t(i)] = s / 16.f;
                    hi = std::max(hi, sc[size_t(i)]);
                }
                float sum = std::exp(sinks[size_t(h)] - hi);
                std::vector<float> acc(size_t(Kr), 0.f);
                for (int i = 0; i < nk; ++i) {
                    const float a = std::exp(sc[size_t(i)] - hi);
                    sum += a;
                    const uint16_t* krow = kv.data() + size_t(swa ? (pos - nk + 1 + i) % kSwaRing : i) * (Kr + R);
                    for (int d = 0; d < Kr; ++d) acc[size_t(d)] += a * kernels::f32_from_f16(krow[d]);
                }
                for (int d = 0; d < Kr; ++d) ref[size_t(h) * Kr + d] = acc[size_t(d)] / sum;
            }
            const float* q_d = static_cast<const float*>(upload(q.data(), q.size() * 4));
            const float* qa_d = static_cast<const float*>(upload(qa.data(), qa.size() * 4));
            const uint16_t* kv_d = static_cast<const uint16_t*>(upload(kv.data(), kv.size() * 2));
            const float* sinks_d = static_cast<const float*>(upload(sinks.data(), sinks.size() * 4));
            float* ws_d = static_cast<float*>(alloc(sizeof(float) * heads * kMaxSplits * (Kr + 2)));
            float* acc_d = static_cast<float*>(alloc(ref.size() * 4));
            int plan[4];
            plan[0] = nk;
            attention_plan(nk, 4, plan[2], plan[1]);
            plan[3] = 0;
            int* plan_d = static_cast<int*>(upload(plan, sizeof plan));
            if (swa)
                attn_partial_kernel<true><<<dim3(unsigned(plan[2]), unsigned(heads), 1), 256, 0, st>>>(q_d, NoR + R, qa_d, Kr, kv_d, nullptr, plan_d, pos, ws_d, heads, kMaxSplits);
            else
                attn_partial_kernel<false><<<dim3(unsigned(plan[2]), unsigned(heads), 1), 256, 0, st>>>(q_d, NoR + R, qa_d, Kr, kv_d, nullptr, plan_d, pos, ws_d, heads, kMaxSplits);
            attn_merge_kernel<><<<dim3(unsigned(heads), 1), 256, 0, st>>>(ws_d, plan_d, heads, kMaxSplits, sinks_d, acc_d, Kr);
            check(hipGetLastError(), "self-test attention launch");
            check(hipStreamSynchronize(st), "self-test attention");
            std::vector<float> got(ref.size());
            check(hipMemcpy(got.data(), acc_d, ref.size() * 4, hipMemcpyDeviceToHost), "self-test read");
            const double rel = rel_error(got.data(), ref.data(), ref.size());
            std::cerr << "Hy4 GPU self-test: MLA attention " << name << ", " << heads << " heads, " << nk << " keys in "
                      << plan[2] << " splits, against the scalar softmax with the sink: relative L2 " << rel << '\n';
            worst_attn = std::max(worst_attn, rel);

            const int rows = swa ? kSwaRing : nk;
            std::vector<float> kv_f32(kv.size());
            std::transform(kv.begin(), kv.end(), kv_f32.begin(), kernels::f32_from_f16);
            const auto* kv_src = static_cast<const float*>(upload(kv_f32.data(), kv_f32.size() * sizeof(float)));
            auto* kv_q8 = static_cast<uint16_t*>(alloc(size_t(rows) * sizeof(kv8::Row)));
            auto* q_q8 = static_cast<kv8::Row*>(alloc(size_t(heads) * sizeof(kv8::Row)));
            pack_kv_test_rows<<<unsigned(rows), 256, 0, st>>>(kv_src, kv_q8);
            kv8::pack_queries<<<unsigned(heads), 256, 0, st>>>(qa_d, heads * Kr, heads, q_q8);
            if (swa)
                attn_partial_kernel<true, true><<<dim3(unsigned(plan[2]), unsigned(heads), 1), 256, 0, st>>>(
                    q_d, NoR + R, qa_d, Kr, kv_q8, nullptr, plan_d, pos, ws_d, heads, kMaxSplits, q_q8);
            else
                attn_partial_kernel<false, true><<<dim3(unsigned(plan[2]), unsigned(heads), 1), 256, 0, st>>>(
                    q_d, NoR + R, qa_d, Kr, kv_q8, nullptr, plan_d, pos, ws_d, heads, kMaxSplits, q_q8);
            attn_merge_kernel<true><<<unsigned(heads), 256, 0, st>>>(ws_d, plan_d, heads, kMaxSplits, sinks_d, acc_d, Kr);
            check(hipGetLastError(), "self-test rotated Q8_0 attention launch");
            check(hipStreamSynchronize(st), "self-test rotated Q8_0 attention");
            check(hipMemcpy(got.data(), acc_d, ref.size() * 4, hipMemcpyDeviceToHost), "self-test Q8_0 read");
            const double q8_rel = rel_error(got.data(), ref.data(), ref.size());
            std::cerr << "Hy4 GPU self-test: rotated Q8_0 MLA " << name << ", relative L2 " << q8_rel << '\n';
            if (!(q8_rel < 0.035)) throw std::runtime_error("rotated Q8_0 MLA differs from the FP16 reference");
        };
        attn_case(false, "(direct rows)");
        attn_case(true, "(the sliding ring)");

        // ---- the sparse top-k selection against hy4.cpp's rule, with plenty of exact ties ----
        {
            const int g = 1500, maxg = 511, pos = g * Group + 2;
            std::vector<float> pooled(size_t(g) * I), qi(size_t(IH) * I), wi(size_t(IH), 0.f);
            for (float& v : pooled) v = float(int(next() % 17) - 8);
            for (float& v : qi) v = float(int(next() % 17) - 8);
            for (float& v : wi) v = (next() & 1) ? 1.f : -1.f;
            std::vector<int> scores(size_t(g), 0);
            size_t ties = 0;
            for (int i = 0; i < g; ++i) {
                int s = 0;
                for (int h = 0; h < IH; ++h) {
                    int d = 0;
                    for (int k = 0; k < I; ++k) d += int(pooled[size_t(i) * I + k]) * int(qi[size_t(h) * I + k]);
                    s += std::max(0, d) * int(wi[size_t(h)]);
                }
                scores[size_t(i)] = s;
            }
            std::vector<int> order(size_t(g), 0);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + maxg, order.end(), [&](int a, int b) {
                return scores[size_t(a)] == scores[size_t(b)] ? a < b : scores[size_t(a)] > scores[size_t(b)];
            });
            order.resize(size_t(maxg));
            std::sort(order.begin(), order.end());
            std::vector<int32_t> want;
            for (int s : order)
                for (int c = 0; c < Group; ++c) want.push_back(s * Group + c);
            for (int c = 0; c <= pos % Group; ++c) want.push_back(g * Group + c);
            const int threshold = scores[size_t(order.back())];
            for (int s : scores) ties += s == threshold;
            float* qi_d = static_cast<float*>(upload(qi.data(), qi.size() * 4));
            const float* pooled_d = static_cast<const float*>(upload(pooled.data(), pooled.size() * 4));
            const float* wi_d = static_cast<const float*>(upload(wi.data(), wi.size() * 4));
            std::vector<float> rope(size_t(R), 0.f);   // no rotation: every pair's cos 1, sin 0
            for (int j = 0; j < R / 2; ++j) rope[size_t(2 * j)] = 1.f;
            const float* rope_d = static_cast<const float*>(upload(rope.data(), rope.size() * 4));
            float* scores_d = static_cast<float*>(alloc(sizeof(float) * kScoresCap));
            int32_t* sel_d = static_cast<int32_t*>(alloc(sizeof(int32_t) * kMaxSelected));
            int* nsel_d = static_cast<int*>(alloc(sizeof(int)));
            sparse_select_kernel<<<1, 1024, 0, st>>>(qi_d, wi_d, rope_d, pooled_d, pos, maxg, scores_d, sel_d, nsel_d, IH * I);
            check(hipGetLastError(), "self-test selection launch");
            check(hipStreamSynchronize(st), "self-test selection");
            std::vector<int32_t> got(size_t(kMaxSelected), 0);
            int nsel = 0;
            check(hipMemcpy(got.data(), sel_d, sizeof(int32_t) * kMaxSelected, hipMemcpyDeviceToHost), "self-test read");
            check(hipMemcpy(&nsel, nsel_d, sizeof(int), hipMemcpyDeviceToHost), "self-test read");
            const bool same = nsel == int(want.size()) && std::equal(want.begin(), want.end(), got.begin());
            std::cerr << "Hy4 GPU self-test: sparse top-" << maxg << " of " << g << " groups (" << ties
                      << " at the threshold) with the partial group: " << (same ? "identical to" : "DIFFERS from")
                      << " the reference rule\n";
            if (!same) throw std::runtime_error("self-test: the sparse selection differs from the reference rule");
        }

        // ---- DFly2 cross+causal MLA attention + raw-residual skip (S1 = A + B, B = S1 + norm(O)) ----
        {
            const int heads = 4, n_hist = 260, width = 4;
            std::vector<float> q(size_t(width) * heads * (NoR + R)), qa(size_t(width) * heads * Kr), sinks(size_t(heads), 0.f);
            for (float& v : q) v = float(int(next() % 2001) - 1000) / 250.f;
            for (float& v : qa) v = float(int(next() % 2001) - 1000) / 250.f;
            for (float& v : sinks) v = float(int(next() % 401) - 200) / 100.f;
            std::vector<uint16_t> t_kv(size_t(n_hist) * (Kr + R)), d_kv(size_t(width) * (Kr + R));
            for (auto& v : t_kv) v = kernels::f16_from_f32(float(int(next() % 2001) - 1000) / 1000.f);
            for (auto& v : d_kv) v = kernels::f16_from_f32(float(int(next() % 2001) - 1000) / 1000.f);
            auto f16 = [](float v) { return kernels::f32_from_f16(kernels::f16_from_f32(v)); };
            std::vector<float> ref(size_t(width) * heads * Kr, 0.f);
            int plan[4 * 4]{};
            int max_s = 1;
            for (int row = 0; row < width; ++row) {
                const int nk = n_hist + row + 1;
                plan[row * 4 + 0] = nk;
                attention_plan(nk, 4, plan[row * 4 + 2], plan[row * 4 + 1]);
                plan[row * 4 + 3] = 0;
                max_s = std::max(max_s, plan[row * 4 + 2]);
                for (int h = 0; h < heads; ++h) {
                    float hi = sinks[size_t(h)];
                    std::vector<float> sc(size_t(nk), 0.f);
                    for (int i = 0; i < nk; ++i) {
                        const uint16_t* krow = i < n_hist ? (t_kv.data() + size_t(i) * (Kr + R))
                                                          : (d_kv.data() + size_t(i - n_hist) * (Kr + R));
                        float s = 0.f;
                        for (int d0 = 0; d0 < Kr; ++d0)
                            s += kernels::f32_from_f16(krow[d0]) * f16(qa[(size_t(row) * heads + h) * Kr + d0]);
                        for (int d0 = 0; d0 < R; ++d0)
                            s += kernels::f32_from_f16(krow[Kr + d0]) *
                                 f16(q[(size_t(row) * heads + h) * (NoR + R) + NoR + d0]);
                        sc[size_t(i)] = s / 16.f;
                        hi = std::max(hi, sc[size_t(i)]);
                    }
                    float sum = std::exp(sinks[size_t(h)] - hi);
                    std::vector<float> acc(size_t(Kr), 0.f);
                    for (int i = 0; i < nk; ++i) {
                        const float a = std::exp(sc[size_t(i)] - hi);
                        sum += a;
                        const uint16_t* krow = i < n_hist ? (t_kv.data() + size_t(i) * (Kr + R))
                                                          : (d_kv.data() + size_t(i - n_hist) * (Kr + R));
                        for (int d0 = 0; d0 < Kr; ++d0) acc[size_t(d0)] += a * kernels::f32_from_f16(krow[d0]);
                    }
                    for (int d0 = 0; d0 < Kr; ++d0)
                        ref[(size_t(row) * heads + h) * Kr + d0] = acc[size_t(d0)] / sum;
                }
            }
            const float* q_d = static_cast<const float*>(upload(q.data(), q.size() * 4));
            const float* qa_d = static_cast<const float*>(upload(qa.data(), qa.size() * 4));
            const uint16_t* tkv_d = static_cast<const uint16_t*>(upload(t_kv.data(), t_kv.size() * 2));
            const uint16_t* dkv_d = static_cast<const uint16_t*>(upload(d_kv.data(), d_kv.size() * 2));
            const float* sinks_d = static_cast<const float*>(upload(sinks.data(), sinks.size() * 4));
            const int* plan_d = static_cast<const int*>(upload(plan, sizeof plan));
            float* ws_d = static_cast<float*>(alloc(sizeof(float) * width * heads * kMaxSplits * (Kr + 2)));
            float* acc_d = static_cast<float*>(alloc(ref.size() * 4));
            dfly_attn_partial_kernel<<<dim3(unsigned(max_s), unsigned(heads), unsigned(width)), 256, 0, st>>>(
                q_d, heads * (NoR + R), qa_d, heads * Kr, tkv_d, nullptr, dkv_d, plan_d, n_hist, ws_d, heads, kMaxSplits);
            attn_merge_kernel<><<<dim3(unsigned(heads), unsigned(width)), 256, 0, st>>>(
                ws_d, plan_d, heads, kMaxSplits, sinks_d, acc_d, heads * Kr);
            check(hipGetLastError(), "self-test DFly2 attention launch");
            check(hipStreamSynchronize(st), "self-test DFly2 attention");
            std::vector<float> got(ref.size());
            check(hipMemcpy(got.data(), acc_d, ref.size() * 4, hipMemcpyDeviceToHost), "self-test read");
            const double rel_dfly_attn = rel_error(got.data(), ref.data(), ref.size());
            std::cerr << "Hy4 GPU self-test: DFly2 cross+causal MLA attention (" << n_hist << " target + " << width
                      << " causal keys): relative L2 " << rel_dfly_attn << '\n';
            worst_attn = std::max(worst_attn, rel_dfly_attn);
        }

        if (worst_dense >= 2e-3) throw std::runtime_error("self-test: the dense fdot2 kernel is not the scalar decode");
        if (worst_q8 >= 2e-3) throw std::runtime_error("self-test: the Q8_0 kernel is not its reference");
        if (worst_attn >= 2e-3) throw std::runtime_error("self-test: the attention is not the scalar softmax");
        std::cout << "Hy4 GPU self-test: dense fdot2, planar Q8_0 sdot4, MLA attention, DFly2 cross+causal MLA and sparse selection passed\n";
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Hy4 GPU self-test: " << e.what() << '\n';
        return false;
    }
}

} // namespace strata::hy4g
