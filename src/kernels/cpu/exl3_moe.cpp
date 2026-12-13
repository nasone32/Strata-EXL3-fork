// src/kernels/cpu/exl3_moe.cpp - the EXL3 CPU expert tier (B1): VNNI MoE kernels for mul1
// trellis, ported from exllamav3's exllamav3_ext/cpu/moe_mul1.cpp (turboderp/exllamav3).
//
// The port keeps the reference's kernel bodies and schedule verbatim (they are measured and
// cross-tier bit-exact); what changed for Strata:
//   - no torch: layers are raw pointers into the mmap'd safetensors, registered on an
//     Exl3CpuMoe instance (include/strata/kernels/cpu/exl3_moe.hpp)
//   - the reference's Python loader repacks trellis tensors into the banded layout at load
//     time; here a bounded LRU cache repacks per (layer, expert) on first use, because a full
//     second copy of every routed expert would be ~45 GiB
//   - Strata env names (STRATA_EXL3_CPU_*), silu-only activation, no bias, unweighted output
//     rows (the caller's combine applies router weights, like the GGUF CPU pool)
//   - the pool never pins worker 0 (the calling thread): Strata's session loop owns it
//
// Everything below the x86-64 guard is a no-op stub on other ISAs.

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)

#include "strata/kernels/cpu/exl3_moe.hpp"
#include "strata/platform/aux_cpus.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <chrono>
#include <functional>
#include <limits>
#include <list>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#else
// min/max macro suppression is handled globally (-DNOMINMAX): this TU uses std::min/max throughout
#include <intrin.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#pragma comment(lib, "Synchronization.lib")   // WaitOnAddress / WakeByAddressAll (Pool)
#endif

#include <immintrin.h>

// CPU MoE expert GEMM for mul1 EXL3 tensors.
//
// The mul1 codebook is affine in a byte-sum: w(s) = (bytesum(s * 0x83DCD12D) - 510) * k_inv with
// k_inv = fp16(0x1eee). With int8 activations x8 and one scale q per input row:
//   sum_k w_kn x_k = k_inv * q * ( sum_k bytesum(s_kn * M) * x8_k  -  510 * sum_k x8_k )
// and bytesum(s*M) * x8 is exactly one AVX-512 VNNI vpdpbusd per 16 weights (unsigned operand =
// product bytes, signed operand = the int8 activation replicated x4; u8*s8 word products stay
// below 2^15, which makes the operand order load-bearing). Accuracy matches the GPU int8-GEMV
// mode-2 class (~0.9% per-call output RMS). i32 accumulators are safe for k up to ~8192.
//
// On the AVX2 and AVX-512BW tiers (no VNNI) the byte-sum is emulated with vpmaddubsw, whose i16 pair
// sums saturate once an activation is inside the pair. The accumulate therefore keeps the pair x-free:
// sum the product bytes once per k-row into i16 pair-sums <= 510, then multiply by x with one
// vpmaddwd per token row. +-127 activations, bit-exact vs the masked accumulate it replaces,
// ~2x its throughput (measured on Zen 3 + Zen 5).
//
// State extraction uses compile-time (bits, row) index tables for vpermt2var plus immediate
// funnel shifts. The GEMV streams k-major with a contiguous band of output tiles held in
// register accumulators per worker, so cold expert weights are read near-sequentially from
// DRAM (measured 3.4x over per-output-column traversal on cold stacks).
//
// No generic lambdas inside target-attributed functions (GCC does not let lambdas inherit the
// target), hence the recursive-template row unrolling.

namespace strata::kernels::cpu {
namespace {

constexpr uint32_t MUL1_MULT = 0x83DCD12Du;
constexpr float HAD_SCALE = 0.088388347648f;
constexpr int MAX_M = 4;

// int8 activations resolve a row in steps of 1/127 of its largest element. A row that is a few large
// elements over many small ones (inputs with a dominant component shared by all tokens, which the
// rotation confines to the blocks it lives in) loses the small ones altogether, and with them what
// tells one token from the next. Such a row is carried as two int8 rows, the high and low part of a
// 15-bit value, whose GEMV outputs add up (see prepare_rows, fold_rows). A chunk of MAX_M tokens
// therefore takes up to MAX_SLOTS GEMV rows, the ones past MAX_M in a second pass over the weights
constexpr int MAX_SLOTS = 2 * MAX_M;
constexpr int WIDE_LEVELS = 127 * 128;
// A row goes wide when more than 1 / WIDE_ZERO_DIV of its activations would round to zero
constexpr int WIDE_ZERO_DIV = 16;

#if (defined(__GNUC__) && !defined(_MSC_VER)) || defined(__clang__)
#define M1_TARGET_AVX2 __attribute__((target("avx2,fma,f16c")))
#define M1_TARGET_BW __attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
#define M1_TARGET_VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
#define M1_TARGET_VBMI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,f16c")))
#define M1_ALWAYS_INLINE __attribute__((always_inline)) inline
// Out of line and never specialized per call site: GCC's constant-propagated clones of the
// transform helpers contract their multiplies and adds differently, so the same input would
// round differently through the decode and batched paths
#ifdef __clang__
#define M1_NOINLINE __attribute__((noinline))
#else
#define M1_NOINLINE __attribute__((noipa))
#endif
#else
#define M1_TARGET_AVX2
#define M1_TARGET_BW
#define M1_TARGET_VNNI
#define M1_TARGET_VBMI
#define M1_ALWAYS_INLINE __forceinline
#define M1_NOINLINE __declspec(noinline)
#endif

inline void cpu_pause()
{
#ifdef __linux__
    __builtin_ia32_pause();
#else
    _mm_pause();
#endif
}

// IEEE 754 binary16 -> float (exact), the reference's c10::Half conversion
inline float f16_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t man = h & 0x3ffu;
    if (exp == 0)
    {
        if (man == 0) return reinterpret_cast<const float&>(sign);
        // subnormal: normalize
        uint32_t e = 0;
        uint32_t m = man;
        while ((m & 0x400u) == 0) { m <<= 1; ++e; }
        const uint32_t bits = sign | ((127 - 15 - e + 1) << 23) | ((m & 0x3ffu) << 13);
        return reinterpret_cast<const float&>(bits);
    }
    if (exp == 0x1fu)
    {
        const uint32_t bits = sign | 0x7f800000u | (man << 13);
        return reinterpret_cast<const float&>(bits);
    }
    const uint32_t bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    return reinterpret_cast<const float&>(bits);
}

inline float mul1_k_inv()
{
    // fp16 0x1eee
    static const float v = f16_to_f32(uint16_t(0x1eee));
    return v;
}

// -------------------------------------------------------------------------------------------
//   Format tables
// -------------------------------------------------------------------------------------------

// Matches tensor-core permutation baked into by EXL3 tile storage format
constexpr std::array<uint16_t, 256> make_tc_perm()
{
    std::array<uint16_t, 256> p{};
    #pragma unroll
    for (int t = 0; t < 32; ++t)
    {
        const int r0 = (t % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
        const int c0 = t / 4, c1 = c0 + 8;
        p[t * 8 + 0] = r0 * 16 + c0; p[t * 8 + 1] = r1 * 16 + c0;
        p[t * 8 + 2] = r2 * 16 + c0; p[t * 8 + 3] = r3 * 16 + c0;
        p[t * 8 + 4] = r0 * 16 + c1; p[t * 8 + 5] = r1 * 16 + c1;
        p[t * 8 + 6] = r2 * 16 + c1; p[t * 8 + 7] = r3 * 16 + c1;
    }
    return p;
}

constexpr std::array<uint16_t, 256> make_tc_perm_inv()
{
    std::array<uint16_t, 256> inv{};
    const auto perm = make_tc_perm();
    for (int i = 0; i < 256; ++i) inv[perm[i]] = i;
    return inv;
}

// Bitrate of a tile: `bits` per weight, or bits + 0.5 with `hb` (the half-integer rates 1.5 / 2.5 / 3.5,
// where consecutive states advance bits and bits + 1 alternately). In half-bit units:
constexpr int rate_k2(int bits, bool hb) { return 2 * bits + (hb ? 1 : 0); }
// Packed size of one 256-weight tile, in u16 and in u32 words
constexpr int tile_u16(int bits, bool hb) { return 8 * rate_k2(bits, hb); }
constexpr int tile_words32(int bits, bool hb) { return 4 * rate_k2(bits, hb); }
// End of state t's 16-bit window in the tile's bit ring, biased by one ring length so the start
// stays non-negative
constexpr int state_end(int bits, bool hb, int t)
{
    return (((t + 1) * rate_k2(bits, hb)) >> 1) + 128 * rate_k2(bits, hb);
}
// Rows (2p, 2p + 1) hold consecutive states, even then odd: the odd row sits this many bits on
constexpr int pair_delta(int bits, bool hb) { return bits + (hb ? 1 : 0); }

template <int bits, bool hb, int row, bool second_word>
constexpr std::array<int32_t, 16> make_row_indices()
{
    std::array<int32_t, 16> idx{};
    const auto inv = make_tc_perm_inv();
    constexpr int words32 = tile_words32(bits, hb);
    for (int col = 0; col < 16; ++col) {
        const int t = inv[row * 16 + col];
        const int b1 = state_end(bits, hb, t);
        const int b0 = b1 - 16;
        idx[col] = (second_word ? (b1 - 1) / 32 : b0 / 32) % words32;
    }
    return idx;
}

template <int bits, bool hb, int row, bool second_word>
constexpr uint16_t make_row_himask()
{
    uint16_t mask = 0;
    const auto idx = make_row_indices<bits, hb, row, second_word>();
    for (int col = 0; col < 16; ++col)
        if (idx[col] >= 32) mask |= uint16_t(1) << col;
    return mask;
}

template <int bits, bool hb, int row>
constexpr int row_shift(int col)
{
    const auto inv = make_tc_perm_inv();
    const int t = inv[row * 16 + col];
    const int b1 = state_end(bits, hb, t);
    return ((b1 - 1) / 32 + 1) * 32 - b1;
}

inline uint32_t load_u32_(const uint16_t* ptr, int index)
{
    uint32_t v;
    std::memcpy(&v, ptr + index * 2, sizeof(v));
    return v;
}

template <int bits, bool hb>
inline uint16_t decode_state_scalar(const uint16_t* packed, int t_offset)
{
    constexpr int words32 = tile_words32(bits, hb);
    const int b1 = state_end(bits, hb, t_offset);
    const int b0 = b1 - 16;
    const int shift = ((b1 - 1) / 32 + 1) * 32 - b1;
    const uint64_t merged = (static_cast<uint64_t>(load_u32_(packed, (b0 / 32) % words32)) << 32) |
                            load_u32_(packed, ((b1 - 1) / 32) % words32);
    return static_cast<uint16_t>(merged >> shift);
}

inline float decode_mul1_scalar(uint16_t state)
{
    const uint32_t x = static_cast<uint32_t>(state) * MUL1_MULT;
    const int sum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24);
    return (static_cast<float>(sum) - 510.0f) * mul1_k_inv();
}

// -------------------------------------------------------------------------------------------
//   ISA dispatch
// -------------------------------------------------------------------------------------------

// Declared early: the transforms below select on it. Vbmi = Vnni + AVX512-VBMI (Zen4+, Ice
// Lake+); kept as a separate tier because Cascade/Cooper Lake have VNNI without VBMI. Bw =
// AVX-512F/BW/VL without VNNI (Skylake-SP/X): the dword kernel with the AVX2-style accumulate.
enum class Isa { Scalar, Avx2, Bw, Vnni, Vbmi };

Isa detect_isa()
{
    Isa hw;
#if defined(__GNUC__) && defined(__linux__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma"))
    {
        if (__builtin_cpu_supports("avx512vnni"))
            hw = __builtin_cpu_supports("avx512vbmi") ? Isa::Vbmi : Isa::Vnni;
        else
            hw = Isa::Bw;
    }
    else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        hw = Isa::Avx2;
    else
        hw = Isa::Scalar;
#else
    // __builtin_cpu_supports checks OS state-saving internally; this branch must do it by hand:
    // CPUID feature bits report hardware capability only, so without OSXSAVE + XCR0 checks a
    // hypervisor/OS that doesn't context-switch YMM/ZMM state would pass detection and fault at
    // the first vector instruction. FMA (leaf 1) mirrors the Linux branch's avx2+fma gate.
    int l0[4];
    __cpuid(l0, 0);
    if (l0[0] < 7)
    {
        hw = Isa::Scalar;
    }
    else
    {
        int l1[4];
        __cpuid(l1, 1);
        const bool osxsave = (l1[2] & (1u << 27)) != 0;
        const bool fma = (l1[2] & (1u << 12)) != 0;
        const uint64_t xcr0 = osxsave ? _xgetbv(0) : 0;
        const bool ymm_os = (xcr0 & 0x06) == 0x06;          // XMM + YMM state
        const bool zmm_os = (xcr0 & 0xe6) == 0xe6;          // + opmask, ZMM_Hi256, Hi16_ZMM
        int info[4];
        __cpuidex(info, 7, 0);
        const bool avx512 = (info[1] & (1u << 16)) && (info[1] & (1u << 30)) && (info[1] & (1u << 31));
        const bool vnni = (info[2] & (1u << 11)) != 0;
        const bool vbmi = (info[2] & (1u << 1)) != 0;
        const bool avx2 = (info[1] & (1u << 5)) != 0;
        hw = (avx512 && fma && zmm_os) ? (vnni ? (vbmi ? Isa::Vbmi : Isa::Vnni) : Isa::Bw)
           : (avx2 && fma && ymm_os)    ? Isa::Avx2
           :                              Isa::Scalar;
    }
#endif

    // STRATA_EXL3_CPU_MAX_ISA=scalar|avx2|bw|vnni|vbmi: cap detection at a lower tier for
    // testing (e.g. exercising the AVX2 path on AVX512-VNNI hardware). Never upgrades past
    // what the CPU actually supports; an unrecognized value is ignored.
    if (const char* e = std::getenv("STRATA_EXL3_CPU_MAX_ISA"))
    {
        std::string s(e);
        for (char& c : s) c = (char) std::tolower((unsigned char) c);
        Isa cap;
        if (s == "scalar") cap = Isa::Scalar;
        else if (s == "avx2") cap = Isa::Avx2;
        else if (s == "bw" || s == "avx512bw") cap = Isa::Bw;
        else if (s == "vnni" || s == "avx512") cap = Isa::Vnni;
        else if (s == "vbmi") cap = Isa::Vbmi;
        else return hw;
        if (cap < hw) hw = cap;
    }
    return hw;
}

const Isa g_isa = []{ return detect_isa(); }();

// Packed-layout rule for one trellis rate under the runtime ISA tier (see the header and
// exl3_moe.hpp): band-8 feeds the AVX-512 band kernels (bw/vnni/vbmi share the structure; K8
// is exempt, it routes to the dword kernel which gains nothing); band-2 + planar feeds the
// AVX2 avx2_swz2 kernel; scalar and half rates on AVX2 stay native.
int swizzle_group(double K)
{
    const int bits = static_cast<int>(K);
    if (g_isa >= Isa::Bw) return bits != 8 ? 8 : 0;
    if (g_isa == Isa::Avx2) return K == bits && bits >= 1 && bits <= 8 ? 2 : 0;
    return 0;
}

int planar_layout(double K)
{
    return g_isa == Isa::Avx2 && swizzle_group(K) == 2 ? 1 : 0;
}

}  // namespace
}  // namespace strata::kernels::cpu

namespace strata::kernels::cpu {
namespace {

// -------------------------------------------------------------------------------------------
//   Transforms
// -------------------------------------------------------------------------------------------

void hadamard_128_scalar(float* v)
{
    #pragma unroll
    for (int width = 1; width < 128; width *= 2)
        #pragma unroll
        for (int base = 0; base < 128; base += 2 * width)
            #pragma unroll
            for (int i = 0; i < width; ++i) {
                const float a = v[base + i];
                const float b = v[base + width + i];
                v[base + i] = a + b;
                v[base + width + i] = a - b;
            }
}

M1_TARGET_AVX2
void hadamard_128_avx2(float* v)
{
    __m256 r[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + i * 8);

    // width 1: butterfly within adjacent pairs
    #pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        const __m256 t = _mm256_permute_ps(r[i], 0b10110001);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b10101010);
    }

    // width 2: butterfly between 64-bit pairs
    #pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        const __m256 t = _mm256_permute_ps(r[i], 0b01001110);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11001100);
    }

    // width 4: butterfly between 128-bit halves
    #pragma unroll
    for (int i = 0; i < 16; ++i)
    {
        const __m256 t = _mm256_permute2f128_ps(r[i], r[i], 0x01);
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11110000);
    }

    // widths 8..64: whole-register butterflies
    #pragma unroll
    for (int width = 1; width < 16; width *= 2)
        #pragma unroll
        for (int base = 0; base < 16; base += 2 * width)
            #pragma unroll
            for (int i = 0; i < width; ++i)
            {
                const __m256 a = r[base + i];
                const __m256 b = r[base + width + i];
                r[base + i] = _mm256_add_ps(a, b);
                r[base + width + i] = _mm256_sub_ps(a, b);
            }

    #pragma unroll
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + i * 8, r[i]);
}

inline void hadamard_128(float* v)
{
    if (g_isa != Isa::Scalar) hadamard_128_avx2(v);
    else                      hadamard_128_scalar(v);
}

// -------------------------------------------------------------------------------------------
//   Prepared input (per GEMV, per chunk)
// -------------------------------------------------------------------------------------------

struct MoeCpuMatrix
{
    const uint16_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    int k;
    int n;
    int bits;               // bits per weight, integer part
    int hb = 0;             // half-integer rate: bits + 0.5
    // Packed trellis layout (the repack cache's band order; swz is re-derived from the rate
    // and the ISA tier, never trusted from the caller). Tile (kt, nt) stored at
    // (nt/g) * tiles_k * g + kt * g + nt % g, so each banded kernel's tile group reads as one
    // sequential k-stream; on the AVX2 tier (g = 2) the tile dwords are additionally
    // planar-repacked (dword w at 8 * (w % bits) + w / bits), which is part of the g = 2
    // contract, not a separate flag.
    int swz = 0;
};

struct PreparedIn
{
    float* tin;         // m x k, transformed fp32 (scalar kernel)
    int32_t* splat32;   // m x k, int8 activation replicated x4
    // m x k, x8 (two's-complement, read as i16) in BOTH 16-bit slots of the dword. AVX2
    // bytesum-first accumulate: the product-byte pair sums (b0+b1, b2+b3, each <= 510) are
    // formed once per k-row with x OUTSIDE the pair (so no saturation at full +-127), then a
    // single vpmaddwd per token row against this pattern returns bytesum*x as one i32.
    // Bit-exact reassociation of the same integer sum: 4 ops/row + 4 shared, vs 16 (masked)
    // or 12 (activation-split). VNNI/VBMI ignore.
    int32_t* splat_dup;
    float q[MAX_SLOTS];
    int32_t sum_x8[MAX_SLOTS];
    // GEMV rows in use, and where each token's row (or pair of rows) starts
    int rows;
    uint8_t slot[MAX_M];
    uint8_t wide[MAX_M];
};

// STRATA_EXL3_CPU_WIDE=0: plain int8 activations for every row (testing)
const bool g_wide_rows = []{
    const char* e = std::getenv("STRATA_EXL3_CPU_WIDE");
    return !(e && e[0] == '0');
}();

M1_TARGET_AVX2
float row_absmax_avx2(const float* dst, int k)
{
    __m256 vmax = _mm256_setzero_ps();
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < k; i += 8)
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign, _mm256_loadu_ps(dst + i)));
    alignas(32) float mx[8];
    _mm256_store_ps(mx, vmax);
    float amax = 0.0f;
    for (int i = 0; i < 8; ++i) amax = std::max(amax, mx[i]);
    return amax;
}

M1_TARGET_AVX2
inline int32_t hsum_epi32_avx2(__m256i v)
{
    alignas(32) int32_t sm[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(sm), v);
    return sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
}

// Both activation layouts of one int8 row (see PreparedIn)
M1_TARGET_AVX2
inline void store_x8_avx2(__m256i v, int32_t* splat, int32_t* splat_dup)
{
    const __m256i b = _mm256_and_si256(v, _mm256_set1_epi32(0xff));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(splat), _mm256_mullo_epi32(b, _mm256_set1_epi32(0x01010101)));
    // x in both 16-bit slots: the low 16 bits of v are already the two's-complement i16
    // activation; replicate into the high slot
    if (splat_dup)
    {
        const __m256i low16 = _mm256_and_si256(v, _mm256_set1_epi32(0xffff));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(splat_dup),
            _mm256_or_si256(low16, _mm256_slli_epi32(low16, 16)));
    }
}

// A row as two int8 rows, k apart in splat / splat_dup: the value in steps of amax / WIDE_LEVELS,
// split into a high part in steps of 128 and the remainder
M1_TARGET_AVX2
void quantize_row_wide_avx2(const float* dst, int32_t* splat, int32_t* splat_dup,
    int k, float amax, float* q_out, int32_t* s_out)
{
    const float q = amax * (1.0f / WIDE_LEVELS);
    const __m256 rq = _mm256_set1_ps(static_cast<float>(WIDE_LEVELS) / amax);
    const __m256i lo = _mm256_set1_epi32(-WIDE_LEVELS), hi = _mm256_set1_epi32(WIDE_LEVELS);
    const __m256i half = _mm256_set1_epi32(64);
    __m256i vsum_h = _mm256_setzero_si256(), vsum_l = _mm256_setzero_si256();
    #pragma unroll
    for (int i = 0; i < k; i += 8)
    {
        __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(dst + i), rq));
        v = _mm256_min_epi32(hi, _mm256_max_epi32(lo, v));
        const __m256i vh = _mm256_srai_epi32(_mm256_add_epi32(v, half), 7);
        const __m256i vl = _mm256_sub_epi32(v, _mm256_slli_epi32(vh, 7));
        vsum_h = _mm256_add_epi32(vsum_h, vh);
        vsum_l = _mm256_add_epi32(vsum_l, vl);
        store_x8_avx2(vh, splat + i, splat_dup ? splat_dup + i : nullptr);
        store_x8_avx2(vl, splat + k + i, splat_dup ? splat_dup + k + i : nullptr);
    }
    q_out[0] = q * 128.0f;
    q_out[1] = q;
    s_out[0] = hsum_epi32_avx2(vsum_h);
    s_out[1] = hsum_epi32_avx2(vsum_l);
}

// Returns the number of activations that came out zero
M1_TARGET_AVX2
int quantize_row_avx2(const float* dst, int32_t* splat, int32_t* splat_dup,
    int k, float amax, float& q_out, int32_t& s_out)
{
    // Explicit scale / reciprocal order: the reassociation GCC emits under -Ofast, spelled
    // out so other builds quantize identically at the rounding boundaries
    const float q = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
    const __m256 rq = _mm256_set1_ps(amax > 0.0f ? 127.0f / amax : 1.0f);
    const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
    __m256i vsum = _mm256_setzero_si256();
    __m256i vzero = _mm256_setzero_si256();
    #pragma unroll
    for (int i = 0; i < k; i += 8)
    {
        __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(dst + i), rq));
        v = _mm256_min_epi32(hi, _mm256_max_epi32(lo, v));
        vsum = _mm256_add_epi32(vsum, v);
        vzero = _mm256_sub_epi32(vzero, _mm256_cmpeq_epi32(v, _mm256_setzero_si256()));
        store_x8_avx2(v, splat + i, splat_dup ? splat_dup + i : nullptr);
    }
    s_out = hsum_epi32_avx2(vsum);
    q_out = q;
    return hsum_epi32_avx2(vzero);
}

M1_TARGET_AVX2 M1_NOINLINE
void prepare_block_avx2(const void* srcv, bool f16, const uint16_t* suh, float* dst, int k)
{
    const __m256 hs = _mm256_set1_ps(HAD_SCALE);
    for (int block = 0; block < k; block += 128)
    {
        #pragma unroll
        for (int i = 0; i < 128; i += 8)
        {
            __m256 x;
            if (f16)
                x = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    static_cast<const uint16_t*>(srcv) + block + i)));
            else
                x = _mm256_loadu_ps(static_cast<const float*>(srcv) + block + i);
            const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(
                reinterpret_cast<const uint16_t*>(suh) + block + i)));
            _mm256_storeu_ps(dst + block + i, _mm256_mul_ps(x, s));
        }
        hadamard_128_avx2(dst + block);

        #pragma unroll
        for (int i = 0; i < 128; i += 8)
            _mm256_storeu_ps(dst + block + i,
                             _mm256_mul_ps(_mm256_loadu_ps(dst + block + i), hs));
    }
}

// int8 quantization of token row r (transformed, in dst) into GEMV row `slot`, one scale per
// GEMV row; two rows for a token that goes wide. Returns the next free slot
int quantize_row(const float* dst, int k, PreparedIn& p, int r, int slot)
{
    int32_t* splat = p.splat32 + static_cast<size_t>(slot) * k;
    // dup is only read by the AVX2/BW maddubs kernels; skip the stores on the VNNI/VBMI tiers
    int32_t* splat_dup = (p.splat_dup && (g_isa == Isa::Avx2 || g_isa == Isa::Bw))
        ? p.splat_dup + static_cast<size_t>(slot) * k : nullptr;
    p.slot[r] = static_cast<uint8_t>(slot);
    p.wide[r] = 0;
    float q;
    int32_t s;
    if (g_isa != Isa::Scalar)
    {
        const float amax = row_absmax_avx2(dst, k);
        const int zeros = quantize_row_avx2(dst, splat, splat_dup, k, amax, q, s);
        if (g_wide_rows && amax > 0.0f && zeros * WIDE_ZERO_DIV > k)
        {
            quantize_row_wide_avx2(dst, splat, splat_dup, k, amax, p.q + slot, p.sum_x8 + slot);
            p.wide[r] = 1;
            return slot + 2;
        }
    }
    else
    {
        float amax = 0.0f;
        for (int i = 0; i < k; ++i) amax = std::max(amax, std::fabs(dst[i]));
        q = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float rq = 1.0f / q;
        s = 0;
        for (int i = 0; i < k; ++i)
        {
            int v = static_cast<int>(std::lround(dst[i] * rq));
            v = std::clamp(v, -127, 127);
            s += v;
            splat[i] = static_cast<int32_t>(static_cast<uint8_t>(static_cast<int8_t>(v))) * 0x01010101;
        }
    }
    p.q[slot] = q;
    p.sum_x8[slot] = s;
    return slot + 1;
}

// src_f16 / src_f32: one of them non-null; rows gathered by token index
void prepare_rows
(
    const MoeCpuMatrix& mat,
    const uint16_t* src_f16, const float* src_f32, int src_stride,
    const int* token_idx, int m,
    PreparedIn& p
)
{
    const int k = mat.k;
    int slot = 0;
    for (int r = 0; r < m; ++r)
    {
        float* dst = p.tin + static_cast<size_t>(slot) * k;
        const size_t src_off = static_cast<size_t>(token_idx[r]) * src_stride;
        if (g_isa != Isa::Scalar)
        {
            prepare_block_avx2(src_f16 ? reinterpret_cast<const void*>(src_f16 + src_off)
                                       : reinterpret_cast<const void*>(src_f32 + src_off),
                               src_f16 != nullptr, mat.suh, dst, k);
        }
        else
        {
            for (int block = 0; block < k; block += 128)
            {
                float vals[128];
                for (int i = 0; i < 128; ++i)
                {
                    const float xv = src_f16 ? f16_to_f32(src_f16[src_off + block + i])
                                             : src_f32[src_off + block + i];
                    vals[i] = xv * f16_to_f32(mat.suh[block + i]);
                }
                hadamard_128(vals);
                for (int i = 0; i < 128; ++i)
                    dst[block + i] = vals[i] * HAD_SCALE;
            }
        }

        slot = quantize_row(dst, k, p, r, slot);
    }
    p.rows = slot;
}

}  // namespace
}  // namespace strata::kernels::cpu

namespace strata::kernels::cpu {
namespace {

// -------------------------------------------------------------------------------------------
//   AVX-512 VNNI banded kernel
// -------------------------------------------------------------------------------------------

// Gather the two 32-bit word vectors covering row `row`'s 16-bit states (the permute stage of
// the extraction, split out so a row pair can share it -- see vnni_band_rows)
template <int bits, bool hb, int row>
M1_TARGET_BW
inline void dword_gather(__m512i p0, __m512i p1, __m512i p2, __m512i p3, __m512i& a, __m512i& b)
{
    alignas(64) static constexpr auto i0d = make_row_indices<bits, hb, row, false>();
    alignas(64) static constexpr auto i1d = make_row_indices<bits, hb, row, true>();
    const __m512i i0 = _mm512_load_si512(i0d.data());
    const __m512i i1 = _mm512_load_si512(i1d.data());
    a = _mm512_permutex2var_epi32(p0, i0, p1);
    b = _mm512_permutex2var_epi32(p0, i1, p1);
    if constexpr (tile_words32(bits, hb) > 32)
    {
        // Up to 64 packed words: indices >= 32 select from the second register pair. vpermt2var
        // uses index bits [4:0], so the same index vectors address both pairs; constexpr masks
        // choose per lane
        constexpr __mmask16 hm0 = make_row_himask<bits, hb, row, false>();
        constexpr __mmask16 hm1 = make_row_himask<bits, hb, row, true>();
        if constexpr (hm0 != 0)
            a = _mm512_mask_blend_epi32(hm0, a, _mm512_permutex2var_epi32(p2, i0, p3));
        if constexpr (hm1 != 0)
            b = _mm512_mask_blend_epi32(hm1, b, _mm512_permutex2var_epi32(p2, i1, p3));
    }
}

// Per-lane shift counts for the funnel merge: cols 0-7 use s0, cols 8-15 use s1
template <int s0, int s1>
constexpr std::array<int32_t, 16> make_lane_shifts()
{
    std::array<int32_t, 16> v{};
    for (int i = 0; i < 16; ++i) v[i] = i < 8 ? s0 : s1;
    return v;
}

// Per-column shift counts (or their 32-complements) for the rates whose shift is not uniform over
// a half-row: a half-integer rate advances 16 * (2 * bits + 1) bits per column, so the shift
// alternates by 16 between neighbouring columns
template <int bits, bool hb, int row, int delta, bool complement>
constexpr std::array<int32_t, 16> make_col_shifts()
{
    std::array<int32_t, 16> v{};
    for (int col = 0; col < 16; ++col)
    {
        const int sh = row_shift<bits, hb, row>(col) - delta;
        v[col] = complement ? 32 - sh : sh;
    }
    return v;
}

template <int bits, bool hb, int row>
constexpr int min_row_shift()
{
    int m = 32;
    for (int col = 0; col < 16; ++col)
        m = row_shift<bits, hb, row>(col) < m ? row_shift<bits, hb, row>(col) : m;
    return m;
}

// Shift-merge codes for `row` out of its gathered word vectors; delta = bits extracts row+1
// from row's own gather (valid when word_pair_ok). Vector shifts by >= 32 are well-defined
// zero, so the s' == 0 case needs no special path. The two half-rows generally need different
// shifts: one per-lane variable funnel shift (vpsrlvd/vpsllvd against compile-time count
// vectors) merges both in 4 uops (GCC fuses the or+and into vpternlogd), where two immediate
// funnel shifts plus a lane blend took 8.
template <int bits, bool hb, int row, int delta>
M1_TARGET_BW
inline __m512i dword_codes(__m512i a, __m512i b)
{
    constexpr int s0 = row_shift<bits, hb, row>(0) - delta;
    constexpr int s1 = row_shift<bits, hb, row>(8) - delta;
    static_assert(min_row_shift<bits, hb, row>() >= delta, "pairing delta exceeds shift headroom");
    if constexpr (hb)
    {
        alignas(64) static constexpr auto sh = make_col_shifts<bits, hb, row, delta, false>();
        alignas(64) static constexpr auto shc = make_col_shifts<bits, hb, row, delta, true>();
        const __m512i c = _mm512_or_si512(_mm512_srlv_epi32(b, _mm512_load_si512(sh.data())),
                                          _mm512_sllv_epi32(a, _mm512_load_si512(shc.data())));
        return _mm512_and_si512(c, _mm512_set1_epi32(0xffff));
    }
    else if constexpr (s0 == s1)
    {
        const __m512i c = _mm512_or_si512(_mm512_srli_epi32(b, s0), _mm512_slli_epi32(a, 32 - s0));
        return _mm512_and_si512(c, _mm512_set1_epi32(0xffff));
    }
    else
    {
        alignas(64) static constexpr auto sh = make_lane_shifts<s0, s1>();
        alignas(64) static constexpr auto shc = make_lane_shifts<32 - s0, 32 - s1>();
        const __m512i c = _mm512_or_si512(_mm512_srlv_epi32(b, _mm512_load_si512(sh.data())),
                                          _mm512_sllv_epi32(a, _mm512_load_si512(shc.data())));
        return _mm512_and_si512(c, _mm512_set1_epi32(0xffff));
    }
}

template <int bits, bool hb, int row>
M1_TARGET_BW
inline __m512i extract_row(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    __m512i a, b;
    dword_gather<bits, hb, row>(p0, p1, p2, p3, a, b);
    return dword_codes<bits, hb, row, 0>(a, b);
}

// Word-level row pairing: rows 2p/2p+1 differ by exactly `bits` in bit position, so when both
// half-row shifts of the even row have >= bits of headroom, one word gather serves both rows
// (the odd row is the same gather shifted by an extra `bits`). AVX-512's 32 registers absorb
// the extra live values; the identical restructure measured a net LOSS on 16-register AVX2
// (spills), and on the dword path it only pays where the saved permutes beat the unchanged
// shift-merge epilogue: measured +7% K1/K2, +6% K5, -2..-5% K4/K6/K7 (7960X). Even the
// gated-off pair-step body costs ~2% on K4 (deferred dpbusd changes the dependency chains), so
// non-winning K keep the original row-by-row body verbatim.
template <int bits, bool hb, int row>
constexpr bool word_pair_ok()
{
    return min_row_shift<bits, hb, row>() >= pair_delta(bits, hb);
}

template <int bits, bool hb>
constexpr bool dword_pair_wins() { return !hb && (bits == 1 || bits == 2 || bits == 5); }

template <int bits, bool hb, int rows, int band, int R>
M1_TARGET_VNNI
inline void vnni_band_rows
(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3, int b, const int32_t* splat, int k,
    __m512i (&acc)[band][MAX_M]
)
{
    if constexpr (dword_pair_wins<bits, hb>())
    {
        if constexpr (R < 16) {
            const __m512i mult = _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT));
            __m512i a, wb;
            dword_gather<bits, hb, R>(p0, p1, p2, p3, a, wb);
            const __m512i code0 = dword_codes<bits, hb, R, 0>(a, wb);
            __m512i code1;
            if constexpr (word_pair_ok<bits, hb, R>())
            {
                code1 = dword_codes<bits, hb, R, pair_delta(bits, hb)>(a, wb);
            }
            else
            {
                dword_gather<bits, hb, R + 1>(p0, p1, p2, p3, a, wb);
                code1 = dword_codes<bits, hb, R + 1, 0>(a, wb);
            }
            const __m512i prod0 = _mm512_mullo_epi32(code0, mult);
            const __m512i prod1 = _mm512_mullo_epi32(code1, mult);
            for (int i = 0; i < rows; ++i)
            {
                acc[b][i] = _mm512_dpbusd_epi32(acc[b][i], prod0,
                    _mm512_set1_epi32(splat[static_cast<size_t>(i) * k + R]));
                acc[b][i] = _mm512_dpbusd_epi32(acc[b][i], prod1,
                    _mm512_set1_epi32(splat[static_cast<size_t>(i) * k + R + 1]));
            }
            vnni_band_rows<bits, hb, rows, band, R + 2>(p0, p1, p2, p3, b, splat, k, acc);
        }
    }
    else
    {
        if constexpr (R < 16) {
            const __m512i code = extract_row<bits, hb, R>(p0, p1, p2, p3);
            const __m512i prod = _mm512_mullo_epi32(code, _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT)));
            for (int i = 0; i < rows; ++i)
                acc[b][i] = _mm512_dpbusd_epi32(acc[b][i], prod,
                    _mm512_set1_epi32(splat[static_cast<size_t>(i) * k + R]));
            vnni_band_rows<bits, hb, rows, band, R + 1>(p0, p1, p2, p3, b, splat, k, acc);
        }
    }
}

template <int bits, bool hb, int rows, int band>
M1_TARGET_VNNI
void vnni_band(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0)
{
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    constexpr int words32 = tile_words32(bits, hb);
    // The remaining-word count is computed at the call sites: MSVC rejects reading even a
    // constexpr local inside a capture-less lambda (C3493), unlike GCC/clang
    constexpr auto ld_mask = [](int n) -> __mmask16
    {
        return n >= 16 ? 0xffffu : (n <= 0 ? 0x0000u : static_cast<__mmask16>((1u << n) - 1u));
    };
    constexpr __mmask16 mask0 = ld_mask(words32 - 0);
    constexpr __mmask16 mask1 = ld_mask(words32 - 16);
    constexpr __mmask16 mask2 = ld_mask(words32 - 32);
    constexpr __mmask16 mask3 = ld_mask(words32 - 48);

    __m512i acc[band][MAX_M];
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
            acc[b][i] = _mm512_setzero_si512();

    // Swizzled (band-contiguous) trellis layout: tile (kt, nt) lives at group nt/8, then kt,
    // then member nt%8, so a band's k-stream is (near-)sequential instead of packed_size-sized
    // runs strided by the full row. Requires band-aligned tile ranges (divisors of 8 within one
    // group; enforced by the band tables in *_tiles and the group-aligned splits in
    // forward_phase). Prefetch step differs accordingly.
    const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
    const size_t pf_step = mat.swz ? static_cast<size_t>(8) * packed_size : row_stride;
    const uint16_t* packed_row = mat.trellis + static_cast<size_t>(n0) * packed_size;
    for (int tile_k = 0; tile_k < tiles_k; ++tile_k, packed_row += row_stride)
    {
        const int32_t* splat = in.splat32 + tile_k * 16;
        for (int b = 0; b < band; ++b)
        {
            const uint16_t* packed = mat.swz
                ? mat.trellis + (static_cast<size_t>(n0 / 8) * tiles_k * 8
                                 + static_cast<size_t>(tile_k) * 8 + (n0 % 8) + b) * packed_size
                : packed_row + b * packed_size;
            if (mat.swz && band == 8)
            {
                // Whole-group band on the swizzled layout: the k-stream is sequential, one line
                // one step ahead is enough and the HW prefetcher follows the run (wider/farther
                // measured neutral on K4, 7960X)
                _mm_prefetch(reinterpret_cast<const char*>(packed + pf_step), _MM_HINT_T1);
            }
            else
            {
                // Strided stream: the native layout (K8, or VNNI-only CPUs where nothing is
                // swizzled) strides row_stride per step, and a partial-group band on the
                // swizzled layout (rows 3-4 at band 4) reads half a group then skips half; both
                // outrun the HW prefetcher, so touch every line of the tile row a few steps
                // ahead, as the AVX2 tier does (PR #331). +11% decode on K8 (7960X, four
                // order-alternated pairs, 60.9 -> 67.9 tok/s), prefill unchanged; bits == 6 keeps
                // the shorter distance that tier found necessary for its 96-byte rows
                constexpr int pf_lines = (packed_size * 2 + 63) / 64;
                constexpr int pf_dist = (bits == 6) ? 2 : 4;
                const char* pf = reinterpret_cast<const char*>(packed + pf_step * pf_dist);
                for (int l = 0; l < pf_lines; ++l)
                    _mm_prefetch(pf + l * 64, _MM_HINT_T0);
            }
            const uint32_t* pw = reinterpret_cast<const uint32_t*>(packed);
            const __m512i p0 = _mm512_maskz_loadu_epi32(mask0, pw);
            const __m512i p1 = _mm512_maskz_loadu_epi32(mask1, pw + 16);
            const __m512i p2 = mask2 ? _mm512_maskz_loadu_epi32(mask2, pw + 32) : _mm512_setzero_si512();
            const __m512i p3 = mask3 ? _mm512_maskz_loadu_epi32(mask3, pw + 48) : _mm512_setzero_si512();
            vnni_band_rows<bits, hb, rows, band, 0>(p0, p1, p2, p3, b, splat, mat.k, acc);
        }
    }
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m512 corr = _mm512_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            const __m512 out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[b][i]), _mm512_set1_ps(scale), corr);
            _mm512_storeu_ps(tout + static_cast<size_t>(i) * mat.n + (n0 + b) * 16, out);
        }
}

template <int bits, bool hb, int rows>
M1_TARGET_VNNI
void vnni_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1)
{
    // m = 1 supports band widths up to 16 (16 zmm accumulators). Measured on the 7960X: 16 is
    // not better than 8 for decode-shape jobs (medians 1.01 vs 0.98 ms, interleaved A/B) -- the
    // prefetcher already covers 8-tile bursts and the extra accumulators cost load-scheduling
    // registers -- so 8 is fixed (was a runtime switch via EXL3_MOE_CPU_BAND during that
    // investigation; no case remained for deviating from 8, so removed ahead of further
    // microoptimization work that wants less runtime branching in this path)
    constexpr int band_cap = 8;

    // Swizzled layout requires bands that are divisors of 8 (whole or partial groups); the
    // VBMI tier widens these (see vbmi_tiles) but the dword scheme's extra live temporaries
    // don't leave the register headroom for that here
    const int max_band = mat.swz ? (rows == 1 ? 8 : rows <= 3 ? 4 : 2)
                                 : (rows == 1 ? band_cap : (12 / rows < 8 ? 12 / rows : 8));
    int n0 = tn0;
    while (n0 < tn1)
    {
        const int band = std::min(tn1 - n0, max_band);
        switch (band)
        {
            case 1: vnni_band<bits, hb, rows, 1>(mat, in, tout, n0); break;
            case 2: vnni_band<bits, hb, rows, 2>(mat, in, tout, n0); break;
            case 3: vnni_band<bits, hb, rows, 3>(mat, in, tout, n0); break;
            case 4: vnni_band<bits, hb, rows, 4>(mat, in, tout, n0); break;
            case 5: vnni_band<bits, hb, rows, 5>(mat, in, tout, n0); break;
            case 6: vnni_band<bits, hb, rows, 6>(mat, in, tout, n0); break;
            case 7: vnni_band<bits, hb, rows, 7>(mat, in, tout, n0); break;
            case 8: vnni_band<bits, hb, rows, 8>(mat, in, tout, n0); break;
            default:
                if constexpr (rows == 1)
                {
                    switch (band)
                    {
                        case 9: vnni_band<bits, hb, 1, 9>(mat, in, tout, n0); break;
                        case 10: vnni_band<bits, hb, 1, 10>(mat, in, tout, n0); break;
                        case 11: vnni_band<bits, hb, 1, 11>(mat, in, tout, n0); break;
                        case 12: vnni_band<bits, hb, 1, 12>(mat, in, tout, n0); break;
                        case 13: vnni_band<bits, hb, 1, 13>(mat, in, tout, n0); break;
                        case 14: vnni_band<bits, hb, 1, 14>(mat, in, tout, n0); break;
                        case 15: vnni_band<bits, hb, 1, 15>(mat, in, tout, n0); break;
                        default: vnni_band<bits, hb, 1, 16>(mat, in, tout, n0); break;
                    }
                }
                break;
        }
        n0 += band;
    }
}

}  // namespace
}  // namespace strata::kernels::cpu

namespace strata::kernels::cpu {
namespace {

// -------------------------------------------------------------------------------------------
//   AVX-512 BW banded kernel
//
//   AVX-512F/BW/VL without VNNI (Skylake-SP/X), which otherwise fell through to the AVX2 tier.
//   The VNNI kernel's dword extraction and k-major band structure (pure AVX-512F) with the AVX2
//   tier's accumulate in place of vpdpbusd: vpmaddubsw of the product bytes against 0x01 pairs
//   gives (b0+b1), (b2+b3) as i16 lanes (<= 510, cannot saturate), then one vpmaddwd per token
//   row against splat_dup (x8 in both 16-bit slots). Bit-exact with the AVX2 and VNNI tiers.
//   Separate functions rather than a template flag on the VNNI kernel: a function carries one
//   target attribute, and compiling this accumulate under the VNNI target would permit
//   contracting vpmaddwd+vpaddd into vpdpwssd.
// -------------------------------------------------------------------------------------------

// Force-inlined: GCC otherwise outlines the 16-row chain behind a call on every tile step, and
// with every zmm register caller-saved the band loop then reloads all of its live constants
// (index tables, multiplier, shift vectors) after each call (+8-9% inlined, Skylake-SP)
template <int bits, bool hb, int rows, int band, int R>
M1_TARGET_BW
M1_ALWAYS_INLINE void bw_band_rows
(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3, int b, const int32_t* splat_dup, int k,
    __m512i (&acc)[band][MAX_M]
)
{
    if constexpr (dword_pair_wins<bits, hb>())
    {
        if constexpr (R < 16) {
            const __m512i mult = _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT));
            const __m512i ones = _mm512_set1_epi32(0x01010101);
            __m512i a, wb;
            dword_gather<bits, hb, R>(p0, p1, p2, p3, a, wb);
            const __m512i code0 = dword_codes<bits, hb, R, 0>(a, wb);
            __m512i code1;
            if constexpr (word_pair_ok<bits, hb, R>())
            {
                code1 = dword_codes<bits, hb, R, pair_delta(bits, hb)>(a, wb);
            }
            else
            {
                dword_gather<bits, hb, R + 1>(p0, p1, p2, p3, a, wb);
                code1 = dword_codes<bits, hb, R + 1, 0>(a, wb);
            }
            const __m512i ps0 = _mm512_maddubs_epi16(_mm512_mullo_epi32(code0, mult), ones);
            const __m512i ps1 = _mm512_maddubs_epi16(_mm512_mullo_epi32(code1, mult), ones);
            for (int i = 0; i < rows; ++i)
            {
                const __m512i x0 = _mm512_set1_epi32(splat_dup[static_cast<size_t>(i) * k + R]);
                const __m512i x1 = _mm512_set1_epi32(splat_dup[static_cast<size_t>(i) * k + R + 1]);
                acc[b][i] = _mm512_add_epi32(acc[b][i], _mm512_madd_epi16(ps0, x0));
                acc[b][i] = _mm512_add_epi32(acc[b][i], _mm512_madd_epi16(ps1, x1));
            }
            bw_band_rows<bits, hb, rows, band, R + 2>(p0, p1, p2, p3, b, splat_dup, k, acc);
        }
    }
    else
    {
        if constexpr (R < 16) {
            const __m512i mult = _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT));
            const __m512i ones = _mm512_set1_epi32(0x01010101);
            const __m512i code = extract_row<bits, hb, R>(p0, p1, p2, p3);
            const __m512i ps = _mm512_maddubs_epi16(_mm512_mullo_epi32(code, mult), ones);
            for (int i = 0; i < rows; ++i)
                acc[b][i] = _mm512_add_epi32(acc[b][i], _mm512_madd_epi16(ps,
                    _mm512_set1_epi32(splat_dup[static_cast<size_t>(i) * k + R])));
            bw_band_rows<bits, hb, rows, band, R + 1>(p0, p1, p2, p3, b, splat_dup, k, acc);
        }
    }
}

template <int bits, bool hb, int rows, int band>
M1_TARGET_BW
void bw_band(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0)
{
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    constexpr int words32 = tile_words32(bits, hb);
    constexpr auto ld_mask = [](int n) -> __mmask16
    {
        return n >= 16 ? 0xffffu : (n <= 0 ? 0x0000u : static_cast<__mmask16>((1u << n) - 1u));
    };
    constexpr __mmask16 mask0 = ld_mask(words32 - 0);
    constexpr __mmask16 mask1 = ld_mask(words32 - 16);
    constexpr __mmask16 mask2 = ld_mask(words32 - 32);
    constexpr __mmask16 mask3 = ld_mask(words32 - 48);

    __m512i acc[band][MAX_M];
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
            acc[b][i] = _mm512_setzero_si512();

    // Layout and prefetch handling as in vnni_band (see the comments there); the host hands
    // this tier the swizzled layout too (swizzle_group, group 8)
    const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
    const size_t pf_step = mat.swz ? static_cast<size_t>(8) * packed_size : row_stride;
    const uint16_t* packed_row = mat.trellis + static_cast<size_t>(n0) * packed_size;
    for (int tile_k = 0; tile_k < tiles_k; ++tile_k, packed_row += row_stride)
    {
        const int32_t* splat_dup = in.splat_dup + tile_k * 16;
        for (int b = 0; b < band; ++b)
        {
            const uint16_t* packed = mat.swz
                ? mat.trellis + (static_cast<size_t>(n0 / 8) * tiles_k * 8
                                 + static_cast<size_t>(tile_k) * 8 + (n0 % 8) + b) * packed_size
                : packed_row + b * packed_size;
            if (mat.swz && band == 8)
            {
                _mm_prefetch(reinterpret_cast<const char*>(packed + pf_step), _MM_HINT_T1);
            }
            else
            {
                constexpr int pf_lines = (packed_size * 2 + 63) / 64;
                constexpr int pf_dist = (bits == 6) ? 2 : 4;
                const char* pf = reinterpret_cast<const char*>(packed + pf_step * pf_dist);
                for (int l = 0; l < pf_lines; ++l)
                    _mm_prefetch(pf + l * 64, _MM_HINT_T0);
            }
            const uint32_t* pw = reinterpret_cast<const uint32_t*>(packed);
            const __m512i p0 = _mm512_maskz_loadu_epi32(mask0, pw);
            const __m512i p1 = _mm512_maskz_loadu_epi32(mask1, pw + 16);
            const __m512i p2 = mask2 ? _mm512_maskz_loadu_epi32(mask2, pw + 32) : _mm512_setzero_si512();
            const __m512i p3 = mask3 ? _mm512_maskz_loadu_epi32(mask3, pw + 48) : _mm512_setzero_si512();
            bw_band_rows<bits, hb, rows, band, 0>(p0, p1, p2, p3, b, splat_dup, mat.k, acc);
        }
    }
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m512 corr = _mm512_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            const __m512 out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[b][i]), _mm512_set1_ps(scale), corr);
            _mm512_storeu_ps(tout + static_cast<size_t>(i) * mat.n + (n0 + b) * 16, out);
        }
}

template <int bits, bool hb, int rows>
M1_TARGET_BW
void bw_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1)
{
    // Same band widths as vnni_tiles (one more live temporary per band step, same budget)
    constexpr int band_cap = 8;
    const int max_band = mat.swz ? (rows == 1 ? 8 : rows <= 3 ? 4 : 2)
                                 : (rows == 1 ? band_cap : (12 / rows < 8 ? 12 / rows : 8));
    int n0 = tn0;
    while (n0 < tn1)
    {
        const int band = std::min(tn1 - n0, max_band);
        switch (band)
        {
            case 1: bw_band<bits, hb, rows, 1>(mat, in, tout, n0); break;
            case 2: bw_band<bits, hb, rows, 2>(mat, in, tout, n0); break;
            case 3: bw_band<bits, hb, rows, 3>(mat, in, tout, n0); break;
            case 4: bw_band<bits, hb, rows, 4>(mat, in, tout, n0); break;
            case 5: bw_band<bits, hb, rows, 5>(mat, in, tout, n0); break;
            case 6: bw_band<bits, hb, rows, 6>(mat, in, tout, n0); break;
            case 7: bw_band<bits, hb, rows, 7>(mat, in, tout, n0); break;
            default: bw_band<bits, hb, rows, 8>(mat, in, tout, n0); break;
        }
        n0 += band;
    }
}

// -------------------------------------------------------------------------------------------
//   AVX-512 VBMI banded kernel
//
//   Replaces the dword extraction's two 32-bit cross permutes + shift-merge with a single
//   byte-level permute (vpermb / vpermt2b): the 3 bytes covering each column's 16-bit state
//   are gathered directly into the dword lane, then one (even K) or two blended (odd K)
//   sub-byte right-shifts + mask produce the same codes bit-exactly.
//
//   Layout facts this relies on (from make_tc_perm; validated bit-exact against the dword
//   scheme for K1-8 x m1-4 in the reference's benchmarks/moe_mul1_bench):
//   - within a half-row (cols 0-7 / 8-15) the inverse-permutation index steps by 32 per
//     column, so bit offsets step by 32*bits and shift % 8 is uniform per half-row at every K
//   - the two half-rows differ by 4*bits bits: same shift % 8 for even K, +/-4 for odd K
//     (half-integer rates: 16 * (2 * bits + 1) per column, still a multiple of 8; the rows of a
//     pair differ by bits + 1)
//   - rows (2p, 2p+1) differ by exactly `bits` bits, so when shift % 8 >= bits for every
//     column of the even row, one gather serves both rows ("byte pairing": K1/K2/K4 all 8
//     pairs, K3/K6 rows 8-15 only, K5/K7/K8 never)
// -------------------------------------------------------------------------------------------

// For each column, byte indices (into the tile's 32*bits packed bytes) of the 3 bytes covering
// bits [shift, shift+16) of the (w0:w1) combined word window; 4th lane byte unused (index 0,
// never observed: shift%8 + 16 <= 23 keeps the value inside the low 3 bytes)
template <int bits, bool hb, int row>
constexpr std::array<uint8_t, 64> make_row_byte_indices()
{
    std::array<uint8_t, 64> idx{};
    const auto inv = make_tc_perm_inv();
    constexpr int words32 = tile_words32(bits, hb);
    for (int col = 0; col < 16; ++col)
    {
        const int t = inv[row * 16 + col];
        const int b1 = state_end(bits, hb, t);
        const int b0 = b1 - 16;
        const int w0 = (b0 / 32) % words32;          // high (earlier) word
        const int w1 = ((b1 - 1) / 32) % words32;    // low (later) word
        const int shift = ((b1 - 1) / 32 + 1) * 32 - b1;
        const int fb = shift / 8;
        for (int byte = 0; byte < 3; ++byte)
        {
            const int mb = fb + byte;
            const int src = mb < 4 ? w1 * 4 + mb : w0 * 4 + (mb - 4);
            idx[col * 4 + byte] = static_cast<uint8_t>(src);
        }
        idx[col * 4 + 3] = 0;
    }
    return idx;
}

// For bits > 4 (tile spans 4 zmms): which gathered bytes come from the (p2,p3) pair.
// vpermt2b consumes idx bits [6:0], so raw indices >= 128 address the high pair directly.
template <int bits, bool hb, int row>
constexpr uint64_t make_row_byte_himask()
{
    const auto idx = make_row_byte_indices<bits, hb, row>();
    uint64_t m = 0;
    for (int i = 0; i < 64; ++i)
        if (idx[i] >= 128) m |= uint64_t(1) << i;
    return m;
}

// Byte-level pairing is valid iff the odd row's value stays inside the even row's gathered
// byte window for every column, i.e. shift % 8 >= bits everywhere (stricter than the dword
// path's word_pair_ok, which only needs the full shift's headroom)
template <int bits, bool hb, int row>
constexpr bool byte_pair_ok()
{
    for (int col = 0; col < 16; ++col)
        if (row_shift<bits, hb, row>(col) % 8 < pair_delta(bits, hb)) return false;
    return true;
}

template <int bits, bool hb, int row>
M1_TARGET_VBMI
inline __m512i gather_row_bytes(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    alignas(64) static constexpr auto bidx = make_row_byte_indices<bits, hb, row>();
    const __m512i idx = _mm512_load_si512(bidx.data());
    if constexpr (tile_words32(bits, hb) <= 16)
    {
        (void) p1; (void) p2; (void) p3;
        return _mm512_permutexvar_epi8(idx, p0);
    }
    else if constexpr (tile_words32(bits, hb) <= 32)
    {
        (void) p2; (void) p3;
        return _mm512_permutex2var_epi8(p0, idx, p1);
    }
    else
    {
        constexpr uint64_t hm = make_row_byte_himask<bits, hb, row>();
        if constexpr (hm == 0)
            return _mm512_permutex2var_epi8(p0, idx, p1);
        else if constexpr (hm == ~uint64_t(0))
            return _mm512_permutex2var_epi8(p2, idx, p3);
        else
            return _mm512_mask_blend_epi8(static_cast<__mmask64>(hm),
                _mm512_permutex2var_epi8(p0, idx, p1),
                _mm512_permutex2var_epi8(p2, idx, p3));
    }
}

// delta = 0 extracts `row` itself; delta = bits extracts row+1 from row's gathered bytes
template <int bits, bool hb, int row, int delta>
M1_TARGET_VBMI
inline __m512i shift_mask_row(__m512i g)
{
    constexpr int s0 = row_shift<bits, hb, row>(0) % 8 - delta;
    constexpr int s1 = row_shift<bits, hb, row>(8) % 8 - delta;
    static_assert(s0 >= 0 && s1 >= 0, "pairing delta exceeds sub-byte shift headroom");
    if constexpr (s0 == s1)
        return _mm512_and_si512(_mm512_srli_epi32(g, s0), _mm512_set1_epi32(0xffff));
    else
        return _mm512_and_si512(_mm512_mask_blend_epi32(0xff00,
            _mm512_srli_epi32(g, s0), _mm512_srli_epi32(g, s1)), _mm512_set1_epi32(0xffff));
}

// stride: the accumulator array's inner extent (MAX_M for the batched bands, rows for the
// one-row decode band, which keeps its accumulators in registers)
template <int bits, bool hb, int rows, int band, int P, int stride>
M1_TARGET_VBMI
inline void vbmi_band_rows
(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3, int b, const int32_t* splat, int k,
    __m512i (&acc)[band][stride]
)
{
    if constexpr (P < 8)
    {
        constexpr int R = P * 2;
        const __m512i mult = _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT));
        __m512i c0, c1;
        if constexpr (byte_pair_ok<bits, hb, R>())
        {
            const __m512i g = gather_row_bytes<bits, hb, R>(p0, p1, p2, p3);
            c0 = shift_mask_row<bits, hb, R, 0>(g);
            c1 = shift_mask_row<bits, hb, R, pair_delta(bits, hb)>(g);
        }
        else
        {
            c0 = shift_mask_row<bits, hb, R, 0>(gather_row_bytes<bits, hb, R>(p0, p1, p2, p3));
            c1 = shift_mask_row<bits, hb, R + 1, 0>(gather_row_bytes<bits, hb, R + 1>(p0, p1, p2, p3));
        }
        const __m512i prod0 = _mm512_mullo_epi32(c0, mult);
        const __m512i prod1 = _mm512_mullo_epi32(c1, mult);
        for (int i = 0; i < rows; ++i)
        {
            acc[b][i] = _mm512_dpbusd_epi32(acc[b][i], prod0,
                _mm512_set1_epi32(splat[static_cast<size_t>(i) * k + R]));
            acc[b][i] = _mm512_dpbusd_epi32(acc[b][i], prod1,
                _mm512_set1_epi32(splat[static_cast<size_t>(i) * k + R + 1]));
        }
        vbmi_band_rows<bits, hb, rows, band, P + 1>(p0, p1, p2, p3, b, splat, k, acc);
    }
}

// Split-K slice of one 8-tile group (decode_phase): the band kernels run tile rows [kt0, kt1)
// only and store their raw int32 accumulators at raw + row * 128 + (tile - n_base) * 16 instead
// of the scaled output, for the worker completing the group to sum and finish (finish_partials)
struct KSlice
{
    int kt0, kt1;
    int n_base;
    int32_t* raw;
};

template <int bits, bool hb, int rows, int band>
M1_TARGET_VBMI
void vbmi_band(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0, const KSlice* ks = nullptr)
{
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    constexpr int words32 = tile_words32(bits, hb);
    // Same MSVC-safe form as vnni_band (C3493: no constexpr locals read inside the lambda)
    constexpr auto ld_mask = [](int n) -> __mmask16
    {
        return n >= 16 ? 0xffffu : (n <= 0 ? 0x0000u : static_cast<__mmask16>((1u << n) - 1u));
    };
    constexpr __mmask16 mask0 = ld_mask(words32 - 0);
    constexpr __mmask16 mask1 = ld_mask(words32 - 16);
    constexpr __mmask16 mask2 = ld_mask(words32 - 32);
    constexpr __mmask16 mask3 = ld_mask(words32 - 48);

    __m512i acc[band][MAX_M];
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
            acc[b][i] = _mm512_setzero_si512();

    const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
    const size_t pf_step = mat.swz ? static_cast<size_t>(8) * packed_size : row_stride;
    const int kt0 = ks ? ks->kt0 : 0;
    const int kt1 = ks ? ks->kt1 : tiles_k;
    const uint16_t* packed_row = mat.trellis + static_cast<size_t>(n0) * packed_size + kt0 * row_stride;
    for (int tile_k = kt0; tile_k < kt1; ++tile_k, packed_row += row_stride)
    {
        const int32_t* splat = in.splat32 + tile_k * 16;
        for (int b = 0; b < band; ++b)
        {
            const uint16_t* packed = mat.swz
                ? mat.trellis + (static_cast<size_t>(n0 / 8) * tiles_k * 8
                                 + static_cast<size_t>(tile_k) * 8 + (n0 % 8) + b) * packed_size
                : packed_row + b * packed_size;
            if (mat.swz && band == 8)
            {
                // Whole-group band on the swizzled layout: the k-stream is sequential, one line
                // one step ahead is enough and the HW prefetcher follows the run
                _mm_prefetch(reinterpret_cast<const char*>(packed + pf_step), _MM_HINT_T1);
            }
            else
            {
                // Strided stream: the native layout (K8, or VNNI-only CPUs where nothing is
                // swizzled) strides row_stride per step, and a partial-group band on the
                // swizzled layout (rows 3-4 at band 4) reads half a group then skips half; both
                // outrun the HW prefetcher, so touch every line of the tile row a few steps
                // ahead, as the AVX2 tier does.
                constexpr int pf_lines = (packed_size * 2 + 63) / 64;
                constexpr int pf_dist = (bits == 6) ? 2 : 4;
                const char* pf = reinterpret_cast<const char*>(packed + pf_step * pf_dist);
                for (int l = 0; l < pf_lines; ++l)
                    _mm_prefetch(pf + l * 64, _MM_HINT_T0);
            }
            const uint32_t* pw = reinterpret_cast<const uint32_t*>(packed);
            const __m512i p0 = _mm512_maskz_loadu_epi32(mask0, pw);
            const __m512i p1 = _mm512_maskz_loadu_epi32(mask1, pw + 16);
            const __m512i p2 = mask2 ? _mm512_maskz_loadu_epi32(mask2, pw + 32) : _mm512_setzero_si512();
            const __m512i p3 = mask3 ? _mm512_maskz_loadu_epi32(mask3, pw + 48) : _mm512_setzero_si512();
            vbmi_band_rows<bits, hb, rows, band, 0>(p0, p1, p2, p3, b, splat, mat.k, acc);
        }
    }
    if (ks)
    {
        for (int b = 0; b < band; ++b)
            for (int i = 0; i < rows; ++i)
                _mm512_storeu_si512(ks->raw + i * 128 + (n0 - ks->n_base + b) * 16, acc[b][i]);
        return;
    }
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m512 corr = _mm512_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            const __m512 out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[b][i]), _mm512_set1_ps(scale), corr);
            _mm512_storeu_ps(tout + static_cast<size_t>(i) * mat.n + (n0 + b) * 16, out);
        }
}

}  // namespace
}  // namespace strata::kernels::cpu

namespace strata::kernels::cpu {
namespace {

// One-row decode specialization. Keep the band loop explicitly unrolled here rather
// than forcing unrolling for batched shapes.
template <int bits, bool hb, int rows, int band>
M1_TARGET_VBMI
void vbmi_decode_band(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0, const KSlice* ks = nullptr)
{
    static_assert(rows == 1, "vbmi_decode_band is the one-row specialization");
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    constexpr int words32 = tile_words32(bits, hb);
    constexpr auto ld_mask = [](int n) -> __mmask16
    {
        return n >= 16 ? 0xffffu : (n <= 0 ? 0x0000u : static_cast<__mmask16>((1u << n) - 1u));
    };
    constexpr __mmask16 mask0 = ld_mask(words32 - 0);
    constexpr __mmask16 mask1 = ld_mask(words32 - 16);
    constexpr __mmask16 mask2 = ld_mask(words32 - 32);
    constexpr __mmask16 mask3 = ld_mask(words32 - 48);

    __m512i acc[band][rows];
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
            acc[b][i] = _mm512_setzero_si512();

    const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
    const size_t pf_step = mat.swz ? static_cast<size_t>(8) * packed_size : row_stride;
    const int kt0 = ks ? ks->kt0 : 0;
    const int kt1 = ks ? ks->kt1 : tiles_k;
    const uint16_t* packed_row = mat.trellis + static_cast<size_t>(n0) * packed_size + kt0 * row_stride;
    for (int tile_k = kt0; tile_k < kt1; ++tile_k, packed_row += row_stride)
    {
        const int32_t* splat = in.splat32 + tile_k * 16;
#ifdef __GNUC__
        #pragma GCC unroll 8
#endif
        for (int b = 0; b < band; ++b)
        {
            const uint16_t* packed = mat.swz
                ? mat.trellis + (static_cast<size_t>(n0 / 8) * tiles_k * 8
                                 + static_cast<size_t>(tile_k) * 8 + (n0 % 8) + b) * packed_size
                : packed_row + b * packed_size;
            if (mat.swz && band == 8)
            {
                // Whole-group band on the swizzled layout: the k-stream is sequential, one line
                // one step ahead is enough and the HW prefetcher follows the run
                _mm_prefetch(reinterpret_cast<const char*>(packed + pf_step), _MM_HINT_T1);
            }
            else
            {
                // Strided stream: the native layout strides row_stride per step; touch every
                // line of the tile row a few steps ahead, as the AVX2 tier does.
                constexpr int pf_lines = (packed_size * 2 + 63) / 64;
                constexpr int pf_dist = (bits == 6) ? 2 : 4;
                const char* pf = reinterpret_cast<const char*>(packed + pf_step * pf_dist);
                for (int l = 0; l < pf_lines; ++l)
                    _mm_prefetch(pf + l * 64, _MM_HINT_T0);
            }
            const uint32_t* pw = reinterpret_cast<const uint32_t*>(packed);
            const __m512i p0 = _mm512_maskz_loadu_epi32(mask0, pw);
            const __m512i p1 = _mm512_maskz_loadu_epi32(mask1, pw + 16);
            const __m512i p2 = mask2 ? _mm512_maskz_loadu_epi32(mask2, pw + 32) : _mm512_setzero_si512();
            const __m512i p3 = mask3 ? _mm512_maskz_loadu_epi32(mask3, pw + 48) : _mm512_setzero_si512();
            vbmi_band_rows<bits, hb, rows, band, 0>(p0, p1, p2, p3, b, splat, mat.k, acc);
        }
    }
    if (ks)
    {
        for (int b = 0; b < band; ++b)
            for (int i = 0; i < rows; ++i)
                _mm512_storeu_si512(ks->raw + i * 128 + (n0 - ks->n_base + b) * 16, acc[b][i]);
        return;
    }
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m512 corr = _mm512_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            const __m512 out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[b][i]), _mm512_set1_ps(scale), corr);
            _mm512_storeu_ps(tout + static_cast<size_t>(i) * mat.n + (n0 + b) * 16, out);
        }
}

template <int bits, bool hb, int rows>
M1_TARGET_VBMI
void vbmi_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1, const KSlice* ks = nullptr)
{
    constexpr int band_cap = 8;

    // Swizzled layout: bands must be divisors of 8 (whole or partial groups). Unlike the
    // dword scheme, byte-gather extraction needs few temporaries, so wider bands (up to 16
    // zmm accumulators: rows2 x band8, rows3/4 x band4) fit the register budget and keep the
    // swizzled stream at full duty. Narrow divisor bands (read-N-skip-N) measured BELOW
    // native layout at m>1. K2 rows4 prefers band 2 (measured 216 vs 197 Gw/s at band 4).
    const int max_band = mat.swz
        ? (rows <= 2 ? 8 : (rows == 4 && bits == 2 && !hb ? 2 : 4))
        : (rows == 1 ? band_cap : (12 / rows < 8 ? 12 / rows : 8));
    int n0 = tn0;
    while (n0 < tn1)
    {
        const int band = std::min(tn1 - n0, max_band);
        if constexpr (rows == 1)
        {
            if (band == 8)
            {
                vbmi_decode_band<bits, hb, rows, 8>(mat, in, tout, n0, ks);
                n0 += band;
                continue;
            }
        }
        switch (band)
        {
            case 1: vbmi_band<bits, hb, rows, 1>(mat, in, tout, n0, ks); break;
            case 2: vbmi_band<bits, hb, rows, 2>(mat, in, tout, n0, ks); break;
            case 3: vbmi_band<bits, hb, rows, 3>(mat, in, tout, n0, ks); break;
            case 4: vbmi_band<bits, hb, rows, 4>(mat, in, tout, n0, ks); break;
            case 5: vbmi_band<bits, hb, rows, 5>(mat, in, tout, n0, ks); break;
            case 6: vbmi_band<bits, hb, rows, 6>(mat, in, tout, n0, ks); break;
            case 7: vbmi_band<bits, hb, rows, 7>(mat, in, tout, n0, ks); break;
            default: vbmi_band<bits, hb, rows, 8>(mat, in, tout, n0, ks); break;
        }
        n0 += band;
    }
}

// Sum a group's split-K partials (parts slices of 2 x 128 int32, see KSlice) and apply the
// band kernels' epilogue: the integer sum is exact, so the result matches an unsplit run
M1_TARGET_VBMI
void finish_partials(const int32_t* raw, int parts, const PreparedIn& in, float* tout, int n, int n_base)
{
    for (int i = 0; i < in.rows; ++i)
    {
        const float scale = mul1_k_inv() * in.q[i];
        const __m512 corr = _mm512_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
        for (int col = 0; col < 128; col += 16)
        {
            __m512i acc = _mm512_loadu_si512(raw + i * 128 + col);
            for (int part = 1; part < parts; ++part)
                acc = _mm512_add_epi32(acc, _mm512_loadu_si512(raw + part * 256 + i * 128 + col));
            const __m512 out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(scale), corr);
            _mm512_storeu_ps(tout + static_cast<size_t>(i) * n + n_base * 16 + col, out);
        }
    }
}

}  // namespace
}  // namespace strata::kernels::cpu

namespace strata::kernels::cpu {
namespace {

// -------------------------------------------------------------------------------------------
//   AVX2
// -------------------------------------------------------------------------------------------

// maddubs saturates its i16 pair sums (2 * 255 * 127 > 32767), so the product bytes are split
// even/odd; each masked pair then holds a single u8 x s8 product

// State decode: AVX2 has no cross-lane permute wider than one 256-bit (8-lane) register, unlike
// AVX-512's vpermt2var (16-wide, spanning 2 registers = 32 lanes). A row's 8-column half can draw
// from any of the `bits` registers a k-tile occupies (packed_size = 16*bits u16 = bits registers
// of 8 u32 each), so instead of the VNNI path's fixed two-register-pair span, this walks every
// candidate register and blends in only the ones that actually contribute for a given (bits,
// row, half) -- resolved entirely at compile time via row/half/word-selector being template
// parameters, exactly mirroring how VNNI's hi/lo masks are compile-time per row. Requires the
// row loop itself to be compile-time-unrolled (below), not the runtime loop the gather-based
// first cut of this used: a runtime row made the blend masks runtime values too, which needs a
// variable blend (or a gather) instead of a free compile-time-immediate blend, and benchmarking
// showed AVX2 gather is not a win on this hardware (a modest 1.7x over the scalar-decode
// baseline, vs the several-x this register-permute version gets).

constexpr int avx2_regs(int bits, bool hb) { return (tile_words32(bits, hb) + 7) / 8; }

template <int bits, bool hb, int row, bool second_word, int half, int Reg>
constexpr uint8_t avx2_reg_mask()
{
    constexpr auto idx16 = make_row_indices<bits, hb, row, second_word>();
    uint8_t mask = 0;
    for (int i = 0; i < 8; ++i)
        if (idx16[half * 8 + i] / 8 == Reg) mask |= uint8_t(1) << i;
    return mask;
}

template <int bits, bool hb, int row, bool second_word, int half>
constexpr std::array<int32_t, 8> avx2_lane_idx()
{
    constexpr auto idx16 = make_row_indices<bits, hb, row, second_word>();
    std::array<int32_t, 8> out{};
    for (int i = 0; i < 8; ++i) out[i] = idx16[half * 8 + i] % 8;
    return out;
}

// Permutes+blends together only the registers that actually contribute a lane to this half, in
// increasing Reg order (skipped candidates cost nothing -- if constexpr eliminates them, so low
// bitrates collapse to a single unconditional permute, same as VNNI's cheapest case)
template <int bits, bool hb, int row, bool second_word, int half, int Reg = 0>
M1_TARGET_AVX2
inline __m256i avx2_gather_half(const __m256i (&preg)[avx2_regs(bits, hb)])
{
    // All-compile-time-constant arguments: the compiler folds this to a single constant load,
    // same as a hand-written lookup table. No lambda (this function is target-attributed, and
    // GCC does not propagate the target to a lambda's closure -- see file header note).
    constexpr auto li = avx2_lane_idx<bits, hb, row, second_word, half>();
    const __m256i lane_idx_v = _mm256_setr_epi32(li[0], li[1], li[2], li[3], li[4], li[5], li[6], li[7]);
    if constexpr (Reg + 1 >= avx2_regs(bits, hb))
    {
        // last candidate: every column not already claimed must come from here
        return _mm256_permutevar8x32_epi32(preg[Reg], lane_idx_v);
    }
    else
    {
        constexpr uint8_t mask = avx2_reg_mask<bits, hb, row, second_word, half, Reg>();
        if constexpr (mask == 0)
        {
            return avx2_gather_half<bits, hb, row, second_word, half, Reg + 1>(preg);
        }
        else
        {
            const __m256i cur = _mm256_permutevar8x32_epi32(preg[Reg], lane_idx_v);
            const __m256i rest = avx2_gather_half<bits, hb, row, second_word, half, Reg + 1>(preg);
            return _mm256_blend_epi32(rest, cur, mask);
        }
    }
}

// Decodes row `row`'s 16 states into two 8-wide registers (cols 0-7, cols 8-15) from the k-tile's
// pre-loaded registers; no scalar decode_state_scalar calls. b0/b1 and the funnel shift follow
// the same bit layout as decode_state_scalar; the shift is shared across each 8-column half (by
// construction of the tile's tensor-core permutation, the same invariant the VNNI path relies on
// for its single per-half s0/s1).
template <int bits, bool hb, int row>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_row_codes(const __m256i (&preg)[avx2_regs(bits, hb)], __m256i& codes_lo, __m256i& codes_hi)
{
    const __m256i a_lo = avx2_gather_half<bits, hb, row, false, 0>(preg);
    const __m256i b_lo = avx2_gather_half<bits, hb, row, true, 0>(preg);
    const __m256i a_hi = avx2_gather_half<bits, hb, row, false, 1>(preg);
    const __m256i b_hi = avx2_gather_half<bits, hb, row, true, 1>(preg);
    const __m256i mask16 = _mm256_set1_epi32(0xffff);
    if constexpr (hb)
    {
        // The shift alternates between columns at the half-integer rates (see make_col_shifts)
        constexpr auto sh = make_col_shifts<bits, hb, row, 0, false>();
        constexpr auto shc = make_col_shifts<bits, hb, row, 0, true>();
        const __m256i sh_lo = _mm256_setr_epi32(sh[0], sh[1], sh[2], sh[3], sh[4], sh[5], sh[6], sh[7]);
        const __m256i sh_hi = _mm256_setr_epi32(sh[8], sh[9], sh[10], sh[11], sh[12], sh[13], sh[14], sh[15]);
        const __m256i shc_lo = _mm256_setr_epi32(shc[0], shc[1], shc[2], shc[3], shc[4], shc[5], shc[6], shc[7]);
        const __m256i shc_hi = _mm256_setr_epi32(shc[8], shc[9], shc[10], shc[11], shc[12], shc[13], shc[14], shc[15]);
        codes_lo = _mm256_and_si256(_mm256_or_si256(
            _mm256_srlv_epi32(b_lo, sh_lo), _mm256_sllv_epi32(a_lo, shc_lo)), mask16);
        codes_hi = _mm256_and_si256(_mm256_or_si256(
            _mm256_srlv_epi32(b_hi, sh_hi), _mm256_sllv_epi32(a_hi, shc_hi)), mask16);
        return;
    }
    constexpr int s0 = row_shift<bits, hb, row>(0);
    constexpr int s1 = row_shift<bits, hb, row>(8);
    codes_lo = _mm256_and_si256(_mm256_or_si256(
        _mm256_srli_epi32(b_lo, s0), _mm256_slli_epi32(a_lo, 32 - s0)), mask16);
    codes_hi = _mm256_and_si256(_mm256_or_si256(
        _mm256_srli_epi32(b_hi, s1), _mm256_slli_epi32(a_hi, 32 - s1)), mask16);
}

// Rows == MAX_M retains the runtime bound for existing AVX2 callers.
template <int Rows = MAX_M>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_accum_row(__m256i codes_lo, __m256i codes_hi, const int32_t* splat_dup, int k,
    int m, __m256i (&acc)[Rows][2], const __m256i& mult, const __m256i& ones32, int row)
{
    static_assert(Rows > 0 && Rows <= MAX_M, "AVX2 row extent");
    // Bytesum-first accumulate: maddubs(prod, 0x01010101) sums each product-byte pair into an
    // i16 lane ((b0+b1), (b2+b3), <= 510). x is OUTSIDE the pair so vpmaddubsw cannot saturate
    // at full +-127 activations; one vpmaddwd per token row against splat_dup (x8 in both 16-bit
    // slots) then folds (b0+b1)*x+(b2+b3)*x into a single i32. 4 shared + 4 per-row ops,
    // bit-exact vs the 16-op masked accumulate it replaces (verified K1-K8 x m1-4 against an
    // exact scalar reference). The token loop is unrolled by hand: with a runtime-bounded loop
    // GCC spills the pair sums and pays per-iteration overhead (~1.4x on Zen 3).
    const __m256i p_lo = _mm256_maddubs_epi16(_mm256_mullo_epi32(codes_lo, mult), ones32);
    const __m256i p_hi = _mm256_maddubs_epi16(_mm256_mullo_epi32(codes_hi, mult), ones32);
    #define ACC_ROW(i) \
        if constexpr ((i) < Rows) \
        if (Rows != MAX_M || (i) < m) { \
            const __m256i xs = _mm256_set1_epi32(splat_dup[static_cast<size_t>(i) * k + row]); \
            acc[i][0] = _mm256_add_epi32(acc[i][0], _mm256_madd_epi16(p_lo, xs)); \
            acc[i][1] = _mm256_add_epi32(acc[i][1], _mm256_madd_epi16(p_hi, xs)); \
        }
    ACC_ROW(0) ACC_ROW(1) ACC_ROW(2) ACC_ROW(3)
    #undef ACC_ROW
}

// Word-level row pairing on AVX2 is gated to bits == 8 ONLY: measured +11% there (each gather
// walks all 8 candidate registers, so halving gathers wins even though the 4 shared word
// registers staying live across the even row's accumulate spills -- AVX2 has 16 architectural
// ymm registers). At every other K the same restructure measured neutral-to-negative
// (K3 -5% 1T / -14% 24T-cold on the 7960X); do not widen the gate without re-measuring.
template <int bits, bool hb, int row = 0>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_rows_accum(
    const __m256i (&preg)[avx2_regs(bits, hb)], const int32_t* splat_dup, int k, int m, __m256i (&acc)[MAX_M][2],
    const __m256i& mult, const __m256i& ones32)
{
    if constexpr (bits == 8 && !hb)
    {
        if constexpr (row < 16)
        {
            static_assert(word_pair_ok<bits, hb, row>(), "K8 pairs are fully eligible by layout");
            const __m256i a_lo = avx2_gather_half<bits, hb, row, false, 0>(preg);
            const __m256i b_lo = avx2_gather_half<bits, hb, row, true, 0>(preg);
            const __m256i a_hi = avx2_gather_half<bits, hb, row, false, 1>(preg);
            const __m256i b_hi = avx2_gather_half<bits, hb, row, true, 1>(preg);
            constexpr int s0 = row_shift<bits, hb, row>(0);
            constexpr int s1 = row_shift<bits, hb, row>(8);
            const __m256i mask16 = _mm256_set1_epi32(0xffff);
            __m256i codes_lo = _mm256_and_si256(_mm256_or_si256(
                _mm256_srli_epi32(b_lo, s0), _mm256_slli_epi32(a_lo, 32 - s0)), mask16);
            __m256i codes_hi = _mm256_and_si256(_mm256_or_si256(
                _mm256_srli_epi32(b_hi, s1), _mm256_slli_epi32(a_hi, 32 - s1)), mask16);
            avx2_accum_row(codes_lo, codes_hi, splat_dup, k, m, acc, mult, ones32, row);
            // Odd row: same gathered words, shifted by an extra `bits` (>= 32 shifts are
            // well-defined zero, so the slli term drops out cleanly when s - bits == 0)
            codes_lo = _mm256_and_si256(_mm256_or_si256(
                _mm256_srli_epi32(b_lo, s0 - bits), _mm256_slli_epi32(a_lo, 32 - (s0 - bits))), mask16);
            codes_hi = _mm256_and_si256(_mm256_or_si256(
                _mm256_srli_epi32(b_hi, s1 - bits), _mm256_slli_epi32(a_hi, 32 - (s1 - bits))), mask16);
            avx2_accum_row(codes_lo, codes_hi, splat_dup, k, m, acc, mult, ones32, row + 1);
            avx2_rows_accum<bits, hb, row + 2>(preg, splat_dup, k, m, acc, mult, ones32);
        }
    }
    else if constexpr (row < 16)
    {
        __m256i codes_lo, codes_hi;
        avx2_row_codes<bits, hb, row>(preg, codes_lo, codes_hi);
        avx2_accum_row(codes_lo, codes_hi, splat_dup, k, m, acc, mult, ones32, row);
        avx2_rows_accum<bits, hb, row + 1>(preg, splat_dup, k, m, acc, mult, ones32);
    }
}

template <int bits, bool hb>
M1_TARGET_AVX2
void avx2_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1)
{
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    const __m256i mult = _mm256_set1_epi32(static_cast<int32_t>(MUL1_MULT));
    const __m256i ones32 = _mm256_set1_epi32(0x01010101);
    const int32_t* splat_dup = in.splat_dup;

    // The k-major stream strides row_stride (>= 8 KB) per step, beyond what the HW prefetcher
    // tracks (swizzled AVX2 matrices skip this kernel: they run the prefetch-free band-2
    // avx2_swz2). Cold-stack (offloaded expert) microbench: +20..70% at K>=4, largest at K8,
    // warm-neutral, so always on. Distance 4 measured best cold (>= 2 everywhere within noise,
    // 4 adds another +10..35%
    // at K5-K8 cold); prefetching past the allocation end is architecturally safe.
    constexpr int pf_lines = (packed_size * 2 + 63) / 64;   // cache lines per tile row
    // bits==6 (96B rows) collapses at distance 4 when cold (reproducibly ~2x slower on both
    // the 7960X and a Zen5 box; the 3-line window from 4 rows out interacts badly with the
    // 96B stride). Distance 2 measures >= everywhere else for K6 while costing <2% warm.
    constexpr int pf_dist = (bits == 6) ? 2 : 4;

    for (int tile_n = tn0; tile_n < tn1; ++tile_n)
    {
        __m256i acc[MAX_M][2];
        for (int i = 0; i < m; ++i)
        {
            acc[i][0] = _mm256_setzero_si256();
            acc[i][1] = _mm256_setzero_si256();
        }

        const uint16_t* packed = mat.trellis + static_cast<size_t>(tile_n) * packed_size;
        const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
        for (int tile_k = 0; tile_k < tiles_k; ++tile_k, packed += row_stride)
        {
            const uint16_t* pf = packed + row_stride * pf_dist;
            #pragma unroll
            for (int l = 0; l < pf_lines; ++l)
                _mm_prefetch(reinterpret_cast<const char*>(pf) + l * 64, _MM_HINT_T0);

            const int32_t* splat_k = splat_dup + tile_k * 16;
            // One 256-bit (8xu32) register per 8 packed words. Integer rates fill `bits`
            // registers exactly; the half-integer rates end on a 4-word remainder, loaded as such
            // (the tile may be the last one of the allocation)
            constexpr int nreg = avx2_regs(bits, hb);
            __m256i preg[nreg];
            for (int i = 0; i < nreg - 1; ++i)
                preg[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + i * 16));
            if constexpr (hb)
                preg[nreg - 1] = _mm256_zextsi128_si256(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed + (nreg - 1) * 16)));
            else
                preg[nreg - 1] = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(packed + (nreg - 1) * 16));
            avx2_rows_accum<bits, hb>(preg, splat_k, mat.k, m, acc, mult, ones32);
        }

        for (int i = 0; i < m; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            float* out = tout + static_cast<size_t>(i) * mat.n + tile_n * 16;
            _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][0]), _mm256_set1_ps(scale), corr));
            _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][1]), _mm256_set1_ps(scale), corr));
        }
    }
}

}  // namespace
}  // namespace strata::kernels::cpu

namespace strata::kernels::cpu {
namespace {

// -------------------------------------------------------------------------------------------
//   AVX2 swizzle: band-2 kernel over the group-2 + planar layout
// -------------------------------------------------------------------------------------------

// Register holding a half-row's source dwords under the planar order: the half-row's dword
// residue class mod bits. All 8 columns must agree (the orbit property); a disagreement is
// a layout bug, caught at compile time by the caller's static_assert.
template <int bits, int row, bool second_word, int half>
constexpr int planar_reg()
{
    constexpr auto idx = make_row_indices<bits, false, row, second_word>();
    const int r = idx[half * 8] % bits;
    for (int c = 1; c < 8; ++c)
        if (idx[half * 8 + c] % bits != r) return -1;
    return r;
}

// True when the half-row's lanes are already 0..7 inside the register: GCC does not fold an
// identity vpermd (it emits the permute plus its constant), so those slots must return the
// register directly. Most row/half slots qualify at every rate, so the wasted permutes would be
// a measurable share of the kernel's ALU work.
template <int bits, int row, bool second_word, int half>
constexpr bool planar_identity()
{
    constexpr auto idx = make_row_indices<bits, false, row, second_word>();
    for (int c = 0; c < 8; ++c)
        if (idx[half * 8 + c] / bits != c) return false;
    return true;
}

// One vpermd replaces avx2_gather_half's register walk: native dword w of the tile lives at
// planar position 8 * (w % bits) + w / bits, i.e. in register w % bits at lane w / bits
template <int bits, int row, bool second_word, int half>
M1_TARGET_AVX2
inline __m256i avx2_gather_half_planar(const __m256i (&preg)[bits])
{
    static_assert(planar_reg<bits, row, second_word, half>() >= 0, "half-row words span registers");
    if constexpr (planar_identity<bits, row, second_word, half>())
        return preg[planar_reg<bits, row, second_word, half>()];
    constexpr auto idx = make_row_indices<bits, false, row, second_word>();
    const __m256i lane = _mm256_setr_epi32(
        idx[half * 8 + 0] / bits, idx[half * 8 + 1] / bits, idx[half * 8 + 2] / bits,
        idx[half * 8 + 3] / bits, idx[half * 8 + 4] / bits, idx[half * 8 + 5] / bits,
        idx[half * 8 + 6] / bits, idx[half * 8 + 7] / bits);
    return _mm256_permutevar8x32_epi32(preg[planar_reg<bits, row, second_word, half>()], lane);
}

template <int bits, int row>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_row_codes_planar(const __m256i (&preg)[bits], __m256i& codes_lo, __m256i& codes_hi)
{
    const __m256i a_lo = avx2_gather_half_planar<bits, row, false, 0>(preg);
    const __m256i b_lo = avx2_gather_half_planar<bits, row, true, 0>(preg);
    const __m256i a_hi = avx2_gather_half_planar<bits, row, false, 1>(preg);
    const __m256i b_hi = avx2_gather_half_planar<bits, row, true, 1>(preg);
    const __m256i mask16 = _mm256_set1_epi32(0xffff);
    constexpr int s0 = row_shift<bits, false, row>(0);
    constexpr int s1 = row_shift<bits, false, row>(8);
    codes_lo = _mm256_and_si256(_mm256_or_si256(
        _mm256_srli_epi32(b_lo, s0), _mm256_slli_epi32(a_lo, 32 - s0)), mask16);
    codes_hi = _mm256_and_si256(_mm256_or_si256(
        _mm256_srli_epi32(b_hi, s1), _mm256_slli_epi32(a_hi, 32 - s1)), mask16);
}

template <int bits, int row = 0, int Rows = MAX_M>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_rows_accum_planar(
    const __m256i (&preg)[bits], const int32_t* splat_dup, int k, int m, __m256i (&acc)[Rows][2],
    const __m256i& mult, const __m256i& ones32)
{
    if constexpr (row < 16)
    {
        __m256i codes_lo, codes_hi;
        avx2_row_codes_planar<bits, row>(preg, codes_lo, codes_hi);
        avx2_accum_row<Rows>(codes_lo, codes_hi, splat_dup, k, m, acc, mult, ones32, row);
        avx2_rows_accum_planar<bits, row + 1, Rows>(preg, splat_dup, k, m, acc, mult, ones32);
    }
}

// The AVX2 analogue of the AVX-512 band kernels: two adjacent n-tiles per k-step, each
// accumulated with the production per-tile body, so output is bit-identical to avx2_tiles.
// On the group-2 tile order (tile (kt, nt) at (nt/2, kt, nt%2)) the pair's k-stream is one
// sequential run: no software prefetch needed, and the native layout's row_stride-sized
// k-step (tens of KB, a new page every step) collapses to one page per 8-16 steps. Group 2
// is the widest band that pays: 2 tiles x 2 ymm accumulators plus the tile registers already
// use most of the 16 ymm at m=1 (the AVX-512 group-8 order cannot be banded here at all),
// and a band-4 kernel over a group-4 order was measured anyway -- spill-free, yet slower at
// every rate on Zen 3 and Zen 5: band-2 already runs the kernel at its throughput ceiling,
// and a wider band removes no per-weight work.
//
// The tile dwords are additionally planar-repacked by the loader: native dword w of a tile
// moves to 8 * (w % bits) + w / bits. Under the tc-perm layout a half-row's 8 source dwords
// advance by exactly `bits` per column, i.e. they form one residue class mod bits, and the
// planar order puts that class in a single 8-dword register. Every gather then collapses to
// one vpermd (or nothing) instead of avx2_tiles' O(bits) register walk with blends. That
// removes the rate-proportional ALU wall of the walk (every rate lands at the accumulate
// ceiling) and frees the registers the walk needed -- without planar the band-2 body spills
// at the odd and high rates, which would lock those rates out of the swizzle. Half-integer
// rates are never packed on this tier: their per-column word step is not integral, so the
// residue classes do not partition the tile, and avx2_swz2 has no hb instances.
//
// tn0/tn1 are always even: assign_gemvs splits in 8-tile groups (2-tile aligned) and
// tiles_n is a multiple of 8. There is no per-tile edge handling.
template <int bits, int Rows = MAX_M>
M1_TARGET_AVX2
void avx2_swz2(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1)
{
    const int rows = Rows == MAX_M ? m : Rows;
    const int tiles_k = mat.k / 16;
    constexpr int packed_size = 16 * bits;
    const __m256i mult = _mm256_set1_epi32(static_cast<int32_t>(MUL1_MULT));
    const __m256i ones32 = _mm256_set1_epi32(0x01010101);
    const int32_t* splat_dup = in.splat_dup;
    const size_t step = static_cast<size_t>(2) * packed_size;

    for (int pair = tn0; pair < tn1; pair += 2)
    {
        __m256i accA[Rows][2], accB[Rows][2];
        for (int i = 0; i < rows; ++i)
        {
            accA[i][0] = _mm256_setzero_si256(); accA[i][1] = _mm256_setzero_si256();
            accB[i][0] = _mm256_setzero_si256(); accB[i][1] = _mm256_setzero_si256();
        }
        const uint16_t* pA = mat.trellis
            + static_cast<size_t>(pair >> 1) * tiles_k * 2 * packed_size;
        const uint16_t* pB = pA + packed_size;
        for (int tile_k = 0; tile_k < tiles_k; ++tile_k, pA += step, pB += step)
        {
            const int32_t* dup = splat_dup + tile_k * 16;
            __m256i preg[bits];
            for (int i = 0; i < bits; ++i)
                preg[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pA + i * 16));
            avx2_rows_accum_planar<bits, 0, Rows>(preg, dup, mat.k, rows, accA, mult, ones32);
            for (int i = 0; i < bits; ++i)
                preg[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pB + i * 16));
            avx2_rows_accum_planar<bits, 0, Rows>(preg, dup, mat.k, rows, accB, mult, ones32);
        }
        for (int i = 0; i < rows; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            float* outA = tout + static_cast<size_t>(i) * mat.n + pair * 16;
            float* outB = outA + 16;
            _mm256_storeu_ps(outA, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accA[i][0]), _mm256_set1_ps(scale), corr));
            _mm256_storeu_ps(outA + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accA[i][1]), _mm256_set1_ps(scale), corr));
            _mm256_storeu_ps(outB, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accB[i][0]), _mm256_set1_ps(scale), corr));
            _mm256_storeu_ps(outB + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accB[i][1]), _mm256_set1_ps(scale), corr));
        }
    }
}

// -------------------------------------------------------------------------------------------
//   Scalar fallback
// -------------------------------------------------------------------------------------------

template <int bits, bool hb>
void scalar_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1)
{
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    constexpr auto perm = make_tc_perm();

    for (int tile_n = tn0; tile_n < tn1; ++tile_n)
    {
        float acc[MAX_M][16] = {};
        for (int tile_k = 0; tile_k < tiles_k; ++tile_k)
        {
            const uint16_t* packed = mat.trellis + (static_cast<size_t>(tile_k) * tiles_n + tile_n) * packed_size;
            float tile[256];

            for (int t = 0; t < 256; ++t)
                tile[perm[t]] = decode_mul1_scalar(decode_state_scalar<bits, hb>(packed, t));

            for (int i = 0; i < m; ++i)
            {
                const float* x = in.tin + static_cast<size_t>(i) * mat.k + tile_k * 16;
                for (int r = 0; r < 16; ++r)
                    for (int c = 0; c < 16; ++c)
                        acc[i][c] += x[r] * tile[r * 16 + c];
            }
        }
        for (int i = 0; i < m; ++i)
            std::memcpy(tout + static_cast<size_t>(i) * mat.n + tile_n * 16, acc[i], 16 * sizeof(float));
    }
}

// -------------------------------------------------------------------------------------------
//   Dispatch
// -------------------------------------------------------------------------------------------

// ks (split-K slice, see KSlice): VBMI tier only and never K8, which that tier routes to the VNNI
// kernels; decode_phase checks split_k_ok first
void run_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
               const KSlice* ks = nullptr)
{
    if (tn0 >= tn1) return;
    switch (g_isa) {
        case Isa::Vbmi:
        {
            if (mat.hb)
            {
                switch (mat.bits * 4 + m - 1)
                {
                    case 1 * 4 + 0: vbmi_tiles<1, true, 1>(mat, in, tout, tn0, tn1, ks); return;
                    case 1 * 4 + 1: vbmi_tiles<1, true, 2>(mat, in, tout, tn0, tn1, ks); return;
                    case 1 * 4 + 2: vbmi_tiles<1, true, 3>(mat, in, tout, tn0, tn1, ks); return;
                    case 1 * 4 + 3: vbmi_tiles<1, true, 4>(mat, in, tout, tn0, tn1, ks); return;
                    case 2 * 4 + 0: vbmi_tiles<2, true, 1>(mat, in, tout, tn0, tn1, ks); return;
                    case 2 * 4 + 1: vbmi_tiles<2, true, 2>(mat, in, tout, tn0, tn1, ks); return;
                    case 2 * 4 + 2: vbmi_tiles<2, true, 3>(mat, in, tout, tn0, tn1, ks); return;
                    case 2 * 4 + 3: vbmi_tiles<2, true, 4>(mat, in, tout, tn0, tn1, ks); return;
                    case 3 * 4 + 0: vbmi_tiles<3, true, 1>(mat, in, tout, tn0, tn1, ks); return;
                    case 3 * 4 + 1: vbmi_tiles<3, true, 2>(mat, in, tout, tn0, tn1, ks); return;
                    case 3 * 4 + 2: vbmi_tiles<3, true, 3>(mat, in, tout, tn0, tn1, ks); return;
                    case 3 * 4 + 3: vbmi_tiles<3, true, 4>(mat, in, tout, tn0, tn1, ks); return;
                    case 4 * 4 + 0: vbmi_tiles<4, true, 1>(mat, in, tout, tn0, tn1, ks); return;
                    case 4 * 4 + 1: vbmi_tiles<4, true, 2>(mat, in, tout, tn0, tn1, ks); return;
                    case 4 * 4 + 2: vbmi_tiles<4, true, 3>(mat, in, tout, tn0, tn1, ks); return;
                    case 4 * 4 + 3: vbmi_tiles<4, true, 4>(mat, in, tout, tn0, tn1, ks); return;
                }
                return;
            }
            switch (mat.bits * 4 + m - 1)
            {
                case 1 * 4 + 0: vbmi_tiles<1, false, 1>(mat, in, tout, tn0, tn1, ks); return;
                case 1 * 4 + 1: vbmi_tiles<1, false, 2>(mat, in, tout, tn0, tn1, ks); return;
                case 1 * 4 + 2: vbmi_tiles<1, false, 3>(mat, in, tout, tn0, tn1, ks); return;
                case 1 * 4 + 3: vbmi_tiles<1, false, 4>(mat, in, tout, tn0, tn1, ks); return;
                case 2 * 4 + 0: vbmi_tiles<2, false, 1>(mat, in, tout, tn0, tn1, ks); return;
                case 2 * 4 + 1: vbmi_tiles<2, false, 2>(mat, in, tout, tn0, tn1, ks); return;
                case 2 * 4 + 2: vbmi_tiles<2, false, 3>(mat, in, tout, tn0, tn1, ks); return;
                case 2 * 4 + 3: vbmi_tiles<2, false, 4>(mat, in, tout, tn0, tn1, ks); return;
                case 3 * 4 + 0: vbmi_tiles<3, false, 1>(mat, in, tout, tn0, tn1, ks); return;
                case 3 * 4 + 1: vbmi_tiles<3, false, 2>(mat, in, tout, tn0, tn1, ks); return;
                case 3 * 4 + 2: vbmi_tiles<3, false, 3>(mat, in, tout, tn0, tn1, ks); return;
                case 3 * 4 + 3: vbmi_tiles<3, false, 4>(mat, in, tout, tn0, tn1, ks); return;
                case 4 * 4 + 0: vbmi_tiles<4, false, 1>(mat, in, tout, tn0, tn1, ks); return;
                case 4 * 4 + 1: vbmi_tiles<4, false, 2>(mat, in, tout, tn0, tn1, ks); return;
                case 4 * 4 + 2: vbmi_tiles<4, false, 3>(mat, in, tout, tn0, tn1, ks); return;
                case 4 * 4 + 3: vbmi_tiles<4, false, 4>(mat, in, tout, tn0, tn1, ks); return;
                case 5 * 4 + 0: vbmi_tiles<5, false, 1>(mat, in, tout, tn0, tn1, ks); return;
                case 5 * 4 + 1: vbmi_tiles<5, false, 2>(mat, in, tout, tn0, tn1, ks); return;
                case 5 * 4 + 2: vbmi_tiles<5, false, 3>(mat, in, tout, tn0, tn1, ks); return;
                case 5 * 4 + 3: vbmi_tiles<5, false, 4>(mat, in, tout, tn0, tn1, ks); return;
                case 6 * 4 + 0: vbmi_tiles<6, false, 1>(mat, in, tout, tn0, tn1, ks); return;
                case 6 * 4 + 1: vbmi_tiles<6, false, 2>(mat, in, tout, tn0, tn1, ks); return;
                case 6 * 4 + 2: vbmi_tiles<6, false, 3>(mat, in, tout, tn0, tn1, ks); return;
                case 6 * 4 + 3: vbmi_tiles<6, false, 4>(mat, in, tout, tn0, tn1, ks); return;
                case 7 * 4 + 0: vbmi_tiles<7, false, 1>(mat, in, tout, tn0, tn1, ks); return;
                case 7 * 4 + 1: vbmi_tiles<7, false, 2>(mat, in, tout, tn0, tn1, ks); return;
                case 7 * 4 + 2: vbmi_tiles<7, false, 3>(mat, in, tout, tn0, tn1, ks); return;
                case 7 * 4 + 3: vbmi_tiles<7, false, 4>(mat, in, tout, tn0, tn1, ks); return;
                // K8: byte pairing impossible (shift % 8 == 0) and the byte windows straddle
                // the register pairs -- measured slower than the dword scheme, so route there
                case 8 * 4 + 0: vnni_tiles<8, false, 1>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 1: vnni_tiles<8, false, 2>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 2: vnni_tiles<8, false, 3>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 3: vnni_tiles<8, false, 4>(mat, in, tout, tn0, tn1); return;
            }
            return;
        }
        case Isa::Vnni:
        {
            if (mat.hb)
            {
                switch (mat.bits * 4 + m - 1)
                {
                    case 1 * 4 + 0: vnni_tiles<1, true, 1>(mat, in, tout, tn0, tn1); return;
                    case 1 * 4 + 1: vnni_tiles<1, true, 2>(mat, in, tout, tn0, tn1); return;
                    case 1 * 4 + 2: vnni_tiles<1, true, 3>(mat, in, tout, tn0, tn1); return;
                    case 1 * 4 + 3: vnni_tiles<1, true, 4>(mat, in, tout, tn0, tn1); return;
                    case 2 * 4 + 0: vnni_tiles<2, true, 1>(mat, in, tout, tn0, tn1); return;
                    case 2 * 4 + 1: vnni_tiles<2, true, 2>(mat, in, tout, tn0, tn1); return;
                    case 2 * 4 + 2: vnni_tiles<2, true, 3>(mat, in, tout, tn0, tn1); return;
                    case 2 * 4 + 3: vnni_tiles<2, true, 4>(mat, in, tout, tn0, tn1); return;
                    case 3 * 4 + 0: vnni_tiles<3, true, 1>(mat, in, tout, tn0, tn1); return;
                    case 3 * 4 + 1: vnni_tiles<3, true, 2>(mat, in, tout, tn0, tn1); return;
                    case 3 * 4 + 2: vnni_tiles<3, true, 3>(mat, in, tout, tn0, tn1); return;
                    case 3 * 4 + 3: vnni_tiles<3, true, 4>(mat, in, tout, tn0, tn1); return;
                    case 4 * 4 + 0: vnni_tiles<4, true, 1>(mat, in, tout, tn0, tn1); return;
                    case 4 * 4 + 1: vnni_tiles<4, true, 2>(mat, in, tout, tn0, tn1); return;
                    case 4 * 4 + 2: vnni_tiles<4, true, 3>(mat, in, tout, tn0, tn1); return;
                    case 4 * 4 + 3: vnni_tiles<4, true, 4>(mat, in, tout, tn0, tn1); return;
                }
                return;
            }
            switch (mat.bits * 4 + m - 1)
            {
                case 1 * 4 + 0: vnni_tiles<1, false, 1>(mat, in, tout, tn0, tn1); return;
                case 1 * 4 + 1: vnni_tiles<1, false, 2>(mat, in, tout, tn0, tn1); return;
                case 1 * 4 + 2: vnni_tiles<1, false, 3>(mat, in, tout, tn0, tn1); return;
                case 1 * 4 + 3: vnni_tiles<1, false, 4>(mat, in, tout, tn0, tn1); return;
                case 2 * 4 + 0: vnni_tiles<2, false, 1>(mat, in, tout, tn0, tn1); return;
                case 2 * 4 + 1: vnni_tiles<2, false, 2>(mat, in, tout, tn0, tn1); return;
                case 2 * 4 + 2: vnni_tiles<2, false, 3>(mat, in, tout, tn0, tn1); return;
                case 2 * 4 + 3: vnni_tiles<2, false, 4>(mat, in, tout, tn0, tn1); return;
                case 3 * 4 + 0: vnni_tiles<3, false, 1>(mat, in, tout, tn0, tn1); return;
                case 3 * 4 + 1: vnni_tiles<3, false, 2>(mat, in, tout, tn0, tn1); return;
                case 3 * 4 + 2: vnni_tiles<3, false, 3>(mat, in, tout, tn0, tn1); return;
                case 3 * 4 + 3: vnni_tiles<3, false, 4>(mat, in, tout, tn0, tn1); return;
                case 4 * 4 + 0: vnni_tiles<4, false, 1>(mat, in, tout, tn0, tn1); return;
                case 4 * 4 + 1: vnni_tiles<4, false, 2>(mat, in, tout, tn0, tn1); return;
                case 4 * 4 + 2: vnni_tiles<4, false, 3>(mat, in, tout, tn0, tn1); return;
                case 4 * 4 + 3: vnni_tiles<4, false, 4>(mat, in, tout, tn0, tn1); return;
                case 5 * 4 + 0: vnni_tiles<5, false, 1>(mat, in, tout, tn0, tn1); return;
                case 5 * 4 + 1: vnni_tiles<5, false, 2>(mat, in, tout, tn0, tn1); return;
                case 5 * 4 + 2: vnni_tiles<5, false, 3>(mat, in, tout, tn0, tn1); return;
                case 5 * 4 + 3: vnni_tiles<5, false, 4>(mat, in, tout, tn0, tn1); return;
                case 6 * 4 + 0: vnni_tiles<6, false, 1>(mat, in, tout, tn0, tn1); return;
                case 6 * 4 + 1: vnni_tiles<6, false, 2>(mat, in, tout, tn0, tn1); return;
                case 6 * 4 + 2: vnni_tiles<6, false, 3>(mat, in, tout, tn0, tn1); return;
                case 6 * 4 + 3: vnni_tiles<6, false, 4>(mat, in, tout, tn0, tn1); return;
                case 7 * 4 + 0: vnni_tiles<7, false, 1>(mat, in, tout, tn0, tn1); return;
                case 7 * 4 + 1: vnni_tiles<7, false, 2>(mat, in, tout, tn0, tn1); return;
                case 7 * 4 + 2: vnni_tiles<7, false, 3>(mat, in, tout, tn0, tn1); return;
                case 7 * 4 + 3: vnni_tiles<7, false, 4>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 0: vnni_tiles<8, false, 1>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 1: vnni_tiles<8, false, 2>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 2: vnni_tiles<8, false, 3>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 3: vnni_tiles<8, false, 4>(mat, in, tout, tn0, tn1); return;
            }
            return;
        }
        case Isa::Bw:
        {
            if (mat.hb)
            {
                switch (mat.bits * 4 + m - 1)
                {
                    case 1 * 4 + 0: bw_tiles<1, true, 1>(mat, in, tout, tn0, tn1); return;
                    case 1 * 4 + 1: bw_tiles<1, true, 2>(mat, in, tout, tn0, tn1); return;
                    case 1 * 4 + 2: bw_tiles<1, true, 3>(mat, in, tout, tn0, tn1); return;
                    case 1 * 4 + 3: bw_tiles<1, true, 4>(mat, in, tout, tn0, tn1); return;
                    case 2 * 4 + 0: bw_tiles<2, true, 1>(mat, in, tout, tn0, tn1); return;
                    case 2 * 4 + 1: bw_tiles<2, true, 2>(mat, in, tout, tn0, tn1); return;
                    case 2 * 4 + 2: bw_tiles<2, true, 3>(mat, in, tout, tn0, tn1); return;
                    case 2 * 4 + 3: bw_tiles<2, true, 4>(mat, in, tout, tn0, tn1); return;
                    case 3 * 4 + 0: bw_tiles<3, true, 1>(mat, in, tout, tn0, tn1); return;
                    case 3 * 4 + 1: bw_tiles<3, true, 2>(mat, in, tout, tn0, tn1); return;
                    case 3 * 4 + 2: bw_tiles<3, true, 3>(mat, in, tout, tn0, tn1); return;
                    case 3 * 4 + 3: bw_tiles<3, true, 4>(mat, in, tout, tn0, tn1); return;
                    case 4 * 4 + 0: bw_tiles<4, true, 1>(mat, in, tout, tn0, tn1); return;
                    case 4 * 4 + 1: bw_tiles<4, true, 2>(mat, in, tout, tn0, tn1); return;
                    case 4 * 4 + 2: bw_tiles<4, true, 3>(mat, in, tout, tn0, tn1); return;
                    case 4 * 4 + 3: bw_tiles<4, true, 4>(mat, in, tout, tn0, tn1); return;
                }
                return;
            }
            switch (mat.bits * 4 + m - 1)
            {
                case 1 * 4 + 0: bw_tiles<1, false, 1>(mat, in, tout, tn0, tn1); return;
                case 1 * 4 + 1: bw_tiles<1, false, 2>(mat, in, tout, tn0, tn1); return;
                case 1 * 4 + 2: bw_tiles<1, false, 3>(mat, in, tout, tn0, tn1); return;
                case 1 * 4 + 3: bw_tiles<1, false, 4>(mat, in, tout, tn0, tn1); return;
                case 2 * 4 + 0: bw_tiles<2, false, 1>(mat, in, tout, tn0, tn1); return;
                case 2 * 4 + 1: bw_tiles<2, false, 2>(mat, in, tout, tn0, tn1); return;
                case 2 * 4 + 2: bw_tiles<2, false, 3>(mat, in, tout, tn0, tn1); return;
                case 2 * 4 + 3: bw_tiles<2, false, 4>(mat, in, tout, tn0, tn1); return;
                case 3 * 4 + 0: bw_tiles<3, false, 1>(mat, in, tout, tn0, tn1); return;
                case 3 * 4 + 1: bw_tiles<3, false, 2>(mat, in, tout, tn0, tn1); return;
                case 3 * 4 + 2: bw_tiles<3, false, 3>(mat, in, tout, tn0, tn1); return;
                case 3 * 4 + 3: bw_tiles<3, false, 4>(mat, in, tout, tn0, tn1); return;
                case 4 * 4 + 0: bw_tiles<4, false, 1>(mat, in, tout, tn0, tn1); return;
                case 4 * 4 + 1: bw_tiles<4, false, 2>(mat, in, tout, tn0, tn1); return;
                case 4 * 4 + 2: bw_tiles<4, false, 3>(mat, in, tout, tn0, tn1); return;
                case 4 * 4 + 3: bw_tiles<4, false, 4>(mat, in, tout, tn0, tn1); return;
                case 5 * 4 + 0: bw_tiles<5, false, 1>(mat, in, tout, tn0, tn1); return;
                case 5 * 4 + 1: bw_tiles<5, false, 2>(mat, in, tout, tn0, tn1); return;
                case 5 * 4 + 2: bw_tiles<5, false, 3>(mat, in, tout, tn0, tn1); return;
                case 5 * 4 + 3: bw_tiles<5, false, 4>(mat, in, tout, tn0, tn1); return;
                case 6 * 4 + 0: bw_tiles<6, false, 1>(mat, in, tout, tn0, tn1); return;
                case 6 * 4 + 1: bw_tiles<6, false, 2>(mat, in, tout, tn0, tn1); return;
                case 6 * 4 + 2: bw_tiles<6, false, 3>(mat, in, tout, tn0, tn1); return;
                case 6 * 4 + 3: bw_tiles<6, false, 4>(mat, in, tout, tn0, tn1); return;
                case 7 * 4 + 0: bw_tiles<7, false, 1>(mat, in, tout, tn0, tn1); return;
                case 7 * 4 + 1: bw_tiles<7, false, 2>(mat, in, tout, tn0, tn1); return;
                case 7 * 4 + 2: bw_tiles<7, false, 3>(mat, in, tout, tn0, tn1); return;
                case 7 * 4 + 3: bw_tiles<7, false, 4>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 0: bw_tiles<8, false, 1>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 1: bw_tiles<8, false, 2>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 2: bw_tiles<8, false, 3>(mat, in, tout, tn0, tn1); return;
                case 8 * 4 + 3: bw_tiles<8, false, 4>(mat, in, tout, tn0, tn1); return;
            }
            return;
        }
        case Isa::Avx2:
        {
            // Swizzled matrices on this tier are always group-2 + planar dwords (the rule
            // couples the two, the repack cache follows the same rule and the resolved matrix
            // re-derives the flag from it, so bytes and kernel cannot drift). Half rates are
            // never swizzled here and take the hb branch below.
            if (mat.swz)
            {
                // Compile-time row count for two and three rows (two tokens, or one token split
                // into a wide pair), which lets the row guards and accumulator extent fold away.
                // Four rows keep the runtime bound, where the fully unrolled accumulators spill.
                // One row: GCC already folds the runtime guards into its best code and loses a
                // little to the constant; Clang needs it (its single-row runtime code keeps the
                // accumulators in memory)
                #if defined(__clang__)
                #define AVX2_SWZ2_ROW1(B) case 1: avx2_swz2<B, 1>(mat, in, tout, m, tn0, tn1); return;
                #else
                #define AVX2_SWZ2_ROW1(B)
                #endif
                #define AVX2_SWZ2_ROWS(B) \
                    switch (m) { \
                        AVX2_SWZ2_ROW1(B) \
                        case 2: avx2_swz2<B, 2>(mat, in, tout, m, tn0, tn1); return; \
                        case 3: avx2_swz2<B, 3>(mat, in, tout, m, tn0, tn1); return; \
                        default: avx2_swz2<B>(mat, in, tout, m, tn0, tn1); return; }
                switch (mat.bits)
                {
                    case 1: AVX2_SWZ2_ROWS(1)
                    case 2: AVX2_SWZ2_ROWS(2)
                    case 3: AVX2_SWZ2_ROWS(3)
                    case 4: AVX2_SWZ2_ROWS(4)
                    case 5: AVX2_SWZ2_ROWS(5)
                    case 6: AVX2_SWZ2_ROWS(6)
                    case 7: AVX2_SWZ2_ROWS(7)
                    default: AVX2_SWZ2_ROWS(8)
                }
                #undef AVX2_SWZ2_ROWS
                #undef AVX2_SWZ2_ROW1
            }
            if (mat.hb)
            {
                switch (mat.bits)
                {
                    case 1: avx2_tiles<1, true>(mat, in, tout, m, tn0, tn1); return;
                    case 2: avx2_tiles<2, true>(mat, in, tout, m, tn0, tn1); return;
                    case 3: avx2_tiles<3, true>(mat, in, tout, m, tn0, tn1); return;
                    case 4: avx2_tiles<4, true>(mat, in, tout, m, tn0, tn1); return;
                }
                return;
            }
            switch (mat.bits)
            {
                case 1: avx2_tiles<1, false>(mat, in, tout, m, tn0, tn1); return;
                case 2: avx2_tiles<2, false>(mat, in, tout, m, tn0, tn1); return;
                case 3: avx2_tiles<3, false>(mat, in, tout, m, tn0, tn1); return;
                case 4: avx2_tiles<4, false>(mat, in, tout, m, tn0, tn1); return;
                case 5: avx2_tiles<5, false>(mat, in, tout, m, tn0, tn1); return;
                case 6: avx2_tiles<6, false>(mat, in, tout, m, tn0, tn1); return;
                case 7: avx2_tiles<7, false>(mat, in, tout, m, tn0, tn1); return;
                default: avx2_tiles<8, false>(mat, in, tout, m, tn0, tn1); return;
            }
        }
        case Isa::Scalar:
        {
            if (mat.hb)
            {
                switch (mat.bits)
                {
                    case 1: scalar_tiles<1, true>(mat, in, tout, m, tn0, tn1); return;
                    case 2: scalar_tiles<2, true>(mat, in, tout, m, tn0, tn1); return;
                    case 3: scalar_tiles<3, true>(mat, in, tout, m, tn0, tn1); return;
                    case 4: scalar_tiles<4, true>(mat, in, tout, m, tn0, tn1); return;
                }
                return;
            }
            switch (mat.bits)
            {
                case 1: scalar_tiles<1, false>(mat, in, tout, m, tn0, tn1); return;
                case 2: scalar_tiles<2, false>(mat, in, tout, m, tn0, tn1); return;
                case 3: scalar_tiles<3, false>(mat, in, tout, m, tn0, tn1); return;
                case 4: scalar_tiles<4, false>(mat, in, tout, m, tn0, tn1); return;
                case 5: scalar_tiles<5, false>(mat, in, tout, m, tn0, tn1); return;
                case 6: scalar_tiles<6, false>(mat, in, tout, m, tn0, tn1); return;
                case 7: scalar_tiles<7, false>(mat, in, tout, m, tn0, tn1); return;
                default: scalar_tiles<8, false>(mat, in, tout, m, tn0, tn1); return;
            }
        }
    }
}

}  // namespace
}  // namespace strata::kernels::cpu

#include <fstream>

namespace strata::kernels::cpu {
namespace {

// -------------------------------------------------------------------------------------------
//   Thread pool (persistent, spin-parked; master participates as worker 0)
// -------------------------------------------------------------------------------------------

typedef void (*PoolFn)(void* ctx, int worker, int num_workers);

// Physical-core-first CPU ordering: one logical CPU per distinct physical core, SMT siblings
// appended after. Pinning the workers to it keeps two of them off one physical core and, with
// the host process confined to its own core, off the host's threads: a worker that shares a
// core with other work is the straggler at every per-phase barrier.
//
// Strata: worker 0 is the CALLING thread (the session loop, whose affinity Strata already
// owns) and is never pinned by the pool; workers 1.. take core_order[1..], leaving
// core_order[0] (the first physical core) to the host. STRATA_EXL3_CPU_PIN=0 floats the
// workers.
//
// Linux: entries are plain logical CPU indices (as taken by CPU_SET). Windows: entries encode
// (processor group << 16) | bit-within-group, decoded by Pool::pin_self.
struct CoreOrder
{
    std::vector<int> order;
    int n_phys = 0;
};

#ifdef __linux__
inline CoreOrder physical_core_order()
{
    std::vector<int> order;
    std::map<std::pair<int, int>, int> seen;
    std::vector<int> smt_siblings;
    std::map<int, std::vector<int>> siblings;
    std::map<std::pair<int, int>, std::vector<int>> llc_cores;
    const char* spread_env = std::getenv("STRATA_EXL3_CPU_SPREAD");
    const bool spread = spread_env && spread_env[0] == '1';
    bool have_llc = true;
    const int ncpu = static_cast<int>(std::thread::hardware_concurrency());
    for (int cpu = 0; cpu < ncpu; ++cpu)
    {
        auto read_int = [&](const char* file) -> int {
            std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/" + file);
            int v = -1;
            f >> v;
            return v;
        };
        const int core_id = read_int("topology/core_id");
        const int pkg_id = read_int("topology/physical_package_id");
        if (core_id < 0) { order.push_back(cpu); have_llc = false; continue; }   // topology unreadable: fall back
        auto key = std::make_pair(pkg_id, core_id);
        if (seen.find(key) == seen.end())
        {
            seen[key] = cpu;
            order.push_back(cpu);
            if (spread)
            {
                int llc_id = -1;
                for (int index = 0; index < 8; ++index)
                {
                    const std::string path = "cache/index" + std::to_string(index);
                    const int level = read_int((path + "/level").c_str());
                    if (level < 0) break;
                    if (level == 3) { llc_id = read_int((path + "/id").c_str()); break; }
                }
                if (pkg_id < 0 || llc_id < 0) have_llc = false;
                llc_cores[{pkg_id, llc_id}].push_back(cpu);
            }
        }
        else
        {
            smt_siblings.push_back(cpu);
            siblings[seen[key]].push_back(cpu);
        }
    }
    // With a reduced pool, contiguous CPU IDs can confine all workers to only one or two CCDs.
    // Opt-in round-robin placement uses each L3 domain before adding more cores to any one
    // domain. This does not place memory across NUMA nodes; multi-socket hosts must benchmark
    // their own allocation.
    if (spread && have_llc && llc_cores.size() > 1)
    {
        order.clear();
        for (size_t round = 0;; ++round)
        {
            bool added = false;
            for (const auto& domain : llc_cores)
                if (round < domain.second.size())
                {
                    order.push_back(domain.second[round]);
                    added = true;
                }
            if (!added) break;
        }
        smt_siblings.clear();
        for (int cpu : order)
            smt_siblings.insert(smt_siblings.end(), siblings[cpu].begin(), siblings[cpu].end());
    }
    const int n_phys = static_cast<int>(order.size());
    order.insert(order.end(), smt_siblings.begin(), smt_siblings.end());
    return { order, n_phys };
}
#else
inline CoreOrder physical_core_order()
{
    std::vector<int> order, smt_siblings;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return {};
    std::vector<char> buf(len);
    auto* first_rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, first_rec, &len)) return {};
    size_t off = 0;
    while (off < len)
    {
        auto* rec = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
        if (rec->Relationship == RelationProcessorCore)
        {
            bool first = true;
            for (WORD g = 0; g < rec->Processor.GroupCount; ++g)
            {
                const GROUP_AFFINITY& ga = rec->Processor.GroupMask[g];
                for (int bit = 0; bit < 64; ++bit)
                {
                    if (ga.Mask & (KAFFINITY(1) << bit))
                    {
                        const int enc = (static_cast<int>(ga.Group) << 16) | bit;
                        if (first) { order.push_back(enc); first = false; }
                        else smt_siblings.push_back(enc);
                    }
                }
            }
        }
        off += rec->Size;
    }
    const int n_phys = static_cast<int>(order.size());
    order.insert(order.end(), smt_siblings.begin(), smt_siblings.end());
    return { order, n_phys };
}
#endif

inline bool pin_threads_enabled()
{
    static const bool v = [] {
        const char* e = std::getenv("STRATA_EXL3_CPU_PIN");
        return !(e && *e == '0');
    }();
    return v;
}

struct Pool
{
    ~Pool() {
        // Retire detached helpers before their dispatch storage is freed. Do not
        // call ensure(): an unused or failed pool must not parse settings/spawn.
        limit.store(1, std::memory_order_relaxed);
        while (live.load(std::memory_order_acquire) > 0) {
#ifndef __linux__
            WakeByAddressAll(&dispatch);
#endif
            std::this_thread::yield();
        }
    }
    int spawned = 0;
    // One word per dispatch: generation in the high bits, participant count in the low 16. A
    // worker reads both in a single load, so a worker that was preempted between observing a
    // new generation and reading its participant count can never pair a stale generation with
    // the next dispatch's count
    std::atomic<uint64_t> dispatch{0};
    uint64_t generation = 0;
    std::atomic<uint64_t> done{0};
    std::atomic<PoolFn> fn{nullptr};
    void* ctx = nullptr;
    int num_workers = 1;
    static constexpr int DISPATCH_NW_BITS = 16;
    static int dispatch_nw(uint64_t d) { return (int) (d & ((1ull << DISPATCH_NW_BITS) - 1)); }
    std::vector<int> core_order;
    bool custom_cpus = false;

    void pin_self(int idx)
    {
        if (core_order.empty()) return;
        const int enc = core_order[(custom_cpus ? idx - 1 : idx) % core_order.size()];
#ifdef __linux__
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(enc, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
        GROUP_AFFINITY ga{};
        ga.Group = static_cast<WORD>(enc >> 16);
        ga.Mask = KAFFINITY(1) << (enc & 0xffff);
        SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#endif
    }

    // Workers at or above this index exit (see ensure); checked only while idle
    std::atomic<int> limit{0};
    std::atomic<int> live{0};
    std::atomic<int> sleeping{0};   // Dekker count of parked Windows helpers (avoids WakeByAddressAll when hot-spinning)

    static int64_t spin_budget_us()
    {
        static const int64_t us = []() -> int64_t {
            const char* e = std::getenv("STRATA_EXL3_POOL_SPIN_US");
            if (!e || !*e) return 4000;   // 4 ms default: bridges 2-4 ms GPU-only spans without premature park
            const long long v = std::atoll(e);
            return v >= 0 ? static_cast<int64_t>(v) : 4000;
        }();
        return us;
    }

    // seen: the dispatch word at spawn time, which belongs to a run that already completed
    void worker_loop(int idx, uint64_t seen)
    {
        strata::aux_cpus::note_owned_thread();
        pin_self(idx);
        const int64_t spin_us = spin_budget_us();
        int idle = 0;
        std::chrono::steady_clock::time_point idle_t0{};
        while (true) {
            const uint64_t g = dispatch.load(std::memory_order_acquire);
            if (g == seen)
            {
                if (idx >= limit.load(std::memory_order_relaxed))
                {
                    live.fetch_sub(1, std::memory_order_release);
                    return;
                }
                if (idle == 0) idle_t0 = std::chrono::steady_clock::now();
                if (++idle < 4096) { cpu_pause(); continue; }
                const int64_t elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - idle_t0).count();
                if (elapsed_us < spin_us) {
                    idle = 1;
                    cpu_pause();
                    continue;
                }
#ifdef __linux__
                // Progressive 3-tier Linux nap: 100 us (<100 ms) -> 1 ms (<2 s) -> 10 ms (>2 s)
                const int nap_us = (elapsed_us < 100000) ? 100 : ((elapsed_us < 2000000) ? 1000 : 10000);
                std::this_thread::sleep_for(std::chrono::microseconds(nap_us));
#else
                // Dekker seq_cst handshake with dispatch.store(seq_cst) so hot-spinning workers
                // never pay WakeByAddressAll kernel syscalls on every layer.
                sleeping.fetch_add(1, std::memory_order_seq_cst);
                if (dispatch.load(std::memory_order_seq_cst) == seen &&
                    idx < limit.load(std::memory_order_relaxed)) {
                    uint64_t cmp = seen;
                    WaitOnAddress(&dispatch, &cmp, sizeof(uint64_t), INFINITE);
                }
                sleeping.fetch_sub(1, std::memory_order_relaxed);
#endif
                continue;
            }
            idle = 0;
            seen = g;

            // The participant count may sit below this worker's index (pool shrink, or a
            // small-job dispatch cap): surplus workers must not run the function (their
            // (idx, nw) pair indexes out of range) and must not ack, or run() returns before
            // the participating workers have finished. The count travels in the dispatch word
            // itself, so it always belongs to the generation just observed
            const int nw = dispatch_nw(g);
            if (idx < nw)
            {
                fn.load(std::memory_order_relaxed)(ctx, idx, nw);
                done.fetch_add(1, std::memory_order_release);
            }
        }
    }

    // Called between runs (under the owning service's mutex), so no worker is inside fn. A
    // smaller n retires the surplus workers instead of keeping them: every one of them would
    // wake and spin on each later dispatch, pinned onto the same cores as the participants
    // (core_order wraps).
    // Strata: worker 0 is the CALLING thread and is never pinned or spawned.
    void ensure(int n)
    {
        if (n < 1) n = 1;
        if (pin_threads_enabled() && core_order.empty()) {
#ifdef __linux__
            const char* list = std::getenv("STRATA_EXL3_CPU_CPUS");
            if (list && *list) {
                if (!strata::aux_cpus::parse_cpu_list(list, core_order) || core_order.back() >= CPU_SETSIZE)
                    throw std::runtime_error("exl3 cpu: invalid STRATA_EXL3_CPU_CPUS list");
                custom_cpus = true;
            } else
#endif
                core_order = physical_core_order().order;
        }
        if (custom_cpus) n = std::min(n, (int) core_order.size() + 1);
        if (spawned > n - 1)
        {
            limit.store(n, std::memory_order_relaxed);
            while (live.load(std::memory_order_acquire) > n - 1)
            {
#ifndef __linux__
                // Repeated: a worker that read the old limit may only now be parking
                WakeByAddressAll(&dispatch);
#endif
                std::this_thread::yield();
            }
            spawned = n - 1;
        }
        limit.store(std::max(n, 1), std::memory_order_relaxed);
        while (spawned < n - 1)
        {
            live.fetch_add(1, std::memory_order_relaxed);
            std::thread(&Pool::worker_loop, this, spawned + 1, dispatch.load(std::memory_order_relaxed)).detach();
            ++spawned;
        }
        num_workers = n;
    }

    // A zero-participant generation wakes parked helpers without a completion barrier or
    // touching fn/ctx. Helpers may safely skip it if real work is published first.
    void prime()
    {
        dispatch.store((++generation << DISPATCH_NW_BITS), std::memory_order_seq_cst);
#ifndef __linux__
        if (sleeping.load(std::memory_order_seq_cst) > 0) WakeByAddressAll(&dispatch);
#endif
    }

    // Run fn on workers 0..n-1; returns when all are done (implicit barrier). n_req > 0
    // caps the worker count for this run: small jobs (one or two experts) saturate RAM
    // bandwidth on a fraction of the pool, and every surplus worker is another straggler
    // candidate at the per-phase barriers
    void run(PoolFn f, void* c, int n_req = 0)
    {
        int n = num_workers;
        if (n_req > 0 && n_req < n) n = n_req;
        if (n <= 1) { f(c, 0, 1); return; }
        ctx = c;
        fn.store(f, std::memory_order_relaxed);
        const uint64_t d0 = done.load(std::memory_order_acquire);
        ++generation;
        dispatch.store((generation << DISPATCH_NW_BITS) | (uint64_t) n, std::memory_order_seq_cst);
#ifndef __linux__
        if (sleeping.load(std::memory_order_seq_cst) > 0) WakeByAddressAll(&dispatch);
#endif
        f(c, 0, n);
        while (static_cast<int64_t>(done.load(std::memory_order_acquire) - d0) < n - 1)
            cpu_pause();
    }

    // ---- Background dispatch (the engine's overlap path) ----
    // run_bg publishes fn on workers 1..n-1 WITHOUT the calling thread participating and
    // returns immediately; join_bg() later waits for their acks.  The EXL3 drive paths use
    // this to compute the CPU tier's refused rows WHILE the GPU part of the same window runs:
    // computing them first and the GPU after serializes the two, which measured slower than
    // the evict-and-upload policy the tier replaces.  Between run_bg and join_bg the caller
    // must not call run()/ensure() on this pool.  With no spare worker the join runs the
    // function inline on the calling thread (degenerate to the blocking shape).
    uint64_t bg_d0 = 0;
    int64_t bg_acks = 0;
    PoolFn bg_fn = nullptr;
    void* bg_ctx = nullptr;
    bool bg_async = false;

    void run_bg(PoolFn f, void* c)
    {
        bg_fn = f;
        bg_ctx = c;
        bg_async = num_workers >= 2;
        if (!bg_async) return;
        ctx = c;
        fn.store(f, std::memory_order_relaxed);
        bg_d0 = done.load(std::memory_order_acquire);
        bg_acks = num_workers - 1;
        ++generation;
        dispatch.store((generation << DISPATCH_NW_BITS) | (uint64_t) num_workers, std::memory_order_seq_cst);
#ifndef __linux__
        if (sleeping.load(std::memory_order_seq_cst) > 0) WakeByAddressAll(&dispatch);
#endif
    }

    void join_bg()
    {
        if (!bg_async)
        {
            bg_fn(bg_ctx, 0, 1);
            return;
        }
        while (static_cast<int64_t>(done.load(std::memory_order_acquire) - bg_d0) < bg_acks)
            cpu_pause();
    }
};

}  // namespace
}  // namespace strata::kernels::cpu

namespace strata::kernels::cpu {
namespace {

// -------------------------------------------------------------------------------------------
//   Forward driver (Strata adaptation)
//
//   Differences from the reference's exl3_moe_cpu_forward_raw, beyond the renames:
//   - the input is fp32 rows gathered by token index with a caller stride (the reference is
//     handed a contiguous fp16 [m, H]); the verify path's window buffer and the decode
//     doorbell's single row both map directly
//   - chunks reference RESOLVED matrices (trellis pointing at the repack cache's banded copy
//     or the native mmap), decided once per expert per call
//   - output rows are UNWEIGHTED and written per selection (out + outrow * out_stride):
//     Strata's combine applies the router weights on the device, exactly like the GGUF CPU
//     pool's rows; there is nothing to zero or accumulate across chunks
// -------------------------------------------------------------------------------------------

struct Chunk
{
    int expert;
    int m;
    int token[MAX_M];
    int outrow[MAX_M];
    MoeCpuMatrix g, u, d;   // resolved (native or repacked trellis)
    std::shared_ptr<std::vector<uint16_t>> repack_owner;  // pins bytes across later LRU evictions in this job
};

struct PaddedCounter
{
    alignas(64) std::atomic<int> v;
};

struct ForwardCtx
{
    int hidden;         // H
    int interm;         // I
    const float* x;     // fp32 token rows
    int x_stride;
    float* out;         // fp32 selection rows (unweighted)
    int out_stride;
    int m_total;        // distinct token rows
    std::vector<Chunk> chunks;

    // workspace, per chunk (pointers into the persistent per-thread arena below: fresh
    // allocations per call cost more in first-touch page faults than the small phases do work)
    float* tout_g;       // chunks x MAX_SLOTS x I (quant space, then folded and transformed in place)
    float* tout_u;
    float* tout_d;       // chunks x MAX_SLOTS x H
    std::vector<PreparedIn> prep_g, prep_u, prep_d;

    // Single-token decode (decode_phase): completed GEMV groups per (chunk, 128-column block
    // of I) and per 128-column block of H
    std::atomic<int>* blk_done = nullptr;
    std::atomic<int>* out_done = nullptr;
    // Split-K: completed slices per 8-tile group (gate/up groups, then down groups) and the
    // slices' raw accumulators, 2 x 128 int32 per slice
    std::atomic<int>* grp_done_gu = nullptr;
    std::atomic<int>* grp_done_d = nullptr;
    int32_t* partials = nullptr;
    // Per phase: split-K slices per group, units, and one cursor per worker (decode_phase)
    int parts[2] = { 1, 1 };
    int units[2] = { 0, 0 };
    PaddedCounter* cursor = nullptr;

    float act_limit = 0.f;   // the layer's SwiGLU clamp (0: none)

    int phase = 0;
    int decode_kind = 0;   // 1 = the two-dispatch decode schedule (set by prepare)
    int num_phases = 0;    // total phases of the chosen schedule (set by prepare)
    int nw_used = 1;       // the participant count the decode setup assumed (set by prepare)
};

struct ForwardArena
{
    std::vector<float> tin_g, tin_u, tin_d;
    std::vector<int32_t> splat_g, splat_u, splat_d;
    std::vector<int32_t> splat_dup_g, splat_dup_u, splat_dup_d;
    std::vector<float> tout_g, tout_u, tout_d;
    std::vector<PreparedIn> prep_g, prep_u, prep_d;
    std::unique_ptr<std::atomic<int>[]> counters;
    size_t num_counters = 0;
    std::vector<int32_t> partials;
    std::unique_ptr<PaddedCounter[]> cursors;
    size_t num_cursors = 0;

    static ForwardArena& get()
    {
        static thread_local ForwardArena arena;
        return arena;
    }
};

M1_TARGET_AVX2 M1_NOINLINE
void transform_out_avx2(const MoeCpuMatrix& mat, float* tout, int m)
{
    const __m256 hs = _mm256_set1_ps(HAD_SCALE);
    for (int r = 0; r < m; ++r)
        for (int block = 0; block < mat.n; block += 128)
        {
            float* v = tout + static_cast<size_t>(r) * mat.n + block;
            hadamard_128_avx2(v);
            for (int i = 0; i < 128; i += 8)
            {
                const __m256 s = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    reinterpret_cast<const uint16_t*>(mat.svh) + block + i)));
                const __m256 x = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(v + i), hs), s);
                _mm256_storeu_ps(v + i, x);
            }
        }
}

void transform_out(const MoeCpuMatrix& mat, float* tout, int m)
{
    if (g_isa != Isa::Scalar) { transform_out_avx2(mat, tout, m); return; }

    for (int r = 0; r < m; ++r)
        for (int block = 0; block < mat.n; block += 128)
        {
            float* v = tout + static_cast<size_t>(r) * mat.n + block;
            hadamard_128(v);
            for (int i = 0; i < 128; ++i)
                v[i] *= HAD_SCALE * f16_to_f32(mat.svh[block + i]);
        }
}

// silu(g) * u into g. One out-of-line copy, so the whole-row (batched) and per-block (decode)
// callers vectorize the same way and agree bitwise. The exponent is bounded: past 88.7 exp()
// overflows, and the division by infinity that follows does not survive the reciprocal the
// compiler makes of it (NaN out of a pre-activation that should give zero)
//
// `limit` > 0 is a layer's registered SwiGLU clamp (Hy4's routed experts, swiglu_limit):
// silu(min(limit, g)) * clamp(u, -limit, limit), the same clamp Strata's GGUF kernels apply.
// limit <= 0 (every engine caller) is the loop above, unchanged and on its own path so its
// results stay bitwise what they were.
M1_NOINLINE void apply_activation(float* g, float* u, size_t count, float limit)
{
    const float exp_max = 80.0f;
    if (!(limit > 0.0f)) {
        for (size_t i = 0; i < count; ++i) {
            const float gv = g[i];
            const float av = gv / (1.0f + std::exp(std::min(-gv, exp_max)));
            g[i] = av * u[i];
        }
        return;
    }
    const float neg_limit = -limit;
    for (size_t i = 0; i < count; ++i) {
        const float gv = std::min(limit, g[i]);
        const float uv = std::min(limit, std::max(neg_limit, u[i]));
        const float av = gv / (1.0f + std::exp(std::min(-gv, exp_max)));
        g[i] = av * uv;
    }
}

// The GEMV over every row of a chunk, MAX_M at a time
inline void run_rows(const MoeCpuMatrix& mat, const PreparedIn& p, float* tout, int tn0, int tn1)
{
    run_tiles(mat, p, tout, std::min(p.rows, MAX_M), tn0, tn1);
    if (p.rows <= MAX_M) return;
    PreparedIn rest = p;
    rest.tin += static_cast<size_t>(MAX_M) * mat.k;
    rest.splat32 += static_cast<size_t>(MAX_M) * mat.k;
    if (rest.splat_dup) rest.splat_dup += static_cast<size_t>(MAX_M) * mat.k;
    for (int i = 0; i < MAX_M; ++i)
    {
        rest.q[i] = p.q[MAX_M + i];
        rest.sum_x8[i] = p.sum_x8[MAX_M + i];
    }
    run_tiles(mat, rest, tout + static_cast<size_t>(MAX_M) * mat.n, p.rows - MAX_M, tn0, tn1);
}

// GEMV rows back to token rows, columns [c0, c1) of n: the two rows of a wide token add up
inline void fold_rows(float* tout, const PreparedIn& p, int m, int n, int c0, int c1)
{
    for (int r = 0; r < m; ++r)
    {
        float* dst = tout + static_cast<size_t>(r) * n;
        const float* a = tout + static_cast<size_t>(p.slot[r]) * n;
        if (p.wide[r])
        {
            const float* b = a + n;
            for (int col = c0; col < c1; ++col) dst[col] = a[col] + b[col];
        }
        else if (p.slot[r] != r)
            std::memmove(dst + c0, a + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
    }
}

// Assign this worker its share of a phase's `total` GEMVs (all of one width, tiles_n tiles),
// calling gemv(j, t0, t1) per tile range. Few GEMVs (decode, small batches; each expert read
// once): the GEMVs' tiles form one flat range, split evenly across workers in 8-tile groups so
// no piece crosses a group of its GEMV (the swizzled band kernels' invariant; 8-tile groups are
// also 2-tile aligned, covering the AVX2 group-2 layout. n % 128 == 0
// makes every tiles_n a multiple of 8). Whole-GEMV assignment left a 2:1 imbalance whenever
// 2 * cold experts fell between multiples of the worker count (16 gate/up GEMVs on 20 workers:
// twelve single-worker GEMVs set the phase time while eight workers idled half of it). Many
// GEMVs (prefill): whole GEMVs strided across workers, so all workers stream the same expert's
// chunks together and L3 serves the repeats; the imbalance there is at most one GEMV in four.
constexpr int FLAT_MAX_GEMVS_PER_WORKER = 4;

template <typename Gemv>
inline void assign_gemvs(int worker, int num_workers, int total, int tiles_n, Gemv gemv)
{
    if (total > FLAT_MAX_GEMVS_PER_WORKER * num_workers)
    {
        for (int j = worker; j < total; j += num_workers) gemv(j, 0, tiles_n);
        return;
    }
    const int64_t groups = static_cast<int64_t>(total) * (tiles_n / 8);
    const int f0 = static_cast<int>(groups * worker / num_workers) * 8;
    const int f1 = static_cast<int>(groups * (worker + 1) / num_workers) * 8;
    for (int j = f0 / tiles_n; j * tiles_n < f1; ++j)
        gemv(j, std::max(f0 - j * tiles_n, 0), std::min(f1 - j * tiles_n, tiles_n));
}

struct DecodeScratch
{
    std::vector<float> tin_g, tin_u;
    std::vector<int32_t> splat_g, splat_u, splat_d, dup_g, dup_u, dup_d;
    PreparedIn pg{}, pu{}, pd{};

    // Up to MAX_M token rows, each of which may take two GEMV rows (wide -> MAX_SLOTS total)
    static DecodeScratch& get(int H, int I)
    {
        static thread_local DecodeScratch s;
        auto grow = [](auto& v, size_t n) { if (v.size() < n) v.resize(n); };
        grow(s.tin_g, static_cast<size_t>(MAX_SLOTS) * H);
        grow(s.tin_u, static_cast<size_t>(MAX_SLOTS) * H);
        grow(s.splat_g, static_cast<size_t>(MAX_SLOTS) * H);
        grow(s.splat_u, static_cast<size_t>(MAX_SLOTS) * H);
        grow(s.splat_d, static_cast<size_t>(MAX_SLOTS) * I);
        grow(s.dup_g, static_cast<size_t>(MAX_SLOTS) * H);
        grow(s.dup_u, static_cast<size_t>(MAX_SLOTS) * H);
        grow(s.dup_d, static_cast<size_t>(MAX_SLOTS) * I);
        s.pg.tin = s.tin_g.data(); s.pg.splat32 = s.splat_g.data(); s.pg.splat_dup = s.dup_g.data();
        s.pu.tin = s.tin_u.data(); s.pu.splat32 = s.splat_u.data(); s.pu.splat_dup = s.dup_u.data();
        s.pd.splat32 = s.splat_d.data(); s.pd.splat_dup = s.dup_d.data();
        return s;
    }
};

// One 128-column block of a matrix's output transform, on token row v
inline void transform_out_block(const MoeCpuMatrix& mat, float* v, int block)
{
    MoeCpuMatrix part = mat;
    part.n = 128;
    part.svh += block;
    transform_out(part, v + block, 1);
}

// Gate/up block complete: output transforms, activation, and the down input's transform for
// those columns (the down quantization needs the whole row, see decode_phase)
void decode_gu_block(ForwardCtx& c, int j, int block)
{
    const int I = c.interm;
    const Chunk& ch = c.chunks[j];
    float* g_base = c.tout_g + static_cast<size_t>(j) * MAX_SLOTS * I;
    float* u_base = c.tout_u + static_cast<size_t>(j) * MAX_SLOTS * I;
    for (int r = 0; r < ch.m; ++r)
    {
        float* g = g_base + static_cast<size_t>(r) * I;
        float* u = u_base + static_cast<size_t>(r) * I;
        transform_out_block(ch.g, g, block);
        transform_out_block(ch.u, u, block);
        apply_activation(g + block, u + block, 128, c.act_limit);
        prepare_block_avx2(g + block, false, ch.d.suh + block,
                           c.prep_d[j].tin + static_cast<size_t>(r) * I + block, 128);
    }
}

// Down block complete for every chunk: output transform and the UNWEIGHTED row write. Shared
// with the five-phase path, which folds the wide rows here (fold); the decode path folds them
// right after each GEMV
void decode_out_block(ForwardCtx& c, int block, bool fold)
{
    const int H = c.hidden;
    const int nc = static_cast<int>(c.chunks.size());
    for (int j = 0; j < nc; ++j)
    {
        const Chunk& ch = c.chunks[j];
        float* d = c.tout_d + static_cast<size_t>(j) * MAX_SLOTS * H;
        if (fold) fold_rows(d, c.prep_d[j], ch.m, H, block, block + 128);
        // Each selection row is owned by exactly one chunk row: ASSIGN, never accumulate
        for (int r = 0; r < ch.m; ++r)
        {
            float* v = d + static_cast<size_t>(r) * H;
            transform_out_block(ch.d, v, block);
            float* dst = c.out + static_cast<size_t>(ch.outrow[r]) * c.out_stride + block;
            std::memcpy(dst, v + block, 128 * sizeof(float));
        }
    }
}

void forward_phase(void* vctx, int worker, int num_workers)
{
    ForwardCtx& c = *static_cast<ForwardCtx*>(vctx);
    const int nc = static_cast<int>(c.chunks.size());
    const int H = c.hidden;
    const int I = c.interm;

    switch (c.phase) {

        case 0:
        {
            // Prepare gate and up inputs, distributed over (chunk, gate/up)
            for (int j = worker; j < nc * 2; j += num_workers)
            {
                const Chunk& ch = c.chunks[j / 2];
                const bool up = j % 2;
                const MoeCpuMatrix& mat = up ? ch.u : ch.g;
                PreparedIn& p = (up ? c.prep_u : c.prep_g)[j / 2];
                prepare_rows(mat, nullptr, c.x, c.x_stride, ch.token, ch.m, p);
            }
            break;
        }

        case 1:
        {
            // Gate + up GEMVs (see assign_gemvs)
            assign_gemvs(worker, num_workers, nc * 2, I / 16, [&](int j, int t0, int t1)
            {
                const Chunk& ch = c.chunks[j / 2];
                const bool up = j % 2;
                const MoeCpuMatrix& mat = up ? ch.u : ch.g;
                const PreparedIn& p = (up ? c.prep_u : c.prep_g)[j / 2];
                float* tout = (up ? c.tout_u : c.tout_g) + static_cast<size_t>(j / 2) * MAX_SLOTS * I;
                run_rows(mat, p, tout, t0, t1);
            });
            break;
        }

        case 2:
        {
            // Output transform for gate/up, activation, prepare down input; per chunk
            for (int j = worker; j < nc; j += num_workers) {
                const Chunk& ch = c.chunks[j];
                float* g = c.tout_g + static_cast<size_t>(j) * MAX_SLOTS * I;
                float* u = c.tout_u + static_cast<size_t>(j) * MAX_SLOTS * I;
                fold_rows(g, c.prep_g[j], ch.m, I, 0, I);
                transform_out(ch.g, g, ch.m);
                fold_rows(u, c.prep_u[j], ch.m, I, 0, I);
                transform_out(ch.u, u, ch.m);
                const size_t count = static_cast<size_t>(ch.m) * I;
                apply_activation(g, u, count, c.act_limit);
                static const int idx4[MAX_M] = {0, 1, 2, 3};   // (token rows, after the fold)
                prepare_rows(ch.d, nullptr, g, I, idx4, ch.m, c.prep_d[j]);
            }
            break;
        }

        case 3:
        {
            // Down GEMVs
            assign_gemvs(worker, num_workers, nc, H / 16, [&](int j, int t0, int t1)
            {
                const Chunk& ch = c.chunks[j];
                float* tout = c.tout_d + static_cast<size_t>(j) * MAX_SLOTS * H;
                run_rows(ch.d, c.prep_d[j], tout, t0, t1);
            });
            break;
        }

        case 4:
        {
            // Single-token decode: each worker owns complete 128-column Hadamard blocks
            // and writes them directly. No other worker touches those output columns,
            // so phase 5 and its barrier are unnecessary. Keep the batched path below.
            if (c.m_total == 1)
            {
                const int b0 = (H / 128) * worker / num_workers;
                const int b1 = (H / 128) * (worker + 1) / num_workers;
                for (int block = b0 * 128; block < b1 * 128; block += 128)
                    decode_out_block(c, block, true);
                break;
            }
            // Down output transform (per chunk); rows written by phase 5
            for (int j = worker; j < nc; j += num_workers) {
                const Chunk& ch = c.chunks[j];
                float* d = c.tout_d + static_cast<size_t>(j) * MAX_SLOTS * H;
                fold_rows(d, c.prep_d[j], ch.m, H, 0, H);
                transform_out(ch.d, d, ch.m);
            }
            break;
        }

        case 5:
        {
            const int c0 = H * worker / num_workers;
            const int c1 = H * (worker + 1) / num_workers;
            for (int j = 0; j < nc; ++j) {
                const Chunk& ch = c.chunks[j];
                const float* d = c.tout_d + static_cast<size_t>(j) * MAX_SLOTS * H;
                for (int r = 0; r < ch.m; ++r) {
                    float* dst = c.out + static_cast<size_t>(ch.outrow[r]) * c.out_stride + c0;
                    const float* src = d + static_cast<size_t>(r) * H + c0;
                    std::memcpy(dst, src, static_cast<size_t>(c1 - c0) * sizeof(float));
                }
            }
            break;
        }
    }
}

// Single-token decode in two dispatches, gate/up and down (see the reference's
// exl3_moe_cpu_forward_raw). Splitting the five-phase schedule into separate preparation
// phases handed every prepared input from the worker that wrote it to all the workers that
// read it, and most of those phases' time went to moving cache lines between cores rather
// than to arithmetic. Here each worker prepares the inputs of its own GEMVs in thread-private
// buffers (the gate/up preparation is repeated by each worker touching that expert, the down
// quantization reads the shared transformed row), and the block-local steps between the GEMVs
// (output transform, activation, the down input's transform; the final transform and write)
// run on whichever worker completes a 128-column block last. Same arithmetic in the same
// order as the five-phase path, so the results agree bitwise
inline bool split_k_ok(const MoeCpuMatrix& mat) { return g_isa == Isa::Vbmi && (mat.hb || mat.bits < 8); }

// Split-K slices per 8-tile group for a decode phase of `groups` groups on nw workers. Small
// jobs have fewer groups than workers, or a few more: whole groups would leave workers idle or
// give some of them one group more than the rest, so each group is split in P slices along k
// (KSlice), each a sequential run of the group's packed stream, summed exactly by whichever
// worker completes the group. P minimizes the busiest worker's share, with a small cost per
// slice
int decode_parts(int groups, int nw, bool split_ok)
{
    if (!split_ok) return 1;
    int best_p = 1;
    float best = 1e30f;
    for (int p = 1; p <= 4; p *= 2)
    {
        const int per_worker = (groups * p + nw - 1) / nw;
        const float cost = per_worker * (1.0f / p + 0.03f);
        if (cost < best) { best = cost; best_p = p; }
    }
    return best_p;
}

void decode_phase(void* vctx, int worker, int num_workers)
{
    ForwardCtx& c = *static_cast<ForwardCtx*>(vctx);
    const int H = c.hidden;
    const int I = c.interm;
    DecodeScratch& s = DecodeScratch::get(H, I);

    // Units (a group, or one of its P split-K slices, see decode_parts) are split evenly over
    // the workers as one flat range, each worker taking its own from the front through its
    // cursor. Then it takes what is left of the others' ranges through theirs: the slowest
    // worker of a phase is a different one every job (memory-side stragglers), which no static
    // split can balance. A unit's result does not depend on who computes it
    const int P = c.parts[c.phase];
    const int total = c.units[c.phase];
    PaddedCounter* cur = c.cursor + c.phase * num_workers;
    auto end_of = [&](int w) { return static_cast<int>(static_cast<int64_t>(total) * (w + 1) / num_workers); };
    auto claim = [&](int w)
    {
        const int e = end_of(w);
        if (cur[w].v.load(std::memory_order_relaxed) >= e) return -1;
        const int u = cur[w].v.fetch_add(1, std::memory_order_relaxed);
        return u < e ? u : -1;
    };
    auto run_units = [&](auto&& unit)
    {
        for (int u; (u = claim(worker)) >= 0;) unit(u);
        for (int k = 1; k < num_workers; ++k)
            for (int u; (u = claim((worker + k) % num_workers)) >= 0;) unit(u);
    };

    if (c.phase == 0)
    {
        // Gate and up groups of a block are adjacent, so a worker usually completes both and
        // finishes the block itself
        const int nb = I / 128;
        int prep_j[2] = { -1, -1 };
        run_units([&](int id)
        {
            const int gid = id / P;
            const int j = gid / (nb * 2);
            const int b = (gid % (nb * 2)) / 2;
            const bool up = gid % 2;
            const Chunk& ch = c.chunks[j];
            const MoeCpuMatrix& mat = up ? ch.u : ch.g;
            PreparedIn& p = up ? s.pu : s.pg;
            if (prep_j[up] != j)
            {
                prepare_rows(mat, nullptr, c.x, c.x_stride, ch.token, ch.m, p);
                prep_j[up] = j;
            }
            float* tout = (up ? c.tout_u : c.tout_g) + static_cast<size_t>(j) * MAX_SLOTS * I;
            if (P == 1)
                run_rows(mat, p, tout, b * 8, b * 8 + 8);
            else
            {
                const int tk = mat.k / 16;
                const int part = id % P;
                const KSlice ks { tk * part / P, tk * (part + 1) / P, b * 8, c.partials + static_cast<size_t>(id) * 256 };
                run_tiles(mat, p, nullptr, p.rows, b * 8, b * 8 + 8, &ks);
                if (c.grp_done_gu[gid].fetch_add(1, std::memory_order_acq_rel) != P - 1) return;
                finish_partials(c.partials + static_cast<size_t>(gid) * P * 256, P, p, tout, I, b * 8);
            }
            fold_rows(tout, p, ch.m, I, b * 128, b * 128 + 128);
            if (c.blk_done[j * nb + b].fetch_add(1, std::memory_order_acq_rel) == 1)
                decode_gu_block(c, j, b * 128);
        });
    }
    else
    {
        const int nc = static_cast<int>(c.chunks.size());
        const int nb = H / 128;
        int prep_j = -1;
        run_units([&](int id)
        {
            const int gid = id / P;
            const int j = gid / nb;
            const int b = gid % nb;
            const Chunk& ch = c.chunks[j];
            const MoeCpuMatrix& mat = ch.d;
            if (prep_j != j)
            {
                s.pd.tin = c.prep_d[j].tin;
                int slot = 0;
                for (int r = 0; r < ch.m; ++r)
                    slot = quantize_row(s.pd.tin + static_cast<size_t>(r) * I, I, s.pd, r, slot);
                s.pd.rows = slot;
                prep_j = j;
            }
            float* tout = c.tout_d + static_cast<size_t>(j) * MAX_SLOTS * H;
            if (P == 1)
                run_rows(mat, s.pd, tout, b * 8, b * 8 + 8);
            else
            {
                const int tk = mat.k / 16;
                const int part = id % P;
                const KSlice ks { tk * part / P, tk * (part + 1) / P, b * 8, c.partials + static_cast<size_t>(id) * 256 };
                run_tiles(mat, s.pd, nullptr, s.pd.rows, b * 8, b * 8 + 8, &ks);
                if (c.grp_done_d[gid].fetch_add(1, std::memory_order_acq_rel) != P - 1) return;
                finish_partials(c.partials + static_cast<size_t>(gid) * P * 256, P, s.pd, tout, H, b * 8);
            }
            fold_rows(tout, s.pd, ch.m, H, b * 128, b * 128 + 128);
            if (c.out_done[b].fetch_add(1, std::memory_order_acq_rel) == nc - 1)
                decode_out_block(c, b * 128, false);
        });
    }
}

}  // namespace
}  // namespace strata::kernels::cpu

namespace strata::kernels::cpu {

// -------------------------------------------------------------------------------------------
//   Exl3CpuMoe: layer registry, repack cache, and the public entry points
// -------------------------------------------------------------------------------------------

// The reference loader's _copy_repacked: tile (kt, nt) moves to (nt/group, kt, nt%group),
// and with planar each tile's dwords transpose -- dword w to 8 * (w % bits) + w / bits
// (integer rates only, where the group is nonzero). Group 0 is a plain copy.
// File-local (was Impl::repack_trellis): the fixture packer below reuses the identical
// helper, so a test's packed bytes can never drift from what the repack cache produces.
static void repack_trellis(uint16_t* dst, const Exl3CpuMatrix& m, int group, bool planar)
{
    const int tk = m.k / 16;
    const int tn = m.n / 16;
    const int ps = tile_u16(m.bits, m.hb != 0);
    const size_t words = static_cast<size_t>(tk) * tn * ps;
    if (group <= 0)
    {
        std::memcpy(dst, m.trellis, words * 2);
        return;
    }
    if (!planar)
    {
        for (int kt = 0; kt < tk; ++kt)
            for (int nt = 0; nt < tn; ++nt)
                std::memcpy(dst + ((static_cast<size_t>(nt) / group * tk * group +
                                    static_cast<size_t>(kt) * group + nt % group) * ps),
                            m.trellis + (static_cast<size_t>(kt) * tn + nt) * ps,
                            static_cast<size_t>(ps) * 2);
    }
    else
    {
        const int wd = ps / 2;   // dwords per tile (integer rates on this path)
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(m.trellis);
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
        for (int kt = 0; kt < tk; ++kt)
            for (int nt = 0; nt < tn; ++nt)
            {
                const uint32_t* s = src32 + (static_cast<size_t>(kt) * tn + nt) * wd;
                uint32_t* d = dst32 + (static_cast<size_t>(nt) / 2 * tk * 2 +
                                       static_cast<size_t>(kt) * 2 + (nt % 2)) * wd;
                for (int w = 0; w < wd; ++w)
                    d[8 * (w % m.bits) + w / m.bits] = s[w];
            }
    }
}

// src/kernels/cpu/exl3_moe_fixture.hpp declares this; TEST/Fixture code only.  It packs one
// projection's trellis into the canonical band-8 order through the same repack helper the
// cache path uses.  There is deliberately no inverse: production services never reinterpret
// a canonical matrix, so nothing here may unpack one hidden behind a "service" either.
void exl3cpu_fixture_pack_band8(uint16_t* dst, const uint16_t* trellis, int k, int n, int bits, int hb)
{
    repack_trellis(dst, Exl3CpuMatrix{ trellis, nullptr, nullptr, k, n, bits, hb,
                                       Exl3CpuTrellisLayout::Native }, 8, false);
}

struct Exl3CpuMoe::Impl
{
    struct LayerInfo
    {
        int hidden = 0;
        int interm = 0;
        int num_experts = 0;
        float act_limit = 0.f;                          // registered SwiGLU clamp (0: none)
        std::vector<Exl3CpuMatrix> gates, ups, downs;   // native pointers (mmap), index = expert
    };
    std::unordered_map<int, LayerInfo> layers;

    // The repack cache: one entry per (layer, expert), the three projections' trellises
    // concatenated in gate/up/down order, each repacked into its own rate's banded layout.
    struct Entry
    {
        std::shared_ptr<std::vector<uint16_t>> buf;
        size_t off[3] = { 0, 0, 0 };   // gate, up, down within buf
        size_t bytes = 0;
    };
    std::list<std::pair<uint32_t, Entry>> lru;                        // front = most recent
    std::unordered_map<uint32_t, std::list<std::pair<uint32_t, Entry>>::iterator> where;
    size_t cache_bytes = 0;
    size_t cache_budget = 0;
    bool swizzle = true;

    Pool pool;
    int threads_wanted = 0;   // 0 = auto (one per physical core)
    std::mutex mu;

    // stats (STRATA_EXL3_CPU_PROF prints them periodically)
    std::atomic<int64_t> stat_calls{0};
    std::atomic<int64_t> stat_rows{0};
    std::atomic<int64_t> stat_fills{0};
    std::atomic<int64_t> stat_evictions{0};
    std::atomic<int64_t> stat_native{0};
    std::atomic<double> stat_ms{0};
    std::atomic<double> stat_prep_ms{0};   // host-serial prepare (classify/resolve/publish)
    std::atomic<double> stat_join_ms{0};   // the residual CPU wait AFTER the caller's GPU work
    std::atomic<int> stat_bg_nw{0};        // last bg job's participant count (ctx.nw_used: the
                                           // pool's workers WITHOUT the calling thread)
    std::atomic<double> stat_gb{0};
    std::atomic<int64_t> stat_jobs{0};

    Impl()
    {
        const char* mib = std::getenv("STRATA_EXL3_CPU_CACHE_MIB");
        // Default 16 GiB: the miss tail is bounded by (experts - cache slots) x per-expert
        // bytes, but the budget keeps the second copy out of the page cache's way on small-RAM
        // machines. 0 disables the repack entirely (native layout, which every tier reads).
        const long long budget_mib = mib != nullptr ? std::atoll(mib) : 16384;
        cache_budget = budget_mib > 0 ? (size_t) budget_mib * (size_t(1) << 20) : 0;
        const char* swz = std::getenv("STRATA_EXL3_CPU_SWIZZLE");
        swizzle = !(swz && swz[0] == '0');
        const char* thr = std::getenv("STRATA_EXL3_CPU_THREADS");
        if (thr != nullptr) threads_wanted = std::atoi(thr);
    }

    static size_t trellis_u16(const Exl3CpuMatrix& m)
    {
        return static_cast<size_t>(m.k / 16) * (m.n / 16) * (size_t) tile_u16(m.bits, m.hb != 0);
    }

    // Resolve one expert's three matrices: repacked trellis from the cache when the rate's
    // group is nonzero and the budget allows, native bytes otherwise. Caller holds mu.
    void resolve(LayerInfo& L, int layer, int e, MoeCpuMatrix& g, MoeCpuMatrix& u, MoeCpuMatrix& d,
                 std::shared_ptr<std::vector<uint16_t>>& owner)
    {
        const Exl3CpuMatrix* src[3] = { &L.gates[(size_t) e], &L.ups[(size_t) e], &L.downs[(size_t) e] };
        MoeCpuMatrix* dst[3] = { &g, &u, &d };

        // Canonical caller-packed band-8 (Exl3CpuTrellisLayout::Band8).  add_layer() has
        // already validated the ISA tier, the rate and the three projections' agreement, so
        // resolution is a plain field copy with swz = 1: the band kernels stream the CALLER's
        // bytes directly.  This path ignores `swizzle` and `cache_budget` (STRATA_EXL3_CPU_
        // SWIZZLE / STRATA_EXL3_CPU_CACHE_MIB) - those gate OPTIONAL conversions of native
        // bytes, not the physical format the caller declared.  No LRU lookup, no repack, no
        // allocation, nothing to pin: the caller owns the bytes for the service's lifetime.
        if (src[0]->layout == Exl3CpuTrellisLayout::Band8 ||
            src[0]->layout == Exl3CpuTrellisLayout::Avx2Swz2)
        {
            for (int p = 0; p < 3; ++p)
            {
                dst[p]->trellis = src[p]->trellis;
                dst[p]->suh = src[p]->suh;
                dst[p]->svh = src[p]->svh;
                dst[p]->k = src[p]->k;
                dst[p]->n = src[p]->n;
                dst[p]->bits = src[p]->bits;
                dst[p]->hb = src[p]->hb;
                dst[p]->swz = 1;
            }
            return;
        }

        int grp[3] = { 0, 0, 0 };
        bool pln[3] = { false, false, false };
        for (int p = 0; p < 3; ++p)
        {
            if (swizzle)
            {
                const double rate = src[p]->bits + src[p]->hb * 0.5;
                grp[p] = swizzle_group(rate);
                pln[p] = grp[p] == 2 && planar_layout(rate) != 0;
            }
            dst[p]->trellis = src[p]->trellis;
            dst[p]->suh = src[p]->suh;
            dst[p]->svh = src[p]->svh;
            dst[p]->k = src[p]->k;
            dst[p]->n = src[p]->n;
            dst[p]->bits = src[p]->bits;
            dst[p]->hb = src[p]->hb;
            dst[p]->swz = 0;
        }
        const bool any_group = grp[0] != 0 || grp[1] != 0 || grp[2] != 0;
        if (!any_group || cache_budget == 0) { ++stat_native; return; }

        const uint32_t key = (uint32_t) layer * 512u + (uint32_t) e;   // <= 47 * 512 + 511
        const uint16_t* cached[3] = { nullptr, nullptr, nullptr };
        auto hit = where.find(key);
        if (hit != where.end())
        {
            lru.splice(lru.begin(), lru, hit->second);   // promote
            const Entry& en = lru.front().second;
            owner = en.buf;
            for (int p = 0; p < 3; ++p) cached[p] = en.buf->data() + en.off[p];
        }
        else
        {
            size_t need = 0;            // u16 words
            size_t off[3] = { 0, 0, 0 };
            for (int p = 0; p < 3; ++p)
            {
                off[p] = need;
                need += trellis_u16(*src[p]);
            }
            const size_t need_bytes = need * 2;
            // Evict from the LRU tail until the new entry fits; an entry larger than the whole
            // budget would evict everything and still not fit, so it is never made
            while (cache_bytes + need_bytes > cache_budget && !lru.empty())
            {
                cache_bytes -= lru.back().second.bytes;
                where.erase(lru.back().first);
                lru.pop_back();
                ++stat_evictions;
            }
            if (need_bytes <= cache_budget)
            {
                lru.push_front({ key, Entry{} });
                auto lit = lru.begin();
                Entry& en = lit->second;
                en.buf = std::make_shared<std::vector<uint16_t>>(need);
                en.off[0] = off[0];
                en.off[1] = off[1];
                en.off[2] = off[2];
                en.bytes = need * 2;
                for (int p = 0; p < 3; ++p)
                    repack_trellis(en.buf->data() + off[p], *src[p], grp[p], pln[p]);
                where[key] = lit;
                cache_bytes += need * 2;
                ++stat_fills;
                owner = en.buf;
                for (int p = 0; p < 3; ++p) cached[p] = en.buf->data() + off[p];
            }
        }
        if (cached[0] == nullptr)
        {
            ++stat_native;   // a banded rate served from native bytes (budget refused)
            return;
        }
        for (int p = 0; p < 3; ++p)
            if (grp[p] != 0)
            {
                dst[p]->trellis = cached[p];
                dst[p]->swz = 1;
            }
    }

    int threads_auto()
    {
        if (threads_wanted > 0) return threads_wanted;
        const CoreOrder co = physical_core_order();
        return std::max(1, co.n_phys > 0 ? co.n_phys : (int) std::thread::hardware_concurrency());
    }

    // Shared job preparation for run_rows / run_rows_bg (see their definitions below): the
    // grouping, cache resolution, arena wiring and decode setup, under the service mutex.  The
    // on_ready hook runs inside the lock once the pool is ensured (the bg path resets its
    // phase counters there, before any worker can observe them).
    bool prepare(int layer, const float* x, int64_t x_stride, const int* ids, const int* t,
                 const int* r, int count, float* out, int64_t out_stride,
                 ForwardCtx& ctx, int& n_run, bool bg, const std::function<void()>& on_ready);
};

bool Exl3CpuMoe::supported()
{
#if defined(_MSC_VER) && !defined(__clang__)
    // The MSVC build compiles this TU with AVX-512 enabled, so the scalar tier cannot be
    // promised on machines without the vector ISAs; require at least AVX2 there
    return detect_isa() != Isa::Scalar;
#else
    return true;
#endif
}

Exl3CpuMoe::Exl3CpuMoe() : impl_(std::make_unique<Impl>()) {}
Exl3CpuMoe::~Exl3CpuMoe()
{
    if (impl_ == nullptr) return;
    const char* prof = std::getenv("STRATA_EXL3_CPU_PROF");
    const Stats s = stats();
    if (prof && s.calls > 0)
        std::fprintf(stderr, "strata exl3 cpu: %lld calls, %lld rows, isa %d, %d threads; repack fills %lld "
                             "(evictions %lld), native chunks %lld; %.1f ms accounted "
                             "(blocking service + bg residual wait; prep %.1f, join-wait %.1f); "
                             "%.1f GB trellis scheduled (not a bandwidth measurement)\n",
                     (long long) s.calls, (long long) s.rows, s.isa, s.threads,
                     (long long) s.repack_fills, (long long) s.repack_evictions,
                     (long long) s.native_reads, s.ms, impl_->stat_prep_ms.load(),
                     impl_->stat_join_ms.load(), s.trellis_gb);
}

void Exl3CpuMoe::add_layer(int layer, const Exl3CpuMatrix* gates, const Exl3CpuMatrix* ups,
                           const Exl3CpuMatrix* downs, int num_experts)
{
    if (layer < 0 || num_experts <= 0 || gates == nullptr || ups == nullptr || downs == nullptr)
        throw std::runtime_error("exl3 cpu: invalid add_layer arguments");
    Impl::LayerInfo L;
    L.num_experts = num_experts;
    L.gates.assign(gates, gates + num_experts);
    L.ups.assign(ups, ups + num_experts);
    L.downs.assign(downs, downs + num_experts);
    for (int e = 0; e < num_experts; ++e)
        for (const Exl3CpuMatrix* m : { &L.gates[(size_t) e], &L.ups[(size_t) e], &L.downs[(size_t) e] })
        {
            if (m->trellis == nullptr || m->suh == nullptr || m->svh == nullptr ||
                m->bits < 1 || m->bits > 8 || m->hb < 0 || m->hb > 1 ||
                m->k % 128 != 0 || m->n % 128 != 0 || m->k <= 0 || m->n <= 0)
                throw std::runtime_error("exl3 cpu: matrix geometry out of range (need K in [1,8], dims % 128)");
            if (m->k > 8192)
                throw std::runtime_error("exl3 cpu: k too large for i32 accumulation");
        }
    // Canonical band-8 registration (Exl3CpuTrellisLayout::Band8), decided HERE from metadata
    // only - no trellis byte is read at registration or before the first job.  A layer may mix
    // canonical and native EXPERTS, but the three projections of one expert must agree: a
    // mixed-projection expert is refused outright rather than partially reinterpreted.  Rates
    // are restricted to the four the band kernels are verified on (K2/K2.5/K3/K4; K8's dword
    // kernel ignores SWZ and reads native only).  An unsupported CPU throws here too - packed
    // bytes are never silently decoded as native (or unpacked hidden) on a lower tier.
    for (int e = 0; e < num_experts; ++e)
    {
        const Exl3CpuMatrix* trio[3] = { &L.gates[(size_t) e], &L.ups[(size_t) e], &L.downs[(size_t) e] };
        int band8 = 0;
        int avx2_swz2 = 0;
        for (const Exl3CpuMatrix* m : trio)
        {
            const int layout = static_cast<int>(m->layout);
            if (layout < static_cast<int>(Exl3CpuTrellisLayout::Native) ||
                layout > static_cast<int>(Exl3CpuTrellisLayout::Avx2Swz2))
                throw std::runtime_error("exl3 cpu: unknown trellis layout " + std::to_string(layout));
            band8 += m->layout == Exl3CpuTrellisLayout::Band8 ? 1 : 0;
            avx2_swz2 += m->layout == Exl3CpuTrellisLayout::Avx2Swz2 ? 1 : 0;
        }
        if (band8 == 0 && avx2_swz2 == 0) continue;
        if (band8 > 0)
        {
            if (band8 != 3)
                throw std::runtime_error("exl3 cpu: band-8 layout must cover gate, up AND down of expert " +
                                         std::to_string(e) + " (mixed-layout expert refused, not partially reinterpreted)");
            if (g_isa < Isa::Bw)
                throw std::runtime_error("exl3 cpu: band-8 trellis needs the AVX-512BW band kernels; this CPU/tier cannot read it");
            for (const Exl3CpuMatrix* m : trio)
            {
                if (m->bits == 8)
                    throw std::runtime_error("exl3 cpu: K8 trellis has no band layout (the dword kernel reads native only)");
                const int half_bits = 2 * m->bits + m->hb;   // K2/K2.5/K3/K3.5/K4/K4.5/K5 = 4/5/6/7/8/9/10
                if (half_bits != 4 && half_bits != 5 && half_bits != 6 && half_bits != 7 &&
                    half_bits != 8 && half_bits != 9 && half_bits != 10)
                    throw std::runtime_error("exl3 cpu: band-8 layout is enabled for K2..K5 only (got K" +
                                             std::to_string(0.5 * half_bits) + ")");
            }
        }
        else
        {
            if (avx2_swz2 != 3)
                throw std::runtime_error("exl3 cpu: avx2-swz2 layout must cover gate, up AND down of expert " +
                                         std::to_string(e) + " (mixed-layout expert refused, not partially reinterpreted)");
            if (g_isa != Isa::Avx2)
                throw std::runtime_error("exl3 cpu: avx2-swz2 trellis requires the AVX2 tier; this CPU/tier cannot read it");
            for (const Exl3CpuMatrix* m : trio)
            {
                if (m->hb != 0 || m->bits < 1 || m->bits > 8)
                    throw std::runtime_error("exl3 cpu: avx2-swz2 layout requires integer rates K1..K8");
            }
        }
    }
    L.hidden = L.ups[0].k;
    L.interm = L.ups[0].n;
    // EVERY expert must chain H->I->H with expert 0's dimensions, not just expert 0 (the
    // legacy check): prepare() uses the layer-wide hidden/interm for arena sizing and the
    // phase setup, so a deeper expert with different dimensions would read/write out of
    // bounds at job time.  Metadata only; native and canonical experts alike.
    for (int e = 0; e < num_experts; ++e)
    {
        const Exl3CpuMatrix* trio[3] = { &L.gates[(size_t) e], &L.ups[(size_t) e], &L.downs[(size_t) e] };
        const char* proj[3] = { "gate", "up", "down" };
        for (int p = 0; p < 3; ++p)
        {
            const bool want_down = p == 2;   // gate/up: H->I, down: I->H
            if (trio[p]->k != (want_down ? L.interm : L.hidden) ||
                trio[p]->n != (want_down ? L.hidden : L.interm))
                throw std::runtime_error("exl3 cpu: expert " + std::to_string(e) + " " + proj[p] +
                                         " is " + std::to_string(trio[p]->k) + "x" + std::to_string(trio[p]->n) +
                                         ", expected the layer's " + std::to_string(L.hidden) + "x" +
                                         std::to_string(L.interm) + " chain (gate/up H->I, down I->H)");
        }
    }
    const std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->layers[layer] = std::move(L);
}

bool Exl3CpuMoe::ready() const
{
    const std::lock_guard<std::mutex> lock(impl_->mu);
    return !impl_->layers.empty();
}

bool Exl3CpuMoe::band8_supported()
{
    // The same tier add_layer refuses a Band8 matrix below (g_isa < Isa::Bw), resolved the
    // same way (STRATA_EXL3_CPU_MAX_ISA caps it), so a preflight answer cannot drift from
    // the registration check.
    return detect_isa() >= Isa::Bw;
}

bool Exl3CpuMoe::avx2_swz2_supported()
{
    return detect_isa() == Isa::Avx2;
}

void Exl3CpuMoe::set_threads(int threads)
{
    const std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->threads_wanted = threads;
}

void Exl3CpuMoe::set_activation_limit(int layer, float limit)
{
    const std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = impl_->layers.find(layer);
    if (it == impl_->layers.end())
        throw std::runtime_error("exl3 cpu: layer " + std::to_string(layer) + " not registered");
    if (!(limit == limit))   // NaN never reaches the kernels; a non-positive limit means none
        throw std::runtime_error("exl3 cpu: activation limit is not a number");
    it->second.act_limit = limit > 0.0f ? limit : 0.0f;
}

void Exl3CpuMoe::set_cache_budget(size_t bytes)
{
    const std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->cache_budget = bytes;
}

// -------------------------------------------------------------------------------------------
//   Job preparation shared by the blocking and overlapping entry points, and the background
//   phase driver (see Pool::run_bg)
// -------------------------------------------------------------------------------------------

struct BgRun
{
    ForwardCtx* ctx = nullptr;
    bool decode = false;
    int num_phases = 0;
    int nw = 0;                          // phase participants (workers, indices shifted to 0..)
    std::atomic<int> phase{0};
    std::atomic<int64_t> arrived{0};     // MONOTONIC: nw arrivals per phase, never reset
};

// One dispatched function for a whole multi-phase job: every worker walks the phases, with an
// internal barrier after each.  The arrival count is monotonic (never reset): a phase advances
// only when all nw participants of THAT phase have arrived, however laggardly - a resettable
// counter would credit a straggler's late arrival to the next round and let a phase advance one
// worker early, and that worker would read preparation the round before it wrote (this exact
// corruption was caught by the PROSE bench texts).  The last arriver publishes the next phase;
// the rest spin on the phase counter, which is what the pinned workers do between phases anyway.
void bg_driver(void* v, int worker, int /*pool_nw*/)
{
    BgRun* b = static_cast<BgRun*>(v);
    const int w = worker > 0 ? worker - 1 : 0;  // worker 0 is the single-worker inline join
    const PoolFn phase_fn = b->decode ? &decode_phase : &forward_phase;
    for (;;)
    {
        const int ph = b->phase.load(std::memory_order_acquire);
        if (ph >= b->num_phases) return;
        phase_fn(b->ctx, w, b->nw);
        const int64_t mine = b->arrived.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (mine == (int64_t)(ph + 1) * b->nw) {
            // Only the last arriver writes the non-atomic phase selector, after
            // every reader has left the old phase. Release publishes it to the
            // next phase; concurrent same-value writes would still be a C++ race.
            b->ctx->phase = ph + 1;
            b->phase.store(ph + 1, std::memory_order_release);
        } else
            while (b->phase.load(std::memory_order_acquire) == ph) cpu_pause();
    }
}

// The per-calling-thread persistent job (the workers reach it through the pool's published
// pointer; it must stay alive until the join, and the caller is one thread per service use)
struct BgJob
{
    BgRun run;
    ForwardCtx ctx;
};
static thread_local BgJob g_bg_job;

// Validate, group by expert, resolve/repack the matrices, wire the arena, and set up the
// decode path's counters.  Returns false when there is nothing to do.  Throws on bad input
// (the caller's catch treats the whole job as failed).  `bg`: the overlapping shape, whose
// participants are the pool's workers WITHOUT the calling thread (one fewer, and no small-job
// cap).  The participant count is derived AFTER pool.ensure() - reading it earlier sizes the
// decode cursors for a pool that has not spawned yet.
bool Exl3CpuMoe::Impl::prepare(int layer, const float* x, int64_t x_stride, const int* ids, const int* t,
                               const int* r, int count, float* out, int64_t out_stride,
                               ForwardCtx& ctx, int& n_run, bool bg, const std::function<void()>& on_ready)
{
    const std::lock_guard<std::mutex> lock(mu);
    ++stat_calls;
    stat_rows += count;
    auto it = layers.find(layer);
    if (it == layers.end())
        throw std::runtime_error("exl3 cpu: layer " + std::to_string(layer) + " not registered");
    LayerInfo& L = it->second;
    for (int i = 0; i < count; ++i)
        if (ids[i] < 0 || ids[i] >= L.num_experts)
            throw std::runtime_error("exl3 cpu: expert id out of range");

    // Group selections by expert, then split into chunks of MAX_M rows; resolve each chunk's
    // matrices once (repacked or native).  Token indices are dense and few (decode: 1; verify
    // windows: <= 8), so distinct counting is a linear scan.  Everything here is reused
    // thread-local storage: this runs per LAYER CALL on the session thread, and a fresh
    // 512-bucket vector-of-vectors per call is host-serial time the overlap cannot hide.
    static thread_local std::vector<std::vector<std::pair<int, int>>> per_expert;
    static thread_local std::vector<int> seen_tokens;
    static thread_local std::vector<Chunk> chunks;
    if (per_expert.size() != (size_t) L.num_experts)
    {
        per_expert.assign((size_t) L.num_experts, {});
        seen_tokens.clear();
        chunks.clear();
    }
    else
    {
        for (auto& lst : per_expert) lst.clear();
        seen_tokens.clear();
        chunks.clear();
    }
    for (int i = 0; i < count; ++i)
    {
        per_expert[(size_t) ids[i]].emplace_back(t[i], r[i]);
        if (std::find(seen_tokens.begin(), seen_tokens.end(), t[i]) == seen_tokens.end())
            seen_tokens.push_back(t[i]);
    }
    const int m_total = static_cast<int>(seen_tokens.size());
    const bool one_token = m_total == 1;
    for (int e = 0; e < L.num_experts; ++e)
    {
        auto& lst = per_expert[(size_t) e];
        for (size_t i = 0; i < lst.size(); i += MAX_M)
        {
            Chunk ch;
            ch.expert = e;
            ch.m = static_cast<int>(std::min<size_t>(MAX_M, lst.size() - i));
            for (int q = 0; q < ch.m; ++q)
            {
                ch.token[q] = lst[i + q].first;
                ch.outrow[q] = lst[i + q].second;
            }
            resolve(L, layer, e, ch.g, ch.u, ch.d, ch.repack_owner);
            chunks.push_back(ch);
        }
    }
    const int nc = static_cast<int>(chunks.size());
    if (nc == 0) return false;
    double jb = 0.0;
    for (const Chunk& ch : chunks)
        jb += (double) (trellis_u16({ch.g.trellis, ch.g.suh, ch.g.svh, ch.g.k, ch.g.n, ch.g.bits, ch.g.hb}) +
                        trellis_u16({ch.u.trellis, ch.u.suh, ch.u.svh, ch.u.k, ch.u.n, ch.u.bits, ch.u.hb}) +
                        trellis_u16({ch.d.trellis, ch.d.suh, ch.d.svh, ch.d.k, ch.d.n, ch.d.bits, ch.d.hb})) * 2.0;
    stat_gb += jb / (1000.0 * 1000.0 * 1000.0);

    ctx = ForwardCtx{};
    ctx.hidden = L.hidden;
    ctx.interm = L.interm;
    ctx.x = x;
    ctx.x_stride = static_cast<int>(x_stride);
    ctx.out = out;
    ctx.out_stride = static_cast<int>(out_stride);
    ctx.m_total = m_total;
    ctx.act_limit = L.act_limit;
    ctx.chunks = chunks;   // copy from the reused buffer: a move would drain it for the next call

    const int H = ctx.hidden;
    const int I = ctx.interm;
    const int cn = nc;
    ForwardArena& ar = ForwardArena::get();
    auto grow = [](auto& v, size_t n) { if (v.size() < n) v.resize(n); };
    grow(ar.tin_g, static_cast<size_t>(cn) * MAX_SLOTS * H);
    grow(ar.tin_u, static_cast<size_t>(cn) * MAX_SLOTS * H);
    grow(ar.tin_d, static_cast<size_t>(cn) * MAX_SLOTS * I);
    grow(ar.splat_g, static_cast<size_t>(cn) * MAX_SLOTS * H);
    grow(ar.splat_u, static_cast<size_t>(cn) * MAX_SLOTS * H);
    grow(ar.splat_d, static_cast<size_t>(cn) * MAX_SLOTS * I);
    grow(ar.splat_dup_g, static_cast<size_t>(cn) * MAX_SLOTS * H);
    grow(ar.splat_dup_u, static_cast<size_t>(cn) * MAX_SLOTS * H);
    grow(ar.splat_dup_d, static_cast<size_t>(cn) * MAX_SLOTS * I);
    grow(ar.tout_g, static_cast<size_t>(cn) * MAX_SLOTS * I);
    grow(ar.tout_u, static_cast<size_t>(cn) * MAX_SLOTS * I);
    grow(ar.tout_d, static_cast<size_t>(cn) * MAX_SLOTS * H);
    grow(ar.prep_g, (size_t) cn); grow(ar.prep_u, (size_t) cn); grow(ar.prep_d, (size_t) cn);
    ctx.tout_g = ar.tout_g.data();
    ctx.tout_u = ar.tout_u.data();
    ctx.tout_d = ar.tout_d.data();
    ctx.prep_g = ar.prep_g; ctx.prep_u = ar.prep_u; ctx.prep_d = ar.prep_d;
    for (int j = 0; j < cn; ++j)
    {
        ctx.prep_g[j] = { ar.tin_g.data() + static_cast<size_t>(j) * MAX_SLOTS * H,
                          ar.splat_g.data() + static_cast<size_t>(j) * MAX_SLOTS * H,
                          ar.splat_dup_g.data() + static_cast<size_t>(j) * MAX_SLOTS * H, {}, {} };
        ctx.prep_u[j] = { ar.tin_u.data() + static_cast<size_t>(j) * MAX_SLOTS * H,
                          ar.splat_u.data() + static_cast<size_t>(j) * MAX_SLOTS * H,
                          ar.splat_dup_u.data() + static_cast<size_t>(j) * MAX_SLOTS * H, {}, {} };
        ctx.prep_d[j] = { ar.tin_d.data() + static_cast<size_t>(j) * MAX_SLOTS * I,
                          ar.splat_d.data() + static_cast<size_t>(j) * MAX_SLOTS * I,
                          ar.splat_dup_d.data() + static_cast<size_t>(j) * MAX_SLOTS * I, {}, {} };
    }

    pool.ensure(threads_auto());
    if (on_ready) on_ready();

    // Small-job worker cap (see Pool::run): enough cores to saturate RAM bandwidth on a
    // couple of expert GEMVs, few enough to keep the phase barriers tight (blocking shape
    // only; the bg shape always runs the full worker set)
    static const int small_cap = [](){
        const char* e = getenv("STRATA_EXL3_CPU_SMALL_WORKERS");
        return e ? atoi(e) : 0;
    }();
    n_run = (!bg && nc <= 2) ? small_cap : 0;

    // Participants: the decode setup below and the phase dispatch MUST agree on this count
    // (the cursors are strided by it)
    const int nw = bg ? std::max(1, pool.num_workers - 1)
                      : std::max(1, (n_run > 0 && n_run < pool.num_workers) ? n_run : pool.num_workers);

    // All SIMD jobs (single-token decode, speculative verify windows, and multi-row chunks
    // up to MAX_M) run as two dispatches with work-stealing (decode_phase). Split-K remains
    // gated to all-m==1 chunks (finish_partials assumes one token row). The multi-phase
    // schedule remains only for the scalar fallback.
    const bool decode = (g_isa != Isa::Scalar);
    bool all_m1 = one_token;
    for (const Chunk& ch : ctx.chunks) all_m1 = all_m1 && ch.m == 1;
    if (decode)
    {
        const size_t num_blk = static_cast<size_t>(nc) * (I / 128);
        const size_t num_grp_gu = num_blk * 2;
        const size_t num_grp_d = static_cast<size_t>(nc) * (H / 128);
        const size_t n = num_blk + H / 128 + num_grp_gu + num_grp_d;
        if (ar.num_counters < n)
        {
            ar.counters.reset(new std::atomic<int>[n]);
            ar.num_counters = n;
        }
        for (size_t i = 0; i < n; ++i) ar.counters[i].store(0, std::memory_order_relaxed);
        ctx.blk_done = ar.counters.get();
        ctx.out_done = ctx.blk_done + num_blk;
        ctx.grp_done_gu = ctx.out_done + H / 128;
        ctx.grp_done_d = ctx.grp_done_gu + num_grp_gu;
        // Up to four split-K slices per group
        grow(ar.partials, std::max(num_grp_gu, num_grp_d) * 4 * 256);
        ctx.partials = ar.partials.data();

        bool ok_gu = all_m1, ok_d = all_m1;
        for (const Chunk& ch : ctx.chunks)
        {
            ok_gu = ok_gu && split_k_ok(ch.u) && split_k_ok(ch.g);
            ok_d = ok_d && split_k_ok(ch.d);
        }
        ctx.parts[0] = decode_parts(static_cast<int>(num_grp_gu), nw, ok_gu);
        ctx.parts[1] = decode_parts(static_cast<int>(num_grp_d), nw, ok_d);
        ctx.units[0] = static_cast<int>(num_grp_gu) * ctx.parts[0];
        ctx.units[1] = static_cast<int>(num_grp_d) * ctx.parts[1];
        if (ar.num_cursors < static_cast<size_t>(2 * nw))
        {
            ar.cursors.reset(new PaddedCounter[2 * nw]);
            ar.num_cursors = 2 * nw;
        }
        for (int ph = 0; ph < 2; ++ph)
            for (int w = 0; w < nw; ++w)
                ar.cursors[ph * nw + w].v.store(
                    static_cast<int>(static_cast<int64_t>(ctx.units[ph]) * w / nw), std::memory_order_relaxed);
        ctx.cursor = ar.cursors.get();
    }
    ctx.decode_kind = decode ? 1 : 0;
    ctx.num_phases = decode ? 2 : (ctx.m_total == 1 ? 5 : 6);
    ctx.nw_used = nw;
    return true;
}

void Exl3CpuMoe::run_rows(int layer, const float* x, int64_t x_stride, const int* ids, const int* t,
                          const int* r, int count, float* out, int64_t out_stride)
{
    if (count <= 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    ForwardCtx ctx;
    int n_run = 0;
    if (!impl_->prepare(layer, x, x_stride, ids, t, r, count, out, out_stride, ctx, n_run, false, nullptr))
        return;
    const int num_phases = ctx.num_phases;
    const PoolFn phase_fn = ctx.decode_kind ? &decode_phase : &forward_phase;
    for (int phase = 0; phase < num_phases; ++phase) {
        ctx.phase = phase;
        impl_->pool.run(phase_fn, &ctx, n_run);
    }
    impl_->stat_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (++impl_->stat_jobs % 8192 == 0)
    {
        const char* prof = std::getenv("STRATA_EXL3_CPU_PROF");
        if (prof) fprintf(stderr, "strata exl3 cpu: %lld jobs, %.3f ms/job, %.1f GB streamed\n",
                          (long long) impl_->stat_jobs.load(),
                          impl_->stat_ms.load() / (double) impl_->stat_jobs.load(),
                          impl_->stat_gb.load());
    }
}

void Exl3CpuMoe::run_rows_bg(int layer, const float* x, int64_t x_stride, const int* ids, const int* t,
                             const int* r, int count, float* out, int64_t out_stride)
{
    if (count <= 0) return;
    BgJob& job = g_bg_job;
    int n_run_unused = 0;
    const auto prep0 = std::chrono::steady_clock::now();
    if (!impl_->prepare(layer, x, x_stride, ids, t, r, count, out, out_stride, job.ctx,
                        n_run_unused, true,
                        [&] { job.run.phase.store(0, std::memory_order_relaxed);
                              job.run.arrived.store(0, std::memory_order_relaxed); }))
        return;
    job.run.ctx = &job.ctx;
    job.run.decode = job.ctx.decode_kind != 0;
    job.run.num_phases = job.ctx.num_phases;
    job.run.nw = job.ctx.nw_used;
    impl_->stat_bg_nw.store(job.ctx.nw_used, std::memory_order_relaxed);
    impl_->pool.run_bg(&bg_driver, &job.run);
    impl_->stat_prep_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prep0).count();
}

void Exl3CpuMoe::run_rows_join()
{
    const auto t0 = std::chrono::steady_clock::now();
    impl_->pool.join_bg();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    impl_->stat_ms += ms;
    impl_->stat_join_ms += ms;
}

Exl3CpuMoe::Stats Exl3CpuMoe::stats() const
{
    const std::lock_guard<std::mutex> lock(impl_->mu);
    Stats s;
    s.calls = impl_->stat_calls.load();
    s.rows = impl_->stat_rows.load();
    s.repack_fills = impl_->stat_fills.load();
    s.repack_evictions = impl_->stat_evictions.load();
    s.native_reads = impl_->stat_native.load();
    s.ms = impl_->stat_ms.load();
    s.prepare_ms = impl_->stat_prep_ms.load();
    s.join_ms = impl_->stat_join_ms.load();
    s.trellis_gb = impl_->stat_gb.load();
    s.threads = impl_->pool.num_workers;
    s.isa = static_cast<int>(g_isa);
    s.bg_workers = impl_->stat_bg_nw.load();
    s.cache_bytes = (int64_t) impl_->cache_bytes;
    return s;
}

}  // namespace strata::kernels::cpu

#else  // !(x86-64 / x86)

#include "strata/kernels/cpu/exl3_moe.hpp"
#include <cstdio>
#include <stdexcept>

namespace strata::kernels::cpu {

struct Exl3CpuMoe::Impl {};
bool Exl3CpuMoe::supported() { return false; }
Exl3CpuMoe::Exl3CpuMoe() : impl_(nullptr) {}
Exl3CpuMoe::~Exl3CpuMoe() = default;
void Exl3CpuMoe::add_layer(int, const Exl3CpuMatrix*, const Exl3CpuMatrix*, const Exl3CpuMatrix*, int)
{
    throw std::runtime_error("exl3 cpu: not built on this architecture");
}
bool Exl3CpuMoe::ready() const { return false; }
bool Exl3CpuMoe::band8_supported() { return false; }
void Exl3CpuMoe::set_threads(int) {}
void Exl3CpuMoe::set_activation_limit(int, float) {}
void Exl3CpuMoe::set_cache_budget(size_t) {}
void Exl3CpuMoe::run_rows(int, const float*, int64_t, const int*, const int*, const int*, int, float*, int64_t)
{
    throw std::runtime_error("exl3 cpu: not built on this architecture");
}
void Exl3CpuMoe::run_rows_bg(int, const float*, int64_t, const int*, const int*, const int*, int, float*, int64_t)
{
    throw std::runtime_error("exl3 cpu: not built on this architecture");
}
void Exl3CpuMoe::run_rows_join() {}
Exl3CpuMoe::Stats Exl3CpuMoe::stats() const { return {}; }

}  // namespace strata::kernels::cpu

#endif
