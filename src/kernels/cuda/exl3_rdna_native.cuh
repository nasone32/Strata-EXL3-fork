// RDNA3 low-K expert GEMV, adapted from the register-prefetch / raw mul1 dot2
// design in ExllamaV3-rocm exl3_rdna3_kernel.cuh. Included inside exl3.cu's namespace.
//
// MIT License
// Copyright (c) 2025 Turboderp
// Permission is hereby granted, free of charge, to any person obtaining a copy of
// this software and associated documentation files (the "Software"), to deal in
// the Software without restriction, including without limitation the rights to
// use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
// the Software, and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#if defined(STRATA_WMMA_GFX11)
namespace rdna_native {
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));

// RDNA3/RDNA4 VALU butterfly lane exchange: 1-cycle DPP row_xmask for offsets 1..8 and
// v_permlanex16 across half-waves for offset 16, keeping wave reductions off the LDS/DS pipe.
template <int STEP>
__device__ __forceinline__ float xor_f32(float v) {
#if defined(__GFX11__) || defined(__GFX12__)
    const int x = __float_as_int(v);
    if constexpr (STEP == 16)
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    else
        return __int_as_float(__builtin_amdgcn_update_dpp(0, x, 0x160 + STEP, 0xf, 0xf, false));
#else
    return __shfl_xor_sync(0xffffffffu, v, STEP);
#endif
}

__device__ __forceinline__ float had32_diff(float v, int lane) {
    float d;
    d = xor_f32<1>(v);  v = (lane & 1)  ? d - v : v + d;
    d = xor_f32<2>(v);  v = (lane & 2)  ? d - v : v + d;
    d = xor_f32<4>(v);  v = (lane & 4)  ? d - v : v + d;
    d = xor_f32<8>(v);  v = (lane & 8)  ? d - v : v + d;
    d = xor_f32<16>(v); v = (lane & 16) ? d - v : v + d;
    return v;
}

__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(HalfPair, a),
                                  __builtin_bit_cast(HalfPair, b), c, false);
}
__device__ __forceinline__ uint32_t pair(float a, float b) {
    return (uint32_t) __half_as_ushort(__float2half_rn(a)) |
           ((uint32_t) __half_as_ushort(__float2half_rn(b)) << 16);
}
__device__ __forceinline__ uint32_t hash16(uint32_t x) {
    uint32_t hi, product;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(hi) : "v"(x), "s"(0x83DC0000u));
    asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(product) : "v"(x), "s"(0xD12Du), "v"(hi));
    return product;
}
__device__ __forceinline__ uint32_t hash16_hi(uint32_t x) {
    uint32_t hi, product;
    asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(hi) : "v"(x), "s"(0x83DC0000u));
    asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(product) : "v"(x), "s"(0xD12Du), "v"(hi));
    return product;
}
__device__ __forceinline__ uint32_t raw_pair_h(uint32_t ha, uint32_t hb) {
    const uint32_t s = __builtin_amdgcn_sad_u8(ha, 0u, 0x64006400u);
    return __builtin_amdgcn_sad_hi_u8(hb, 0u, s);
}
template <typename T>
__device__ __forceinline__ const T* uni_ptr(const T* p) {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(a)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(a >> 32)));
    return reinterpret_cast<const T*>((static_cast<uint64_t>(hi) << 32) | lo);
}
__device__ __forceinline__ uint32_t opaque_u32(uint32_t v) {
    asm volatile("" : "+v"(v));
    return v;
}
template <bool FastHash>
__device__ __forceinline__ uint32_t raw_pair(uint32_t a, uint32_t b) {
    // Full-rate RDNA3 16-bit hash (`v_pk_mul_lo_u16` + `v_mad_u32_u16`) is bit-identical to
    // `(uint16_t(x) * 0x83DCD12Du) mod 2^32` for every 16-bit window, at 4x VALU throughput.
    return raw_pair_h(hash16(a), hash16(b));
}

template <bool Frac, bool Band8 = false>
__device__ __forceinline__ void unit(const Exl3Mat& m, const float* xh, float* out,
                                    int parts, float* xs) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int e = blockIdx.z, part = blockIdx.y;
    const int k = m.ki * 16, n = m.nj * 16;
    // Whole H128 blocks, matching the input/output Hadamard boundaries.
    const int kb0 = (m.ki / 8) * part / parts, kb1 = (m.ki / 8) * (part + 1) / parts;
    const int kt0 = kb0 * 8, kt1 = kb1 * 8;
    const int nt = blockIdx.x * 8 + wave;
    for (int i = threadIdx.x; i < (kt1 - kt0) * 16; i += blockDim.x)
        xs[i] = xh[(size_t) e * k + kt0 * 16 + i];
    __syncthreads();
    constexpr int words = Frac ? 20 : 16;
    const auto* tr = reinterpret_cast<const uint32_t*>(m.trellis);
    uint32_t pf0[4], pf1[4], pf2[4], pf3[4];
    auto load = [&](int kt, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
        a = b = c = d = 0;
        if (kt >= kt1 || nt >= m.nj) return;
        const uint32_t* tw;
        if constexpr (Band8)
            tw = tr + (size_t) blockIdx.x * m.ki * 8 * words + wave * words + (size_t) kt * 8 * words;
        else tw = tr + ((size_t) kt * m.nj + nt) * words;
        if constexpr (Frac) {
            // Two four-window runs per lane. Each span fits in 24 bits at K2.5,
            // so four coalesced dword loads replace sixteen cross-lane gathers.
            const int first = lane * 20 + 642, last = first + 8;
            a = tw[((first - 16) >> 5) % 20]; b = tw[((last - 1) >> 5) % 20];
            c = tw[((first - 6) >> 5) % 20]; d = tw[((last + 9) >> 5) % 20];
        } else {
            const int i = lane >> 1;
            a = tw[(i + 15) & 15]; b = tw[i];
        }
    };
#pragma unroll
    for (int p = 0; p < 4; ++p) load(kt0 + p, pf0[p], pf1[p], pf2[p], pf3[p]);
    float acc0 = 0, acc1 = 0, sum = 0;
    for (int kt = kt0; kt < kt1; ++kt) {
        const int at = (kt - kt0) & 3;
        const uint32_t a = pf0[at], b = pf1[at];
        const uint32_t c = pf2[at], d = pf3[at];
        load(kt + 4, pf0[at], pf1[at], pf2[at], pf3[at]);
        __builtin_amdgcn_sched_barrier(0);
        uint32_t windows[8];
        if constexpr (!Frac) {
            const uint32_t bits = __builtin_amdgcn_alignbit(a, b, ((~(lane << 3)) & 8) << 1);
#pragma unroll
            for (int j = 0; j < 8; ++j) windows[7-j] = (bits >> (2*j)) & 0xffffu;
        } else {
            const int end0 = lane * 20 + 650, end1 = end0 + 10;
            const int shift0 = (((end0 - 1) >> 5) + 1) * 32 - end0;
            const int shift1 = (((end1 - 1) >> 5) + 1) * 32 - end1;
            const uint32_t runs[2] = {__builtin_amdgcn_alignbit(a, b, shift0),
                                      __builtin_amdgcn_alignbit(c, d, shift1)};
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                windows[g*4] = (runs[g] >> 8) & 0xffffu;
                windows[g*4+1] = (runs[g] >> 5) & 0xffffu;
                windows[g*4+2] = (runs[g] >> 3) & 0xffffu;
                windows[g*4+3] = runs[g] & 0xffffu;
            }
        }
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = raw_pair<Frac>(windows[2*j], windows[2*j+1]);
            if constexpr (Frac) {
                union { uint32_t u; __half2 h; } value;
                value.u = w[j];
                value.h = __hfma2(value.h, __half2half2(__ushort_as_half((uint16_t) 0x1eee)),
                                          __half2half2(__ushort_as_half((uint16_t) 0xc931)));
                w[j] = value.u;
            }
        }
        const int i = (kt - kt0) * 16 + (lane & 3) * 2;
        const uint32_t x0 = pair(xs[i], xs[i+1]), x1 = pair(xs[i+8], xs[i+9]);
        acc0 = dot2(w[0], x0, acc0); acc0 = dot2(w[1], x1, acc0);
        acc1 = dot2(w[2], x0, acc1); acc1 = dot2(w[3], x1, acc1);
        if constexpr (!Frac) {
            sum += __half2float(__ushort_as_half((uint16_t) x0)) + __half2float(__ushort_as_half(x0 >> 16)) +
                   __half2float(__ushort_as_half((uint16_t) x1)) + __half2float(__ushort_as_half(x1 >> 16));
        }
    }
    acc0 += xor_f32<1>(acc0); acc1 += xor_f32<1>(acc1);
    if constexpr (!Frac) sum += xor_f32<1>(sum);
    acc0 += xor_f32<2>(acc0); acc1 += xor_f32<2>(acc1);
    if constexpr (!Frac) sum += xor_f32<2>(sum);
    if constexpr (!Frac) {
        acc0 = fmaf(acc0, 0.00676727294921875f, sum * -10.3828125f);
        acc1 = fmaf(acc1, 0.00676727294921875f, sum * -10.3828125f);
    }
    if ((lane & 3) == 0 && nt < m.nj) {
        float* dst = out + ((size_t) e * parts + part) * n + nt * 16 + lane / 4;
        dst[0] = acc0; dst[8] = acc1;
    }
}

template <bool Frac, bool Band8 = false>
__global__ __launch_bounds__(256) void gemv(const float* xh, const Exl3Mat* mats, float* out, int parts) {
    extern __shared__ float xs[];
    const Exl3Mat m = mats[blockIdx.z];
    if (!m.trellis || (m.frac != 0) != Frac) return;
    unit<Frac, Band8>(m, xh, out, parts, xs);
}

// The GROUPED twin of gemv: the block's z unit is a GROUP (one expert, first..first+rows
// routes) instead of one route, so the trellis words are prefetched, the windows extracted
// and the packed mul1 pair decoded ONCE per (k tile, column tile, lane) and the resulting
// half2 weights are applied to every LIVE row with the indexed native kernel's own dot2
// arithmetic.  The decode core (load lambda, window extraction incl. the K2.5 half-integer
// geometry, raw_pair + the frac hfma2 scale/bias, the !Frac x-sum correction constants and
// the quad butterfly) is unit<Frac>'s code verbatim - only the activation source (an fp16
// pair slice per row instead of unit's on-the-fly pack of one float row; the pair() rounding
// of the SAME float value, so the bits the dot2s consume are unchanged), the accumulator
// count (2 + the !Frac sum per live row, <= 4 rows) and the output loop (one partials row
// per live route) are new.  Per-row accumulation ORDER therefore matches the indexed native
// kernel's lane/quad structure; it is NOT the scalar twin's (i, r, t) FMA order and no byte
// identity between the arms is claimed - parity is measured in exl3_moe_multi_parity.
//
// Grid: (nj/8 column tiles, ps k partitions, groups); 256 threads = 8 waves of one 16-col
// tile.  Dynamic shared = width * widest partition * 2 bytes (fp16 rows; width = the
// compiled row count 1/2/4 >= the window's widest group).  Fused (the peer's FUSE=3 form)
// folds the prescale Hadamard into the prologue (per-row butterfly, writing the fp16
// slice; FusedSilu is the down projection's silu(g)*up product) and STOPS at the partials:
// the output stage is the PROVEN postscale_grouped_kernel, not a last-arrival epilogue.  A
// fused epilogue on the per-(group, 128-column segment) counters was built and REMOVED on
// evidence: even with fence.sc + acq_rel arrivals + volatile partials, gfx1100 still showed
// intermittent one-segment tears where the reducer saw one partition's stores only (the
// fused scalar twin's identical arrival pattern has not shown this in its proven shapes -
// the native core's different instruction mix widens the window).  With postscale doing
// the reduce, no block of this kernel ever reads another block's writes: two launches per
// projection instead of the scalar twin's one, but prescale's global x round-trip still
// disappears.  Mixed-rate windows launch the <false> and <true> instantiations together;
// each returns before any shared state for the groups that are not its rate.
// KBits extends the integer-rate decode beyond K2 (2026-11-05, Qwen3.8-Flash-Next EXL3
// 3bpw/4bpw whose experts are pure K3/K4 mul1): the lane->position assignment is the SAME
// sequential 8L..8L+7 for every rate (proven for K2/K2.5 by simulation), but a K>=3 lane's
// eight 16-bit windows span 7K+16 ring bits (37 at K3, 44 at K4), no longer one funnel, so
// the K3/K4 arm splits them into the SAME two runs of four the K2.5 geometry uses.  Run g
// covers positions 8L+4g..+3: its four windows live in ring bits [K*(8L+4g+1)-16,
// K*(8L+4g+4)), a 3K+16-bit span (<= 28 bits at K4), so ONE alignbit funnel from the two
// span dwords decodes the whole run with window j at shift K*(3-j) - the established
// grouped RDNA twin's own run geometry (gemv_grouped_rdna_kernel), NOT a new bit layout.
// Verified against read_window/window16 on the host before landing: 200k random tiles per
// rate plus a full bit-flip sweep and all-zero/all-one/single-bit tiles (51.6M window
// comparisons per rate, 0 mismatches), and the halves through raw_pair reproduce the
// oracle's h = 0x6400+bytesum(hash(window)) per (row, col) over the full 256-weight tile.
// The integer-K epilogue (the fmaf/sum correction) is rate-independent algebra: every half
// is exactly 1024+S with S <= 1020 whatever K is, so K3/K4 keep the deferred scale/bias
// and the raw_pair<FastHash=false> plain-multiply hash.  OUT of this kernel: KBits > 5, and the
// half-integer tiles above K4.5 (KBits == 5 && Frac), which the host plan refuses (such a run's
// alternating spans would need per-window S() shifts).  In: K2..K5 integer and K2.5..K4.5
// half-integer (KBits <= 5 && (!Frac || KBits <= 4)).
template <bool Frac, int MAX_ROWS, bool Fused = false, bool FusedSilu = false, int KBits = 2, bool Band8 = false, bool DualGU = false>
__global__ __launch_bounds__(256) void gemv_grouped(const float* __restrict__ xh,
                                    const Exl3Mat* __restrict__ gmats,
                                    const int* __restrict__ gfirst, const int* __restrict__ grows,
                                    float* __restrict__ z, const uint16_t* __restrict__ x_raw = nullptr,
                                    long x_stride = 0, const int* __restrict__ input_rows = nullptr,
                                    const uint16_t* __restrict__ x_up = nullptr,
                                    const Exl3Mat* __restrict__ gmats_up = nullptr,
                                    int total_routes = 0) {
    static_assert(KBits >= 2 && KBits <= 5, "the native grouped core decodes integer K2..K5 (plus K2.5..K4.5 via Frac)");
    static_assert(!Frac || (KBits >= 2 && KBits <= 4), "the half-integer arm covers K2.5, K3.5, K4.5");
    static_assert(!DualGU || (Fused && !FusedSilu), "DualGU requires Fused=true and FusedSilu=false");
    const int g = DualGU ? (int(blockIdx.z) >> 1) : int(blockIdx.z);
    const bool is_up = DualGU && ((int(blockIdx.z) & 1) != 0);
    const Exl3Mat m = is_up ? gmats_up[g] : gmats[g];
    if (!m.trellis || (m.frac != 0) != Frac || m.bits != KBits) return;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int first = gfirst[g];
    const int rows = grows[g] > MAX_ROWS ? MAX_ROWS : grows[g];
    const int k = m.ki * 16, n = m.nj * 16;
    const int parts = gridDim.y, part = blockIdx.y;
    const int kt0 = m.ki * part / parts, kt1 = m.ki * (part + 1) / parts;
    const int nt = blockIdx.x * 8 + wave;
    const int elems = (kt1 - kt0) * 16;
    extern __shared__ __half2 slices[];
    if constexpr (Fused) {
        // Zero-LDS-barrier Wave32 shuffle H128 prologue: all 8 warps transform independent
        // (row, H128-block) pairs in registers with exact step=1..64 IEEE-754 order.
        const int hb0 = (kt0 * 16) / HAD, hb1 = (kt1 * 16 + HAD - 1) / HAD;
        const int n_hb = hb1 - hb0;
        const int total_jobs = rows * n_hb;
        __half* dst = (__half*) slices;
        for (int job = wave; job < total_jobs; job += 8) {
            const int mm = job / n_hb;
            const int hb = hb0 + (job % n_hb);
            const int base = hb * HAD;
            const long row = input_rows ? input_rows[first + mm] : first + mm;
            float r[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = base + lane + 32 * i;
                float v;
                if constexpr (FusedSilu) {
                    const float gv = dh2f(x_raw[row * x_stride + idx]);
                    const float s = gv / (1.0f + expf(-gv));
                    const uint16_t h = __half_as_ushort(__float2half_rn(s * dh2f(x_up[row * x_stride + idx])));
                    v = dh2f(h) * dh2f(m.suh[idx]);
                } else {
                    v = dh2f(x_raw[row * x_stride + idx]) * dh2f(m.suh[idx]);
                }
                r[i] = had32_diff(v, lane);
            }
            const float a0 = r[0] + r[1], a1 = r[0] - r[1], a2 = r[2] + r[3], a3 = r[2] - r[3];
            const float outv[4] = {
                (a0 + a2) * 0.08838834764831845f,
                (a1 + a3) * 0.08838834764831845f,
                (a0 - a2) * 0.08838834764831845f,
                (a1 - a3) * 0.08838834764831845f,
            };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = base + lane + 32 * i;
                if (idx >= kt0 * 16 && idx < kt1 * 16)
                    dst[(size_t) mm * elems + idx - kt0 * 16] = __float2half_rn(outv[i]);
            }
        }
        __syncthreads();
    } else {
        // Unfused: pack the prescaled fp32 route rows into the same fp16 slice layout.
        __half* dst = (__half*) slices;
        for (int mm = 0; mm < rows; ++mm) {
            const float* src = xh + (size_t) (first + mm) * k + (size_t) kt0 * 16;
            for (int i = threadIdx.x * 2; i < elems; i += blockDim.x * 2) {
                dst[(size_t) mm * elems + i] = __float2half_rn(src[i]);
                dst[(size_t) mm * elems + i + 1] = __float2half_rn(src[i + 1]);
            }
        }
        __syncthreads();
    }
    constexpr int words = Frac ? (8 * KBits + 4) : (8 * KBits);
    constexpr bool kTwoWord = !Frac && (KBits == 2 || KBits == 3 || KBits == 4);
    const auto* tr_raw = reinterpret_cast<const uint32_t*>(m.trellis);
    // Wave-uniform tile base + constant per-lane dword offsets -> global_load saddr with zero
    // 64-bit VGPR address math per K-tile.
    const uint32_t* tr_base = uni_ptr(
        Band8 ? (tr_raw + (size_t) blockIdx.x * m.ki * 8 * words + (size_t) wave * words)
              : (tr_raw + (size_t) nt * words));
    const size_t kt_stride = static_cast<size_t>(__builtin_amdgcn_readfirstlane(Band8 ? (8 * words) : (m.nj * words)));
    uint32_t off0 = 0, off1 = 0, off2 = 0, off3 = 0;
    uint32_t sh0 = 0, sh1 = 0;
    if constexpr (!Frac && KBits == 2) {
        const uint32_t i = static_cast<uint32_t>(lane >> 1);
        off0 = opaque_u32((i + 15u) & 15u);
        off1 = opaque_u32(i);
        sh0 = static_cast<uint32_t>(((~(lane << 3)) & 8) << 1);
    } else if constexpr (!Frac && KBits == 3) {
        const int b1 = (8 * lane + 257) * 3;
        const int b0 = b1 - 16, b2 = b1 + 21;
        off0 = opaque_u32(static_cast<uint32_t>((b0 / 32) % 24));
        off1 = opaque_u32(static_cast<uint32_t>(((b2 - 1) / 32) % 24));
        sh0 = static_cast<uint32_t>((((b2 - 1) / 32) + 1) * 32 - b2);
    } else if constexpr (!Frac && KBits == 4) {
        off0 = opaque_u32(static_cast<uint32_t>((lane + 31) & 31));
        off1 = opaque_u32(static_cast<uint32_t>(lane));
    } else if constexpr (!Frac) {
        const int bf0 = KBits * (8 * lane + 1) - 16 + words * 32;
        const int bf1 = bf0 + 4 * KBits;
        off0 = opaque_u32(static_cast<uint32_t>((bf0 >> 5) % words));
        off1 = opaque_u32(static_cast<uint32_t>(((bf0 + 3 * KBits + 15) >> 5) % words));
        off2 = opaque_u32(static_cast<uint32_t>((bf1 >> 5) % words));
        off3 = opaque_u32(static_cast<uint32_t>(((bf1 + 3 * KBits + 15) >> 5) % words));
        sh0 = static_cast<uint32_t>(32 * (((bf0 + 3 * KBits) + 15) >> 5) + 16 - (bf0 + 3 * KBits));
        sh1 = static_cast<uint32_t>(32 * (((bf1 + 3 * KBits) + 15) >> 5) + 16 - (bf1 + 3 * KBits));
    } else {
        constexpr int ring = 32 * words;
        const int fst0 = lane * words + KBits + ring;
        const int end0 = lane * words + (4 * KBits + 2) + ring;
        const int fst1 = end0 + KBits;
        const int end1 = end0 + (4 * KBits + 2);
        off0 = opaque_u32(static_cast<uint32_t>(((fst0 - 16) >> 5) % words));
        off1 = opaque_u32(static_cast<uint32_t>(((end0 - 1) >> 5) % words));
        off2 = opaque_u32(static_cast<uint32_t>(((fst1 - 16) >> 5) % words));
        off3 = opaque_u32(static_cast<uint32_t>(((end1 - 1) >> 5) % words));
        sh0 = static_cast<uint32_t>((((end0 - 1) >> 5) + 1) * 32 - end0);
        sh1 = static_cast<uint32_t>((((end1 - 1) >> 5) + 1) * 32 - end1);
    }
    uint32_t pf0[4], pf1[4], pf2[4], pf3[4];
    auto load = [&](int kt, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
        a = b = c = d = 0;
        if (kt >= kt1 || nt >= m.nj) return;
        const uint32_t* tw = tr_base + static_cast<size_t>(kt) * kt_stride;
        a = tw[off0];
        b = tw[off1];
        if constexpr (!kTwoWord) {
            c = tw[off2];
            d = tw[off3];
        }
    };
#pragma unroll
    for (int p = 0; p < 4; ++p) load(kt0 + p, pf0[p], pf1[p], pf2[p], pf3[p]);
    float acc0[MAX_ROWS], acc1[MAX_ROWS], xsum[MAX_ROWS];
#pragma unroll
    for (int mm = 0; mm < MAX_ROWS; ++mm) acc0[mm] = acc1[mm] = xsum[mm] = 0;
    const int row_pairs = elems >> 1;
    for (int kt = kt0; kt < kt1; ++kt) {
        const int at = (kt - kt0) & 3;
        const uint32_t a = pf0[at], b = pf1[at];
        const uint32_t c = pf2[at], d = pf3[at];
        load(kt + 4, pf0[at], pf1[at], pf2[at], pf3[at]);
        __builtin_amdgcn_sched_barrier(0);
        uint32_t w[4];
        if constexpr (!Frac && KBits == 2) {
            const uint32_t bits = __builtin_amdgcn_alignbit(a, b, sh0);
            w[0] = raw_pair<false>(bits >> 14, bits >> 12);
            w[1] = raw_pair<false>(bits >> 10, bits >> 8);
            w[2] = raw_pair<false>(bits >> 6,  bits >> 4);
            w[3] = raw_pair<false>(bits >> 2,  bits);
        } else if constexpr (!Frac && KBits == 3) {
            const uint32_t w7 = __builtin_amdgcn_alignbit(a, b, sh0);
            const uint32_t w3 = (sh0 >= 20u) ? (a >> (sh0 - 20u)) : __builtin_amdgcn_alignbit(a, b, sh0 + 12u);
            w[0] = raw_pair<false>(w3 >> 9, w3 >> 6);
            w[1] = raw_pair<false>(w3 >> 3, w3);
            w[2] = raw_pair<false>(w7 >> 9, w7 >> 6);
            w[3] = raw_pair<false>(w7 >> 3, w7);
        } else if constexpr (!Frac && KBits == 4) {
            const uint32_t s = __builtin_amdgcn_alignbit(a, b, 20u);
            w[0] = raw_pair_h(hash16(s >> 8),  hash16(s >> 4));
            w[1] = raw_pair_h(hash16(s),       hash16_hi(b));
            w[2] = raw_pair_h(hash16(b >> 12), hash16(b >> 8));
            w[3] = raw_pair_h(hash16(b >> 4),  hash16(b));
        } else if constexpr (!Frac) {
            const uint32_t run0 = __builtin_amdgcn_alignbit(a, b, sh0);
            const uint32_t run1 = __builtin_amdgcn_alignbit(c, d, sh1);
            w[0] = raw_pair<false>(run0 >> (3 * KBits), run0 >> (2 * KBits));
            w[1] = raw_pair<false>(run0 >> KBits,       run0);
            w[2] = raw_pair<false>(run1 >> (3 * KBits), run1 >> (2 * KBits));
            w[3] = raw_pair<false>(run1 >> KBits,       run1);
        } else {
            const uint32_t runs[2] = {__builtin_amdgcn_alignbit(a, b, sh0),
                                      __builtin_amdgcn_alignbit(c, d, sh1)};
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                w[2*q]     = raw_pair<true>(runs[q] >> (3 * KBits + 2), runs[q] >> (2 * KBits + 1));
                w[2*q + 1] = raw_pair<true>(runs[q] >> (KBits + 1),     runs[q]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                union { uint32_t u; __half2 h; } value;
                value.u = w[j];
                value.h = __hfma2(value.h, __half2half2(__ushort_as_half((uint16_t) 0x1eee)),
                                          __half2half2(__ushort_as_half((uint16_t) 0xc931)));
                w[j] = value.u;
            }
        }
        const int i = (kt - kt0) * 16 + (lane & 3) * 2;
        const int p2 = i >> 1, p1 = (i + 8) >> 1;
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            const uint32_t x0 = __builtin_bit_cast(uint32_t, slices[(size_t) mm * row_pairs + p2]);
            const uint32_t x1 = __builtin_bit_cast(uint32_t, slices[(size_t) mm * row_pairs + p1]);
            acc0[mm] = dot2(w[0], x0, acc0[mm]); acc0[mm] = dot2(w[1], x1, acc0[mm]);
            acc1[mm] = dot2(w[2], x0, acc1[mm]); acc1[mm] = dot2(w[3], x1, acc1[mm]);
            if constexpr (!Frac) {
                xsum[mm] += __half2float(__ushort_as_half((uint16_t) x0)) +
                            __half2float(__ushort_as_half(x0 >> 16)) +
                            __half2float(__ushort_as_half((uint16_t) x1)) + __half2float(__ushort_as_half(x1 >> 16));
            }
        }
    }
#pragma unroll
    for (int mm = 0; mm < MAX_ROWS; ++mm) {
        if (mm >= rows) break;   // rows is uniform across the block: full wave32 executes
        acc0[mm] += xor_f32<1>(acc0[mm]);
        acc1[mm] += xor_f32<1>(acc1[mm]);
        if constexpr (!Frac) xsum[mm] += xor_f32<1>(xsum[mm]);
        acc0[mm] += xor_f32<2>(acc0[mm]);
        acc1[mm] += xor_f32<2>(acc1[mm]);
        if constexpr (!Frac) xsum[mm] += xor_f32<2>(xsum[mm]);
    }
    if constexpr (!Frac) {
        // unit's own integer-K epilogue: the dot2s accumulated the raw [0x6400+s] fp16 values
        // (1024 + s); this folds the mul1 scale/bias into one fmaf per row
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            acc0[mm] = fmaf(acc0[mm], 0.00676727294921875f, xsum[mm] * -10.3828125f);
            acc1[mm] = fmaf(acc1[mm], 0.00676727294921875f, xsum[mm] * -10.3828125f);
        }
    }
    if ((lane & 3) == 0 && nt < m.nj) {
        float* z_out = is_up ? (z + (size_t) total_routes * parts * n) : z;
#pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            float* dst = z_out + ((size_t) (first + mm) * parts + part) * n + nt * 16 + lane / 4;
            dst[0] = acc0[mm]; dst[8] = acc1[mm];
        }
    }
}
}  // namespace rdna_native
#endif
