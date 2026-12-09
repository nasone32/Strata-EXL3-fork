// include/strata/kernels/gfx_arch.hpp - which AMD architecture names the gfx11 matrix-core code (and the gfx12 native
// prompt-expert kernels) was built for.
//
// The WMMA kernels select their intrinsic with `#if defined(__gfx1100__) || ... || defined(__gfx1151__)`: a gfx11 part
// outside that list (gfx1152, ...) gets an empty or trapping body.  The runtime gates therefore match the SAME
// list, not the "gfx11" prefix, so such a part falls back to hipBLASLt / the portable kernels instead of launching code
// that is not there.  Pure string matching (no HIP headers), usable from host code of any build.
#pragma once

#include <cstddef>
#include <cstring>

namespace strata::kernels {

/// `gcn` is hipDeviceProp_t::gcnArchName ("gfx1151", or "gfx1151:sramecc-:xnack-"): true when it is exactly `name`.
inline bool gfx_arch_is(const char* gcn, const char* name) {
    if (gcn == nullptr) return false;
    const std::size_t n = std::strlen(name);
    return std::strncmp(gcn, name, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
}

/// The gfx11 targets the matrix-core kernels (prompt GEMM / attention / scorer / fused experts) are compiled for.
inline bool gfx_arch_is_gfx11_wmma(const char* gcn) {
    return gfx_arch_is(gcn, "gfx1100") || gfx_arch_is(gcn, "gfx1101") || gfx_arch_is(gcn, "gfx1102") || gfx_arch_is(gcn, "gfx1103") ||
           gfx_arch_is(gcn, "gfx1150") || gfx_arch_is(gcn, "gfx1151");
}

/// The gfx12 (RDNA4) targets the gfx12 matrix-core kernels are compiled for (`#if defined(__gfx1200__) ||
/// defined(__gfx1201__)`): the R9700 / 9070 (XT) are gfx1201, the 9060 (XT) gfx1200.
inline bool gfx_arch_is_gfx12_wmma(const char* gcn) { return gfx_arch_is(gcn, "gfx1200") || gfx_arch_is(gcn, "gfx1201"); }

/// Wave32 RDNA3 / RDNA3.5 / RDNA4 targets supporting 16x16x16 WMMA and native fdot2 EXL3 kernels.
inline bool gfx_arch_is_rdna34_wmma(const char* gcn) {
    return gfx_arch_is_gfx11_wmma(gcn) || gfx_arch_is_gfx12_wmma(gcn);
}

/// Strix Halo (Ryzen AI Max, RDNA3.5): the part the gfx1151 defaults (docs/STRIX_HALO.md) are measured on.
inline bool gfx_arch_is_gfx1151(const char* gcn) { return gfx_arch_is(gcn, "gfx1151"); }

/// RDNA4 (Radeon AI PRO R9700 = gfx1201, RX 9070 / 9070 XT = gfx1201, RX 9060 = gfx1200).
inline bool gfx_arch_is_gfx12(const char* gcn) { return gfx_arch_is(gcn, "gfx1200") || gfx_arch_is(gcn, "gfx1201"); }

// The C/D fragment row of the 16x16x16 wave32 WMMA (bf16 / f16 / f32_16x16x16_*_w32) as this code object's
// target gives it to a lane: `elem` is the lane's accumulator element (0..7) and `half_wave` is lane / 16. RDNA3
// and RDNA3.5 (gfx11) interleave the two half-waves' rows; RDNA4 (gfx12) gives each half-wave a run of 8. One
// definition for every WMMA epilogue (prompt GEMM, EXL3 routed MoE, Hy4 prefill, prompt attention): a kernel
// that duplicates the formula can be compiled for both and get one of them wrong. This is the row of the C
// fragment only; the A and B operands have their own, other layouts.
#if defined(__gfx1200__) || defined(__gfx1201__)
/// True in a code object compiled for gfx1200 / gfx1201 (RDNA4).
constexpr bool kRdnaWmmaRowIsGfx12 = true;
#else
constexpr bool kRdnaWmmaRowIsGfx12 = false;
#endif
// Host-only includers (no CUDA / HIP runtime in the translation unit) get a plain constexpr.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_WMMA_ROW_HD __host__ __device__
#else
#define STRATA_WMMA_ROW_HD
#endif
/// The row of the WMMA C fragment held by the calling lane: RDNA4 `8 * half_wave + elem`, RDNA3 / RDNA3.5
/// `2 * elem + half_wave`. A constant expression on the host as well.
STRATA_WMMA_ROW_HD constexpr int rdna_wmma_row(int elem, int half_wave) {
    return kRdnaWmmaRowIsGfx12 ? 8 * half_wave + elem : 2 * elem + half_wave;
}
#undef STRATA_WMMA_ROW_HD
/// The same row for a target named at runtime: `gfx12` is gfx_arch_is_gfx12(gcnArchName).
constexpr int rdna_wmma_row_for(bool gfx12, int elem, int half_wave) {
    return gfx12 ? 8 * half_wave + elem : 2 * elem + half_wave;
}

}  // namespace strata::kernels
