#pragma once

#include <cstddef>
#include <cstring>

namespace strata::kernels {

inline bool gfx_arch_is(const char* gcn, const char* name) {
    if (gcn == nullptr) return false;
    const std::size_t n = std::strlen(name);
    return std::strncmp(gcn, name, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
}

inline bool gfx_arch_is_gfx11_wmma(const char* gcn) {
    return gfx_arch_is(gcn, "gfx1100") || gfx_arch_is(gcn, "gfx1101") || gfx_arch_is(gcn, "gfx1102") || gfx_arch_is(gcn, "gfx1103") ||
           gfx_arch_is(gcn, "gfx1150") || gfx_arch_is(gcn, "gfx1151");
}

inline bool gfx_arch_is_gfx12_wmma(const char* gcn) { return gfx_arch_is(gcn, "gfx1200") || gfx_arch_is(gcn, "gfx1201"); }

inline bool gfx_arch_is_rdna34_wmma(const char* gcn) {
    return gfx_arch_is_gfx11_wmma(gcn) || gfx_arch_is_gfx12_wmma(gcn);
}

inline bool gfx_arch_is_gfx1151(const char* gcn) { return gfx_arch_is(gcn, "gfx1151"); }

inline bool gfx_arch_is_gfx12(const char* gcn) { return gfx_arch_is(gcn, "gfx1200") || gfx_arch_is(gcn, "gfx1201"); }

#if defined(__gfx1200__) || defined(__gfx1201__)
constexpr bool kRdnaWmmaRowIsGfx12 = true;
#else
constexpr bool kRdnaWmmaRowIsGfx12 = false;
#endif
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_WMMA_ROW_HD __host__ __device__
#else
#define STRATA_WMMA_ROW_HD
#endif
STRATA_WMMA_ROW_HD constexpr int rdna_wmma_row(int elem, int half_wave) {
    return kRdnaWmmaRowIsGfx12 ? 8 * half_wave + elem : 2 * elem + half_wave;
}
#undef STRATA_WMMA_ROW_HD
constexpr int rdna_wmma_row_for(bool gfx12, int elem, int half_wave) {
    return gfx12 ? 8 * half_wave + elem : 2 * elem + half_wave;
}

}
