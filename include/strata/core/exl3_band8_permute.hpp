// include/strata/core/exl3_band8_permute.hpp - the ONE native->Band8 tile permutation.
//
// Factored out of src/artifact/exl3_band8_store.cpp so the offline packer and the
// runtime in-memory repack (Exl3ResidentBacking) share the exact same byte-level
// formula and the same four feasibility-verified rates (notes/
// EXL3-BAND8-FEASIBILITY-2026-11-06.md) instead of drifting copies. Header-only,
// dependency-free; keep it byte-identical when touching either producer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata {

/// The seven verified rates (K = bits + frac/2): K2, K2.5, K3, K3.5, K4, K4.5 and K5. Anything
/// else (K1, K6 and up, K5.5) is refused by every Band8 producer, never silently packed.
inline bool exl3_band8_verified_rate(int bits, int frac) {
    return (bits == 2 && frac == 0) || (bits == 2 && frac == 1) ||
           (bits == 3 && frac == 0) || (bits == 3 && frac == 1) ||
           (bits == 4 && frac == 0) || (bits == 4 && frac == 1) ||
           (bits == 5 && frac == 0);
}

/// Native -> band-8: tile (kt,nt) moves from ((kt*nj)+nt)*P to (((nt/8)*ki+kt)*8+nt%8)*P;
/// words within a tile are untouched. Pure permutation, size-preserving (the bytes are
/// identical as a multiset). `P` is uint16 words per 256-weight tile (16*K).
inline void exl3_band8_permute(const uint16_t* src, uint16_t* dst, uint32_t ki, uint32_t nj,
                               size_t P) {
    for (uint32_t nt = 0; nt < nj; ++nt) {
        const size_t band = nt >> 3, lane = nt & 7;
        const uint16_t* s = src + (size_t)nt * P;
        uint16_t* d = dst + ((band * ki) * 8 + lane) * P;
        for (uint32_t kt = 0; kt < ki; ++kt)
            std::memcpy(d + (size_t)kt * 8 * P, s + (size_t)kt * nj * P, P * 2);
    }
}

/// Integer rates K in 1..8 (frac == 0) supported by the AVX2 group-2 + planar-dword kernel
/// (`avx2_swz2` in `src/kernels/cpu/exl3_moe.cpp`). Half-integer rates stay Native on AVX2.
inline bool exl3_avx2_swz2_verified_rate(int bits, int frac) {
    return frac == 0 && bits >= 1 && bits <= 8;
}

namespace detail {

template <int Bits>
inline void avx2_swz2_permute_fixed(const uint32_t* src32, uint32_t* dst32, uint32_t ki, uint32_t nj) {
    constexpr size_t wd = size_t(8 * Bits);
    for (uint32_t kt = 0; kt < ki; ++kt) {
        for (uint32_t nt = 0; nt < nj; ++nt) {
            const uint32_t* s = src32 + (size_t(kt) * nj + nt) * wd;
            uint32_t* d = dst32 + ((size_t(nt >> 1) * ki * 2 + size_t(kt) * 2 + size_t(nt & 1)) * wd);
            for (int w = 0; w < int(wd); ++w)
                d[8 * (w % Bits) + w / Bits] = s[w];
        }
    }
}

template <int Bits>
inline void avx2_swz2_unpermute_fixed(const uint32_t* src32, uint32_t* dst32, uint32_t ki, uint32_t nj) {
    constexpr size_t wd = size_t(8 * Bits);
    for (uint32_t kt = 0; kt < ki; ++kt) {
        for (uint32_t nt = 0; nt < nj; ++nt) {
            const uint32_t* s = src32 + ((size_t(nt >> 1) * ki * 2 + size_t(kt) * 2 + size_t(nt & 1)) * wd);
            uint32_t* d = dst32 + (size_t(kt) * nj + nt) * wd;
            for (int w = 0; w < int(wd); ++w)
                d[w] = s[8 * (w % Bits) + w / Bits];
        }
    }
}

}  // namespace detail

/// Native -> AVX2 group-2 + planar-dword layout (`avx2_swz2`): tile (kt, nt) moves to
/// (((nt/2)*ki + kt)*2 + nt%2), and dword `w` within each 8*bits-dword tile moves to
/// `8 * (w % bits) + w / bits`. Pure bijection of unchanged byte size.
inline void exl3_avx2_swz2_permute(const uint16_t* src, uint16_t* dst, uint32_t ki, uint32_t nj,
                                   int bits) {
    const auto* src32 = reinterpret_cast<const uint32_t*>(src);
    auto* dst32 = reinterpret_cast<uint32_t*>(dst);
    switch (bits) {
        case 2: detail::avx2_swz2_permute_fixed<2>(src32, dst32, ki, nj); return;
        case 3: detail::avx2_swz2_permute_fixed<3>(src32, dst32, ki, nj); return;
        case 4: detail::avx2_swz2_permute_fixed<4>(src32, dst32, ki, nj); return;
        default: break;
    }
    const size_t wd = size_t(8 * bits);
    for (uint32_t kt = 0; kt < ki; ++kt) {
        for (uint32_t nt = 0; nt < nj; ++nt) {
            const uint32_t* s = src32 + (size_t(kt) * nj + nt) * wd;
            uint32_t* d = dst32 + ((size_t(nt >> 1) * ki * 2 + size_t(kt) * 2 + size_t(nt & 1)) * wd);
            for (int w = 0; w < int(wd); ++w)
                d[8 * (w % bits) + w / bits] = s[w];
        }
    }
}

/// Exact inverse (`Avx2Swz2 -> Native`), writing `dst` sequentially in native `(kt, nt)` order
/// for host->GPU staging copies.
inline void exl3_avx2_swz2_unpermute(const uint16_t* src, uint16_t* dst, uint32_t ki, uint32_t nj,
                                     int bits) {
    const auto* src32 = reinterpret_cast<const uint32_t*>(src);
    auto* dst32 = reinterpret_cast<uint32_t*>(dst);
    switch (bits) {
        case 2: detail::avx2_swz2_unpermute_fixed<2>(src32, dst32, ki, nj); return;
        case 3: detail::avx2_swz2_unpermute_fixed<3>(src32, dst32, ki, nj); return;
        case 4: detail::avx2_swz2_unpermute_fixed<4>(src32, dst32, ki, nj); return;
        default: break;
    }
    const size_t wd = size_t(8 * bits);
    for (uint32_t kt = 0; kt < ki; ++kt) {
        for (uint32_t nt = 0; nt < nj; ++nt) {
            const uint32_t* s = src32 + ((size_t(nt >> 1) * ki * 2 + size_t(kt) * 2 + size_t(nt & 1)) * wd);
            uint32_t* d = dst32 + (size_t(kt) * nj + nt) * wd;
            for (int w = 0; w < int(wd); ++w)
                d[w] = s[8 * (w % bits) + w / bits];
        }
    }
}

}  // namespace strata
