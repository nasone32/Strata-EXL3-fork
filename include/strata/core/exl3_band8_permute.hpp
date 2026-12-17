#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata {

inline bool exl3_band8_verified_rate(int bits, int frac) {
    return (bits == 2 && frac == 0) || (bits == 2 && frac == 1) ||
           (bits == 3 && frac == 0) || (bits == 3 && frac == 1) ||
           (bits == 4 && frac == 0) || (bits == 4 && frac == 1) ||
           (bits == 5 && frac == 0);
}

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

}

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

}
