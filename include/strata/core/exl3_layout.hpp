// Physical compressed EXL3 trellis layout; this is not a quantization setting.
#pragma once

#include <cstdint>

namespace strata {

enum class Exl3TrellisLayout : uint32_t {
    Native = 0,
    // Tile (kt, nt) is stored at ((nt / 8) * ki + kt) * 8 + nt % 8.
    // Words within each tile and the suh/svh scales are unchanged.
    Band8 = 1,
    // Integer-rate (frac == 0, K1..K8) mul1 tiles in the AVX2 group-2 + planar-dword order
    // the `avx2_swz2` CPU kernel streams (exl3_band8_permute.hpp): tile (kt, nt) at
    // (((nt / 2) * ki + kt) * 2 + nt % 2), dword w of each 8*bits-dword tile at
    // 8 * (w % bits) + w / bits. A HOST (CPU-tier) layout only: no GPU kernel reads it, so
    // every GPU upload first runs exl3_avx2_swz2_unpermute into its staging buffer.
    Avx2Swz2 = 2,
};

inline constexpr uint32_t kExl3Band8FormatVersion = 1;

}  // namespace strata
