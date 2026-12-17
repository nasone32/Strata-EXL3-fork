#pragma once

#include <cstdint>

namespace strata {

enum class Exl3TrellisLayout : uint32_t {
    Native = 0,
    Band8 = 1,
    Avx2Swz2 = 2,
};

inline constexpr uint32_t kExl3Band8FormatVersion = 1;

}
