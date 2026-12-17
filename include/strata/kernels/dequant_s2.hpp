#pragma once

#include <cstdint>

namespace strata::kernels {

void dequant_s2(const uint8_t* codes, const float* scales, float* out, int64_t n_blocks);

}
