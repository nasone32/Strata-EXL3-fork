#pragma once

#include <cstdint>

namespace strata::kernels::cpu {

void exl3cpu_fixture_pack_band8(uint16_t* dst, const uint16_t* trellis, int k, int n, int bits, int hb);

}
