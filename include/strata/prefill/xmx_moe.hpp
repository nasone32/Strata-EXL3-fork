#pragma once
#include <cstdint>

namespace strata::prefill::xmx {
constexpr int kMaxGroup = 16;

bool enabled();
int mode();
int gu_max_mean();

void grouped_f16(const uint16_t* X, const uint16_t* const* W, const int32_t* cnt, int n, float* Y, int N, int K,
                 void* stream);
}
