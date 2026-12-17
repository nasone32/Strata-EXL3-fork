#pragma once
#include <cstdint>
namespace strata::kernels {
void resident_plan_set_mirror(const int32_t* d_res, const unsigned long long* mirror_table, int32_t* usage = nullptr,
                              long long entries = 0);
}
