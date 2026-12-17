#pragma once

#include "strata/prefill/moe_fused.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::prefill::fused {

struct NativeGeom {
    int gu_type = -1, d_type = -1;
    size_t gu_row = 0, d_row = 0;
    size_t up_off = 0, down_off = 0;
};

bool native_supported(int gu_type, int d_type);

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream);

}
