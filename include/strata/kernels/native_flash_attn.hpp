#pragma once
#include "strata/kernels/qsa.hpp"

namespace strata::kernels {

enum NativeFlashAttnStatus : int32_t {
    kNativeFlashAttnSuccess = 0,
    kNativeFlashAttnUnsupportedStep = 1,
};

void native_flash_attn_short_step(const float* q, const uint16_t* k, const uint16_t* v,
                                  const int32_t* step, int64_t capacity, int max_context,
                                  const QsaShapes& shapes, float* output, int32_t* status,
                                  const uint16_t* mask, void* stream);

}
