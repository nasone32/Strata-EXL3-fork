#pragma once
#include "strata/kernels/gdn.hpp"

namespace strata::kernels {

void native_gdn_set_enabled(bool enabled);
bool native_gdn_enabled();

void native_gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* output,
                     const GdnShapes& shapes, void* stream);

}
