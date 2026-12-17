#pragma once
#include "strata/kernels/ple.hpp"

namespace strata::kernels {

struct NativePlePostopsBuffers {
    float* key;
    float* query;
    float* gate;
    float* gated;
    float* normalized;
    float* conv;
    float* result;
};

void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& weights, const NativePlePostopsBuffers& buffers,
                        void* stream);

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream);

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream);

void native_ple_postops_window(const float* projected_key, float* hidden, const float* value, float* history,
                               const PleWeights& w, int T, float* snap, void* stream);

}
