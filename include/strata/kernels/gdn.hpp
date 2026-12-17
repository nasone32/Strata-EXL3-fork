#pragma once

#include <cstdint>

namespace strata::kernels {

struct GdnShapes {
    int64_t S = 0;
    int64_t h_k = 0;
    int64_t h_v = 0;
};

void gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate,
              const float* beta, float* o, const GdnShapes& s, void* stream);

void gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t channels,
                   int64_t d_conv, void* stream);

void gdn_l2_norm(float* x, int64_t rows, int64_t cols, float eps, void* stream);

void gdn_beta_gate(float* beta, int64_t h_v, void* stream);

void gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int64_t h_v, int64_t S,
                  float eps, void* stream);

}
