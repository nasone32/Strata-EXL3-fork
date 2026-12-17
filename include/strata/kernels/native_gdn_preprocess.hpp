#pragma once
#include <cstdint>

namespace strata::kernels {

void native_gdn_conv_silu(float* history, const float* input, const float* weights,
                          float* raw_output, float* silu_output, int64_t channels,
                          int64_t d_conv, void* stream);

void native_gdn_l2_norm(float* input, int64_t rows, int64_t cols, float epsilon, void* stream);

void native_gdn_beta_gate(float* beta, int64_t heads, void* stream);

void native_gdn_gate(const float* alpha, const float* dt, const float* ssm_a,
                     float* gate, int64_t heads, void* stream);

void native_gdn_out_norm(const float* output, const float* z, const float* gamma,
                         float* destination, int64_t heads, int64_t cols,
                         float epsilon, void* stream);

}
