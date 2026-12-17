#pragma once

#include <cstdint>

#include "strata/kernels/s_gemv.hpp"

namespace strata::kernels {

void shared_expert_set_native_bf16(bool enabled);
bool shared_expert_native_bf16_enabled();

struct NativeSharedWeights {
    int gate_type = -1, up_type = -1, down_type = -1;
    const void* gate_data = nullptr;
    const void* up_data = nullptr;
    const void* down_data = nullptr;
    void* q8_1 = nullptr;
    const void* x_q8_1 = nullptr;
};

uint64_t shared_expert_scratch_bytes(int64_t n_ff);

void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32 = nullptr,
                   const NativeSharedWeights* native = nullptr);

void shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, const void* x_q8_1_ready = nullptr,
                         int lfuse = 0);

void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd,
                 int64_t k, void* stream);

}
