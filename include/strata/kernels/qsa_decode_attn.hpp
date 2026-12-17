#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

struct QsaAttnPools {
    const uint16_t* k_pool = nullptr;
    const uint16_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;
    const uint8_t* v_q4 = nullptr;
    const int32_t* page_table = nullptr;
};

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s);

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream);

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

}
