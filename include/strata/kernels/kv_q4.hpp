#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

inline constexpr int QK4_0 = 32;

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;
    uint8_t qs[QK4_0 / 2];
};
#pragma pack(pop)

static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

inline uint64_t kv_q4_bytes_per_head(int head_dim) { return (uint64_t) (head_dim / QK4_0) * sizeof(block_q4_0); }

inline uint64_t kv_q4_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_q4_bytes_per_head((int) s.head_dim) * 2;
}

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream);
inline void fwht256_inplace_cuda(float* data, int64_t n_rows, void* stream) { fwht256_cuda(data, data, n_rows, stream); }

void kv_append_q8_fwht256_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                const int32_t* page_table, const int32_t* step, int step_stride,
                                const float* kcur, const float* vcur, int cur_stride, int n_tok,
                                const QsaShapes& s, void* stream, const KvHostPools* host);

void qsa_q_norm_rope_fwht256_cuda(const float* qfull, int qfull_stride, const float* q_norm_w, float eps,
                                  const float* rope_cs, float* qcur, int n_tok, int n_head, void* stream);

void kv_norm_rope_append_q8_fwht256_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                          const int32_t* page_table, const int32_t* step, int step_stride,
                                          const float* kcur, const float* vcur, int cur_stride,
                                          const float* k_norm_w, float eps, const float* rope_cs,
                                          int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host);

void fwht256_gate_q8_1_cuda(const float* attn_in, const float* qfull, float* attn_out,
                            void* xq_out, int64_t n_rows, void* stream);

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host = nullptr);

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host = nullptr);

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host = nullptr,
                  const KvHostPools* stage = nullptr);

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream);

}
