#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>

namespace strata::prefill {

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo = nullptr);

void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo = nullptr, int64_t ldx = 0);

void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr);

bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream);
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo = nullptr,
                      int64_t ldx = 0);

void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l,
                           const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs,
                           uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo = nullptr, int64_t ldx = 0,
                           int n_dirs = 1);

void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo = nullptr);

void set_act_f16(bool on);

void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr);

void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream);

void gr_broadcast(const float* e, float* R, int64_t T, void* stream);

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream);

void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream);

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream,
                    int64_t ld16 = 0);

void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16 = 0);

void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream,
           int64_t k_top = strata::core::kCompiledGeometry.n_expert_used, int64_t k_norm = 0);

void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream);

void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream);

void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream);

void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream);

void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream);

void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream);

void moe_combine(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd = nullptr,
                 int64_t k_top = strata::core::kCompiledGeometry.n_expert_used);

void moe_combine_peer(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream,
                      int64_t k_top = strata::core::kCompiledGeometry.n_expert_used);

void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream,
                      int64_t k_top = strata::core::kCompiledGeometry.n_expert_used);

void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok,
                     const int32_t* start, const int32_t* list, int64_t n_tok, void* stream);

void moe_combine_peer16(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg,
                         const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream,
                         int64_t k_top = strata::core::kCompiledGeometry.n_expert_used);

void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream);

void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream);

void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream);

void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream);

void split_q(const float* q_full, float* q, int64_t T, void* stream);

void split_q_norm(const float* q_full, const float* w, float* q, int64_t T, float eps, void* stream);

void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16 = 0);

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host = nullptr,
               const strata::kernels::KvHostPools* stage = nullptr);

void to_f16(const float* x, uint16_t* y, int64_t n, void* stream);
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo = nullptr);

void pack_bf16_r(const float* x, uint16_t* y, int64_t n, void* stream);
void unpack_bf16_r(const uint16_t* x, float* y, int64_t n, void* stream);

void round_f16(const float* x, float* y, int64_t n, void* stream);

void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream);

}
