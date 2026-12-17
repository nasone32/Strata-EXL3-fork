#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kDf2Rows = 8;
constexpr int kDf2Kv = 8;
constexpr int kDf2Gqa = 4;
constexpr int kDf2Hd = 128;
constexpr int kDf2Chunk = 128;
constexpr int kDf2MaxChunks = 17;
constexpr int kDf2TopK = 16;
constexpr int kDf2TopBlocks = 64;

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out,
              int rows, int H, int group, void* stream);

void df2_rope_inv(float theta, double* inv, void* stream);
void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream);
void df2_rope_table_inv_range(int32_t pos0, int rows, const double* inv, float* table, void* stream);

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo,
                      float* ko, int rows, int q_heads, int k_heads, float eps, void* stream);

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                 float* kring, float* vring, int slots, int rows, int heads, float eps, void* stream,
                 int64_t* tag = nullptr, const int32_t* epoch = nullptr);
void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                 uint16_t* kring, uint16_t* vring, int slots, int rows, int heads, float eps, void* stream,
                 int64_t* tag = nullptr, const int32_t* epoch = nullptr);
void df2_kv_ring_range(const float* kin, const float* vin, const float* gk, int32_t pos0, const float* table,
                       float* kring, float* vring, int slots, int rows, int heads, float eps, void* stream,
                       int64_t* tag = nullptr, int32_t epoch_val = 0);
void df2_kv_ring_range(const float* kin, const float* vin, const float* gk, int32_t pos0, const float* table,
                       uint16_t* kring, uint16_t* vring, int slots, int rows, int heads, float eps, void* stream,
                       int64_t* tag = nullptr, int32_t epoch_val = 0);

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk,
                   const int32_t* anchor_pos, int ring_slots, int window, float* part, float* out, void* stream,
                   const int64_t* tag = nullptr, const int32_t* epoch = nullptr, int q_heads = 32, int kv_heads = 8);
void df2_attention(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk,
                   const int32_t* anchor_pos, int ring_slots, int window, float* part, float* out, void* stream,
                   const int64_t* tag = nullptr, const int32_t* epoch = nullptr, int q_heads = 32, int kv_heads = 8);

void df2_embed_rms(const uint16_t* embd, int N, int64_t vocab, bool is_bf16, const int32_t* toks, int rows,
                   float* h, const float* gamma, float* xn, float eps, void* stream);

void df2_conv_rms(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma,
                  float* xn, int rows, int H, int group, float eps, void* stream);

void df2_rms(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* stream);

void df2_swiglu(const float* gate, const float* up, float* out, int rows, int I, void* stream);

void df2_f16_gemv(const float* x, int64_t x_stride, const uint16_t* w, float* y, int64_t y_stride, int n_in,
                  int n_out, int rows, void* stream);

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val,
              int32_t* tok, void* stream);

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb,
                const uint16_t* succ_cb, int rank, int rows, const int32_t* anchor_tok, int32_t* out_tok,
                float* out_prob, void* stream, const int32_t* gumbel_meta = nullptr);

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject,
                int64_t inj_stride, float* out, int64_t out_stride, int rows, int64_t n_embd, int hc, void* stream);

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream);

void df2_tap_rows_bf16(const uint16_t* src, float* out, int64_t out_stride, int64_t n_embd, int rows, void* stream);

}
