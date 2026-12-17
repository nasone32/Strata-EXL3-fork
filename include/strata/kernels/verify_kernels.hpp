#pragma once

#include <cstdint>

namespace strata::kernels {

inline constexpr int kVerifyMaxT = 8;

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin = 0, bool commit = false,
                       const int32_t* defer_meta = nullptr, int64_t h_par_stride = 0);
void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream);
void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream, const int32_t* defer_meta = nullptr, int64_t h_par_stride = 0,
                       int64_t gb_par_stride = 0);
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream,
                  const int32_t* defer_meta = nullptr, int64_t gb_par_stride = 0);
void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin = 0, void* xq_out = nullptr,
                         const int32_t* defer_meta = nullptr, int64_t h_par_stride = 0, int64_t gb_par_stride = 0);
bool gdn_defer_supported();
bool gdn_commit_conv_only_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv,
                                 int64_t qkv_stride, int conv_channels, int n_layers, const int32_t* n_keep,
                                 void* stream);
void gdn_commit_state_only_layers_val(float* state, int64_t state_stride, const float* h, int64_t h_stride,
                                      const float* gate, const float* beta, int64_t gb_stride, int conv_channels,
                                      int h_k, int h_v, int n_layers, int n_keep_val, void* stream);
bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream);
void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream);
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream);
void gpu_stamp(unsigned long long* buf, int i, void* stream);
void gpu_noop(void* stream);
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream);

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err = nullptr);
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream);
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream);
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream);

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream);
void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream);

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream);
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream);

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream);
void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs = nullptr,
                float* out_p = nullptr);
void force_token(int32_t* tok, const int32_t* force, int j, void* stream);
void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream);
void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream);
void map_ids(int32_t* ids, const int32_t* table, int n, void* stream);
void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream);
uint64_t argmax_rows_scratch_bytes(int n_rows);
void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream);
uint64_t row_top_prob_scratch_bytes(int n_rows);
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream);
inline constexpr int kNonfiniteBlocks = 16;
void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream);
bool multi_block_head_ops();
bool argmax_rows_wanted();
void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream);
void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream);

void copy_i32_3_from_mapped(int32_t* d0, const int32_t* s0, int64_t n0, int32_t* d1, const int32_t* s1, int64_t n1,
                            int32_t* d2, const int32_t* s2, int64_t n2, void* stream);
void embed16_gather_broadcast_streams(const uint16_t* table, int64_t n_embd, int64_t n_vocab, bool is_bf16,
                                      const int32_t* tokens, int n_tok, int hc, float* emb_out, float* R_out,
                                      void* stream);
void bf16_gemv_pair_multi(const float* x, int64_t ldx, const uint16_t* w0, float* y0, int64_t ldy0, int n_out0,
                          const uint16_t* w1, float* y1, int64_t ldy1, int n_out1, int n_in, int n_tok, void* stream);

}
