#pragma once

#include <cstdint>

namespace strata::kernels {

void mimo_rope_f16(void* qk, const int64_t* positions, int rows, int n_heads, int head_dim_qk,
                   int n_rot, double theta, void* stream);

void mimo_attn_decode(const void* q, const void* k_cache, const void* v_cache, void* out,
                      const int64_t* positions, const int* seq_lens, int rows, int n_q_head,
                      int n_kv_head, int head_dim_qk, int head_dim_v, int capacity, int window,
                      const void* sinks, double sm_scale, void* stream, int cache_ring = 0);

void mimo_attn_prefill(const void* q, const void* k_cache, const void* v_cache, void* out,
                       int64_t pos0, int rows, int n_q_head, int n_kv_head, int head_dim_qk,
                       int head_dim_v, int capacity, int window, const void* sinks,
                       double sm_scale, void* stream, int cache_ring = 0);

bool mimo_attn_split_enabled();

struct MimoAttnSplitWs {
    void* mem = nullptr;
    uint64_t bytes = 0;
    uint32_t max_rows = 0;
    uint32_t max_splits = 0;
};

uint64_t mimo_attn_split_ws_bytes(uint32_t max_rows, uint32_t n_kv_head, uint32_t n_q_head,
                                  uint32_t head_dim_v, uint32_t max_splits);

bool mimo_attn_split_ws_check(const MimoAttnSplitWs* ws, uint32_t rows, uint32_t n_kv_head,
                              uint32_t n_q_head, uint32_t head_dim_v, int64_t keys_bound,
                              int splits_hint, int* n_splits_out);

void mimo_attn_decode_split(const void* q, const void* k_cache, const void* v_cache, void* out,
                            const int64_t* positions, const int* seq_lens, int rows, int n_q_head,
                            int n_kv_head, int head_dim_qk, int head_dim_v, int capacity, int window,
                            const void* sinks, double sm_scale, int keys_hint, int splits_hint,
                            const MimoAttnSplitWs* ws, void* stream, int cache_ring = 0);

void mimo_attn_prefill_split(const void* q, const void* k_cache, const void* v_cache, void* out,
                             int64_t pos0, int rows, int n_q_head, int n_kv_head, int head_dim_qk,
                             int head_dim_v, int capacity, int window, const void* sinks,
                             double sm_scale, int keys_hint, int splits_hint,
                             const MimoAttnSplitWs* ws, void* stream, int cache_ring = 0);

void mimo_attn_block(const void* q, const void* k_cache, const void* v_cache, void* out,
                     const int64_t* positions, const int* seq_lens, int rows, int n_q_head,
                     int n_kv_head, int head_dim_qk, int head_dim_v, int capacity, int window,
                     int window_right, const void* sinks, double sm_scale, void* stream);

}
