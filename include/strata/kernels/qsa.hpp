#pragma once

#include "strata/core/geometry.hpp"

#include <cstdint>

namespace strata::kernels {

struct QsaShapes {
    int64_t n_head = 0;
    int64_t n_head_kv = 0;
    int64_t head_dim = 0;
    int64_t n_rot = 0;
    int64_t idx_n_head = 0;
    int64_t idx_dim = 0;
    int64_t idx_block = 0;
    int64_t idx_top_k = 0;
    int64_t page_size = 0;
};

inline QsaShapes qsa_real_shapes() {
    QsaShapes s;
    s.n_head = strata::core::kCompiledGeometry.n_head;
    s.n_head_kv = strata::core::kCompiledGeometry.n_head_kv;
    s.head_dim = strata::core::kCompiledGeometry.head_dim;
    s.n_rot = strata::core::kCompiledGeometry.n_rot;
    s.idx_n_head = strata::core::kCompiledGeometry.idx_q_heads;
    s.idx_dim = strata::core::kCompiledGeometry.idx_key_dim;
    s.idx_block = strata::core::kCompiledGeometry.idx_block;
    s.idx_top_k = strata::core::kCompiledGeometry.idx_top_k;
    s.page_size = 4;
    return s;
}

inline float qsa_rms_eps() { return 1e-6f; }
inline double qsa_freq_base() { return 1e7; }

inline int64_t qsa_selection_width(int64_t n_kv, const QsaShapes& s) {
    const int64_t w = s.idx_top_k + s.idx_block - 1;
    return n_kv < w ? n_kv : w;
}

enum QsaStep : int {
    kStepPos = 0,
    kStepNKv = 1,
    kStepNBid = 2,
    kStepWidth = 3,
    kStepCount = 4,
};

inline uint64_t qsa_step_bytes() { return sizeof(int32_t) * (uint64_t) kStepCount; }

void qsa_step_fill(int32_t* host_step, int64_t pos, const QsaShapes& s);


void kv_append(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, int64_t pos,
               const float* kcur, const float* vcur, const QsaShapes& s, void* stream);

void kv_gather(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table, const int32_t* ids,
               int64_t n_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

struct QsaIndexerBuffers {
    float* tail = nullptr;
    float* dead = nullptr;
    float* pooled = nullptr;
    int32_t* block_pos = nullptr;
};

void indexer_key_append(const float* raw, const int32_t* pos_dev, int32_t pos_base, const float* w_k_norm,
                        float eps, const QsaIndexerBuffers& b, const QsaShapes& s, const float* cos_tab,
                        const float* sin_tab, void* stream);

void qsa_index(const float* pooled, int64_t n_bid, const float* q_idx, const float* bias, const QsaShapes& s,
               int64_t n_kv, float* cell_scores, void* stream);

inline constexpr int64_t kTopkMaxCells = 32768;

void topk_512(const float* cell_scores, int64_t n_kv, const QsaShapes& s, int64_t cap, int32_t* ids,
              void* stream);

void qsa_attend(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch, int64_t n_ids,
                const QsaShapes& s, float* attn, float* weights, void* stream);

void qsa_gate_apply(const float* attn, const float* q_full, const QsaShapes& s, uint16_t* out, void* stream);

void qsa_gate_apply_f32(const float* attn, const float* q_full, const QsaShapes& s, float* out, void* stream);

void qsa_index_step(const float* pooled, const float* q_idx, const float* bias, const QsaShapes& s,
                    const int32_t* step, int64_t max_blocks, float* cell_scores, void* stream);

void topk_512_step(const float* cell_scores, const QsaShapes& s, int64_t cap, const int32_t* step,
                   int32_t* ids, void* stream);

void kv_gather_step(const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                    const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                    uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

void qsa_attend_step(const float* q, const uint16_t* k_scratch, const uint16_t* v_scratch,
                     const int32_t* step, int64_t max_ids, const QsaShapes& s, float* attn, float* weights,
                     void* stream);

struct KvHostPools;

void kv_append_step(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table, const int32_t* step,
                    const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                    const KvHostPools* host = nullptr);

}
