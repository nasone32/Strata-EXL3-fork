#pragma once

#include "strata/core/layout.hpp"
#include "strata/core/weights.hpp"

#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

#include <cstdio>
#include <functional>

#include "strata/core/vmm.hpp"
#include <cstdlib>
#include <cstdint>
#include <string>

namespace strata::core {

void layer_set_native_bf16(bool enabled);
void layer_set_native_flash_attn_short(bool enabled);

struct GdnBuffers {
    uint8_t* x_q8k = nullptr;
    uint8_t* x_q8_0 = nullptr;
    uint16_t* x_bf16 = nullptr;

    float* qkv = nullptr;
    float* conv_out = nullptr;
    float* h = nullptr;

    float* alpha = nullptr;
    float* beta = nullptr;
    float* gate = nullptr;
    float* o = nullptr;
    float* z = nullptr;
    float* y = nullptr;
    uint8_t* y_q8k = nullptr;
    uint8_t* y_q8_0 = nullptr;

    float* state = nullptr;
    float* conv_state = nullptr;
};

uint64_t gdn_buffers_bytes(const ModelGeometry& g);
uint64_t gdn_buffers_init(const ModelGeometry& g, void* base, GdnBuffers& b);
void gdn_buffers_zero_state(const GdnBuffers& b, const ModelGeometry& g, void* stream);

bool gdn_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const GdnBuffers& b,
               const float* mixed, float* out, void* stream, std::string& err);

struct Doorbell;

struct MoEBuffers {
    uint16_t* x_bf16 = nullptr;
    uint16_t* x_f16 = nullptr;
    float* logits = nullptr;
    int* ids = nullptr;
    float* weights = nullptr;
    float* shared = nullptr;
    float* sh_scratch = nullptr;
    uint8_t* x_q8_0 = nullptr;
    uint8_t* x_q8k = nullptr;
};

uint64_t moe_buffers_bytes(const ModelGeometry& g, int64_t k);
uint64_t moe_buffers_init(const ModelGeometry& g, int64_t k, void* base, MoEBuffers& b);

bool moe_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
               const float* x, const float* parts, float* out, void* stream, std::string& err,
               const Doorbell* db = nullptr);

bool moe_route(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
               const float* x, void* stream, std::string& err, const Doorbell* db = nullptr);
bool moe_route_window(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
                      const float* x, float* logits, int32_t* ids, float* weights, int n, void* stream, std::string& err);

bool moe_finish(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
                const float* x, const float* parts, float* out, void* stream, std::string& err);

bool moe_shared(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const MoEBuffers& b,
                const float* x, void* stream, std::string& err);
bool moe_combine_parts(const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* parts,
                       float* out, void* stream, std::string& err);

void layer_set_shared_early(bool enabled);
bool layer_shared_early();

struct QsaState {
    uint16_t* k_pool = nullptr;
    uint16_t* v_pool = nullptr;
    bool kv_int8 = false;
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    bool kv_q4 = false;
    uint8_t* k_q4 = nullptr;
    uint8_t* v_q4 = nullptr;
    bool kv_hybrid = false;
    bool kv_rot = false;
    int32_t* page_table = nullptr;
    int64_t n_pages = 0;
    int64_t max_cells = 0;

    int kv_mode = 0;
    int64_t n_slots = 0;
    int32_t kv_elastic = -1;
    strata::kernels::KvHostPools host;
    strata::kernels::KvStreamMap map;
    int64_t idx_pooled_rows = 0;

    float* idx_tail = nullptr;
    float* idx_dead = nullptr;
    float* idx_pooled = nullptr;
    int32_t* idx_block_pos = nullptr;

    float* cos_tab = nullptr;
    bool owns_rope = false;
    float* sin_tab = nullptr;

    int32_t* step = nullptr;
    int32_t* attention_status = nullptr;
    int32_t* pos_dev = nullptr;

    int32_t* host_step = nullptr;
    int32_t* host_pos = nullptr;
};

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope = true, int64_t ring_cells = 0);
void qsa_set_kv_resident(int64_t cells);
void qsa_set_kv_elastic(bool enabled, int64_t init_cells);
bool qsa_kv_elastic();
int64_t qsa_kv_elastic_cells();
int64_t qsa_kv_elastic_need(int64_t cells);
bool qsa_kv_elastic_grow(int64_t cells, const std::function<VmmChunk()>& take);
int64_t qsa_kv_elastic_shrink(int64_t cells, const std::function<void(VmmChunk)>& give);
uint64_t qsa_kv_elastic_mapped_bytes();
uint64_t qsa_kv_elastic_full_bytes();
int64_t qsa_kv_resident();
int64_t qsa_kv_resident_min(int64_t idx_top_k = 2048);
uint64_t qsa_kv_host_bytes();
uint64_t qsa_kv_host_bytes_est(const ModelGeometry& g, int64_t max_cells, int64_t layer_lo = 0, int64_t layer_hi = -1);
void qsa_set_kv_int8(bool enabled);
void qsa_set_kv_int8_rotate(bool enabled);
bool qsa_kv_int8();
void qsa_set_kv_q4(bool enabled);
bool qsa_kv_q4();
void qsa_set_kv_hybrid(bool enabled);
bool qsa_kv_hybrid();
inline int qsa_kv_format(const QsaState& st) {
    if (st.kv_hybrid) return strata::kernels::kKvHybrid;
    return st.kv_q4 ? strata::kernels::kKvQ4 : st.kv_int8 ? strata::kernels::kKvInt8 : strata::kernels::kKvF16;
}
uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        const QsaState* share_rope = nullptr, int64_t ring_cells = 0);
strata::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st);
void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream);
void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream);

bool stage_timing_enable();
void stage_timing_name(int slot, const char* name);
void stage_timing_report(int64_t n_layers);
void stage_mark_begin(int64_t layer, int slot, void* stream);
void stage_mark_end(int64_t layer, int slot, void* stream);

struct QsaBuffers {
    uint8_t* x_q8_0 = nullptr;
    uint8_t* x_q8k = nullptr;
    uint16_t* x_bf16 = nullptr;
    float* q_full = nullptr;
    float* qcur = nullptr;
    float* kcur = nullptr;
    float* vcur = nullptr;
    float* idx_raw = nullptr;
    float* q_idx = nullptr;
    float* cell_scores = nullptr;
    int32_t* ids = nullptr;
    uint16_t* k_scratch = nullptr;
    uint16_t* v_scratch = nullptr;
    float* attn = nullptr;
    uint16_t* attn16 = nullptr;
    float* attn32 = nullptr;
    uint8_t* attn_q8k = nullptr;
    float* attn_scratch = nullptr;
};

uint64_t qsa_buffers_bytes(const ModelGeometry& g, int64_t max_cells);
uint64_t qsa_buffers_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers& b);

bool qsa_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base,
               const QsaState& st, const QsaBuffers& b, const float* x, float* out, void* stream,
               std::string& err, float* dump = nullptr);

struct Doorbell {
    int64_t n_embd = 0;
    int64_t k = 0;
    float* h_x_f = nullptr;
    int32_t* h_ids = nullptr;
    float* h_weights = nullptr;
    uint32_t* h_seq = nullptr;
    uint32_t* h_flag = nullptr;
    float* d_x_f = nullptr;
    int32_t* d_ids = nullptr;
    float* d_weights = nullptr;
    uint32_t* d_seq = nullptr;
    uint32_t* d_flag = nullptr;
};

uint64_t doorbell_init(const ModelGeometry& g, int64_t k, Doorbell& db);
void doorbell_free(Doorbell& db);
void doorbell_reset(const Doorbell& db);

struct BlockBuffers {
    float* R = nullptr;
    float* mixed = nullptr;
    float* block_out = nullptr;
    float* inject = nullptr;
    float* inject2 = nullptr;
    float* gr_rs = nullptr;
    uint8_t* head_q8k = nullptr;
    strata::kernels::GrWorkspace gr;

    float* dump = nullptr;
};

uint64_t block_buffers_bytes(const ModelGeometry& g);

void layer_set_fused_gr(bool enabled);
bool layer_fused_gr();

void layer_set_fast_attn(bool enabled);
void layer_set_publish_kernel(bool enabled);
void layer_set_fused_gdn(bool enabled);
void layer_set_fast_select(bool enabled);
bool layer_verify_compatible(std::string& why);
uint64_t block_buffers_init(const ModelGeometry& g, void* base, BlockBuffers& b);

bool embed_row(const WeightTable& tables, const ModelGeometry& g, int64_t token, float* out_dev, void* stream,
               std::string& err);

bool lm_head(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb, float* logits,
             void* stream, std::string& err);

bool lm_head_mix(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
                 void* stream, std::string& err);

struct PleRun {
    strata::kernels::PleTable* table = nullptr;
    strata::kernels::PleWeights w;
    const int32_t* token = nullptr;
    const int32_t* prev = nullptr;
    float* hist = nullptr;
    float* emb_dev = nullptr;
    float* emb_host = nullptr;
    float* scratch = nullptr;
    strata::kernels::PleConsts consts;
    bool ready() const {
        return table != nullptr && table->is_open() && hist != nullptr && emb_dev != nullptr &&
               emb_host != nullptr && scratch != nullptr && token != nullptr && prev != nullptr &&
               ((w.key_codes != nullptr && w.key_scales != nullptr) || w.key_bf16 != nullptr ||
                w.key_native_data != nullptr) &&
               w.value_bf16 != nullptr &&
               w.norm_key != nullptr && w.norm_query != nullptr && w.norm_conv != nullptr &&
               w.conv1d_f16 != nullptr;
    }
};

bool ple_stage_token(const PleRun& p, void* stream, std::string& err);

bool ple_issue_token(const PleRun& p, std::string& err);
bool ple_finish_token(const PleRun& p, void* stream, std::string& err);

uint64_t ple_run_scratch_bytes();

bool block_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base,
                 const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb, const MoEBuffers& mb,
                 int64_t k, const BlockBuffers& bb, const float* parts, void* stream, std::string& err,
                 const Doorbell* db = nullptr, const PleRun* ple = nullptr);

bool block_layer_pre(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos,
                     int32_t pos_base, const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb,
                     const MoEBuffers& mb, int64_t k, const BlockBuffers& bb, void* stream, std::string& err,
                     const Doorbell* db = nullptr, const PleRun* ple = nullptr, int half = 0,
                     int stage_prefix = 0);

bool block_layer_post(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k,
                      const MoEBuffers& mb, const BlockBuffers& bb, const float* parts, void* stream,
                      std::string& err);

}
