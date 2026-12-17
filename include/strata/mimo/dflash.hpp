#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::mimo {

struct DflashConfig {
    int n_layers = 5;
    int hidden = 4096;
    int inter = 16384;
    int n_q_head = 64;
    int n_kv_head = 8;
    int head_dim_qk = 128;
    int head_dim_v = 128;
    int n_rot = 64;
    double rope_theta = 1e4;
    double rms_eps = 1e-6;
    int block = 8;
    int window = 1024;
    int window_right = 1023;
    bool causal = false;
    int mask_token = 151675;
    double value_scale = 0.612;
    bool has_sinks = true;
    int target_hidden = 4096;
    std::vector<int> taps = {0, 11, 23, 35, 47};
    int page = 256;
    int ring = 0;

    int ring_size() const { return ring > 0 ? ring : ((window - 1 + 2 * page) + page - 1) / page * page; }
    int q_dim() const { return n_q_head * head_dim_qk; }
    int kv_dim() const { return n_kv_head * head_dim_qk; }
    int fc_in() const { return (int) taps.size() * target_hidden; }
};

DflashConfig from_dir(const std::string& dir, std::string* error);

struct DflashLayer {
    uint16_t* ln1 = nullptr;
    uint16_t* ln2 = nullptr;
    uint16_t* q_w = nullptr;
    uint16_t* k_w = nullptr;
    uint16_t* v_w = nullptr;
    uint16_t* o_w = nullptr;
    uint16_t* q_norm = nullptr;
    uint16_t* k_norm = nullptr;
    float* sink = nullptr;
    uint16_t* gate_w = nullptr;
    uint16_t* up_w = nullptr;
    uint16_t* down_w = nullptr;
};

struct Dflash {
    DflashConfig cfg;
    bool loaded = false;
    bool quantized = false;
    bool q8_linears = false;
    uint16_t* fc_w = nullptr;
    uint16_t* hidden_norm = nullptr;
    uint16_t* mask_embed = nullptr;
    uint16_t* final_norm = nullptr;
    DflashLayer* layers = nullptr;
};

bool dflash_load(Dflash* d, const std::string& dir, std::string* error);
void dflash_unload(Dflash* d);

using DflashEmbedFn = void (*)(int32_t token_id, uint16_t* out_row, void* user);

using DflashArgmaxFn = void (*)(const uint16_t* state_rows, int n, int32_t* out_ids, void* user);

struct DflashDrafter {
    DflashConfig cfg;
    Dflash weights_view;
    DflashEmbedFn embed_fn = nullptr;
    DflashArgmaxFn argmax_fn = nullptr;
    void* hooks_user = nullptr;

    uint16_t* ring_k = nullptr;
    uint16_t* ring_v = nullptr;
    int64_t window_beg = 0;
    int64_t committed = 0;

    uint16_t* sc_blk = nullptr;
    float* sc_x = nullptr;
    uint16_t* sc_nx = nullptr;
    float* sc_g1 = nullptr;
    uint16_t* sc_q = nullptr;
    uint16_t* sc_k = nullptr;
    uint16_t* sc_v = nullptr;
    float* sc_attn = nullptr;
    uint16_t* sc_o_in = nullptr;
    float* sc_gate = nullptr;
    float* sc_up = nullptr;
    uint16_t* sc_act = nullptr;
    int64_t* sc_pos = nullptr;
    int64_t* sc_rpos = nullptr;
    int* sc_len = nullptr;
    uint16_t* sc_state = nullptr;
    float* sc_cf = nullptr;
    uint16_t* sc_ctx = nullptr;
    uint16_t* sc_ckv = nullptr;
    const uint16_t** sc_taps = nullptr;
    uint16_t* sc_shift = nullptr;
    int max_commit_rows = 0;

    bool ready = false;
    void* q8_scratch = nullptr;
    float* sc_linear_input = nullptr;
    void* q8_stream = nullptr;
    void* q8_ready = nullptr;
    void* q8_done = nullptr;

    bool init(const Dflash& w, DflashEmbedFn embed, DflashArgmaxFn argmax, void* hooks_user,
              int max_commit_rows = 4096);
    void free();

    void reset();

    bool commit_from_taps(const uint16_t* const* taps, int64_t position, int rows);

    bool draft(int32_t carry_token_id, int64_t P, int32_t* out_ids, int block_rows = 0);

    int64_t committed_pos() const { return committed; }
    uint16_t* ring_k_layer(int l) { return ring_k + (size_t) l * cfg.ring_size() * cfg.kv_dim(); }
    uint16_t* ring_v_layer(int l) { return ring_v + (size_t) l * cfg.ring_size() * cfg.n_kv_head * cfg.head_dim_v; }
    void ring_shift_(int shift, int64_t cache_pos, std::string* err);
    const uint16_t* last_state() const { return sc_state; }
    const uint16_t* ring_k_layer(int l) const { return ring_k + (size_t) l * cfg.ring_size() * cfg.kv_dim(); }
    const uint16_t* ring_v_layer(int l) const { return ring_v + (size_t) l * cfg.ring_size() * cfg.n_kv_head * cfg.head_dim_v; }

};

}
