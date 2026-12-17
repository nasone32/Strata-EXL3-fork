#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "hy4_weights.hpp"
#include "hy4_exl3_hip.hpp"

namespace strata::hy4g {

using hy4::E;
using hy4::F;
using hy4::H;
using hy4::HC;
using hy4::Top;
using hy4::Vocab;

constexpr int MaxTokens = 8;
constexpr int kMaxPrefillChunk = 2048;
constexpr int kSwaRing = 2560;
constexpr int kScratchExperts = 16;
constexpr int kMaxSelected = 2048;

struct Lin {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0;
    int out = 0;
    int parts = 1, tiles_per_part = 0;
    int frac = 0;
};

struct Q8 {
    const uint8_t* base = nullptr;
    int rows = 0, cols = 0;
};

struct LayerIn {
    Lin q_a, q_b, kv_a, gate, out, iq, dense_gate, dense_up, dense_down, latent_down, latent_up;
    Q8 k_b, v_b;
    Q8 ekv;
    const uint16_t* router = nullptr;
    const uint16_t* ik = nullptr;
    const uint16_t* iw = nullptr;
    const float* an = nullptr;
    const float* q_n = nullptr;
    const float* kv_n = nullptr;
    const float* sinks = nullptr;
    const float* an_post = nullptr;
    const float* fn = nullptr;
    const float* fn_post = nullptr;
    const float* ikn = nullptr;
    const float* iv = nullptr;
    const float* ig = nullptr;
    const float* iape = nullptr;
    const float* ipn = nullptr;
    const float* bias = nullptr;
    const float* eln = nullptr;
    const float* epg = nullptr;
    const float* eg = nullptr;
    const float* ehs = nullptr;
    const float* ekvb = nullptr;
    const float* attn_fn = nullptr;
    const float* attn_base = nullptr;
    const float* attn_scale = nullptr;
    const float* ffn_fn = nullptr;
    const float* ffn_base = nullptr;
    const float* ffn_scale = nullptr;
    int heads = 0;
    bool sliding = false;
    int sparse_index = -1;
    int swa_index = -1;
    int engram = -1;
    float clamp = 0;
    bool moe = false;
};

struct HeadIn {
    Lin lm_head;
    const float* mix_fn = nullptr;
    const float* mix_base = nullptr;
    const float* mix_scale = nullptr;
    const float* norm = nullptr;
};

void quantize_q8_row(const float* src, int cols, uint8_t* codes, uint16_t* scales);

struct Input {
    float tok_rows[MaxTokens][H];
    float engram[4][MaxTokens][hy4::EN * hy4::EH];
    uint8_t active[4][MaxTokens];
    float rope[MaxTokens][2][hy4::R / 2][2];
    float rope_pooled[MaxTokens][hy4::R / 2][2];
    int swa_plan[MaxTokens][4];
    int sp_plan[MaxTokens][4];
};

struct Request {
    int n = 1;
    int pos0 = 0;
    bool head_last = false;
    bool head_all = false;
    bool full_logits = false;
    bool want_hidden = false;
    bool capture_taps = false;
    bool allow_doorbell = true;
};

struct Results {
    const int* row_argmax = nullptr;
    const int* last_argmax = nullptr;
    const uint8_t* finite = nullptr;
    const float* hidden = nullptr;
    const float* logits = nullptr;
    const int* n_sel = nullptr;
    const int* sel = nullptr;
    const uint16_t* kv_rows = nullptr;
};

struct MoEHost {
    void* ctx = nullptr;
    void (*dispatch)(void* ctx, int moe_layer, int n, const int32_t* ids, const float* xr) = nullptr;
    int (*collect)(void* ctx, int moe_layer, float* ext_rows, int32_t* ext_slots) = nullptr;
};

struct RecordLayout {
    size_t bytes = 0;
    size_t trellis[3]{}, suh[3]{}, svh[3]{};
    int bits = 3;
    int frac = 0;
    bool avx2_swz2 = false;
};

struct DflyLayerIn {
    Lin q_a, q_b, kv_a, gate, out, mlp_gate, mlp_up, mlp_down;
    Q8 k_b, v_b;
    const float* input_ln = nullptr;
    const float* post_ln = nullptr;
    const float* q_ln = nullptr;
    const float* kv_ln = nullptr;
    const float* post_proj_norm = nullptr;
    const float* sinks = nullptr;
    int target_sparse_index = -1;
};

struct DflyIn {
    std::array<DflyLayerIn, 5> layers{};
    Lin eh_proj, hc_gate, hc_up, hc_down;
    const float* final_norm = nullptr;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    const float* mtp_gate = nullptr;
    const float* hc_hidden_norm = nullptr;
    const float* hc_embed_norm = nullptr;
    int64_t mask_token = 120009;
    float eps = 1e-5f;
};

class Engine {
public:
    struct Params {
        int device = 0;
        size_t reserve_bytes = 0;
        float eps = 0, hc_eps = 0, hc_mag = 0, route_scale = 0;
        int max_groups = 0;
        int sparse_cap = 8192;
        bool kv_q8 = false;
    };

    explicit Engine(const Params& params);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    void set_layers(const std::vector<LayerIn>& layers, const HeadIn& head);
    const uint8_t* upload(const void* host, size_t bytes);
    static void plan_linear(Lin& lin);
    size_t reserve_bytes() const;
    static size_t q8_bytes(int rows, int cols);
    void set_record_layout(const RecordLayout& layout);

    uint8_t* alloc_dfly_block(size_t bytes, size_t min_free_after);
    const uint8_t* upload_dfly_slice(uint8_t*& cursor, size_t& left, const void* host, size_t bytes);
    void set_dfly(const DflyIn& dfly, const uint8_t* embed_bf16_host, size_t embed_bytes,
                  void (*embed_fallback)(void* ctx, int64_t token, float* out), void* embed_ctx,
                  size_t min_free_after);
    bool has_dfly() const;
    size_t dfly_device_bytes() const;
    const char* dfly_embed_mode() const;
    void commit_draft_source(int pos0, int source_row);
    void propose_dfly(int anchor_token, int pos0, int width, int64_t* out_drafts,
                      float* debug_step0_hidden = nullptr,
                      void (*on_launched)(void*) = nullptr, void* on_launched_ctx = nullptr);

    size_t free_bytes() const;
    size_t device_bytes() const;

    Input& input();
    void forward(const Request& request, const MoEHost& moe);
    const Results& results() const;

    int head_argmax(const float* hidden);

    void* stream();
    const float* latent_dev();
    float* parts_dev();
    bool enable_peer_p2p(int peer_device, size_t peer_reserve_bytes, bool force_on = false);
    void dispatch_peer_p2p(int il, hy4x::HipExl3Experts& peer_experts,
                           const hy4x::DeviceExpert* routes, const int* rows, const int* dst_slots,
                           int tokens, int count, float clamp);
    int stage_scratch(const void* const* records, int count);
    const hy4x::DeviceExpert* scratch_experts() const;
    int scratch_room() const;

    void sync();
    void download_parts(float* host, int count);
    void download_weights(float* host, int rows);

    struct StepProfile {
        double router_wait_ms = 0;
        double moe_host_ms = 0;
        double tail_sync_ms = 0;
        uint64_t steps = 0;
    };
    StepProfile step_profile() const;
    void reset_profile();

    struct PrefillBind {
        int device = 0;
        float eps = 0, hc_eps = 0, hc_mag = 0, route_scale = 0;
        int max_groups = 0;
        const LayerIn* layers = nullptr;
        int nlayers = 0;
        HeadIn head{};
        uint16_t* swa = nullptr;
        uint16_t* sparse = nullptr;
        bool kv_q8 = false;
        size_t sparse_cap = 0;
        float* pooled = nullptr;
        float* index_vg = nullptr;
        void* main_stream = nullptr;
        void* side_stream = nullptr;
    };
    PrefillBind bind_prefill(size_t ensure_sparse_rows);
    void reset_kv();
    void finish_prefill_tail(const float* last_x_streams_dev, int last_pos,
                             const int32_t* const* dfly_sel_dev, bool want_full_logits,
                             int* out_argmax, float* out_logits, float* out_host_hidden = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

bool self_test(int device);

}
