// src/program/hy4_gpu.hpp - the GPU-resident forward of the Hy4 Flash runner (hy4.cpp).
//
// With the EXL3 checkpoint on a HIP device, every dense trellis projection, the hyper-connections,
// the norms, the Engram gate, the sparse indexer, the MLA / sliding-window attention and the
// vocabulary head run on one device, and the activations stay in VRAM across all 42 layers: no
// dense host round trip per product (hy4.cpp's older path), one stream sync at the end of a step.
//
// What the host still does per step, and only that:
//   * before the step: the token embeddings and the Engram lookups (they depend on the token ids
//     alone) and the RoPE tables, into one pinned buffer that goes up in one copy;
//   * per MoE layer, after the router: the routed experts' placement.  The router's picks come
//     down (with the latent rows), the host decides which expert runs where - the main GPU's cache,
//     GPU0 scratch slots streaming cold experts, the peer GPU or the CPU tier - and is called again
//     to hand back the rows the main GPU did not produce;
//   * after the step: the argmax (4 bytes a row), or the full logits when a dump or the logits
//     journal wants them, and the final-normed hidden the DFly2 drafter reads.
//
// The kernels keep hy4.cpp's arithmetic: RMSNorms, the hyper-connection mixers, sigmoid gates, the
// clamped/unclamped SwiGLU, the exact top-16 router (ties to the lower expert), the sparse
// indexer's pooling, RoPE tables computed on the host exactly as the CPU path does, and the
// attention sink in the online softmax.  Weights differ from the CPU path where that buys speed:
//   * the trellis linears decode through RDNA3 fdot2 (4-window funnel runs, v_sad, v_dot2_f32_f16)
//     over FP16 activation slices - the Stage 1 expert kernel's arithmetic, for any K3/K5 shape;
//   * kv_b's two halves and the Engram projections are planar Q8_0 (int8 codes, one fp16 scale per
//     32 weights) and run through v_dot4 (sdot4) over Q8_0 activation blocks quantized on device;
//   * routers, the indexer key/head projections are FP16/BF16; the KV rows are FP16.
// Everything here is the object's own: device blocks, scratch, pinned staging, streams.  Nothing is
// shared with exl3.cu's process-global workspaces, so the dense projections of the older path
// (hy4x::HipExl3, which still uploads the trellis linears this engine reads) stay usable.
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

constexpr int MaxTokens = 8;           // the runner's tile width (hy4::MaxBatch)
constexpr int kMaxPrefillChunk = 2048; // batched prefill chunk size (Stage 5)
constexpr int kSwaRing = 2560;         // sliding KV ring rows: 512 + 2048, so a 2048-token prefill chunk never overwrites live history
constexpr int kScratchExperts = 16;    // cold experts streamed to GPU0 scratch per MoE layer at most
constexpr int kMaxSelected = 2048;     // the indexer's selection plus the partial group

// One trellis linear as the GEMV reads it: the uploaded pointers (a hy4x::HipExl3 upload) and how
// the kernel partitions K.  `parts` and `tiles_per_part` depend on the shape alone, never on the
// token count, so a row's product is the same bits in a 1-row and in an 8-row call.
struct Lin {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0;      // 16x16 tiles along input / output, bits a weight
    int out = 0;                       // logical outputs (<= nj * 16: kv_a is stored with 640 for 576)
    int parts = 1, tiles_per_part = 0;
    int frac = 0;
};

// A planar Q8_0 matrix: `rows` rows of `cols` int8 codes, then the fp16 scales [rows][cols/32]
// (rows * cols bytes along).  One row: quantize_q8_row().
struct Q8 {
    const uint8_t* base = nullptr;
    int rows = 0, cols = 0;
};

// What one decoder layer needs on the device.  The pointers come from the engine's uploads (the
// caller keeps the tensors' host side); a missing pointer means the layer has no such weight.
struct LayerIn {
    Lin q_a, q_b, kv_a, gate, out, iq, dense_gate, dense_up, dense_down, latent_down, latent_up;
    Q8 k_b, v_b;                       // `heads` matrices back to back: k_b [Kr x NoR], v_b [V x Kr]
    Q8 ekv;                            // engram_kv: [EN*EH x (HC+1)*H]
    const uint16_t* router = nullptr;  // [E][H] fp16 bits (MoE layers)
    const uint16_t* ik = nullptr;      // [I][H] bf16 bits (sparse layers)
    const uint16_t* iw = nullptr;      // [IH][H] bf16 bits (sparse layers)
    const float* an = nullptr;         // [H]
    const float* q_n = nullptr;        // [Qr]
    const float* kv_n = nullptr;       // [Kr]
    const float* sinks = nullptr;      // [heads]
    const float* an_post = nullptr;    // [H]
    const float* fn = nullptr;         // [H]
    const float* fn_post = nullptr;    // [H]
    const float* ikn = nullptr;        // [I]
    const float* iv = nullptr;         // [I][I]
    const float* ig = nullptr;         // [I][I]
    const float* iape = nullptr;       // [Group][I]
    const float* ipn = nullptr;        // [I]
    const float* bias = nullptr;       // [E] e_score_correction_bias
    const float* eln = nullptr;        // [EN][EH]
    const float* epg = nullptr;        // [H]
    const float* eg = nullptr;         // [HC][H]
    const float* ehs = nullptr;        // [HC][H]
    const float* ekvb = nullptr;       // [(HC+1)*H]
    const float* attn_fn = nullptr;    // [2*HC][HC*H]
    const float* attn_base = nullptr;  // [2*HC]
    const float* attn_scale = nullptr; // [2]
    const float* ffn_fn = nullptr;
    const float* ffn_base = nullptr;
    const float* ffn_scale = nullptr;
    int heads = 0;
    bool sliding = false;
    int sparse_index = -1;             // 0..11: its row among the sparse layers (the KV block)
    int swa_index = -1;                // 0..29: its ring among the sliding layers
    int engram = -1;                   // 0..3
    float clamp = 0;
    bool moe = false;
};

struct HeadIn {
    Lin lm_head;
    const float* mix_fn = nullptr;     // [HC][HC*H]
    const float* mix_base = nullptr;   // [HC]
    const float* mix_scale = nullptr;  // [1]
    const float* norm = nullptr;       // [H]
};

// The Q8_0 row quantizer the CPU tier's kernels and this engine share: per 32 weights, the scale
// amax/127 rounded once to fp16 and the codes x/scale rounded half away from zero (hy4.cpp's
// Quant<block_q8_0, 32>): cols codes to `codes`, cols/32 fp16 scales to `scales`.
void quantize_q8_row(const float* src, int cols, uint8_t* codes, uint16_t* scales);

// The pre-gathered input of one step, in one pinned buffer the engine copies up in one piece.
struct Input {
    float tok_rows[MaxTokens][H];              // the token embeddings, widened
    float engram[4][MaxTokens][hy4::EN * hy4::EH];       // the normed Engram lookups per module and row
    uint8_t active[4][MaxTokens];              // whether row t's token has an n-gram in module e
    float rope[MaxTokens][2][hy4::R / 2][2];   // cos, sin at each row's position: [sparse theta][swa theta]
    float rope_pooled[MaxTokens][hy4::R / 2][2];   // at the group base of a row that completes a group
    // The attention plans, which forward() writes: per row, the keys it attends (count, the split
    // geometry, and whether the sparse layer reads a gathered selection).  A function of the
    // position alone, so the same token is the same bits in a 1-row and in an 8-row call.
    // per row [keys, keys a split, splits, gathered?]: the sliding layers and the sparse ones
    int swa_plan[MaxTokens][4];
    int sp_plan[MaxTokens][4];
};

struct Request {
    int n = 1;                        // rows, 1..MaxTokens
    int pos0 = 0;                     // the position of row 0
    bool head_last = false;           // lm_head on the last row, its argmax
    bool head_all = false;            // lm_head on every row, each argmax (a verify window)
    bool full_logits = false;         // the logits come back (every row with head_all, else the last)
    bool want_hidden = false;         // the final-normed hidden of every row comes back
    bool capture_taps = false;        // the sparse layers' selections and KV rows come back
    bool allow_doorbell = true;       // false when moe.collect synchronizes the main stream (--verify-experts)
};

struct Results {
    const int* row_argmax = nullptr;  // [n]
    const int* last_argmax = nullptr; // [1]
    const uint8_t* finite = nullptr;  // [n] with head_all, [1] with head_last
    const float* hidden = nullptr;    // [n][H]
    const float* logits = nullptr;    // [n or 1][Vocab]
    // With capture_taps: for each sparse layer (decoder order, 12 of them) and row: how many KV
    // rows the attention read (the first n_sel entries of sel; every position when n_sel ==
    // pos + 1), and the layer's KV rows [pos0, pos0 + n) as fp16 bits [12][n][576].
    const int* n_sel = nullptr;       // [12][n]
    const int* sel = nullptr;         // [12][n][kMaxSelected]
    const uint16_t* kv_rows = nullptr;
};

// The host side of the routed experts of one MoE layer (hy4.cpp owns the placement).
struct MoEHost {
    void* ctx = nullptr;
    // The router's picks `ids` [n][Top] (rank order) and the latent rows `xr` [n][F] are on the
    // host.  The hook does the route accounting and dispatches: it may enqueue chains on the
    // engine's main stream (stream(), latent_dev(), parts_dev(), stage_scratch()), start the peer
    // GPU and the CPU tier in the background.  It must not wait for anything it need not.
    void (*dispatch)(void* ctx, int moe_layer, int n, const int32_t* ids, const float* xr) = nullptr;
    // Called when the engine needs the rows its own stream will not produce: the hook finishes
    // the peer and the CPU tier, writes the compact unweighted rows [count][F] into ext_rows and
    // their slots (t * Top + i in parts_dev()) into ext_slots, and returns count (<= n * Top).
    int (*collect)(void* ctx, int moe_layer, float* ext_rows, int32_t* ext_slots) = nullptr;
};

// A geometry and record layout of one routed expert, for the GPU0 scratch slots.
struct RecordLayout {
    size_t bytes = 0;
    size_t trellis[3]{}, suh[3]{}, svh[3]{};
    int bits = 3;
    int frac = 0;
    bool avx2_swz2 = false;
};

// GPU-resident DFly2 drafter layer and model descriptors (5 layers, 44 trellis linears + 5 planar Q8_0 kv_b).
struct DflyLayerIn {
    Lin q_a, q_b, kv_a, gate, out, mlp_gate, mlp_up, mlp_down;
    Q8 k_b, v_b;                       // 32 heads back to back: k_b [Kr x NoR], v_b [V x Kr]
    const float* input_ln = nullptr;   // [H]
    const float* post_ln = nullptr;    // [H]
    const float* q_ln = nullptr;       // [Qr]
    const float* kv_ln = nullptr;      // [Kr]
    const float* post_proj_norm = nullptr; // [H]
    const float* sinks = nullptr;      // [32]
    int target_sparse_index = -1;      // 0..11: Engine's sparse layer index for kTargetLayers[i]
};

struct DflyIn {
    std::array<DflyLayerIn, 5> layers{};
    Lin eh_proj, hc_gate, hc_up, hc_down;
    const float* final_norm = nullptr;     // [H]
    const float* enorm = nullptr;          // [H]
    const float* hnorm = nullptr;          // [H]
    const float* mtp_gate = nullptr;       // [H]
    const float* hc_hidden_norm = nullptr; // [H]
    const float* hc_embed_norm = nullptr;  // [H]
    int64_t mask_token = 120009;
    float eps = 1e-5f;
};

class Engine {
public:
    struct Params {
        int device = 0;
        size_t reserve_bytes = 0;      // what every allocation here leaves free on the device
        float eps = 0, hc_eps = 0, hc_mag = 0, route_scale = 0;
        int max_groups = 0;            // the indexer's: pos / Group above this selects groups
        int sparse_cap = 8192;         // first capacity of each sparse layer's KV block (rows)
        bool kv_q8 = false;            // rotated Q8_0 latent; FP16 RoPE tail
    };

    explicit Engine(const Params& params);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // The layers, after their uploads: which are sparse, sliding, Engram, MoE, and their heads.
    void set_layers(const std::vector<LayerIn>& layers, const HeadIn& head);
    // One device block holding a copy of `bytes` from the host (the object's for its life).
    const uint8_t* upload(const void* host, size_t bytes);
    // Fix the K partitioning of a linear for its shape (call before set_layers).
    static void plan_linear(Lin& lin);
    // The free VRAM the engine was told to keep: set_layers() and set_record_layout() check it
    // once their allocations are done.
    size_t reserve_bytes() const;
    // Bytes one Q8_0 matrix of this shape takes, planar.
    static size_t q8_bytes(int rows, int cols);
    // The scratch slots take records of this layout.
    void set_record_layout(const RecordLayout& layout);

    // GPU-resident DFly2 drafter setup and zero-copy execution.
    uint8_t* alloc_dfly_block(size_t bytes, size_t min_free_after);
    const uint8_t* upload_dfly_slice(uint8_t*& cursor, size_t& left, const void* host, size_t bytes);
    void set_dfly(const DflyIn& dfly, const uint8_t* embed_bf16_host, size_t embed_bytes,
                  void (*embed_fallback)(void* ctx, int64_t token, float* out), void* embed_ctx,
                  size_t min_free_after);
    bool has_dfly() const;
    size_t dfly_device_bytes() const;
    const char* dfly_embed_mode() const;
    // Latch row `source_row` of the most recent forward() at `pos0` as the next draft round's
    // target hidden + 5-layer sparse selections directly in VRAM (zero D2H copies).
    void commit_draft_source(int pos0, int source_row);
    // Propose `width - 1` greedy draft tokens on GPU0 from `anchor_token` at `pos0` (width = 2..8).
    // When `debug_step0_hidden` is non-null, copies step 0's corrected hidden [H] to host for checks.
    // Optional `on_launched(on_launched_ctx)` runs on the host immediately after all DFly2 kernels
    // are enqueued on GPU0, overlapping host bookkeeping/DMA submission with GPU drafting.
    void propose_dfly(int anchor_token, int pos0, int width, int64_t* out_drafts,
                      float* debug_step0_hidden = nullptr,
                      void (*on_launched)(void*) = nullptr, void* on_launched_ctx = nullptr);

    size_t free_bytes() const;
    size_t device_bytes() const;      // what this engine allocated (weights and scratch)

    // The pinned input of the next step: the caller fills n rows and calls forward().
    Input& input();
    // One step: n rows at pos0.  Returns when every kernel and copy of the step has landed.
    void forward(const Request& request, const MoEHost& moe);
    const Results& results() const;

    // The vocabulary head on one final-normed hidden (the drafter's greedy callback): argmax.
    int head_argmax(const float* hidden);

    // For the MoE hook, inside dispatch():
    void* stream();                          // the main stream, hipStream_t
    const float* latent_dev();               // [n][F] of the current layer
    float* parts_dev();                      // [n * Top][F]
    bool enable_peer_p2p(int peer_device, size_t peer_reserve_bytes, bool force_on = false);
    void dispatch_peer_p2p(int il, hy4x::HipExl3Experts& peer_experts,
                           const hy4x::DeviceExpert* routes, const int* rows, const int* dst_slots,
                           int tokens, int count, float clamp);
    // Copy `count` (<= kScratchExperts) expert records into the scratch ring (host staging, then
    // one async copy on the main stream, after what the hook enqueued before).  Returns the first
    // scratch slot; scratch_experts()[first + i] names record i.
    int stage_scratch(const void* const* records, int count);
    const hy4x::DeviceExpert* scratch_experts() const;
    int scratch_room() const;

    // Diagnostics: wait for the main stream and read the current layer's parts_dev() and the
    // router weights w[t][i] (Top a row) back.
    void sync();
    void download_parts(float* host, int count);
    void download_weights(float* host, int rows);

    struct StepProfile {
        double router_wait_ms = 0;   // host spin-wait for GPU0 dense/attn/router before MoE dispatch
        double moe_host_ms = 0;      // host MoE dispatch + collect (peer/CPU overlap wait)
        double tail_sync_ms = 0;     // final layer combine/up + head + step stream sync
        uint64_t steps = 0;
    };
    StepProfile step_profile() const;
    void reset_profile();

    // Internal view for Stage 5 batched prefill (hy4_prefill.hpp / hy4_prefill.hip).
    struct PrefillBind {
        int device = 0;
        float eps = 0, hc_eps = 0, hc_mag = 0, route_scale = 0;
        int max_groups = 0;
        const LayerIn* layers = nullptr;
        int nlayers = 0;
        HeadIn head{};
        uint16_t* swa = nullptr;         // [n_swa][kSwaRing][kv_words]
        uint16_t* sparse = nullptr;      // [12][sparse_cap][kv_words]
        bool kv_q8 = false;
        size_t sparse_cap = 0;
        float* pooled = nullptr;         // [12][sparse_cap / Group][I]
        float* index_vg = nullptr;       // [12][16][2 * I]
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

// --self-test-hip: the dense fdot2 kernel (K5 and K3, 1/2/4/8 rows) and the planar Q8_0 sdot4
// kernel against scalar references, the MLA attention against a scalar online softmax, and the
// sparse top-k selection against hy4.cpp's rule.  Prints each measurement; false when one fails.
bool self_test(int device);

} // namespace strata::hy4g
