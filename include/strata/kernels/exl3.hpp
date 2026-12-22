#pragma once

#include <cstdint>
#include <cstddef>
#include <stdexcept>

#include "strata/core/exl3_layout.hpp"

namespace strata::kernels {

struct Exl3WorkspaceOom : std::runtime_error {
    Exl3WorkspaceOom() : std::runtime_error("exl3 MoE workspace allocation failed: out of memory") {}
};

struct Exl3PeerOutputRecord {
    uint32_t ready = 0, expected = 0, aborted = 0;
    int32_t rank[512];
};
void exl3_peer_output_signal(uint32_t* ready, uint32_t sequence, void* stream);
void exl3_peer_output_transfer(const uint16_t* source,uint16_t* target,int64_t elements,
                               uint32_t* ready,uint32_t sequence,int* arrivals,void* stream);
void exl3_peer_output_copy(const Exl3PeerOutputRecord* record, const uint16_t* rows,
                          float* parts, int routes, int embd, const uint32_t* skip,
                          uint32_t ring, void* stream, bool fused = false);

static constexpr int kExl3P2pMaxRoutes = 256;
struct Exl3Mat;
class Exl3MoeWorkspace;

struct alignas(64) Exl3P2pLayerSummary {
    uint32_t n_gpu0_hits = 0;
    uint32_t n_peer_hits = 0;
    uint32_t n_ram_misses = 0;
    uint32_t n_routes = 0;
    uint32_t non_gpu0_mask[8] = {};
    uint32_t miss_mask[8] = {};
};

int exl3_native_rate_bit(int bits, int frac, bool band8 = false);

void exl3_p2p_latch_window_gen(const uint32_t* mapped_gen, uint32_t* dev_gen, void* stream);
void exl3_p2p_publish_x16(const float* xm, const int32_t* ids, int n_elems, int n_routes,
                          uint16_t* prim_x16_uncached, uint16_t* peer_x16_uncached,
                          uint32_t* peer_x_seq_uncached, const uint32_t* dev_gen,
                          int32_t* mapped_ids, uint32_t* mapped_seq, uint32_t ring, void* stream);
void exl3_p2p_wait_stage_x16(const uint16_t* peer_x16_uncached, uint16_t* peer_x16_cached, int n_elems,
                             const uint32_t* peer_x_seq_uncached, uint32_t win_gen,
                             const uint32_t* mapped_abort, void* stream);
void exl3_p2p_push_f16_signal(const uint16_t* src_rows16, const int32_t* d_row_of, int count, int embd,
                              uint16_t* prim_parts16_uncached, uint32_t* peer_blk_cnt,
                              uint32_t* primary_peer_done_uncached, uint32_t win_gen, void* stream);
void exl3_p2p_verify_join_scatter(const uint16_t* prim_parts16_uncached, const uint32_t* prim_done_uncached,
                                  const uint32_t* peer_done_uncached, const uint32_t* dev_gen,
                                  const uint32_t* mapped_flag, int routes_cap, int embd,
                                  float* parts_out, void* stream);
void exl3_p2p_verify_join_scatter_masked(const uint16_t* prim_parts16_uncached, const uint32_t* prim_done_uncached,
                                         const uint32_t* peer_done_uncached, const uint32_t* dev_gen,
                                         const uint32_t* mapped_flag, const uint32_t* d_non_gpu0_mask,
                                         int routes_cap, int embd, float* parts_out, void* stream);

void exl3_p2p_publish_inline_hits(
    const Exl3Mat* d_gpu0_layer_table, const uint8_t* d_peer_layer_bitmap,
    int rate_gu, int rate_d, bool band8, int table_stride, int peer_bitmap_stride,
    const float* xm, const int32_t* ids, int n_tok, int k, int n_embd, int n_ff,
    uint16_t* d_x16_local, uint16_t* peer_x16_uncached, int32_t* peer_ids_uncached,
    uint32_t* peer_x_seq_uncached, const uint32_t* dev_gen,
    uint32_t* prim_done_uncached, uint32_t* peer_done_uncached,
    uint32_t* d_non_gpu0_mask, int32_t* mapped_ids, Exl3P2pLayerSummary* mapped_summary,
    uint32_t* mapped_seq, uint32_t ring, bool peer_graph_on,
    Exl3Mat* d_gate, Exl3Mat* d_up, Exl3Mat* d_down,
    int* d_gfirst, int* d_grows, int* d_in_rows, int* d_dest,
    float* parts_out, void* stream, Exl3MoeWorkspace* inline_workspace,
    uint16_t* cpu_x16 = nullptr);

void exl3_p2p_launch_miss_grouped(
    const Exl3Mat* d_gate, const Exl3Mat* d_up, const Exl3Mat* d_down,
    const int* d_gfirst, const int* d_grows, const int* d_in_rows, const int* d_dest_routes,
    int groups, int miss_routes, int max_rows, int rate_gu, int rate_d, bool band8,
    const uint16_t* d_x16_cached, int n_embd, int n_ff,
    uint16_t* prim_parts16_uncached, uint32_t* d_prim_blk_cnt,
    uint32_t* prim_done_uncached, uint32_t win_gen,
    void* stream, Exl3MoeWorkspace& workspace);

void exl3_p2p_peer_latch_window_gen(const uint32_t* mapped_gen, uint32_t* dev_gen,
                                    uint32_t* dev_aborted, void* stream);
void exl3_p2p_peer_graph_layer(
    const Exl3Mat* d_peer_layer_table, int rate_gu, int rate_d, bool band8,
    int table_stride, int max_width,
    const uint16_t* peer_x16_uncached, const int32_t* peer_ids_uncached,
    const uint32_t* peer_x_seq_uncached, const uint32_t* d_peer_win_gen,
    uint32_t* d_peer_aborted, const uint32_t* mapped_abort,
    uint16_t* d_peer_x16_cached,
    Exl3Mat* d_gate, Exl3Mat* d_up, Exl3Mat* d_down,
    int* d_gfirst, int* d_grows, int* d_in_rows, int* d_dest, int* d_peer_ng,
    int n_tok, int k, int n_embd, int n_ff,
    uint16_t* prim_parts16_uncached, uint32_t* peer_blk_cnt,
    uint32_t* primary_peer_done_uncached, void* stream, Exl3MoeWorkspace& workspace);

void exl3_p2p_probe_ping(uint16_t* peer_buf_uncached, int act_vec4, uint32_t* peer_seq_uncached,
                         const uint16_t* prim_ret_uncached, int ret_vec4, const uint32_t* prim_seq_uncached,
                         uint32_t* prim_ok_uncached, uint32_t r_begin, uint32_t r_end, void* stream);
void exl3_p2p_probe_pong(const uint16_t* peer_buf_uncached, int act_vec4, const uint32_t* peer_seq_uncached,
                         uint16_t* prim_ret_uncached, int ret_vec4, uint32_t* prim_seq_uncached,
                         uint32_t r_begin, uint32_t r_end, void* stream);

const uint16_t* exl3_moe_rows_masked(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                          int routes, int n_in, int n_ff, int n_out, const uint16_t* x,
                          const int* input_rows, void* stream,
                          Exl3MoeWorkspace& workspace, int native_rates = 0);

void exl3_reconstruct_weight(const uint16_t* trellis, int ki, int nj, int bits, int cb,
                             const uint16_t* suh, const uint16_t* svh, uint16_t* out, void* stream,
                             int frac = 0);

void exl3_transpose_f16(const uint16_t* in, uint16_t* out, int rows, int cols, void* stream);

void exl3_gemv(const uint16_t* x, const uint16_t* suh, const uint16_t* svh, const uint16_t* trellis,
               int ki, int nj, int bits, int cb, uint16_t* y, void* stream, int frac = 0);

void exl3_gemv_f32(const float* x, const uint16_t* suh, const uint16_t* svh, const uint16_t* trellis,
                   int ki, int nj, int bits, int cb, float* y, void* stream, int frac = 0);

void exl3_dense_gemv_multi(int slot, const float* x, long x_stride, const uint16_t* trellis,
                           const uint16_t* suh, const uint16_t* svh, int ki, int nj, int bits, int cb,
                           int rows, float* y, long y_stride, void* stream, int frac = 0, int n_out = 0);

void exl3_dense_gemv_pair_multi(int slot, const float* x, long x_stride,
                                const uint16_t* tr_a, const uint16_t* suh_a, const uint16_t* svh_a,
                                const uint16_t* tr_b, const uint16_t* suh_b, const uint16_t* svh_b,
                                int ki, int nj, int bits, int cb, int rows,
                                float* ya, long ya_stride, float* yb, long yb_stride,
                                void* stream, bool fuse_swiglu = false, int frac = 0);

void exl3_dense_mr_reserve_shape(int slot, int ki, int nj);
void exl3_dense_mr_reserve_pair_shape(int slot, int ki, int nj, int max_rows = 8);
bool exl3_dense_mr_available();
bool exl3_dense_rdna_enabled();

bool exl3_dense_mr_rdna_enabled();

void exl3_silu_mul_f32(const float* g, const float* u, float* h, long n, void* stream);
void exl3_sigmoid_scale_rows(float* out, const float* g, int n, int rows, void* stream);

struct Exl3Mat {
    const uint16_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int ki = 0, nj = 0, bits = 0, cb = 2;
    int frac = 0;
    Exl3TrellisLayout layout = Exl3TrellisLayout::Native;

    int words() const { return 16 * bits + 8 * frac; }
};

static_assert(sizeof(void*) != 8 || sizeof(Exl3Mat) == 48, "Exl3Mat must keep its 48-byte ABI");

bool exl3_dense_project_many(int slot, const float* x, int width, int rows,
                             const Exl3Mat* const* mats, float* const* outputs,
                             const int* widths, int count, void* stream);

struct Exl3Group { Exl3Mat gate, up, down; int first = 0, rows = 0; };

class Exl3MoeWorkspace {
public:
    Exl3MoeWorkspace();
    ~Exl3MoeWorkspace();
    Exl3MoeWorkspace(const Exl3MoeWorkspace&) = delete;
    Exl3MoeWorkspace& operator=(const Exl3MoeWorkspace&) = delete;
    void reserve(int routes, int n_in, int n_ff, int n_out, bool indexed = false);

    void reserve_runtime_scratch(int routes, int n_in, int n_ff, int n_out);

    void reserve_group_scratch(int routes, int n_in, int n_ff, int n_out, bool wmma_scratch);

    bool group_tile_fits(int routes, int n_in, int n_ff, int n_out, bool wmma_scratch) const;
    void reserve_expert_batch(int groups, int routes, int n_in, int n_ff, int n_out);

    void reserve_recon_batch(int experts_cap, int rows_cap, int n_in, int n_ff, int n_out);

    void reserve_small_m(int routes, int groups, int n_in, int n_ff, int n_out);
    size_t allocated_bytes() const;

    void set_trellis_layout(Exl3TrellisLayout layout);
    Exl3TrellisLayout trellis_layout() const;
    struct Impl;
    Impl& implementation();
private:
    Impl* impl_ = nullptr;
};

void exl3_moe_ffn(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down, const float* weights,
                  int n_experts, const uint16_t* x, uint16_t* out, void* stream, Exl3MoeWorkspace* workspace = nullptr);

void exl3_moe_rows_part(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down, int k, const uint16_t* x,
                        uint16_t* out, void* stream, Exl3MoeWorkspace* workspace = nullptr);

void exl3_moe_rows_indexed(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down, int routes,
                           const uint16_t* x, const int* input_rows, uint16_t* out, void* stream,
                           Exl3MoeWorkspace& workspace);

void exl3_moe_rows_grouped(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                           const int* group_first, const int* group_rows, int groups,
                           int routes, const uint16_t* x, const int* input_rows, uint16_t* out,
                            void* stream, Exl3MoeWorkspace& workspace, bool fused = false);

struct Exl3MoeDevicePlan {
    const Exl3Mat *gate = nullptr, *up = nullptr, *down = nullptr;
    const int *first = nullptr, *rows = nullptr;
};

struct Exl3Band8Matrices { const Exl3Mat *gate, *up, *down; };

bool exl3_experimental_band8_rows(Exl3Band8Matrices packed,
    const int* group_first, const int* group_rows, int groups, int routes,
    const uint16_t* x, const int* input_rows, uint16_t* out, void* stream,
    Exl3MoeWorkspace& workspace, bool fused = false, int forced_parts = 0);

bool exl3_experimental_band8_reconstruct(const Exl3Mat& packed, uint16_t* out, void* stream);

bool exl3_experimental_band8_indexed_dot(const Exl3Mat* packed, const Exl3Mat* device_packed,
    int routes, const float* xh, size_t xh_elements, float* partials, size_t partial_elements,
    int parts, void* stream);

bool exl3_experimental_band8_group_wmma(const Exl3Mat& gate, const Exl3Mat& up, const Exl3Mat& down,
    int rows, const uint16_t* x, const int* input_rows, float* out, void* stream,
    Exl3MoeWorkspace& workspace);
bool exl3_experimental_band8_recon_batch(const Exl3Group* groups, int count, const uint16_t* x,
    const int* input_rows, const int* destinations, float* out, void* stream,
    Exl3MoeWorkspace& workspace);

void exl3_moe_rows_indexed_device_plan(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                            int routes, const uint16_t* x, const int* input_rows, uint16_t* out,
                            const Exl3MoeDevicePlan& plan, void* stream, Exl3MoeWorkspace& workspace);

const uint16_t* exl3_moe_rows_grouped_device_plan(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                            const int* group_first, const int* group_rows, int groups,
                            int routes, const uint16_t* x, const int* input_rows,
                            const Exl3MoeDevicePlan& plan, void* stream,
                            Exl3MoeWorkspace& workspace, bool fused = false, uint16_t* direct_out = nullptr);

bool exl3_fused_multirow_supported();

void exl3_moe_group_gemm(const Exl3Mat& gate, const Exl3Mat& up, const Exl3Mat& down, int rows,
                         const uint16_t* x, const int* input_rows, float* out, void* stream,
                         Exl3MoeWorkspace& workspace);

bool exl3_moe_group_wmma(const Exl3Mat& gate, const Exl3Mat& up, const Exl3Mat& down, int rows,
                         const uint16_t* x, const int* input_rows, float* out, void* stream,
                         Exl3MoeWorkspace& workspace);

bool exl3_moe_group_wmma_accumulate(const Exl3Mat& gate, const Exl3Mat& up, const Exl3Mat& down,
                                   int rows, const uint16_t* x, const int* input_rows, float* sum,
                                   const float* weights, const int32_t* pair, int top_k,
                                   void* stream, Exl3MoeWorkspace& workspace);

bool exl3_wmma_stg_pad_enabled();
void exl3_wmma_stg_pad_set(bool on);

void exl3_pf_small_wmma_silu_set(bool on);

bool exl3_native_grouped_plan(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                              int groups, int max_rows, bool armed, bool fused,
                              int rates[3], int parts[3]);

bool exl3_gemm_fp16_out_enabled();
void exl3_gemm_fp16_out_set(bool on);

struct Exl3Fp16OutCounters {
    long long group_gemm_calls = 0, group_gemm_rows = 0;
    long long recon_calls = 0, recon_experts = 0, recon_rows = 0;
    long long fp16_epilogue_calls = 0;
};
Exl3Fp16OutCounters exl3_gemm_fp16_out_counters();
void exl3_gemm_fp16_out_counters_set_enabled(bool on);

void exl3_pf_scatter_add(float* sum, const float* rows, const float* weights, const int32_t* pair,
                         int64_t n, int k, int64_t n_embd, void* stream);

bool exl3_moe_expert_batch(const Exl3Group* groups, int count, const uint16_t* x,
                           const int* input_rows, const int* destinations, float* out, void* stream,
                           Exl3MoeWorkspace& workspace, bool small_peer = false,
                           const Exl3Group* device_groups = nullptr);

bool exl3_moe_recon_batch(const Exl3Group* groups, int count, const uint16_t* x,
                          const int* input_rows, const int* destinations, float* out, void* stream,
                          Exl3MoeWorkspace& workspace);

void exl3_moe_rows_slot_table(const Exl3Mat* d_gate_table, const Exl3Mat* d_up_table, const Exl3Mat* d_down_table,
                              int table_slots, const int* d_slot_of_route, int routes, int n_in, int n_ff, int n_out,
                              const uint16_t* x, const int* input_rows, uint16_t* out, void* stream,
                              Exl3MoeWorkspace& workspace);

void exl3_rows_scatter(const uint16_t* a, const int* a_row, int na, const uint16_t* b, const int* b_row, int nb,
                       int n, uint16_t* out, void* stream);

void exl3_moe_rows(const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down, const int* ids,
                   int k, const uint16_t* x, uint16_t* out, void* stream, Exl3MoeWorkspace* workspace = nullptr);

void exl3_embed_gather(const uint16_t* row, int64_t n, bool bf16, float* out, void* stream);

void exl3_embed_gather_rows(const uint16_t* table, int64_t n_embd, int64_t n_vocab, bool bf16,
                            const int32_t* tokens, int rows, float* out, void* stream);

void exl3_shared_reserve(int n_ff);
void exl3_shared_expert(const float* x, const Exl3Mat* gate, const Exl3Mat* up, const Exl3Mat* down,
                        const uint16_t* w_ginp, float* out, int n_embd, int n_ff, void* stream);

void exl3_gemv_reserve(int max_k, int max_n);

bool exl3_ar_device_supported();
void exl3_ar_reserve_workspace(Exl3MoeWorkspace& workspace, int max_routes, int n_in, int max_ff, int n_out);

void exl3_ar_launch_grouped(const Exl3Mat* d_layer_table, int layer_bits, int layer_frac, bool band8,
                            int n_experts, const float* xm, const int32_t* ids, int n_tok, int k,
                            int n_embd, int n_ff, uint16_t* d_x16,
                            Exl3Mat* d_gate, Exl3Mat* d_up, Exl3Mat* d_down,
                            int* d_gfirst, int* d_grows, int* d_in_rows, int* d_dest,
                            float* parts_out, void* stream, Exl3MoeWorkspace& workspace);
void exl3_ar_launch_grouped_rates(const Exl3Mat* d_layer_table, int rate_gu, int rate_d, bool band8,
                                  int n_experts, const float* xm, const int32_t* ids, int n_tok, int k,
                                  int n_embd, int n_ff, uint16_t* d_x16,
                                  Exl3Mat* d_gate, Exl3Mat* d_up, Exl3Mat* d_down,
                                  int* d_gfirst, int* d_grows, int* d_in_rows, int* d_dest,
                                  float* parts_out, void* stream, Exl3MoeWorkspace& workspace);

}
