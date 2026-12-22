#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/kernels/exl3.hpp"

namespace strata {
class Exl3ExpertBacking;
}

namespace strata::kernels {

class Exl3ExpertStore {
public:

    Exl3ExpertStore(const std::string& model_dir, int layer, int n_experts, void* stream,
                    const std::string& layer_prefix = "model.language_model.layers.");
    ~Exl3ExpertStore();
    Exl3ExpertStore(const Exl3ExpertStore&) = delete;
    Exl3ExpertStore& operator=(const Exl3ExpertStore&) = delete;

    int n_experts() const { return n_experts_; }

    size_t bytes() const { return bytes_; }

    void run(const uint16_t* x, const int* ids, const float* weights, int k, uint16_t* out, void* stream) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int n_experts_ = 0;
    size_t bytes_ = 0;
};

class Exl3ExpertStream {
public:

    Exl3ExpertStream(const std::string& model_dir, int n_embd, int n_layers, int slots_per_layer, void* stream,
                     size_t ram_cache_bytes = 0, size_t reserve_device_bytes = (size_t) 512 << 20,
                     int layer_lo = 0, int layer_hi = -1, int prefill_tokens = 0,
                     const std::string& layer_prefix = "model.language_model.layers.",
                     std::shared_ptr<const Exl3ExpertBacking> expert_backing = {},
                     size_t auto_loan_bytes = 0);
    ~Exl3ExpertStream();
    Exl3ExpertStream(const Exl3ExpertStream&) = delete;
    Exl3ExpertStream& operator=(const Exl3ExpertStream&) = delete;

    bool run(int layer, const float* x_f32, const int* ids, int k, float* out, void* stream,
              uint8_t* cpu_rows = nullptr);

    bool run_decode_device(int layer, const float* x_device, const int* ids, int k,
                            float* out_device, void* stream, uint8_t* cpu_rows = nullptr);

    void enable_decode_handoff(int k, int max_tokens = 1);

    void prepare_decode_handoff_t1();
    void decode_handoff(int layer, const float* x, const int32_t* ids, int k,
                        float* out, void* stream, const int32_t*& host_ids,
                        const float*& host_x, const uint8_t*& hits);

    void enqueue_decode_handoff(int layer, const float* x, const int32_t* ids, int k,
                                float* out, uint32_t ring, void* stream,
                                int tokens = 1, const float* weights = nullptr);

    void collect_decode_handoff(int layer, uint32_t ring, void* poll_stream,
                                const int32_t*& ids, const float*& x, const uint8_t*& hits,
                                int* tokens = nullptr, const float** weights = nullptr);
    void complete_decode_handoff(int layer, uint32_t ring, void* service_stream = nullptr);
    void abort_decode_handoff();

    void recover_host_service();

    bool run_multi(int layer, const float* x_f32, const int32_t* ids, int tokens, int k,
                    float* out, void* stream, uint8_t* cpu_rows = nullptr);

    bool run_multi_complement(int layer, const float* x_f32, const int32_t* ids, int tokens, int k,
                               float* out, void* stream, const uint8_t* cpu_skip = nullptr);

    bool run_device(int layer, const float* x_f32, const int32_t* ids, int tokens, int k,
                     float* out, void* stream, const uint8_t* skip = nullptr);

    bool run_multi_complement_device(int layer, const float* x_device, const int32_t* ids,
                                     int tokens, int k, float* out_device, void* stream,
                                     const uint8_t* cpu_skip = nullptr);

    bool run_multi_complement_p2p(int layer, const uint16_t* x16_uncached, const int32_t* ids,
                                  int tokens, int k, uint16_t* parts16_uncached,
                                  uint32_t* prim_done_uncached, uint32_t win_gen,
                                  uint32_t* empty_peer_done_uncached = nullptr);

    bool window_complement_device_ready(int tokens, int k) const;

    void enable_verify_graph(int max_tokens, int k);

    bool batch_cold_armed() const;

    void configure_batch_cold_scratch(bool interleaved_drafts, int routed_k);

    void refresh_verify_graph(void* stream = nullptr, int window_tokens = 0);

    void set_window_graph_hits(bool enabled);
    void verify_graph_hits(int layer, const float* x, const int32_t* ids, int tokens, int k,
                           float* out, uint32_t ring, void* stream);
    const uint32_t* verify_graph_skip() const;
    void verify_graph_publish(int layer, const float* x, const int32_t* ids, int tokens, int k,
                              float* mapped_x, int32_t* mapped_ids, uint32_t* seq, uint32_t ring, void* stream,
                              const float* weights = nullptr);
    void verify_graph_copy_misses(const float* mapped, float* out, int routes, void* stream);

    int window_hit_tokens() const;
    bool verify_graph_begin_host(int layer);
    void verify_graph_end_host(int layer);
    bool verify_graph_host_active() const;
    void verify_graph_check(int layer, const float* x, const int32_t* ids, int tokens, int k);

    bool enable_all_resident_graph(int max_tokens, int k);
    bool refresh_all_resident_graph(void* stream = nullptr);
    void launch_all_resident_graph(int layer, const float* xm, const int32_t* ids, int n_tok, int k,
                                   float* parts_out, void* stream);

    struct P2pCpu {
        int quota = 0;
        void* user = nullptr;
        void (*start)(void*, int, const float*, const int*, const int*, const int*, int, float*) = nullptr;
        void (*join)(void*) = nullptr;
    };
    bool enable_p2p_inline_hits(int max_tokens, int k, const uint8_t* d_peer_bitmap,
                                int peer_bitmap_stride, bool allow_inline_hits = true, const P2pCpu* cpu = nullptr);
    bool p2p_inline_hits_enabled() const;
    bool p2p_transport_enabled() const;
    void refresh_p2p_inline_hits();
    const Exl3P2pLayerSummary* p2p_layer_summary(int layer) const;
    void capture_p2p_publish_inline(
        int layer, const float* xm, float* parts_out, const int32_t* ids, int n_tok, int k,
        uint16_t* prim_x16_uncached, uint16_t* peer_x16_uncached, int32_t* peer_ids_uncached,
        uint32_t* peer_x_seq_uncached, const uint32_t* dev_gen,
        uint32_t* prim_done_uncached, uint32_t* peer_done_uncached,
        int32_t* m_ids, uint32_t* m_seq, uint32_t ring, bool peer_graph_on, void* stream);
    void capture_p2p_join_inline(
        int layer, const uint16_t* prim_parts16_uncached, const uint32_t* prim_done_uncached,
        const uint32_t* peer_done_uncached, const uint32_t* dev_gen, const uint32_t* m_flag,
        int routes_cap, float* parts_out, void* stream);
    bool run_p2p_misses_only(
        int layer, const int32_t* ids, int tokens, int k,
        uint16_t* parts16_uncached, uint32_t* prim_done_uncached, uint32_t win_gen);

    void set_owned_elsewhere(const uint8_t* table, int64_t n_layers, int64_t n_expert);

    void set_pending_elsewhere(const uint8_t* table);
    void residency(int layers, int experts, std::vector<int32_t>& out) const;
    using RouteObserver = void (*)(void*, int, const int32_t*, int);
    void set_route_observer(RouteObserver observer, void* user);

    bool holds(int64_t layer, int32_t expert) const;

    bool excluded_elsewhere(int64_t layer, int32_t expert) const;

    int64_t owned_exclusions() const;

    bool warmup_fill(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                     int64_t* n_filled, int64_t* n_bytes, std::string& err);

    void classify(int layer, const int32_t* ids, int tokens, int k, uint8_t* flags) const;
    bool cold_adapt_enabled() const;
    void observe_decode_window(int layer, const int32_t* ids, int tokens, int k, float* min_res_freq = nullptr);
    float expert_frequency(int layer, int expert) const;

    size_t bytes() const;
    struct CacheStats { uint64_t staged_experts = 0, staged_bytes = 0; double stage_host_ms = 0; };
    CacheStats cache_stats() const;
    std::vector<int32_t> cache_lru_order(int layer) const;
    int slots_per_layer() const;

    int ram_slots_per_layer() const;
    size_t ram_bytes() const;

    struct Loan {
        void* address = nullptr;
        size_t bytes = 0;
        int ranks = 0;
        uint64_t epoch = 0;
    };

    bool loan_available() const;
    bool auto_sized_for_loan() const;

    size_t loan_rank_bytes() const;

    int loan_max_ranks() const;

    bool loan_active() const;

    int loan_active_ranks() const;

    uint64_t loan_epoch() const;

    Loan lend_tail(int ranks);

    bool restore_tail();

    bool loan_dense_invariant() const;

    void loan_debug_saved(int layer, std::vector<int>& experts) const;

    void loan_debug_restored(int layer, std::vector<int>& experts) const;

    void overlap_debug(long long* splits, long long* fallbacks) const;

    void small_m_debug(long long* calls, long long* routes, long long* stays,
                       size_t* workspace_bytes, bool* enabled = nullptr) const;

    void resident_direct_dma_debug(long long* jobs, long long* bytes, long long* fallbacks,
                                   bool* enabled = nullptr, long long* swz2_pieces = nullptr) const;

private:
    bool run_single_impl(int layer, const float* x_f32, const int* ids, int k,
                         float* out, void* stream, uint8_t* cpu_rows, bool device_io);
    bool run_multi_impl(int layer, const float* x_f32, const int32_t* ids, int tokens, int k,
                         float* out, void* stream, bool device_io, uint8_t* cpu_rows,
                         bool skip_owned, const uint8_t* cpu_skip, bool window_device,
                         bool p2p_async = false, const uint16_t* p2p_x16_in = nullptr,
                         uint16_t* p2p_parts16_out = nullptr, uint32_t* p2p_prim_done = nullptr,
                         uint32_t p2p_gen = 0, uint32_t* p2p_empty_peer_done = nullptr);
    struct Impl;
    Impl* impl_ = nullptr;
};

}
