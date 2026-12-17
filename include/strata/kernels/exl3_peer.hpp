#pragma once

#include "strata/kernels/exl3.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata { class Exl3ExpertBacking; }
namespace strata::kernels {

class Exl3PeerOutput {
public:
    Exl3PeerOutput();
    ~Exl3PeerOutput();
    bool open(int primary, int peer, int embd, int capacity, std::string& err,
              bool p2p = false, bool kernel_transfer = false);
    bool enqueue(const uint16_t* rows, const int* destinations, int count, void* stream, std::string& err);
    void empty();
    void copy(float* parts, int routes, const uint32_t* skip, uint32_t ring, void* stream);
    void release();
    void test_desynchronize();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Exl3Peer {
public:
    struct Entry {
        int64_t layer = -1;
        int32_t expert = -1;
        Exl3Mat g, u, d;
    };

    Exl3Peer();
    ~Exl3Peer();
    Exl3Peer(const Exl3Peer&) = delete;
    Exl3Peer& operator=(const Exl3Peer&) = delete;

    bool open(int device, int n_embd, const std::vector<Entry>& subset,
              int max_tokens, int max_k, std::string& err, size_t min_free_bytes = 0,
              bool* vram_short = nullptr);
    void close();

    bool valid() const;
    int device() const;
    bool has(int64_t layer, int32_t expert) const;
    int64_t resident() const;
    size_t bytes() const;
    int64_t hidden_width() const;

    Exl3TrellisLayout slot_layout(int64_t layer, int32_t expert) const;
    int64_t grouped_launches() const;
    int64_t grouped_routes() const;
    int64_t grouped_groups() const;

    bool native_width4() const;
    int64_t native_width4_calls() const;
    int64_t native_width4_rows() const;

    bool launch(int64_t layer, const float* x, const int32_t* ids, int tokens, int k,
                const int32_t* kind, std::string& err, Exl3PeerOutput* device_output = nullptr);
    bool finish(float* out, std::string& err);
    bool finish_deferred(std::string& err);

    enum class P2pMode { Off = 0, Auto = 1, On = 2 };
    bool open_p2p(int primary_device, int n_layers, int win_routes_cap, P2pMode mode, std::string& err);
    void release_p2p_waits();
    bool p2p_ready() const;
    bool p2p_graph_ready() const;
    size_t p2p_parts16_stride() const;
    uint16_t* p2p_prim_x16_base() const;
    uint16_t* p2p_peer_x16_base() const;
    int32_t* p2p_peer_ids_base() const;
    uint32_t* p2p_peer_x_seq() const;
    uint16_t* p2p_primary_parts16_base() const;
    uint32_t* p2p_dev_win_gen() const;
    uint32_t* p2p_mapped_win_gen() const;
    uint32_t* p2p_host_win_gen() const;
    uint32_t* p2p_prim_done() const;
    uint32_t* p2p_peer_done() const;
    const uint8_t* p2p_primary_peer_bitmap() const;
    int p2p_table_stride() const;
    bool launch_p2p(int64_t layer, const int32_t* ids, int tokens, int k,
                    const int32_t* kind, uint32_t win_gen, std::string& err);
    bool launch_p2p_window_graph(int tokens, int k, std::string& err);

    bool enable_prefill(int64_t max_tokens, int k, int64_t n_expert, int64_t max_rows, std::string& err,
                        bool defer_device = false, bool* vram_short = nullptr);
    bool prefill_enabled() const;
    int64_t prefill_rows_cap() const;
    bool launch_prefill(int64_t layer, const uint16_t* x16, int64_t tokens,
                        const int32_t* ids, const uint8_t* peer_mask, const float* weights,
                        std::string& err, void* x16_ready_event = nullptr);
    bool finish_prefill(std::string& err);
    const float* prefill_sums_host() const;
    bool prefill_sums_f16() const;
    const uint16_t* prefill_sums16_host() const;
    double prefill_link_bw_gbs() const;
    int64_t prefill_last_rows() const;
    int64_t prefill_layers() const;
    int64_t prefill_rows_total() const;

    bool lend_experts(int count, std::string& err);
    bool lend_tail_preview(int count, std::vector<std::pair<int32_t, int32_t>>& out) const;
    bool restore_lent(const std::vector<Entry>& sources, std::string& err);
    int64_t lent_experts() const;
    size_t lent_expert_bytes() const;
    std::vector<std::pair<int32_t, int32_t>> lent_list() const;
    bool prefill_device_ready() const;
    bool prefill_release_device(std::string& err);
    bool prefill_ensure_device(std::string& err);

    struct Replacement { int32_t out = -1; Entry in; };
    bool enable_adaptation(int max_swaps, size_t byte_cap, std::string& err);
    bool can_replace(const Replacement& replacement) const;
    bool copy_to_host(const Entry& destination, std::string& err);
    size_t replacement_bytes(const Replacement& replacement) const;
    bool replace(const std::vector<Replacement>& replacements, std::string& err);
    bool apply_refill(bool wait, std::vector<Replacement>& landed, std::string& err);
    bool refilling() const;
    double refill_ms() const;
    void residency(int layers, int experts, std::vector<int32_t>& out) const;

    bool pending() const;
    bool failed() const;
    bool busy() const;

    int64_t launches() const;
    int64_t rows() const;
    int64_t enqueues() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
