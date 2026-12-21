#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>

namespace strata::core { class PeerExperts; }
namespace strata::kernels::cpu { class ExpertPool; }
namespace strata::kernels { class Exl3ExpertStream; class Exl3Peer; }

namespace strata::prefill {

struct PrefillStats {
    int64_t tokens = 0;
    int64_t chunks = 0;
    double ms_total = 0;
    double ms_experts_host = 0;
    int64_t experts_streamed = 0;
    int64_t experts_dma = 0;
    int64_t experts_resident = 0;
    int64_t experts_cpu = 0;
    double cpu_share = 0;
    double ms_ple = 0;
};

}
namespace strata::core { class MtpDrafter; }
namespace strata::prefill {

class Prefill {
public:

    bool draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                  std::string& err, const char** why = nullptr);
    Prefill();
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    void reset();

    bool init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
              core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
              void* stream, std::string& err, void* borrow = nullptr, uint64_t borrow_bytes = 0,
              bool borrow_spill = false);

    bool relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err);

    bool sync_streams(std::string& err);
    int64_t chunk() const;

    static void set_pinned_share(double share);
    static double pinned_share();

    static int64_t stream_all_min_tokens();

    static void set_ring_override(int slots);

    static void set_ring_budget(int slots, int64_t small_max);

    static uint64_t bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                 bool src = true, int n_taps = 0);

    static uint64_t bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                       bool src = true, int n_taps = 0);
    static uint64_t bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                         bool src = true, int n_taps = 0);

    static int64_t ring_max_slots();

    static int64_t ring_default_slots();

    static int64_t ring_cap_for(int64_t old_chunk);

    static int64_t ring_slots_for(int64_t chunk);

    static bool ring_bytes_enabled();

    bool run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    void set_exl3_experts(kernels::Exl3ExpertStream* experts) { exl3_experts_ = experts; }

    bool set_exl3_peer(kernels::Exl3Peer* peer, const uint8_t* owned, int64_t n_layers, int64_t n_expert,
                       int64_t chunk, std::string& err, bool strict_owned = false);

    const PrefillStats& stats() const { return stats_; }

    bool set_peer(core::PeerExperts* peer, int64_t cap_rows, std::string& err);

    std::function<bool(int64_t layer, const float* R_rows, int64_t T, int64_t pos0, void* stream, std::string& err)> on_layer_r;

    std::function<bool(const float* R_rows, int64_t T, int64_t pos0, std::string& err)> on_chunk;

    std::function<bool(const float* taps, int64_t rows, int64_t pos0, std::string& err)> on_taps;

    std::function<bool(int64_t done, std::string& err)> on_stage_chunk;

    std::function<bool()> should_stop;

    void set_taps(const std::vector<int>& layers) {
        tap_layers_ = layers;
        tap_slot_.clear();
        int64_t top = -1;
        for (int l : layers) {
            if (l < 0) throw std::invalid_argument("prefill: set_taps: a layer id is negative");
            if (l > 1024) throw std::invalid_argument("prefill: set_taps: a layer id is beyond the sanity bound of 1024");
            top = std::max<int64_t>(top, l);
        }
        tap_slot_.assign((size_t) top + 1, -1);
        for (size_t i = 0; i < layers.size(); ++i) {
            if (tap_slot_[(size_t) layers[i]] >= 0)
                throw std::invalid_argument("prefill: set_taps: a layer id appears twice");
            tap_slot_[(size_t) layers[i]] = (int) i;
        }
    }
    const std::vector<int>& tap_layers() const { return tap_layers_; }

    const float* const* embd_rows = nullptr;

    void set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
        stage_lb_ = layer_begin; stage_le_ = layer_end; next_ = next;
    }

    bool reconfigure_stage(int64_t layer_begin, int64_t layer_end, Prefill* next, int64_t step_cap,
                           bool peer_pf_on, std::string& err);

    bool set_stage_helper(Prefill* helper, std::string& err);

    void set_cpu_pool(kernels::cpu::ExpertPool* pool);

    static void arm_cpu_share(bool applies, bool by_default = false);

private:
    static uint64_t bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool owned_pages, bool src, int n_taps = 0);
    kernels::cpu::ExpertPool* cpu_pool_ = nullptr;
    kernels::Exl3ExpertStream* exl3_experts_ = nullptr;
    std::vector<int> tap_layers_;
    std::vector<int> tap_slot_;

    bool run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    bool drain_pipeline(std::string& err);

    int64_t stage_lb_ = 0, stage_le_ = -1;
    Prefill* next_ = nullptr;
    Prefill* helper_ = nullptr;
    bool single_chunk_ = false;
    bool bind_stage_helper(int64_t T);
    const float* hand_in_ = nullptr;
    const uint16_t* hand_bf16_in_ = nullptr;
    void* hand_p2p_wait_ev_ = nullptr;

    std::string next_err_;
    std::future<bool> next_run_;
    int hand_buf_ = 0;

    bool carve(std::size_t T, void* alloc);
    void release();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PrefillStats stats_;
};

}
