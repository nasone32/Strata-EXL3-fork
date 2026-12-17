#pragma once

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

void set_peer_portable(bool on);
bool peer_portable();

class PeerExperts {
public:
    PeerExperts() = default;
    ~PeerExperts();
    PeerExperts(const PeerExperts&) = delete;
    PeerExperts& operator=(const PeerExperts&) = delete;

    bool open(int device, const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
              ExpertSource& src, int64_t n_layers, int64_t n_expert, int reserve_mib, int64_t max_slots,
              std::string& err);
    void close();
    bool valid() const { return device_ >= 0; }
    int device() const { return device_; }

    bool has(int64_t layer, int64_t expert) const { return res_[(size_t) (layer * n_expert_ + expert)] >= 0; }

    const uint8_t* slot_ptr(int64_t layer, int64_t expert) {
        const int32_t sl = res_[(size_t) (layer * n_expert_ + expert)];
        return sl >= 0 ? cache_.device_slot(sl) : nullptr;
    }
    bool p2p() const { return p2p_; }

    bool launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                std::string& err, float* out = nullptr);
    bool finish(float* out, std::string& err);

    bool adapt(const float* usage, const int32_t* res0, int max_swaps, std::string& err);
    void apply_pending(bool wait);

    int64_t resident() const { return resident_; }
    bool launched_direct() const { return launched_direct_; }
    double gib() const { return cache_.gib(); }
    int64_t entries() const { return entries_; }
    int64_t experts() const { return experts_; }
    int64_t swaps() const { return swaps_; }
    double ms_wait = 0;

private:
    int device_ = -1;
    bool p2p_ = false;
    int64_t n_layers_ = 0, n_expert_ = 0;
    ExpertCache cache_;
    ExpertSource* src_ = nullptr;
    std::vector<int32_t> res_;
    std::vector<std::pair<int32_t, int32_t>> pending_;
    int64_t resident_ = 0, entries_ = 0, experts_ = 0, swaps_ = 0;
    dpct::queue_ptr stream_ = &dpct::get_in_order_queue(),
                    refill_ = &dpct::get_in_order_queue();
    dpct::event_ptr refill_ev_ = nullptr;
    float* h_x_ = nullptr;   float* d_x_ = nullptr;
    float* h_out_ = nullptr; float* d_out_ = nullptr;
    void* h_meta_ = nullptr; void* d_meta_ = nullptr;
    uint8_t* d_q8_ = nullptr;
    void* d_scratch_ = nullptr;
    std::vector<int32_t> row_of_;
    int64_t launched_rows_ = 0;
    bool launched_direct_ = false;
};

}
