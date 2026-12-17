#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

class ExpertSource;

struct ForesightSwap {
    struct Slot {
        int32_t expert = -1;
        bool ready = false;
        bool loading = false;
        std::atomic<bool> issued{false};
        uint64_t last_ref = 0;
        unsigned long long dptr = 0;
        const uint8_t* src = nullptr;
        uint64_t bytes = 0;
        void* ev = nullptr;
    };

    int slots = 0, budget = 32, admit = 1, depth = 4;
    int64_t n_layers = 0, n_expert = 0;
    std::unique_ptr<Slot[]> slot;
    std::vector<int16_t> where;
    std::vector<uint8_t> miss_cnt;
    std::vector<uint64_t> miss_at;
    std::vector<int> layer_card, layer_dev;
    std::vector<void*> card_stream;
    std::vector<void*> card_mem;
    std::vector<int> card_dev;
    std::vector<uint64_t> card_round;
    std::vector<int> card_used;
    std::atomic<uint64_t> completed{0};
    std::atomic<bool> failed{false};
    uint64_t hits = 0, copies = 0, busy = 0, over_budget = 0, pending = 0, predicted = 0;
    bool verify = false;
    uint64_t verify_ok = 0, verify_bad = 0;
    uint64_t dropped = 0;
    static constexpr int16_t kHeld = -2;
    static constexpr int32_t kDropped = -2;

    bool init(int slots_per_layer, int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
              const std::vector<int>& devices, std::string& err);
    ~ForesightSwap();

    bool take(int64_t layer, int32_t expert, unsigned long long& ptr);
    void note_miss(ExpertSource* src, int64_t layer, int32_t expert);
    void predict(ExpertSource* src, int64_t layer, int32_t expert);
    void hold(int64_t layer, int32_t expert);
    void unhold(int64_t layer, int32_t expert);
    std::string report() const;

private:
    void request_locked(ExpertSource* src, int64_t layer, int32_t expert, bool predicted);
    std::mutex smu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<int64_t> queue_;
    bool stop_ = false;
    std::thread filler_;
    void fill_loop();
};

ForesightSwap* foresight_swap_from_env(int64_t layers, int64_t experts, const std::vector<int>& card_of_layer,
                                       const std::vector<int>& devices);

}
