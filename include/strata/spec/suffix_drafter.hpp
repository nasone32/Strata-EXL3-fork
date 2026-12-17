#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 4;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    void reset();
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    int propose(int max_k, int32_t* out);

    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    struct Slot {
        uint64_t key = 0;
        uint32_t pos[WAYS] = {};
        uint8_t n = 0;
    };
    struct SamState {
        int len = 0;
        int link = -1;
        uint32_t end_pos = 0;
        std::vector<std::pair<int32_t, int>> next;
        int find_next(int32_t tok) const {
            for (const auto& kv : next) if (kv.first == tok) return kv.second;
            return -1;
        }
        void set_next(int32_t tok, int st) {
            for (auto& kv : next) if (kv.first == tok) { kv.second = st; return; }
            next.emplace_back(tok, st);
        }
    };
    Slot* find_slot(uint64_t key, bool insert);
    uint64_t key_at(size_t end) const;
    void sam_extend(int32_t tok, uint32_t pos);
    bool sam_best_match(size_t cur, int& out_len, size_t& out_end) const;

    int min_match_, max_match_;
    size_t sam_cap_ = 0;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;
    std::vector<SamState> sam_;
    int sam_last_ = 0;
    size_t mask_ = 0;
    int last_match_ = 0;
};

}
