#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::hy4v {

struct Geometry {
    int kv_row = 576;
    int window = 512;
    int index_len = 128;
    int group = 4;
};

inline constexpr Geometry kModel{};

namespace detail {
inline void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("Hy4 verify: ") + what);
}
}

inline int64_t groups_completed(int64_t first, int64_t last, int group) {
    detail::need(group > 0 && first >= 0 && last >= first, "invalid group-completion range");
    return last / group - first / group;
}

inline int argmax(const float* logits, int n) {
    detail::need(logits != nullptr && n > 0, "argmax over an empty logits row");
    return int(std::max_element(logits, logits + n) - logits);
}

class LayerRollback {
public:
    template <class LayerT>
    void capture(const LayerT& l, const Geometry& g, int pos, int n) {
        detail::need(!captured_, "layer capture called twice");
        detail::need(pos >= 0 && n >= 1, "window position or token count out of range");
        detail::need(g.kv_row > 0 && g.window > 0 && g.index_len > 0 && g.group > 0,
                     "invalid geometry");
        if (l.sliding) {
            detail::need(n <= g.window, "window longer than the sliding ring");
            detail::need(l.kv.size() == size_t(g.window) * size_t(g.kv_row),
                         "sliding KV ring has an unexpected size");
        } else {
            detail::need(l.kv.size() % size_t(g.kv_row) == 0, "sparse KV cache is not whole rows");
            detail::need(l.pooled.size() % size_t(g.index_len) == 0,
                         "pooled indexer cache is not whole rows");
            detail::need(l.index_v.size() == size_t(g.group) * size_t(g.index_len) &&
                             l.index_g.size() == size_t(g.group) * size_t(g.index_len),
                         "indexer partial-group state has an unexpected size");
        }
        geo_ = g;
        pos_ = pos;
        planned_ = n;
        sliding_ = l.sliding;
        if (sliding_) {
            ring_.resize(size_t(n) * size_t(g.kv_row));
            for (int t = 0; t < n; ++t)
                std::copy_n(l.kv.begin() + size_t((pos + t) % g.window) * size_t(g.kv_row),
                            size_t(g.kv_row), ring_.begin() + size_t(t) * size_t(g.kv_row));
        } else {
            kv_rows_ = l.kv.size() / size_t(g.kv_row);
            pooled_rows_ = l.pooled.size() / size_t(g.index_len);
            index_v_.assign(l.index_v.begin(), l.index_v.end());
            index_g_.assign(l.index_g.begin(), l.index_g.end());
            journal_v_.reserve(size_t(n) * size_t(g.index_len));
            journal_g_.reserve(size_t(n) * size_t(g.index_len));
        }
        captured_ = true;
    }

    template <class LayerT>
    void tap(const LayerT& l, int t) {
        detail::need(captured_ && !spent_, "tap outside a live window");
        detail::need(t >= 0 && t < planned_, "tap outside the planned window");
        detail::need(t == tapped_, "window tokens must be tapped in order");
        if (!sliding_) {
            const size_t slot = size_t((pos_ + t) % geo_.group), len = size_t(geo_.index_len);
            journal_v_.insert(journal_v_.end(), l.index_v.begin() + slot * len,
                              l.index_v.begin() + (slot + 1) * len);
            journal_g_.insert(journal_g_.end(), l.index_g.begin() + slot * len,
                              l.index_g.begin() + (slot + 1) * len);
        }
        ++tapped_;
    }

    void check(int kept) const {
        detail::need(captured_ && !spent_, "commit outside a live window");
        detail::need(kept >= 0 && kept <= tapped_,
                     "accepted prefix longer than the evaluated window");
    }

    template <class LayerT>
    void commit(LayerT& l, int kept) {
        check(kept);
        spent_ = true;
        if (sliding_) {
            for (int t = kept; t < tapped_; ++t)
                std::copy_n(ring_.begin() + size_t(t) * size_t(geo_.kv_row), size_t(geo_.kv_row),
                            l.kv.begin() + size_t((pos_ + t) % geo_.window) * size_t(geo_.kv_row));
        } else {
            l.kv.resize((kv_rows_ + size_t(kept)) * size_t(geo_.kv_row));
            l.pooled.resize((pooled_rows_ + size_t(groups_completed(pos_, pos_ + kept, geo_.group))) *
                            size_t(geo_.index_len));
            std::copy(index_v_.begin(), index_v_.end(), l.index_v.begin());
            std::copy(index_g_.begin(), index_g_.end(), l.index_g.begin());
            for (int t = 0; t < kept; ++t) {
                const size_t slot = size_t((pos_ + t) % geo_.group), len = size_t(geo_.index_len),
                             src = size_t(t) * len;
                std::copy_n(journal_v_.begin() + src, len, l.index_v.begin() + slot * len);
                std::copy_n(journal_g_.begin() + src, len, l.index_g.begin() + slot * len);
            }
        }
    }

    bool sliding() const { return sliding_; }
    int pos() const { return pos_; }
    int planned() const { return planned_; }
    int tapped() const { return tapped_; }

private:
    Geometry geo_{};
    int pos_ = 0, planned_ = 0, tapped_ = 0;
    bool sliding_ = false, captured_ = false, spent_ = false;
    size_t kv_rows_ = 0, pooled_rows_ = 0;
    std::vector<float> ring_, index_v_, index_g_, journal_v_, journal_g_;
};

template <class LayerT>
class WindowRollback {
public:
    WindowRollback(LayerT* layers, int count, std::vector<int>* history, const Geometry& g, int pos,
                   int n)
        : layers_(layers), count_(count), pos_(pos), history_(history) {
        detail::need(count >= 0 && (count == 0 || layers != nullptr), "invalid layer range");
        detail::need(history_ == nullptr || int(history_->size()) == pos,
                     "token history length does not match the window position");
        per_.resize(size_t(count));
        for (int i = 0; i < count; ++i) per_[size_t(i)].capture(layers[i], g, pos, n);
    }

    void tap(int t) {
        detail::need(!per_.empty(), "tap on a window without layers");
        for (int i = 0; i < count_; ++i) per_[size_t(i)].tap(layers_[i], t);
    }

    void tap_layer(int layer_index, int t) {
        detail::need(layer_index >= 0 && layer_index < count_, "tap_layer layer index out of range");
        per_[size_t(layer_index)].tap(layers_[layer_index], t);
    }

    int tapped() const {
        if (per_.empty()) return 0;
        int n = per_[0].tapped();
        for (size_t i = 1; i < per_.size(); ++i) n = std::min(n, per_[i].tapped());
        return n;
    }
    int tapped(int layer_index) const {
        detail::need(layer_index >= 0 && layer_index < count_, "tapped layer index out of range");
        return per_[size_t(layer_index)].tapped();
    }

    void commit(int kept) {
        detail::need(kept >= 0, "negative accepted length");
        for (const auto& p : per_) p.check(kept);
        if (history_)
            detail::need(history_->size() >= size_t(pos_) + size_t(kept),
                         "token history is shorter than the accepted prefix");
        for (int i = 0; i < count_; ++i) per_[size_t(i)].commit(layers_[i], kept);
        if (history_) history_->resize(size_t(pos_) + size_t(kept));
    }

    int pos() const { return pos_; }
    int planned() const { return count_ ? per_[0].planned() : 0; }

private:
    LayerT* layers_ = nullptr;
    int count_ = 0, pos_ = 0;
    std::vector<int>* history_ = nullptr;
    std::vector<LayerRollback> per_;
};

struct GreedyPlan {
    int kept = 0;
    int bonus = -1;
    bool eos = false;
    int row = -1;
};

inline GreedyPlan greedy(const int* draft, int k, const int* choice, int eos, int64_t emitted,
                         int64_t cap) {
    detail::need(k >= 0, "negative draft length");
    detail::need(choice != nullptr, "null choice row");
    detail::need(k == 0 || draft != nullptr, "null draft row");
    GreedyPlan plan;
    while (plan.kept < k && draft[plan.kept] == choice[plan.kept]) ++plan.kept;
    if (cap > 0)
        while (plan.kept > 0 && emitted + plan.kept > cap) --plan.kept;
    for (int i = 0; i < plan.kept; ++i)
        if (draft[i] == eos) {
            plan.kept = i + 1;
            plan.eos = true;
            break;
        }
    if (!plan.eos) {
        plan.bonus = choice[plan.kept];
        plan.row = plan.kept - 1;
        if (plan.bonus == eos) plan.eos = true;
        if (cap > 0 && emitted + plan.kept + 1 > cap) {
            plan.bonus = -1;
            plan.row = -1;
        }
    }
    return plan;
}

enum class Stop : std::uint8_t { none, eos, budget };

struct Pending {
    int token = -1;
    int64_t emitted = 0;
};

struct RoundStart {
    int drafts = 0;
    int rows = 0;
    Stop halt = Stop::none;
};

inline RoundStart open_round(const Pending& pending, int block, int eos, int64_t cap) {
    detail::need(block >= 2, "a draft block holds the anchor and at least one draft");
    detail::need(pending.emitted >= 1, "the pending anchor counts as an emitted token");
    RoundStart start;
    if (eos >= 0 && pending.token == eos) {
        start.halt = Stop::eos;
        return start;
    }
    if (cap > 0 && pending.emitted >= cap) {
        start.halt = Stop::budget;
        return start;
    }
    int64_t drafts = block - 1;
    if (cap > 0) drafts = std::min(drafts, cap - pending.emitted);
    detail::need(drafts >= 1, "a round needs output budget for a draft");
    start.drafts = int(drafts);
    start.rows = start.drafts + 1;
    return start;
}

struct RoundPlan {
    int correct = 0;
    int keep = 0;
    int bonus = -1;
    int source_row = 0;
    int evaluated_rows = 0;
    int emitted_tokens = 0;
    int final_row = -1;
    Stop stop = Stop::none;
};

inline RoundPlan plan_round(const int* draft, int n, const int* choice, int eos, int64_t emitted,
                            int64_t cap) {
    detail::need(n >= 0, "negative draft length");
    detail::need(cap <= 0 || emitted < cap, "a round needs output budget beyond its anchor");
    const GreedyPlan g = greedy(draft, n, choice, eos, emitted, cap);
    RoundPlan plan;
    plan.correct = g.kept;
    plan.bonus = g.bonus;
    plan.source_row = g.kept;
    plan.evaluated_rows = n + 1;
    plan.emitted_tokens = g.kept + (g.bonus >= 0 ? 1 : 0);
    plan.keep = g.kept + 1;
    if (g.bonus < 0) {
        plan.final_row = g.kept;
        plan.keep = g.kept;
        plan.stop = g.eos ? Stop::eos : Stop::budget;
    } else if (g.eos) {
        plan.stop = Stop::eos;
    }
    return plan;
}

inline Pending advance(const Pending& pending, const RoundPlan& plan) {
    detail::need(plan.bonus >= 0, "a round that kept no bonus has no next round");
    detail::need(plan.emitted_tokens >= 1, "a round that did not stop emitted nothing");
    return {plan.bonus, pending.emitted + plan.emitted_tokens};
}

inline void window_tokens(int* out, int anchor, const int* draft, int n) {
    detail::need(out != nullptr && n >= 0, "null window or negative draft length");
    detail::need(n == 0 || draft != nullptr, "null draft row");
    out[0] = anchor;
    for (int i = 0; i < n; ++i) out[i + 1] = draft[i];
}

inline int emitted_tokens(const RoundPlan& plan, const int* draft, int* out) {
    detail::need(out != nullptr && plan.correct >= 0, "null output or negative accepted length");
    detail::need(plan.correct == 0 || draft != nullptr, "null draft row");
    for (int i = 0; i < plan.correct; ++i) out[i] = draft[i];
    if (plan.bonus >= 0) out[plan.correct] = plan.bonus;
    return plan.emitted_tokens;
}

}
