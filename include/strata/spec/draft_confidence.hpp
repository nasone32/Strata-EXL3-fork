#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace strata::spec {

class DraftConfidenceCalibrator {
public:
    static constexpr int kDefaultBins = 20;

    explicit DraftConfidenceCalibrator(float confidence = 0.0f,
                                       float bin_width = 0.05f,
                                       float decay = 0.995f,
                                       float min_count = 8.0f,
                                       float burn_in = 64.0f)
        : confidence_(confidence),
          bin_width_(bin_width > 0.0f ? bin_width : 0.05f),
          decay_(decay),
          min_count_(min_count),
          burn_in_(burn_in) {
        const int n = std::max(1, static_cast<int>(std::ceil(1.0f / bin_width_)) + 1);
        tested_.assign(static_cast<size_t>(n), 0.0f);
        accepted_.assign(static_cast<size_t>(n), 0.0f);
    }

    bool enabled() const noexcept { return confidence_ > 0.0f && confidence_ < 1.0f; }
    float confidence() const noexcept { return confidence_; }
    float total() const noexcept { return total_; }

    void set_confidence(float c) noexcept { confidence_ = c; }

    void reset() {
        std::fill(tested_.begin(), tested_.end(), 0.0f);
        std::fill(accepted_.begin(), accepted_.end(), 0.0f);
        total_ = 0.0f;
    }

    void add_label(float score, bool accepted) noexcept {
        if (!enabled()) return;
        const int idx = bin_of(score);
        tested_[idx] += 1.0f;
        if (accepted) accepted_[idx] += 1.0f;
        total_ += 1.0f;
    }

    void decay_step() noexcept {
        if (!enabled()) return;
        for (size_t i = 0; i < tested_.size(); ++i) {
            tested_[i] *= decay_;
            accepted_[i] *= decay_;
        }
        total_ *= decay_;
    }

    float estimate(float score) const noexcept {
        if (!enabled() || total_ < burn_in_) return 1.0f;
        const int n = static_cast<int>(tested_.size());
        const int idx = bin_of(score);
        for (int i = idx; i >= 0; --i)
            if (tested_[i] >= min_count_) return accepted_[i] / tested_[i];
        for (int i = idx + 1; i < n; ++i)
            if (tested_[i] >= min_count_) return accepted_[i] / tested_[i];
        return 1.0f;
    }

    int reach_cut(const float* scores, int count, int floor = 0) const noexcept {
        if (!enabled() || count <= floor) return count;
        float reach = 1.0f;
        for (int i = 0; i < count; ++i) {
            reach *= estimate(scores[i]);
            if (reach < confidence_ && i >= floor) return i;
        }
        return count;
    }

    void observe_round(const float* scores, int draft_n, int accepted,
                       bool has_bonus_label = false, float bonus_score = 0.0f,
                       bool bonus_matched = false) noexcept {
        if (!enabled()) return;
        decay_step();
        const int acc = std::clamp(accepted, 0, draft_n);
        for (int i = 0; i < acc; ++i) add_label(scores[i], true);
        if (acc < draft_n) {
            add_label(scores[acc], false);
        } else if (has_bonus_label) {
            add_label(bonus_score, bonus_matched);
        }
    }

private:
    int bin_of(float score) const noexcept {
        const float clamped = std::clamp(score, 0.0f, 1.0f);
        const int idx = static_cast<int>(std::floor(clamped / bin_width_));
        return std::clamp(idx, 0, static_cast<int>(tested_.size()) - 1);
    }

    float confidence_ = 0.0f;
    float bin_width_ = 0.05f;
    float decay_ = 0.995f;
    float min_count_ = 8.0f;
    float burn_in_ = 64.0f;
    float total_ = 0.0f;
    std::vector<float> tested_;
    std::vector<float> accepted_;
};

}
