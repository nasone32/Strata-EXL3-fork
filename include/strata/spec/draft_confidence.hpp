#pragma once

// Online mapping from a speculative drafter's per-position confidence score (e.g.
// top-1 softmax probability) to an observed conditional acceptance probability,
// adapted from ExLlamaV3's DraftConfidenceCalibrator (MIT).
//
// Scores are collected into fixed-width bins of exponentially decayed (tested,
// accepted) counts. Labels come only from positions the verifier actually tested:
// accepted positions, the first mismatch, and the bonus token after a fully
// accepted (possibly truncated) window.
//
// Until `burn_in` labels have been observed, `estimate()` returns 1.0 so full
// windows keep flowing and generating labels.

#include <algorithm>
#include <cmath>
#include <vector>

namespace strata::spec {

class DraftConfidenceCalibrator {
public:
    static constexpr int kDefaultBins = 20;   // 0.05 probability width across [0, 1]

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

    // Estimated conditional acceptance probability from the nearest populated bin
    // at or below `score` (falling back to the nearest populated bin above).
    // Returns 1.0 during burn-in or when no bin has reached `min_count_`.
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

    // Number of leading drafted positions worth verifying (at least `floor`).
    int reach_cut(const float* scores, int count, int floor = 0) const noexcept {
        if (!enabled() || count <= floor) return count;
        float reach = 1.0f;
        for (int i = 0; i < count; ++i) {
            reach *= estimate(scores[i]);
            if (reach < confidence_ && i >= floor) return i;
        }
        return count;
    }

    // Convenience: observe one verification round where `draft_n` drafts with
    // scores `scores[0..draft_n-1]` were proposed, `accepted` of them matched
    // (0 <= accepted <= draft_n), and `bonus_matched` (optional) records whether
    // the verifier's bonus token matched the first truncated draft position
    // `scores[draft_n]` (pass `has_bonus_label = true` when truncated).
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

} // namespace strata::spec
