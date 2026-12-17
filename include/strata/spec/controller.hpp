#pragma once

#include <array>
#include <cstdint>

namespace strata::spec {

inline constexpr int K_MAX = 8;

struct CostModel {
    double dense_ms = 11.0;
    std::array<double, K_MAX + 1> dense_ratio{1.0, 1.05, 1.3, 1.45, 1.85, 2.2, 2.6, 3.0, 3.3};
    double cpu_all_miss_ms = 15.8;
    double hit_rate = 0.55;
    std::array<double, K_MAX + 1> distinct_ratio{1.0, 1.70, 2.31, 2.88, 3.40, 3.89, 4.35, 4.80, 5.2};
    double extra_use_cost = 0.25;
    double sync_ms = 2.4;
    double mtp_draft_ms = 1.2;
    double lookup_draft_ms = 0.01;

    double step_ms(int k, bool mtp) const;
};

enum class Source { None, Lookup, Mtp };

struct Choice {
    Source source = Source::None;
    int k = 0;
    double expected_tokens = 1.0;
    double tokens_per_ms = 0.0;
};

class Controller {
public:
    explicit Controller(CostModel cost = {}, double min_gain = 0.05, double ema = 0.05);

    Choice choose(int lookup_available, int lookup_match, bool mtp_ready) const;

    void observe(const Choice& c, int accepted, int lookup_match);

    double mtp_accept(int position) const { return mtp_p_[position]; }
    double lookup_accept(int match) const { return lookup_q_[bucket(match)]; }
    const CostModel& cost() const { return cost_; }

private:
    static int bucket(int match) { return match >= 16 ? 3 : match >= 8 ? 2 : match >= 5 ? 1 : 0; }
    static double expected(const double* p, int k, bool conditional_same);

    CostModel cost_;
    double min_gain_, ema_;
    std::array<double, K_MAX> mtp_p_{};
    std::array<double, 4> lookup_q_{};
};

}
