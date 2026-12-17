#pragma once

#include <array>

namespace strata::spec {

class DraftPolicy {
public:
    static constexpr int kMaxT = 8;
    static constexpr int kBuckets = 4;

    explicit DraftPolicy(int max_t, double margin = 0.03);

    struct Pick {
        bool lookup = false;
        int t = 1;
    };
    Pick choose(int t_mtp, int lookup_k, int match) const;
    void observe(bool lookup, int t, int accepted, int match, double round_ms);

    int chain(int t_mtp, double p_mtp, int k_avail, int match) const;
    void observe_chain(int t_mtp, int k, int accepted, int match, double round_ms);
    double chain_rate(int match) const;
    double lookup_rate(int match) const;
    double cost_ms(int t) const;

private:
    static int bucket(int match);
    double mtp_tokens(int t) const;
    bool stale(int t) const;

    int max_t_;
    double margin_;
    std::array<double, kMaxT + 1> cost_{}, cost_n_{};
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};
    std::array<double, kBuckets> ok_{}, bad_{};
    std::array<double, kBuckets> cok_{}, cbad_{};
    double rounds_ = 0;
    std::array<double, kMaxT + 1> last_{};
};

}
