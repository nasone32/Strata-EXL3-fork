#pragma once

#include <algorithm>
#include <chrono>

namespace strata::mistral5 {

class AdaptiveMtp {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_;
    int cap_, depth_, rounds_ = 0;
    double conditional_[3] = {0.65, 0.50, 0.40};

    double cost_[3] = {15.2, 17.1, 19.1};
    int visits_[3] = {};
public:
    AdaptiveMtp(bool enabled, int limit)
        : cap_(enabled ? std::min(limit, 3) : 0), depth_(std::min(cap_, 2)) {}

    int begin(int fallback) {
        if (cap_ < 2) return fallback;
        start_ = Clock::now();
        return depth_;
    }

    void finish(int offered, int accepted) {
        if (cap_ < 2) return;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
        observe(offered, accepted, ms);
    }

    void observe(int offered, int accepted, double ms) {
        if (offered != depth_ || depth_ < 1) return;
        const int d = depth_ - 1;
        for (int i = 0; i < offered && i <= accepted; ++i)
            conditional_[i] += 0.12 * (double(i < accepted) - conditional_[i]);

        if (++visits_[d] == 2 && rounds_ == 1) {
            const double scale = ms / cost_[d];
            for (double& c : cost_) c *= scale;
        } else if (visits_[d] > 1 && ms > 0.5 * cost_[d] && ms < 1.5 * cost_[d]) {
            cost_[d] += 0.15 * (ms - cost_[d]);
        }
        if (++rounds_ % 8) return;

        if (rounds_ % 48 == 0) { depth_ = cap_; return; }
        double prefix = 1, tokens = 1, rate[3] = {};
        int best = 0;
        for (int i = 0; i < cap_; ++i) {
            prefix *= conditional_[i];
            tokens += prefix;
            rate[i] = tokens / cost_[i];
            if (rate[i] > rate[best]) best = i;
        }
        if (rate[best] > rate[d] * 1.02) depth_ = best + 1;
    }
};

}
