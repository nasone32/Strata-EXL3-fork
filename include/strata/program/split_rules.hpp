#pragma once

#include <cstdint>
#include <vector>

namespace strata::program::split_rules {

constexpr int64_t kMinStageLayers = 3;

inline bool restriction_possible(int64_t n_layers, int stages) {
    return stages >= 2 && n_layers >= kMinStageLayers * stages;
}

inline int64_t smallest_stage(const std::vector<int64_t>& cuts, int64_t n_layers) {
    int64_t lo = n_layers, prev = 0;
    for (const int64_t c : cuts) {
        if (c - prev < lo) lo = c - prev;
        prev = c;
    }
    if (n_layers - prev < lo) lo = n_layers - prev;
    return lo;
}

inline bool has_tiny_stage(const std::vector<int64_t>& cuts, int64_t n_layers) {
    return smallest_stage(cuts, n_layers) < kMinStageLayers;
}

struct Placement {
    std::vector<int64_t> cuts;
    double ms = 0.0;
    int64_t min_spare = 0;
};

inline size_t fastest(const std::vector<Placement>& c) {
    size_t best = 0;
    for (size_t i = 1; i < c.size(); ++i)
        if (c[i].ms < c[best].ms) best = i;
    return best;
}

inline size_t pick_with_headroom(const std::vector<Placement>& c, double tol) {
    if (c.empty()) return 0;
    const size_t best = fastest(c);
    const double limit = c[best].ms + c[best].ms * (tol > 0.0 ? tol : 0.0);
    size_t pick = best;
    for (size_t i = 0; i < c.size(); ++i) {
        if (c[i].ms > limit) continue;
        if (c[i].min_spare > c[pick].min_spare || (c[i].min_spare == c[pick].min_spare && c[i].ms < c[pick].ms))
            pick = i;
    }
    return pick;
}

constexpr double kLinkScaleMin = 4.0;

inline std::vector<double> link_miss_scale(const std::vector<double>& gbps, double min_ratio = kLinkScaleMin) {
    double fastest = 0.0;
    for (const double b : gbps) fastest = b > fastest ? b : fastest;
    std::vector<double> s(gbps.size(), 1.0);
    if (fastest <= 0.0) return s;
    for (size_t i = 0; i < gbps.size(); ++i) {
        if (gbps[i] <= 0.0) continue;
        const double r = fastest / gbps[i];
        s[i] = r >= min_ratio ? (r > 64.0 ? 64.0 : r) : 1.0;
    }
    return s;
}

template <class Session>
inline int64_t min_spare(const std::vector<int64_t>& cuts, int64_t n_layers, const std::vector<int64_t>& room,
                         const std::vector<int64_t>& need_prefix, Session&& session) {
    int64_t lo = INT64_MAX;
    for (size_t i = 0; i <= cuts.size(); ++i) {
        const int64_t lb = i == 0 ? 0 : cuts[i - 1];
        const int64_t le = i < cuts.size() ? cuts[i] : n_layers;
        const int64_t spare = room[i] - session(lb, le) - (need_prefix[(size_t) le] - need_prefix[(size_t) lb]);
        if (spare < lo) lo = spare;
    }
    return lo;
}

}
