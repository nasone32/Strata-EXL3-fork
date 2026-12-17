#pragma once

#include <cstdint>

namespace strata::mimo {

inline constexpr int kWindowCpuMaxRoutes = 64;
inline constexpr int kWindowCpuMaxGroups = 8;

struct WindowCpuResidency {
    void* user = nullptr;
    bool (*primary_hold)(void* user, int32_t expert) = nullptr;
    bool (*peer_owned)(void* user, int32_t expert) = nullptr;
};

struct WindowCpuPlan {
    bool ok = false;
    int groups = 0;
    int rows = 0;
    int64_t bytes = 0;
    int32_t group_id[kWindowCpuMaxGroups] = {};
    int group_rows[kWindowCpuMaxGroups] = {};
    int group_first[kWindowCpuMaxGroups] = {};
    int row_route[kWindowCpuMaxRoutes] = {};
    int row_token[kWindowCpuMaxRoutes] = {};
    int row_group[kWindowCpuMaxRoutes] = {};
    uint8_t cpu_skip[kWindowCpuMaxRoutes] = {};
};

inline WindowCpuPlan plan_window_cpu(const int32_t* routes, int tokens, int k, int n_expert,
                                     const WindowCpuResidency& residency = WindowCpuResidency{},
                                     int max_groups = 2, int min_groups = 1,
                                     int64_t bytes_per_group = 0) {
    WindowCpuPlan p;
    const int64_t route_count = static_cast<int64_t>(tokens) * k;
    if (routes == nullptr || tokens < 2 || tokens > 8 || k <= 0 ||
        route_count <= 0 || route_count > kWindowCpuMaxRoutes || n_expert <= 0 ||
        max_groups < 0 || max_groups > kWindowCpuMaxGroups || bytes_per_group < 0)
        return p;
    if (max_groups > 0 && (min_groups < 1 || min_groups > max_groups))
        return p;
    const int count = static_cast<int>(route_count);

    int32_t gid[kWindowCpuMaxRoutes] = {};
    int grows[kWindowCpuMaxRoutes] = {};
    int gfirst[kWindowCpuMaxRoutes] = {};
    bool route_ok[kWindowCpuMaxRoutes] = {};
    int ng = 0;
    for (int r = 0; r < count; ++r) {
        const int32_t e = routes[r];
        if (e < 0 || e >= n_expert) continue;
        route_ok[r] = true;
        int g = -1;
        for (int i = 0; i < ng; ++i)
            if (gid[i] == e) { g = i; break; }
        if (g < 0) { gid[ng] = e; grows[ng] = 0; gfirst[ng] = r; g = ng++; }
        ++grows[g];
    }

    bool eligible[kWindowCpuMaxRoutes] = {};
    for (int g = 0; g < ng; ++g) {
        const bool hold = residency.primary_hold != nullptr &&
                          residency.primary_hold(residency.user, gid[g]);
        const bool owned = residency.peer_owned != nullptr &&
                           residency.peer_owned(residency.user, gid[g]);
        eligible[g] = !hold && !owned;
    }

    int cand[kWindowCpuMaxRoutes] = {};
    int nc = 0;
    for (int g = 0; g < ng; ++g)
        if (eligible[g]) {
            int i = nc++;
            while (i > 0 && (grows[cand[i - 1]] > grows[g] ||
                             (grows[cand[i - 1]] == grows[g] && gfirst[cand[i - 1]] > gfirst[g]))) {
                cand[i] = cand[i - 1];
                --i;
            }
            cand[i] = g;
        }
    int nsel = 0;
    int sel[kWindowCpuMaxGroups] = {};
    if (nc >= min_groups)
        for (; nsel < max_groups && nsel < nc; ++nsel) sel[nsel] = cand[nsel];

    if (nsel > 0 && bytes_per_group > INT64_MAX / nsel) return WindowCpuPlan{};

    p.ok = true;
    p.groups = nsel;
    p.bytes = static_cast<int64_t>(nsel) * bytes_per_group;
    bool chosen[kWindowCpuMaxRoutes] = {};
    for (int i = 0; i < nsel; ++i) {
        chosen[sel[i]] = true;
        p.group_id[i] = gid[sel[i]];
        p.group_rows[i] = grows[sel[i]];
        p.group_first[i] = gfirst[sel[i]];
    }
    int row = 0;
    for (int r = 0; r < count; ++r) {
        if (!route_ok[r]) continue;
        int g = -1, i = -1;
        for (int q = 0; q < ng; ++q)
            if (gid[q] == routes[r]) { g = q; break; }
        for (int q = 0; q < nsel; ++q)
            if (sel[q] == g) { i = q; break; }
        if (g < 0 || !chosen[g]) continue;
        p.cpu_skip[r] = 1;
        p.row_route[row] = r;
        p.row_token[row] = r / k;
        p.row_group[row] = i;
        ++row;
    }
    p.rows = row;
    return p;
}

}
