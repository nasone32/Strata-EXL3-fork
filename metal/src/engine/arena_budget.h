#pragma once

#include <algorithm>
#include <cstddef>

namespace strata::metal_engine {

struct ArenaMem {
    double phys = 0;
    double working_set = 0;
    double allocated = 0;
    double available = 0;
    double ple_mapped = 0;
    double proc_footprint = 0;
    double filecache_min = 0;
    double keep_gb = -1;
    double arena_gb = -1;
    double leave_share = -1;
};

constexpr double kGB = 1e9;

constexpr double kLeaveShare = 0.40;
constexpr double kResidentLeaveShare = 0.30;
constexpr double kBigMac = 64.0 * kGB;
constexpr double kFileCacheHeadroom = 12.0 * kGB;

inline double arena_keep(const ArenaMem& m) {
    return m.keep_gb >= 0 ? m.keep_gb * kGB : std::max(7.0 * kGB, 0.15 * m.phys);
}

inline double footprint_cap(const ArenaMem& m) {
    const double share = m.leave_share >= 0 ? m.leave_share : kLeaveShare;
    double leave = arena_keep(m);
    if (m.phys >= kBigMac) leave = std::max({leave, share * m.phys, m.filecache_min > 0 ? m.filecache_min + kFileCacheHeadroom : 0.0});
    return std::min(m.working_set, m.phys - leave);
}

inline double resident_cap(const ArenaMem& m) {
    double leave = arena_keep(m);
    if (m.phys >= kBigMac) leave = std::max(leave, kResidentLeaveShare * m.phys);
    return std::min(m.working_set, m.phys - leave);
}

inline double footprint_base(const ArenaMem& m) { return std::max(m.allocated, m.proc_footprint); }

inline double arena_avail(double free_b, double purgeable_b, double inactive_b, double speculative_b, double file_b) {
    return free_b + purgeable_b + std::min(inactive_b + speculative_b, file_b);
}

inline double arena_ple_reserve(const ArenaMem& m) { return m.ple_mapped > 0 ? m.ple_mapped : 0.5 * kGB; }

inline double arena_budget(const ArenaMem& m) {
    if (m.arena_gb >= 0) return m.arena_gb * kGB;
    const double gpu = m.working_set - footprint_base(m) - 1.0 * kGB;
    const double ram = m.available - arena_keep(m) - arena_ple_reserve(m);
    const double foot = footprint_cap(m) - footprint_base(m) - arena_ple_reserve(m);
    return std::max(1.0 * kGB, std::min(std::min(gpu, ram), foot));
}

struct FootprintPlan {
    double arena = 0, base = 0, ple = 0, total = 0, cap = 0;
    bool over() const { return total > cap + 1e6; }
};
inline FootprintPlan footprint_plan(const ArenaMem& m, double arena) {
    FootprintPlan p;
    p.arena = arena;
    p.base = footprint_base(m);
    p.ple = arena_ple_reserve(m);
    p.total = p.arena + p.base + p.ple;
    p.cap = footprint_cap(m);
    return p;
}

inline bool resident_fits(double phys, double working_set, double model_bytes, double overhead) {
    ArenaMem m;
    m.phys = phys;
    m.working_set = working_set;
    return model_bytes + overhead <= resident_cap(m);
}

inline double arena_shrink(const ArenaMem& m, double planned, double available_now) {
    if (m.arena_gb >= 0) return planned;
    ArenaMem now = m;
    now.available = available_now;
    return std::min(planned, arena_budget(now));
}

inline bool arena_grow(const ArenaMem& m, double available_now, double step) {
    if (m.arena_gb >= 0) return true;
    return available_now - step >= arena_keep(m) + arena_ple_reserve(m);
}

template <class Avail>
inline size_t arena_fill_plan(const ArenaMem& m, const double* cost, size_t n, double step, Avail avail) {
    size_t i = 0;
    double filled = 0;
    while (i < n) {
        double s = 0;
        size_t j = i;
        while (j < n && (s < step || j == i)) s += cost[j++];
        if (!arena_grow(m, avail(filled), s)) break;
        filled += s;
        i = j;
    }
    return i;
}

}
