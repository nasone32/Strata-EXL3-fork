#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core {

inline bool spec_gate_pick() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_SPEC_PROB_GATE");
        return e == nullptr || std::strcmp(e, "top") != 0;
    }();
    return on;
}

inline float spec_draft_temp_scale() {
    static const float s = [] {
        const char* e = std::getenv("STRATA_SPEC_PROB_DT");
        const float v = e != nullptr ? (float) std::atof(e) : 1.0f;
        return v > 0.0f ? v : 1.0f;
    }();
    return s;
}

inline float spec_min_temp() {
    static const float s = [] {
        const char* e = std::getenv("STRATA_SPEC_MIN_TEMP");
        return e != nullptr ? (float) std::atof(e) : 0.0f;
    }();
    return s;
}

inline constexpr int kSpecQEntries = 64;
inline constexpr int kSpecQStride = 2 * kSpecQEntries;

inline constexpr uint64_t kSpecCtrAccept = 1ull << 62;
inline constexpr uint64_t kSpecCtrResid = 1ull << 63;
inline constexpr uint64_t kSpecCtrDraft = 1ull << 61;

struct SpecP {
    const int32_t* id;
    const double* p;
    int n;
};

struct SpecQ {
    const int32_t* id;
    const float* q;
    int n;
};

struct SpecResult {
    int32_t token;
    int accepted;
};

inline int32_t spec_pick(const SpecP& P, const double* w, double sum, float u) {
    double cum = 0.0;
    int last = -1;
    for (int i = 0; i < P.n; ++i) {
        if (!(w[i] > 0.0)) continue;
        last = i;
        cum += w[i] / sum;
        if ((double) u < cum) return P.id[i];
    }
    return last >= 0 ? P.id[last] : P.id[P.n > 0 ? P.n - 1 : 0];
}

inline int32_t spec_sample(const SpecP& P, float u_pick) {
    double cum = 0.0;
    int32_t pick = P.id[P.n > 0 ? P.n - 1 : 0];
    for (int i = 0; i < P.n; ++i) {
        cum += P.p[i];
        if ((double) u_pick < cum) { pick = P.id[i]; break; }
    }
    return pick;
}

inline SpecResult spec_verify_row(const SpecP& P, int32_t d, const SpecQ& Q, float u_accept, float u_resid) {
    double pd = 0.0;
    for (int i = 0; i < P.n; ++i)
        if (P.id[i] == d) { pd = P.p[i]; break; }
    double qd = -1.0;
    if (Q.n >= 0)
        for (int i = 0; i < Q.n; ++i)
            if (Q.id[i] == d) { qd = (double) Q.q[i]; break; }
    const bool point = !(qd > 0.0);
    const bool accept = pd > 0.0 && (point ? (double) u_accept < pd : (double) u_accept * qd < pd);
    if (accept) return {d, 1};
    double w[64];
    double sum = 0.0;
    const int n = P.n < 64 ? P.n : 64;
    for (int i = 0; i < n; ++i) {
        double wi;
        if (point) {
            wi = P.id[i] == d ? 0.0 : P.p[i];
        } else {
            double qi = 0.0;
            for (int j = 0; j < Q.n; ++j)
                if (Q.id[j] == P.id[i]) { qi = (double) Q.q[j]; break; }
            wi = P.p[i] - qi;
            if (wi < 0.0) wi = 0.0;
        }
        w[i] = wi;
        sum += wi;
    }
    if (!(sum > 0.0)) return {d, 1};
    return {spec_pick(SpecP{P.id, P.p, n}, w, sum, u_resid), 0};
}

}
