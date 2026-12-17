#pragma once

#include "strata/kernels/sampler.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_COUPLED_HD __host__ __device__
#else
#define STRATA_COUPLED_HD
#endif

namespace strata::core {

inline constexpr int kCoupledHistCap = 4096;

inline bool& coupled_draft_state() {
    static bool on = [] {
        const char* e = std::getenv("STRATA_SPEC_COUPLED");
        return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

inline bool spec_prob_env() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_SPEC_PROB");
        return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

inline bool coupled_draft_env() {
    return coupled_draft_state() || spec_prob_env();
}

inline void set_coupled_draft(bool on) {
    coupled_draft_state() = on;
}

STRATA_COUPLED_HD inline int64_t coupled_draft_cell(int64_t p, int a, int j) { return p + a + j; }

STRATA_COUPLED_HD inline uint64_t coupled_draft_counter(int64_t cell) { return (uint64_t) (cell + 1); }

STRATA_COUPLED_HD inline int coupled_hist_len(int penalty_last_n, int cap) {
    return penalty_last_n <= 0 ? 0 : (penalty_last_n < cap ? penalty_last_n : cap);
}

STRATA_COUPLED_HD inline int coupled_hist_start(int cap, int j, int h) { return cap + j - h; }

inline void coupled_hist_base(const int32_t* tail, int64_t n_tail, int32_t next, int h, int32_t* out) {
    if (h <= 0) return;
    strata::kernels::penalty_rows(tail, n_tail, &next, 1, h, out);
}

}
