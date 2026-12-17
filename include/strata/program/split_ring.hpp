#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::program {

inline int split_ring_slots(const char* env, double res_share) {
    const int ring = env != nullptr ? std::atoi(env) : (res_share >= 0.75 ? 96 : 0);
    return ring > 0 ? ring : 0;
}

inline int64_t split_lend_slots(int64_t slots, int64_t bytes, const uint64_t* offsets, uint64_t max_blob, uint64_t need) {
    if (offsets != nullptr) {
        int64_t k = 0;
        while (k < slots && (uint64_t) (bytes - (int64_t) offsets[slots - k]) < need) ++k;
        return k;
    }
    return max_blob == 0 ? 0 : (int64_t) ((need + max_blob - 1) / max_blob);
}

}
