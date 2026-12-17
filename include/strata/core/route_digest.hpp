#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

struct RouteDigest {
    uint64_t fnv;
    int distinct;
};

inline RouteDigest route_digest(const int32_t* ids, size_t count, int id_limit = 512)
{
    if (id_limit < 0) id_limit = 0;
    if (id_limit > 512) id_limit = 512;
    uint64_t seen[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < count; ++i) {
        const int32_t e = ids[i];
        h = (h ^ (uint64_t) (uint32_t) e) * 1099511628211ull;
        if (e >= 0 && e < id_limit)
            seen[(unsigned) e >> 6] |= 1ull << ((unsigned) e & 63);
    }
    int distinct = 0;
    for (uint64_t w : seen)
        while (w != 0) { distinct += (int) (w & 1u); w >>= 1; }
    return {h, distinct};
}

}
