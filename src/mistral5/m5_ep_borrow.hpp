#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::mistral5 {

struct EpBorrowPlan {
    int cut = 0;
    int width[2] = {};
    size_t stripe[2] = {};
    size_t payload[2] = {};
    size_t arena[2] = {};
};

inline EpBorrowPlan plan_ep_borrow(int layers, int experts, size_t slot,
                                   const size_t base[2], const size_t cap[2],
                                   const size_t permanent[2], const size_t full[2]) {
    EpBorrowPlan plan;
    if (layers <= 2 || experts < 2 || !slot ||
        slot > SIZE_MAX / size_t(layers) / size_t(experts)) return {};
    const size_t rank = size_t(layers) * slot;
    int room[2];
    for (int d = 0; d < 2; ++d) {
        if (base[d] > cap[d] || permanent[d] > cap[d] - base[d] ||
            full[d] <= permanent[d]) return {};
        room[d] = int(std::min<size_t>(experts, (cap[d] - base[d] - permanent[d]) / rank));
        const size_t width = 1 + (full[d] - permanent[d] - 1) / (size_t(layers - 2) * slot);
        if (width > size_t(room[d])) return {};
        plan.width[d] = int(width);
        plan.stripe[d] = width * slot;
        plan.payload[d] = plan.stripe[d] * layers;
    }
    plan.cut = std::min(room[0], experts - plan.width[1]);
    if (plan.cut < plan.width[0] || experts - plan.cut > room[1]) return {};
    plan.arena[0] = base[0] + permanent[0] + rank * plan.cut;
    plan.arena[1] = base[1] + permanent[1] + rank * (experts - plan.cut);
    return plan;
}

}
