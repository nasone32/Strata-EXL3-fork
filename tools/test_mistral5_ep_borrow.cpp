#include "../src/mistral5/m5_ep_borrow.hpp"
#include <cassert>

int main() {
    using strata::mistral5::plan_ep_borrow;
    constexpr size_t slot = 2575360, rank = 28 * slot;
    const size_t base[] = {1000, 2000}, perm[] = {512, 256};
    size_t cap[] = {base[0] + perm[0] + 216 * rank, base[1] + perm[1] + 296 * rank};
    size_t full[] = {perm[0] + 25 * 26 * slot + 1, perm[1] + 19 * 26 * slot};
    auto plan = [&] { return plan_ep_borrow(28, 512, slot, base, cap, perm, full); };
    auto p = plan();
    assert(p.cut == 216 && p.width[0] == 26 && p.width[1] == 19);
    for (int d : {0, 1}) {
        assert(p.arena[d] == cap[d]);
        assert(perm[d] + p.payload[d] >= full[d] + 2 * p.stripe[d]);
    }
    --cap[1];
    assert(!plan().cut);
    cap[0] += rank;
    assert(plan().cut == 217);
    full[1] = perm[1] + 295 * 26 * slot + 1;
    assert(!plan().cut);
    full[1] = perm[1] + 1;
    cap[0] += 512 * rank;
    assert(plan().cut == 511);
    assert(!plan_ep_borrow(2, 512, slot, base, cap, perm, full).cut);
    assert(!plan_ep_borrow(28, 512, SIZE_MAX, base, cap, perm, full).cut);
    assert(!plan_ep_borrow(28, 512, 0, base, cap, perm, full).cut);
}
