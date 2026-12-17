#include "strata/program/split_ring.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strata::program;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::printf("split_ring_test FAIL line %d: %s\n", __LINE__, #cond);           \
            return 1;                                                                     \
        }                                                                                 \
        ++checks;                                                                         \
    } while (0)

static std::vector<uint64_t> make_offsets(int64_t slots) {
    std::vector<uint64_t> off((size_t) slots + 1, 0);
    for (int64_t i = 0; i < slots; ++i) off[(size_t) i + 1] = off[(size_t) i] + 2400000ull + (uint64_t) (i % 13) * 100000ull;
    return off;
}

int main() {
    int checks = 0;

    CHECK(split_ring_slots(nullptr, 0.9) == 96);
    CHECK(split_ring_slots(nullptr, 0.75) == 96);
    CHECK(split_ring_slots(nullptr, 0.74) == 0);
    CHECK(split_ring_slots("384", 0.9) == 384);
    CHECK(split_ring_slots("384", 0.1) == 384);
    CHECK(split_ring_slots("512", 0.9) == 512);
    CHECK(split_ring_slots("0", 0.9) == 0);
    CHECK(split_ring_slots("-3", 0.9) == 0);
    CHECK(split_ring_slots("junk", 0.9) == 0);

    CHECK(split_lend_slots(1000, 1000 * 100, nullptr, 100, 0) == 0);
    CHECK(split_lend_slots(1000, 1000 * 100, nullptr, 100, 1) == 1);
    CHECK(split_lend_slots(1000, 1000 * 100, nullptr, 100, 100) == 1);
    CHECK(split_lend_slots(1000, 1000 * 100, nullptr, 100, 101) == 2);
    CHECK(split_lend_slots(1000, 0, nullptr, 0, 500) == 0);
    {
        const std::vector<uint64_t> off = make_offsets(50);
        const int64_t bytes = (int64_t) off.back();
        CHECK(split_lend_slots(50, bytes, off.data(), 3600000, 0) == 0);
        const uint64_t last = off[50] - off[49];
        CHECK(split_lend_slots(50, bytes, off.data(), 3600000, last) == 1);
        CHECK(split_lend_slots(50, bytes, off.data(), 3600000, last + 1) == 2);
        CHECK(split_lend_slots(50, bytes, off.data(), 3600000, off[50]) == 50);
        CHECK(split_lend_slots(50, bytes, off.data(), 3600000, off[50] + 1) == 50);
    }

    {
        const int64_t slots = 6000;
        const std::vector<uint64_t> off = make_offsets(slots);
        const int64_t bytes = (int64_t) off.back();
        const uint64_t max_blob = 3600000, buffers = 3000ull << 20;
        auto need = [&](int ring) { return buffers + (uint64_t) ring * max_blob; };
        auto lend = [&](int ring) { return split_lend_slots(slots, bytes, off.data(), max_blob, need(ring)); };

        const int default_ring = 96;
        const int ring = split_ring_slots("384", 0.9);
        const int64_t borrowed = lend(ring);
        const int64_t kept_old_order = lend(default_ring);
        const int64_t kept_new_order = lend(split_ring_slots("384", 0.9));
        CHECK(kept_old_order < borrowed);
        CHECK(kept_new_order == borrowed);
        CHECK(lend(split_ring_slots(nullptr, 0.5) > 0 ? split_ring_slots(nullptr, 0.5) : default_ring) ==
              kept_old_order);
        CHECK(lend(96) <= lend(256) && lend(256) <= lend(384) && lend(384) <= lend(512));
    }

    std::printf("split_ring_test OK (%d checks)\n", checks);
}
