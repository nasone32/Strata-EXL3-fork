#include "strata/core/route_digest.hpp"

#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using strata::core::route_digest;

    {
        const int32_t none[] = {0};
        CHECK(route_digest(none, 0).fnv == 1469598103934665603ull);
        CHECK(route_digest(none, 0).distinct == 0);
        const int32_t x[] = {1, 2, 3};
        CHECK(route_digest(x, 3).fnv == route_digest(x, 3).fnv);
    }
    {
        std::vector<int32_t> ids(4096);
        for (int i = 0; i < 256; ++i) ids[(size_t) i] = 7;
        for (size_t i = 256; i < ids.size(); ++i) ids[i] = (int32_t) ((i - 256) % 256);
        const auto d = route_digest(ids.data(), ids.size());
        CHECK(d.distinct == 256);
        const auto head = route_digest(ids.data(), 256);
        CHECK(head.distinct == 1);
        std::vector<int32_t> tail(ids.begin() + 256, ids.end());
        CHECK(route_digest(tail.data(), 256).distinct == 256);
        CHECK(d.fnv != head.fnv);
    }
    {
        std::vector<int32_t> ids;
        for (int round = 0; round < 8; ++round)
            for (int e = 0; e < 512; ++e) ids.push_back(e);
        CHECK(route_digest(ids.data(), ids.size(), 512).distinct == 512);
        CHECK(route_digest(ids.data(), ids.size(), 256).distinct == 256);
        const int32_t wide[] = {5, 600, -3, 511, 512, 5};
        const auto w = route_digest(wide, 6, 512);
        CHECK(w.distinct == 2);
        const int32_t reordered[] = {511, 5, 600, -3, 512, 5};
        CHECK(route_digest(reordered, 6, 512).fnv != w.fnv);
        CHECK(route_digest(reordered, 6, 512).distinct == w.distinct);
        const int32_t wide2[] = {5, 601, -3, 511, 512, 5};
        CHECK(route_digest(wide2, 6, 512).fnv != w.fnv);
    }

    if (fails == 0) std::printf("route_digest_test PASS\n");
    else std::printf("route_digest_test FAIL (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}
