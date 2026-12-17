#include <cstdio>

#include "strata/platform/host_limits.hpp"

using namespace strata::platform::host_limits;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(auto_chunk_cap(true, true) == 6144);
    CHECK(auto_chunk_cap(true, true) < 8192);
    CHECK(auto_chunk_cap(false, true) == 0);
    CHECK(auto_chunk_cap(true, false) == 0);
    CHECK(auto_chunk_cap(false, false) == 0);
    CHECK(warn_user_chunk(true, false, 8192));
    CHECK(warn_user_chunk(true, false, 16384));
    CHECK(!warn_user_chunk(true, false, 7500));
    CHECK(!warn_user_chunk(true, true, 8192));
    CHECK(!warn_user_chunk(false, false, 8192));
    const uint64_t G = 1ull << 30;
    CHECK(!commit_verdict(90 * G, 188 * G, 10 * G, 4 * G).warn);
    CHECK(!commit_verdict(14 * G, 96 * G, 10 * G, 4 * G).warn);
    const CommitVerdict v = commit_verdict(6 * G, 96 * G, 10 * G, 4 * G);
    CHECK(v.warn);
    CHECK(v.text.find("1607") != std::string::npos);
    CHECK(!commit_verdict(0, 0, 10 * G, 4 * G).warn);
    if (failed == 0) std::printf("host_limits_test: ok\n");
    return failed ? 1 : 0;
}
