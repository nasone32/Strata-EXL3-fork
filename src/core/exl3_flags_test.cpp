#include "strata/core/exl3_flags.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int main() {
    using namespace strata::core;
    const char* exl3 = "STRATA_EXL3_TEST_SWITCH";
    const char* shared = "STRATA_TEST_SHARED_SWITCH";

    unset(exl3); unset(shared);
    CHECK(exl3_env(exl3, shared) == nullptr);
    CHECK(exl3_env(exl3) == nullptr);
    CHECK(exl3_env(nullptr, shared) == nullptr);
    put(shared, "1");
    CHECK(exl3_env(exl3, shared) != nullptr && std::string(exl3_env(exl3, shared)) == "1");
    put(exl3, "0");
    CHECK(exl3_env(exl3, shared) != nullptr && std::string(exl3_env(exl3, shared)) == "0");
    put(exl3, "2");
    CHECK(std::string(exl3_env(exl3, shared)) == "2");

    put(exl3, "");
    CHECK(std::string(exl3_env(exl3, shared)) == "1");
    put(shared, "");
    CHECK(exl3_env(exl3, shared) == nullptr);

    unset(exl3); unset(shared);
    CHECK(exl3_flag(exl3, shared, true));
    CHECK(!exl3_flag(exl3, shared, false));
    put(exl3, "0");
    CHECK(!exl3_flag(exl3, shared, true));
    CHECK(!exl3_flag(exl3, shared, false));
    put(exl3, "1");
    CHECK(exl3_flag(exl3, shared, false));
    put(exl3, "yes");
    CHECK(exl3_flag(exl3, shared, false));
    unset(exl3);
    put(shared, "0");
    CHECK(!exl3_flag(exl3, shared, true));
    put(shared, "1");
    CHECK(exl3_flag(exl3, shared, false));
    unset(shared);

    unset("STRATA_QFUSE"); unset("STRATA_MMVQ_BUNCH"); unset("STRATA_PF_GEMM");
    unset("STRATA_EXL3_QFUSE"); unset("STRATA_EXL3_MMVQ_BUNCH"); unset("STRATA_EXL3_PF_GEMM");
    {
        const auto set = apply_exl3_defaults();
        CHECK(set.size() == 3);
        CHECK(std::getenv("STRATA_QFUSE") != nullptr && std::string(std::getenv("STRATA_QFUSE")) == "1");
        CHECK(std::getenv("STRATA_MMVQ_BUNCH") != nullptr &&
              std::string(std::getenv("STRATA_MMVQ_BUNCH")) == "1");
        CHECK(apply_exl3_defaults().empty());
    }
    put("STRATA_QFUSE", "0");
    unset("STRATA_MMVQ_BUNCH");
    {
        const auto set = apply_exl3_defaults();
        CHECK(set.size() == 1);
        CHECK(std::string(std::getenv("STRATA_QFUSE")) == "0");
        CHECK(std::string(std::getenv("STRATA_MMVQ_BUNCH")) == "1");
    }
    put("STRATA_MMVQ_BUNCH", "0");
    CHECK(apply_exl3_defaults().empty());
    CHECK(std::string(std::getenv("STRATA_MMVQ_BUNCH")) == "0");
    put("STRATA_EXL3_QFUSE", "1");
    CHECK(apply_exl3_defaults().size() == 1);
    CHECK(std::string(std::getenv("STRATA_QFUSE")) == "1");
    put("STRATA_EXL3_QFUSE", "0");
    CHECK(apply_exl3_defaults().size() == 1);
    CHECK(std::string(std::getenv("STRATA_QFUSE")) == "0");
    put("STRATA_EXL3_PF_GEMM", "0");
    CHECK(apply_exl3_defaults().size() == 1);
    CHECK(std::string(std::getenv("STRATA_PF_GEMM")) == "0");
    unset("STRATA_QFUSE"); unset("STRATA_MMVQ_BUNCH"); unset("STRATA_PF_GEMM");
    unset("STRATA_EXL3_QFUSE"); unset("STRATA_EXL3_MMVQ_BUNCH"); unset("STRATA_EXL3_PF_GEMM");

    unset("STRATA_EXL3_RDNA"); unset("STRATA_EXL3_FUSE");
    unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    unset("STRATA_Q8_SPLIT_SUM");
    unset("STRATA_GR_DOWN_CACHED");
    unset("STRATA_EXL3_P2P_ORDERED_DMA");
    unset("STRATA_EXL3_P2P_PROTECT_PROMOS");
    CHECK(apply_exl3_fast_defaults(false).empty());
    CHECK(std::getenv("STRATA_EXL3_RDNA") == nullptr);
    CHECK(std::getenv("STRATA_SELECT_WMMA") == nullptr);
    put("STRATA_EXL3_WMMA", "0");
    put("STRATA_EXL3_PRIMARY_MULTIROW", "0");
    const auto fast = apply_exl3_fast_defaults(true);
    CHECK(!fast.empty());
    CHECK(std::string(std::getenv("STRATA_EXL3_RDNA")) == "1");
    CHECK(std::string(std::getenv("STRATA_EXL3_FUSE")) == "3");
    CHECK(std::string(std::getenv("STRATA_SELECT_WMMA")) == "1");
    CHECK(std::string(std::getenv("STRATA_SELECT_ALT_MIN_TOKENS")) == "28672");
    CHECK(std::string(std::getenv("STRATA_EXL3_WMMA")) == "0");
    CHECK(std::string(std::getenv("STRATA_EXL3_PRIMARY_MULTIROW")) == "0");
    CHECK(std::string(std::getenv("STRATA_EXL3_RESIDENT_DIRECT_DMA")) == "1");
    CHECK(apply_exl3_fast_defaults(true).empty());
    put("STRATA_SELECT_WMMA", "0");
    put("STRATA_SELECT_ALT_MIN_TOKENS", "0");
    (void)apply_exl3_fast_defaults(true);
    CHECK(std::string(std::getenv("STRATA_SELECT_WMMA")) == "0");
    CHECK(std::string(std::getenv("STRATA_SELECT_ALT_MIN_TOKENS")) == "0");
    unset("STRATA_EXL3_PREFILL_INDEXED_BATCH");
    unset("STRATA_PF_QSA_SPLIT_NORM");
    unset("STRATA_EXL3_PEER_DEVICE_OUT");
    unset("STRATA_EXL3_PEER_PREFILL_BORROW");
    unset("STRATA_EXL3_PEER_ARENA");
    put("STRATA_GDN_PP", "0");
    CHECK(apply_exl3_fast_defaults(false, true).empty());
    CHECK(std::getenv("STRATA_EXL3_PREFILL_INDEXED_BATCH") == nullptr);
    CHECK(apply_exl3_fast_defaults(true, false).empty());
    CHECK(std::getenv("STRATA_PF_QSA_SPLIT_NORM") == nullptr);
    CHECK(!apply_exl3_fast_defaults(true, true).empty());
    const char* indexed = exl3_env("STRATA_EXL3_PREFILL_INDEXED_BATCH");
    const char* split_norm = exl3_env("STRATA_PF_QSA_SPLIT_NORM");
    CHECK(indexed && std::string(indexed) == "1");
    CHECK(split_norm && std::string(split_norm) == "1");
    CHECK(std::getenv("STRATA_EXL3_PEER_ARENA") != nullptr &&
          std::string(std::getenv("STRATA_EXL3_PEER_ARENA")) == "1");
    CHECK(std::string(std::getenv("STRATA_GDN_PP")) == "0");
    CHECK(std::getenv("STRATA_EXL3_PEER_DEVICE_OUT") == nullptr);
    CHECK(std::getenv("STRATA_EXL3_PEER_PREFILL_BORROW") == nullptr);

    unset("STRATA_EXL3_PEER_ARENA");
    put("STRATA_EXL3_PEER_PREFILL_BORROW", "400");
    (void)apply_exl3_fast_defaults(true, true);
    CHECK(std::getenv("STRATA_EXL3_PEER_ARENA") == nullptr);
    unset("STRATA_EXL3_PEER_PREFILL_BORROW");
    CHECK(std::getenv("STRATA_QWEN_BAND8") == nullptr);
    CHECK(std::getenv("STRATA_EXL3_RESIDENT") == nullptr);
    CHECK(std::getenv("STRATA_EXL3_CPU_TIER") == nullptr);
    CHECK(!exl3_env("STRATA_Q8_SPLIT_SUM") && !exl3_env("STRATA_GR_DOWN_CACHED"));
    using Model = strata::core::Exl3RdnaModel;
    using strata::core::exl3_rdna_updates;
    using strata::core::exl3_balance_requested;
    unset("STRATA_EXL3_RDNA_FAST");
    CHECK(exl3_rdna_updates(true) && !exl3_rdna_updates(false));
    CHECK(exl3_balance_requested(-1) && !exl3_balance_requested(0));
    CHECK(exl3_balance_requested(-2) && exl3_balance_requested(50));
    put("STRATA_EXL3_RDNA_FAST", "0");
    CHECK(!exl3_rdna_updates(true) && !exl3_balance_requested(-1));
    CHECK(exl3_balance_requested(-2) && exl3_balance_requested(30));
    put("STRATA_EXL3_RDNA_FAST", "1");
    CHECK(!exl3_rdna_updates(false) && exl3_rdna_updates(true));
    CHECK(exl3_balance_requested(-1) && !exl3_balance_requested(0));
    unset("STRATA_EXL3_RDNA_FAST");
    CHECK(apply_exl3_fast_defaults(false, false, Model::Qwen4).empty());
    CHECK(apply_exl3_fast_defaults(true, false, Model::Qwen4).size() == 2);
    (void)apply_exl3_fast_defaults(true, true, Model::Qwen4);
    CHECK(exl3_flag("STRATA_Q8_SPLIT_SUM", nullptr, false));
    CHECK(exl3_flag("STRATA_GR_DOWN_CACHED", nullptr, false));
    CHECK(apply_exl3_fast_defaults(true, false, Model::Qwen38).empty());
    CHECK(!exl3_env("STRATA_EXL3_P2P_ORDERED_DMA") && !exl3_env("STRATA_EXL3_P2P_PROTECT_PROMOS"));
    (void)apply_exl3_fast_defaults(true, true, Model::Qwen38);
    for (const char* key : {"STRATA_Q8_SPLIT_SUM", "STRATA_GR_DOWN_CACHED",
                            "STRATA_EXL3_P2P_ORDERED_DMA", "STRATA_EXL3_P2P_PROTECT_PROMOS"}) {
        CHECK(exl3_flag(key, nullptr, false));
        put(key, "0");
        (void)apply_exl3_fast_defaults(true, true, Model::Qwen38);
        (void)apply_exl3_fast_defaults(true, true, Model::Qwen4);
        CHECK(!exl3_flag(key, nullptr, true));
    }
    std::printf(fails ? "exl3_flags_test: %d FAILED\n" : "exl3_flags_test: OK\n", fails);
    return fails ? 1 : 0;
}
