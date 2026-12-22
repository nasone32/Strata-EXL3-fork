#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

inline const char* exl3_env(const char* exl3_name, const char* shared_name = nullptr) {
    if (exl3_name != nullptr) {
        if (const char* v = std::getenv(exl3_name); v != nullptr && v[0] != '\0') return v;
    }
    if (shared_name != nullptr) {
        if (const char* v = std::getenv(shared_name); v != nullptr && v[0] != '\0') return v;
    }
    return nullptr;
}

inline bool exl3_flag(const char* exl3_name, const char* shared_name, bool default_on) {
    const char* v = exl3_env(exl3_name, shared_name);
    return v == nullptr ? default_on : v[0] != '0';
}

inline std::vector<std::string> apply_exl3_defaults() {
    static const std::pair<const char*, const char*> table[] = {
        {"STRATA_EXL3_QFUSE", "STRATA_QFUSE"},
        {"STRATA_EXL3_MMVQ_BUNCH", "STRATA_MMVQ_BUNCH"},
        {"STRATA_EXL3_PF_GEMM", "STRATA_PF_GEMM"},
    };
    std::vector<std::string> set;
    for (const auto& [scoped, shared] : table) {
        const char* resolved = exl3_env(scoped, shared);
        const std::string value = resolved ? resolved : "1";
        const char* current = std::getenv(shared);
        if (current && value == current) continue;
#if defined(_WIN32)
        _putenv_s(shared, value.c_str());
#else
        setenv(shared, value.c_str(), 1);
#endif
        set.emplace_back(shared);
    }
    return set;
}

enum class Exl3RdnaModel { Other, Qwen38, Qwen4 };

inline bool exl3_rdna_updates(bool compatible) {
    return compatible && exl3_flag("STRATA_EXL3_RDNA_FAST", nullptr, true);
}

inline bool exl3_balance_requested(int mode) {
    return mode != 0 && (mode != -1 || exl3_flag("STRATA_EXL3_RDNA_FAST", nullptr, true));
}

inline std::vector<std::string> apply_exl3_fast_defaults(bool rdna34, bool native_serial = false,
                                                        Exl3RdnaModel model = Exl3RdnaModel::Other) {
    std::vector<std::string> changed;
    if (!rdna34) return changed;
    const std::pair<const char*, const char*> defaults[] = {
        {"STRATA_EXL3_RDNA", "1"}, {"STRATA_EXL3_FUSE", "3"},
        {"STRATA_EXL3_WMMA", "1"}, {"STRATA_WMMA_GEMM", "1"},
        {"STRATA_HIP_WMMA", "1"}, {"STRATA_EXL3_RDNA_NATIVE", "1"},
        {"STRATA_SELECT_WMMA", "1"}, {"STRATA_SELECT_ALT_MIN_TOKENS", "28672"},
        {"STRATA_EXL3_NATIVE_GROUPED", "1"}, {"STRATA_EXL3_NATIVE_GROUPED_K5", "1"},
        {"STRATA_EXL3_WMMA_STG_PAD", "1"},
        {"STRATA_EXL3_PRIMARY_MULTIROW", "auto"}, {"STRATA_EXL3_PEER_MULTIROW", "auto"},
        {"STRATA_EXL3_PEER_MULTIROW_FRAC", "1"},
        {"STRATA_EXL3_P2P_INLINE_HITS", "auto"},
        {"STRATA_EXL3_PEER_ADAPT", "auto"},
        {"STRATA_EXL3_COLD_ADAPT", "1"},
        {"STRATA_EXL3_PEER_GRAPH", "1"},
        {"STRATA_EXL3_CONTIGUOUS_SCRATCH", "1"},
        {"STRATA_EXL3_PEER_PF_ASYNC", "1"},
        {"STRATA_EXL3_PEER_PF_BALANCE", "1"},
        {"STRATA_EXL3_NONTEMPORAL", "1"},
        {"STRATA_EXL3_SINGLETON_GROUPED", "1"},
        {"STRATA_EXL3_SKIP_EMPTY_STAGE", "1"},
        {"STRATA_DF2_MIN_P", "0.25"},
        {"STRATA_DF2_GUMBEL", "1"},
        {"STRATA_GDN_WY", "1"},
        {"STRATA_EXL3_PF_FUSE", "1"},
        {"STRATA_GDN_SPLIT", "1"},
        {"STRATA_GDN_QUAD", "2"},
        {"STRATA_QSA_FUSE", "1"},
        {"STRATA_EXL3_EXPERT_BATCH", "1"}, {"STRATA_EXL3_PEER_BATCH", "1"},
        {"STRATA_EXL3_RESIDENT_DIRECT_DMA", "1"},
        {"STRATA_EXL3_STAGE_INLINE", "2"},
        {"STRATA_CVEC_FUSE", "1"},
    };
    const std::pair<const char*, const char*> serial_prefill_defaults[] = {
        {"STRATA_EXL3_PF_SMALL_WMMA_SILU", "1"},
        {"STRATA_EXL3_PEER_SMALL_BATCH", "1"},
        {"STRATA_EXL3_PEER_DOWN_ACCUMULATE", "1"},
        {"STRATA_EXL3_PREFILL_INDEXED_BATCH", "1"},
        {"STRATA_GDN_CONVL2", "1"}, {"STRATA_GDN_HEAD", "1"}, {"STRATA_GDN_PP", "2"},
        {"STRATA_HC_NO_FLOAT_ATTN", "1"}, {"STRATA_PF_QSA_SPLIT_NORM", "1"},
        {"STRATA_HC_UPMIX", "1"}, {"STRATA_PF_HCDOWN", "1"}, {"STRATA_PF_PAD", "1"},
        {"STRATA_EXL3_PEER_PF_F16", "1"},
    };
    const auto set_default = [&](const char* key, const char* value) {
        if (exl3_env(key)) return;
#if defined(_WIN32)
        _putenv_s(key, value);
#else
        setenv(key, value, 1);
#endif
        changed.emplace_back(key);
    };
    for (const auto& [key, value] : defaults) set_default(key, value);
    if (model != Exl3RdnaModel::Other) {
        set_default("STRATA_Q8_SPLIT_SUM", "1");
        set_default("STRATA_GR_DOWN_CACHED", "1");
        if (native_serial && model == Exl3RdnaModel::Qwen38) {
            set_default("STRATA_EXL3_P2P_ORDERED_DMA", "1");
            set_default("STRATA_EXL3_P2P_PROTECT_PROMOS", "1");
        }
    }
    if (native_serial) {
        for (const auto& [key, value] : serial_prefill_defaults) set_default(key, value);
        const char* borrow_env = exl3_env("STRATA_EXL3_PEER_PREFILL_BORROW");
        if (!borrow_env || std::string(borrow_env) == "0")
            set_default("STRATA_EXL3_PEER_ARENA", "1");
    }
    return changed;
}

}
