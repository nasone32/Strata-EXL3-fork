#pragma once

#include <cstdlib>

namespace strata::program::draft_kv {

inline bool split_env_on(const char* value) { return value != nullptr && std::atoi(value) != 0; }

struct Plan {
    bool try_batched = false;
    const char* why = nullptr;
};

inline Plan plan(bool use_mtp, bool multi_gpu, bool split_env, bool has_native_embed) {
    Plan p;
    if (!use_mtp) return p;
    if (!multi_gpu) {
        p.try_batched = true;
        return p;
    }
    if (!split_env) return p;
    if (!has_native_embed) {
        p.why = "the split's last stage has no GGUF-form token embedding table (not --native)";
        return p;
    }
    p.try_batched = true;
    return p;
}

}
