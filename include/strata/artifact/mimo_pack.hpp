#pragma once

#include "strata/core/mimo_geometry.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata {

std::string mimo_expert_tensor(int layer, int expert, const char* proj);

struct MimoTrellis {
    void* trellis = nullptr;
    void* suh = nullptr;
    void* svh = nullptr;
    int ki = 0, nj = 0, bits = 0, cb = 2, frac = 0;
    bool valid() const { return trellis != nullptr; }
};

struct MimoQ8 {
    void* w = nullptr;
    bool valid() const { return w != nullptr; }
};

struct MimoPack {
    struct LayerDense {
        void* q = nullptr;
        void* k = nullptr;
        void* v = nullptr;
        void* o = nullptr;
        void* router = nullptr;
        void* e_score = nullptr;
        void* sink = nullptr;
        void* norm_attn = nullptr;
        void* norm_mlp = nullptr;
        void* ffn_gate = nullptr;
        void* ffn_up = nullptr;
        void* ffn_down = nullptr;
        MimoTrellis tq, tk, tv, to, tffn_gate, tffn_up, tffn_down;
        MimoQ8 q8q, q8k, q8v, q8o;
    };
    std::vector<LayerDense> layers;

    struct MtpHead {
        void* eh = nullptr;
        void* q = nullptr;
        void* k = nullptr;
        void* v = nullptr;
        void* o = nullptr;
        void* hnorm = nullptr;
        void* enorm = nullptr;
        void* norm_attn = nullptr;
        void* norm_mlp = nullptr;
        void* norm_final = nullptr;
        void* mlp_gate = nullptr;
        void* mlp_up = nullptr;
        void* mlp_down = nullptr;
        void* sink = nullptr;
    };
    std::vector<MtpHead> mtp;

    void* embed = nullptr;
    void* lm_head = nullptr;
    void* norm_final = nullptr;
    MimoTrellis tlm;
    MimoQ8 lm_q8;

    uint64_t vram_bytes = 0;
};

struct MimoInventory {
    int layers = 0;
    int moe_layers = 0;
    int experts_per_moe_layer = 0;
    int mtp_layers = 0;
    std::vector<int> trellis_k_counts;
    std::vector<int> expert_k_counts;
    std::string summary() const;
};

bool mimo_validate_checkpoint(const std::string& exl3_dir, const core::MimoGeometry& g,
                              MimoInventory* inventory, std::string& error);

std::unique_ptr<MimoPack> mimo_pack_build(const std::string& exl3_dir, const core::MimoGeometry& g,
                                          int device, std::string& error,
                                          void (*progress)(const char*) = nullptr,
                                          MimoInventory* inventory = nullptr);

}
