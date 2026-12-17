#pragma once

#include <cstdint>
#include <cstddef>

namespace strata::kernels {

void gr_set_fp32_activations(bool enabled);

void gr_set_native_mmvf(bool enabled);
bool gr_native_mmvf_enabled();

struct GrShapes {
    int64_t n_embd = 0;
    int64_t hc = 0;
    int64_t hc_lr = 0;
};

struct GrWorkspace {
    float* xn = nullptr;
    uint16_t* xq = nullptr;
    uint16_t* lq = nullptr;
    float* gated = nullptr;
    float* lo = nullptr;
    size_t bytes = 0;
};

size_t gr_workspace_init(const GrShapes& s, void* base, GrWorkspace& out);
inline size_t gr_workspace_bytes(const GrShapes& s) { GrWorkspace w; return gr_workspace_init(s, nullptr, w); }

void gr_read(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
             const uint16_t* w_inject, float eps, const GrShapes& s, const GrWorkspace& ws, float* mixed,
             float* inject, void* stream);

void gr_read_multi(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
                   const uint16_t* w_inject, float eps, const GrShapes& s, const GrWorkspace& ws,
                   float* xn_multi, float* lo_multi, float* gated_multi, float* mixed, float* inject,
                   int n_tok, void* stream);

void gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
              void* stream);

void gr_write_multi(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
                    int n_tok, void* stream);

}
