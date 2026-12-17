#pragma once

#include <cstdint>

namespace strata::kernels {

struct FusedGrArgs {
    const float* R = nullptr;
    float* R_out = nullptr;
    bool apply = false;
    const float* bo_prev = nullptr;
    const float* inj_prev = nullptr;
    const float* w_norm = nullptr;
    const uint16_t* w_down = nullptr;
    const uint16_t* w_up = nullptr;
    const uint16_t* w_inject = nullptr;
    float eps = 1e-6f;
    float* lo = nullptr;
    float* rs = nullptr;
    float* inject_out = nullptr;
    float* mixed = nullptr;
    const uint8_t* q8_down = nullptr;
    const uint8_t* q8_up = nullptr;
    const uint8_t* q8_inject = nullptr;
    uint8_t* q8_mixed = nullptr;
    unsigned* q8_cnt = nullptr;
    float* tap_out = nullptr;
};

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr);
void fused_gr_read(const FusedGrArgs& a, void* stream);
void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream);
void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream);

constexpr int kFusedGrMaxT = 8;
bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                         unsigned long long* stamp_buf = nullptr, int stamp_i0 = 0);

void fused_gr_set_fast(int on);
void fused_gr_check();
int fused_gr_variant();

}
