#pragma once
#include <cstdint>

namespace strata::kernels {
void native_router_set_enabled(bool enabled);
bool native_router_enabled();

void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
bool native_router_topk_supported(int n_expert, int k);
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream);
bool native_router_topk_norm_supported(int n_expert, int k, int k_norm);
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream,
                        int k_norm);
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
}
