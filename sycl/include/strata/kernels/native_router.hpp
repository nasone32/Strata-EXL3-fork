#pragma once
#include <cstdint>

namespace strata::kernels {
void native_router_set_enabled(bool enabled);
bool native_router_enabled();

void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
void native_router_top10_multi_ne(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, void* stream);
}
