#pragma once

#include <cstdint>

namespace strata::kernels {

bool mimo_router_supported(int n_expert, int k);

void mimo_router_route(const void* router, const void* x, const void* e_score, int32_t* ids, float* weights,
                       int rows, int n_embd, int n_expert, int k, void* stream);

void mimo_router_route_decode(const void* router, const void* x, const void* e_score, float* scores,
                              int32_t* ids, float* weights, int n_embd, int n_expert, int k, void* stream);

void mimo_router_route_window(const void* router, const void* x, const void* e_score, float* scores,
                              int32_t* ids, float* weights, int rows, int n_embd, int n_expert, int k,
                              void* stream);

}
