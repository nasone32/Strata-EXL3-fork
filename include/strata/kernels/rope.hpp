#pragma once

#include <cstdint>

#include "strata/kernels/rope_scaling.hpp"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_ROPE_HD __host__ __device__
#else
#define STRATA_ROPE_HD
#endif

namespace strata::kernels {

STRATA_ROPE_HD inline void rope_neox_pair(float a, float b, float c, float s, float& oa, float& ob) {
    oa = a * c - b * s;
    ob = a * s + b * c;
}

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab);

void build_rope_table(int n_rot, const RopeScaling& scaling, int max_pos, float* cos_tab, float* sin_tab);

void rope_neox_apply(const float* x, float* out, int64_t rows, int head_dim, int n_rot, const float* cos_tab,
                     const float* sin_tab, const int* pos, void* stream);

}
