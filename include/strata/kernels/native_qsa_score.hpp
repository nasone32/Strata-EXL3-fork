#pragma once
#include "strata/kernels/qsa.hpp"

namespace strata::kernels {

void native_qsa_score_set_enabled(bool enabled);
bool native_qsa_score_enabled();

void native_qsa_score(const float* pooled, const float* query, const float* block_bias,
                      const QsaShapes& shapes, const int32_t* step,
                      int64_t max_blocks, int64_t max_cells,
                      float* cell_scores, void* stream);

}
