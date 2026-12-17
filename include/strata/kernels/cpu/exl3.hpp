#pragma once

#include <cstdint>

namespace strata::kernels::cpu {

enum class Exl3Codebook : int { ThreeInst = 0, Mcg = 1, Mul1 = 2 };

void exl3_codebook_lut(Exl3Codebook cb, uint16_t* lut);

void exl3_decode_tile(const uint16_t* trellis_words, int bits, const uint16_t* lut,
                      uint16_t* out_row_major, int frac = 0);

void exl3_decode_weight_hat(const uint16_t* trellis, int ki, int nj, int bits, Exl3Codebook cb,
                            uint16_t* out, int frac = 0);

void exl3_reconstruct_weight(const uint16_t* trellis, int ki, int nj, int bits, Exl3Codebook cb,
                             const uint16_t* suh, const uint16_t* svh, uint16_t* out, int frac = 0);

void exl3_folded_gemv(const uint16_t* trellis, int ki, int nj, int bits, Exl3Codebook cb,
                      const uint16_t* suh, const uint16_t* svh, const uint16_t* x, int tokens,
                      float* y, int frac = 0);

void exl3_ngram_decode_row(const uint16_t* ring, int K, const uint16_t* lut, int dim,
                           const float* bias, float* out);

}
