#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

bool iq128_supported(int ggml_type) noexcept;
void iq128_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);

bool iq128_down_supported(int ggml_type) noexcept;
void iq128_down_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                     float* const* out, int r0, int r1);

void q8k_quant_avx1(const float* x, void* y, int64_t n);

}
