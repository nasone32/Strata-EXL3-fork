#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

bool kq256_supported(int ggml_type) noexcept;
void kq256_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
void kq256_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

void bf16_rows_dot(const uint16_t* w, int rows, int cols, const float* x, float* out);
void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out);

}
