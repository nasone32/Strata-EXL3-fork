#pragma once

#include <cstdint>

namespace strata::kernels {

void embedding_gather(const uint8_t* codes, const float* scales, const float* offsets,
                      int64_t n, int code_bits, int code_bias, int group_elems,
                      float* out, void* stream);

void gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens,
              int64_t h_v, void* stream);

void scale_inplace(float* x, int64_t n, float s, void* stream);
void add_inplace(float* dst, const float* src, int64_t n, void* stream);

void f32_to_f16_bulk(const float* x, uint16_t* y, int64_t n, void* stream);

void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream);

void silu_inplace(float* x, int64_t n, void* stream);

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream);

void doorbell_ring(uint32_t* d_seq, void* stream);

void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, void* stream);

void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream);
void scatter_rows_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width, void* stream);
void copy_rows_from_mapped(float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                           const int32_t* count, void* stream);
void copy_rows_from_mapped_after(const uint32_t* flag, uint32_t value, float* dst, const float* src, int64_t rows,
                                 int64_t width, const int32_t* hit_rows, const int32_t* count, void* stream);

void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream);
void doorbell_publish_value(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k,
                            float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq, uint32_t value,
                            void* stream);
void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k,
                          float* x_out, int32_t* ids_out, uint32_t* d_seq, void* stream);
void doorbell_plain_payload(bool on);

bool doorbell_payload_ready(const uint32_t* h_seq, const float* h_x, int64_t n, const int32_t* h_ids,
                            const float* h_weights, int64_t k, uint32_t want);
bool doorbell_wait_payload(const uint32_t* h_seq, const float* h_x, int64_t n, const int32_t* h_ids,
                           const float* h_weights, int64_t k, uint32_t want, int timeout_ms = 2000);

void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream);
struct MappedCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    int64_t words = 0;
};
void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream);

}
