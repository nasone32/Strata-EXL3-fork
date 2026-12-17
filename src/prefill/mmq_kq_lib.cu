#include "common.cuh"
#include "mmq.cuh"

#include "strata/prefill/mmq_kq_abi.hpp"

#include <mutex>

#if defined(_WIN32)
#define STRATA_KQ_EXPORT extern "C" __declspec(dllexport)
#else
#define STRATA_KQ_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
std::mutex g_mu;
ggml_backend_cuda_context* g_ctx[GGML_CUDA_MAX_DEVICES] = {};

ggml_backend_cuda_context* ctx_for(int dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_ctx[dev] == nullptr) g_ctx[dev] = new ggml_backend_cuda_context(dev);
    return g_ctx[dev];
}
}

STRATA_KQ_EXPORT int strata_kq_abi() { return STRATA_KQ_ABI_VERSION * 100000 + (int) sizeof(mmq_args); }

STRATA_KQ_EXPORT int strata_kq_init(int device) {
    cudaError_t e = cudaSetDevice(device);
    if (e == cudaSuccess) e = cudaFree(nullptr);
    return (int) e;
}

STRATA_KQ_EXPORT int strata_kq_run(int device, int type, const void* args, void* stream) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return -1;
    if (cudaSetDevice(device) != cudaSuccess) return (int) cudaGetLastError();
    ggml_backend_cuda_context& ctx = *ctx_for(device);
    const mmq_args& a = *(const mmq_args*) args;
    const cudaStream_t s = (cudaStream_t) stream;
    switch ((ggml_type) type) {
        case GGML_TYPE_Q4_K: mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, a, s); break;
        case GGML_TYPE_Q5_K: mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, a, s); break;
        case GGML_TYPE_Q5_1: mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, a, s); break;
        case GGML_TYPE_Q6_K: mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, a, s); break;
        default: return -1;
    }
    return (int) cudaGetLastError();
}
