#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace strata::hy4 {

struct ExpertWeights {
    const uint8_t* gate;
    const uint8_t* up;
    const uint8_t* down;
};
struct ExpertRoute {
    const uint8_t* blob;
    int token;
};

struct GemvStats {
    std::atomic<int64_t> dispatch{0}, wait{0};
    std::atomic<uint64_t> calls{0};
    int64_t total() const {
        return dispatch.load(std::memory_order_relaxed) + wait.load(std::memory_order_relaxed);
    }
};

struct GemvReq {
    const void* weights;
    int type;
    int cols, rows, heads;
    const void* activation;
    float* out;
    int tokens;
};

class HipDense {
public:
    HipDense(int device, size_t weight_bytes);
    ~HipDense();
    const void* upload(const uint8_t* weights, size_t bytes);
    void gemv(const void* weights, int type, int cols, int rows, int heads,
              const void* activation, float* out, int tokens = 1, GemvStats* stats = nullptr);
    void gemv_multi(const GemvReq* requests, int count, GemvStats* stats = nullptr);
    void ffn_chain(const void* gate, const void* up, const void* down, int cols, int inter,
                   const void* x_q8, float* y, float clamp, GemvStats* stats = nullptr);
    void experts_begin(const ExpertWeights* weights, int count, const void* q8k);
    const float* experts_gate_up();
    void experts_down(const void* intermediates, int count);
    const float* experts_finish();
    void fast_experts_begin(const ExpertRoute* routes, int count, const float* activations, int tokens, float clamp);
    const float* fast_experts_finish();
    void set_expert_stats(GemvStats* stats);
    size_t free_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

bool hip_self_test(int device);

}
