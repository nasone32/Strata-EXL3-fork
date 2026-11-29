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

// Wall time a dense round trip spends enqueueing work (transfers plus kernel
// launches) versus blocking on the stream sync, which also covers kernel
// execution. The two slots never overlap and add up to the call's wall time.
struct GemvStats {
    std::atomic<int64_t> dispatch{0}, wait{0};
    std::atomic<uint64_t> calls{0};
    int64_t total() const {
        return dispatch.load(std::memory_order_relaxed) + wait.load(std::memory_order_relaxed);
    }
};

// One dense projection for gemv_multi(): several requests share a single
// stream sync so the host pays one round trip instead of one per matrix.
struct GemvReq {
    const void* weights;      // packed Q8_0 (8), BF16 (30) or F32 (0) rows
    int type;
    int cols, rows, heads;
    const void* activation;   // Q8_0 blocks (type 8) or floats, per head/token
    float* out;
    int tokens;
};

// Dense weights keep the GGUF codes and scales; Q8_0 uses Strata's lossless
// two-plane layout on device. CPU and GPU share the Q8_0 activation bytes.
// BF16 uses FP32 activations on both.
class HipDense {
public:
    HipDense(int device, size_t weight_bytes);
    ~HipDense();
    const void* upload(const uint8_t* weights, size_t bytes);
    void gemv(const void* weights, int type, int cols, int rows, int heads,
              const void* activation, float* out, int tokens = 1, GemvStats* stats = nullptr);
    // Same per-row arithmetic as gemv(); the requests are enqueued back to
    // back and waited on once. Outputs match the separate calls bit for bit.
    void gemv_multi(const GemvReq* requests, int count, GemvStats* stats = nullptr);
    // Shared-FFN chain on one device: gate|up GEMV, SwiGLU with an optional
    // clamp, Q8_0 activation quantizer and the down GEMV, with the gate/up
    // and intermediate tensors staying in VRAM. One H2D and one D2H.
    void ffn_chain(const void* gate, const void* up, const void* down, int cols, int inter,
                   const void* x_q8, float* y, float clamp, GemvStats* stats = nullptr);
    void experts_begin(const ExpertWeights* weights, int count, const void* q8k);
    const float* experts_gate_up();
    void experts_down(const void* intermediates, int count);
    const float* experts_finish();
    void fast_experts_begin(const ExpertRoute* routes, int count, const float* activations, int tokens, float clamp);
    const float* fast_experts_finish();
    // Route the wall time of the expert round trips into one bucket.
    void set_expert_stats(GemvStats* stats);
    size_t free_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// Synthetic-weight checks of the decode kernels without a model file:
// gemv_multi matches gemv bit for bit, ffn_chain matches the host reference
// (bar the device sigmoid's last ulp), and every output is finite.
bool hip_self_test(int device);

} // namespace strata::hy4
