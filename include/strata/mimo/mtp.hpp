#include "strata/artifact/mimo_pack.hpp"
#include "strata/core/mimo_geometry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::prefill {
class Gemm;
}

namespace strata::mimo {

class MimoMtp {
public:
    MimoMtp() = default;
    ~MimoMtp();
    MimoMtp(const MimoMtp&) = delete;
    MimoMtp& operator=(const MimoMtp&) = delete;

    bool init(const core::MimoGeometry& g, const MimoPack* pack, int device, int64_t capacity, int max_rows,
              void* stream, std::string& err);

    bool catch_up(const int32_t* tokens, const float* hidden_rows, int n, int64_t pos0, std::string& err);

    bool head_forward(int head, const int32_t* tokens, const float* hidden_rows, int rows, int64_t pos0,
                      bool kv_only, std::string& err);

    void rewind(int64_t len);

    bool draft(const int32_t* anchor_token, const float* anchor_hidden, int64_t anchor_pos, int32_t out_ids[3],
               std::string& err);

    const float* head_state(int head) const { return head_out_ + (size_t) head * max_rows_ * n_embd_; }
    const int32_t* draft_picks() const { return d_pick_; }

    int64_t committed() const { return committed_; }
    int64_t capacity() const { return capacity_; }
    int64_t n_embd() const { return n_embd_; }
    int64_t vocab() const { return n_vocab_; }
    int n_heads() const { return n_heads_; }
    int device() const { return device_; }
    void* stream() const { return stream_; }
    uint64_t vram_bytes() const { return vram_; }

private:
    bool proj(const void* w, const uint16_t* x16, float* y32, int rows, int n_out, int n_in, std::string& err);

    int64_t n_embd_ = 0, n_vocab_ = 0, inter_ = 0;
    int64_t capacity_ = 0, max_rows_ = 0, committed_ = 0;
    int n_heads_ = 0, n_q_ = 0, n_kv_ = 0, n_rot_ = 0, window_ = 0, hd_qk_ = 0, hd_v_ = 0;
    double theta_ = 0.0, sm_scale_ = 0.0, eps_ = 0.0;
    int device_ = -1;
    void* stream_ = nullptr;
    const MimoPack* pack_ = nullptr;
    prefill::Gemm* gemm_ = nullptr;

    uint16_t* kv_ = nullptr;
    int64_t head_kv_stride_ = 0, plane_kv_stride_ = 0;

    float *eh32_ = nullptr, *x32_ = nullptr, *t32_ = nullptr;
    float *q32_ = nullptr, *k32_ = nullptr, *v32_ = nullptr, *attn32_ = nullptr;
    float *g32_ = nullptr, *u32_ = nullptr, *head_out_ = nullptr, *logits_ = nullptr;
    uint16_t *eh16_ = nullptr, *t16_ = nullptr, *q16_ = nullptr, *k16_ = nullptr, *v16_ = nullptr;
    uint16_t *attn16_ = nullptr, *act16_ = nullptr;
    int64_t* d_pos_ = nullptr;
    int* d_len_ = nullptr;
    int32_t* d_pick_ = nullptr;

    std::vector<void*> owned_;
    uint64_t vram_ = 0;
};

}
