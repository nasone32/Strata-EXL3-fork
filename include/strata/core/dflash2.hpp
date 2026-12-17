#pragma once
#include <cstdlib>

#include "strata/core/session.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;
struct WeightTable;

class Dflash2Drafter {
public:
    static constexpr int kRows = 8;
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kRing2048 = 2048;
    static constexpr int kRing = 2064;

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    bool load(const std::string& dir, int device, std::string& err);
    bool bind(const WeightTable& wt, const NativeHead* head, std::string& err);

    void reset();
    bool begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold);
    bool begin_request(const int64_t* ids, int64_t n, int64_t resume, bool* cold) {
        std::vector<int32_t> narrow(ids, ids + n);
        return begin_request(narrow.data(), n, resume, cold);
    }
    void note_rows(const int32_t* toks, int64_t n, int64_t pos0);
    void note_rows(const int64_t* toks, int64_t n, int64_t pos0) {
        std::vector<int32_t> narrow(toks, toks + n);
        note_rows(narrow.data(), n, pos0);
    }
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err);

    bool prepare(const float* taps_dev, std::string& err);

    void set_max_drafts(int n);

    void set_sampling(float temperature, uint64_t seed) {
        sample_inv_temp_ = (temperature > 0.0f) ? (1.0f / temperature) : 0.0f;
        sample_seed_ = seed;
    }

    uint64_t vram_bytes() const { return vram_; }
    int64_t n_draft_vocab() const { return n_dvocab_; }
    int n_embd() const { return N_; }
    int mask_token() const { return mask_token_; }
    const std::vector<int>& tap_layers() const { return taps_; }
    double ms_draft = 0;
    int64_t rounds = 0;

private:
    struct Linear {
        const uint16_t* trellis = nullptr;
        const uint16_t* suh = nullptr;
        const uint16_t* svh = nullptr;
        int ki = 0, nj = 0;
    };
    struct Raw16 {
        const uint16_t* w = nullptr;
        int64_t rows = 0, cols = 0;
    };
    const Linear& lin(const std::string& name) const;
    const float* f32(const std::string& name) const;
    const Raw16& raw16(const std::string& name) const;
    void gemv_exl3(const Linear& m, const float* x, float* y, int rows, cudaStream_t cs);
    void gemv_exl3_pair(const Linear& a, const Linear& b, const float* x, float* ya, float* yb, int rows,
                        cudaStream_t cs, bool fuse_swiglu = false);
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope_ready = false);
    bool record_block(cudaStream_t cs, std::string& err, bool rope_ready = false);
    bool record_kv(int n, cudaStream_t cs, const float* hctx, const int32_t* pos, std::string& err);
    bool capture(int n, const float* taps, std::string& err);
    bool alloc(std::string& err);
    bool make_streams(std::string& err);

    int device_ = -1;
    cudaStream_t cs_ = nullptr;
    bool bound_ = false;
    uint64_t vram_ = 0;
    uint8_t* blob_ = nullptr;
    uint64_t blob_bytes_ = 0;
    std::vector<Linear> linears_;
    std::vector<std::string> names_;
    std::vector<int> lin_bits_;
    std::vector<Raw16> raws_;
    std::vector<std::string> raw_names_;
    int N_ = 2560, L_ = 5, NH_ = 32, NKV_ = 8, HD_ = 128, I_ = 7680, window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 0;
    int dyn_cols_ = 640;
    float theta_ = 10000.0f, eps_ = 1e-6f;
    std::vector<int> taps_;
    int64_t vocab_ = 0;

    const uint16_t* embd_ = nullptr;
    int64_t embd_vocab_ = 0;
    bool embd_bf16_ = true;
    const NativeHead* head_ = nullptr;
    const void* head_exl3_ = nullptr;
    int head_exl3_slot_ = 2;
    int64_t n_dvocab_ = 0;

    int32_t* d_meta_ = nullptr;
    int32_t* h_meta_ = nullptr;
    int32_t* m_meta_ = nullptr;
    int32_t* h_out_ = nullptr;
    float* hp_out_ = nullptr;
    uint16_t *kring_[8] = {}, *vring_[8] = {};
    float *rt_ctx_ = nullptr, *rt_blk_ = nullptr;
    double* rope_inv_ = nullptr;
    uint8_t* xq_ = nullptr;
    uint8_t* xil_ = nullptr;
    float *fcy_ = nullptr, *hctx_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float *h_ = nullptr, *xn_ = nullptr, *xc_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr, *kblk_ = nullptr;
    float *ao_ = nullptr, *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr, *out_prob_ = nullptr;
    int32_t *toptok_ = nullptr, *out_tok_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    int64_t* tag_ = nullptr;
    cudaGraphExec_t exec_[kRows + 1] = {};
    const float* graph_taps_ = nullptr;
    int ndraft_ = kDrafts;
    std::vector<int32_t> hist_;
    int64_t ring_hi_ = 0;
    int32_t epoch_ = 0;
    uint64_t sample_seed_ = 0;
    float sample_inv_temp_ = 0.0f;
    void invalidate_ring();
};

}
