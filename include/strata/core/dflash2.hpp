// include/strata/core/dflash2.hpp - the DFlash2 drafter for Qwen3.8-Flash-Next on the GPU (CUDA and HIP),
// the direct-compressed EXL3 edition.
//
// Ported from upstream Strata v0.2.13 (engine 0.1.59, include/strata/core/dflash2.hpp + src/core/dflash2.cpp;
// Apache-2.0, Niko1221's DFlash2 work), adapted for this fork: the drafter checkpoint is the r0b0tlab /
// REXL3 EXL3 4.00 bpw re-encode of incoai/Qwen3.8-Flash-Next-DFlash2 - a plain HF model directory
// (config.json + model.safetensors), not upstream's DF2P pack - and the 36 quantized linears (fc and the
// q/k/v/o/gate/up/down projections of the 5 layers) run DIRECTLY through the EXL3 trellis GEMV
// (strata/kernels/exl3.hpp, integer K=4, mul1 codebook) with f32 activations end to end: no weight is ever
// reconstructed to F16/BF16 and nothing is requantized to Q8/Q4.  The two raw F16 conv projections per layer,
// the conv base kernels, the norms (BF16 in the checkpoint, widened exactly once at load) and the candidate
// selector stay checkpoint-native; the two raw F16 projections per layer and the selector's projection run
// through the narrow direct F16 GEMV (kernels/dflash2.hpp, df2_f16_gemv).
//
// The model (upstream's header comment, still the spec): a block drafter of 5 transformer layers of hidden
// 2560 that reads the target's hidden states (the mean of the 4 hyper-connection streams after layers 5, 15,
// 25, 35, 45) as context and, from the last accepted token plus 7 mask tokens, produces 7 draft tokens in one
// forward pass.  A candidate selector (the head's top-16 per row, a rank-256 bilinear score between the
// previous pick and each candidate) picks the path left to right.
//
//   context    taps (5 x 2560 per accepted row) -> fc (12800 -> 2560) -> hidden_norm -> per layer K (norm + rope) and V -> ring slot pos % R
//   block      8 rows: embed(anchor), embed(mask) x 7; per layer
//                rms -> dynamic 2-tap conv (prepare) -> q, k, v -> q/k norm + rope -> attention over the ring + the block's own keys
//                -> o -> conv (finish) + residual -> rms -> conv (prepare) -> gate/up -> silu*up -> down -> conv (finish) + residual
//   selector   final norm -> head over the whole vocabulary (rows 1..7) -> top-16 -> walk
//
// The ring holds only COMMITTED rows (an accepted window row's taps arrive after the verify window), and the
// block's keys stay outside it, so a rejected draft leaves nothing to roll back in the drafter (the TARGET's
// verify window keeps its own recurrent-state rollback, unchanged).  One CUDA graph per context-row count
// n = 1..8 holds the context update and the block; the host stages the positions and the anchor and waits for
// the 7 drafts.
//
// SLIM FIRST CUT (deliberate omissions against upstream): no ring log (begin_request keeps upstream's
// pre-log rule - a conversation that resumes on a prefix the ring does not cover starts the ring over; the
// drafts are then poor, never wrong, until the window refills), no deferred context, no --batch slots, no
// layer split, no draft-vocabulary subset (the head runs whole-vocabulary in whichever form the target
// already holds it).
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
    static constexpr int kRows = 8;           ///< block rows: the anchor + 7 masks
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kRing2048 = 2048;    ///< positions the window covers
    static constexpr int kRing = 2064;        ///< K/V slots per layer: the 2048 window + slack for rows written ahead of a rejection

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Reads the HF model directory (config.json + model.safetensors; docs/EXL3.md's DFlash2 section) to the
    /// GPU `device` and allocates the ring and the buffers (about 0.6 GB, most of it the trellises and the
    /// selector codebooks).  Refuses a checkpoint whose geometry is not the Flash-Next drafter.
    bool load(const std::string& dir, int device, std::string& err);
    /// Binds the target's embedding table and OUTPUT HEAD exactly as the engine already holds them - never a
    /// copy, never a different form: `head` loaded means the Q8_0-requantized native head (native_mmvq); a
    /// null `head` with an EXL3 `output.weight` in `wt` means the trellis head (the direct EXL3 GEMV, the
    /// STRATA_EXL3_DENSE=exl3 arm).  Whole vocabulary; no draft-vocabulary subset in this first cut.
    bool bind(const WeightTable& wt, const NativeHead* head, std::string& err);

    /// A new request: the ring is empty again (the history's longest common prefix with ids[0, resume) that
    /// the ring still covers decides; the pre-log rule - see the file comment).
    void reset();
    /// Serve: a request starts with prompt `ids` (n tokens) and the session continues at `resume`.  With no
    /// ring log the ring starts over whenever the lineage's history does not cover the resumed prefix, and
    /// `*cold` says so (the drafts are poor for the first rounds, never wrong: the verify decides).
    bool begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold);
    bool begin_request(const int64_t* ids, int64_t n, int64_t resume, bool* cold) {   // the serve loop's list
        std::vector<int32_t> narrow(ids, ids + n);
        return begin_request(narrow.data(), n, resume, cold);
    }
    /// Rows [pos0, pos0 + n) were committed with these tokens (a prompt chunk, a decode window's accepted rows).
    void note_rows(const int32_t* toks, int64_t n, int64_t pos0);
    void note_rows(const int64_t* toks, int64_t n, int64_t pos0) {   // the serve loop's token list is int64
        std::vector<int32_t> narrow(toks, toks + n);
        note_rows(narrow.data(), n, pos0);
    }
    /// Context rows without a draft: `n` rows of taps (device, [n][5 * n_embd]) for positions pos0 ... pos0 + n - 1.
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    /// One round: the new context rows (n_new in 1..8: the committed window rows, taps device [n_new][5 * n_embd],
    /// positions pos0 ...), then the block for `anchor` (the last committed token, at pos0 + n_new).  `drafts`
    /// gets kDrafts entries (the selector's pick); `probs` (optional) their softmax probabilities.  The taps
    /// pointer must be the same device buffer on every call (graphs are captured on it).
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err);

    /// Captures the eight round graphs (n_new = 1..8) on `taps` now, so no round pays for a capture.
    bool prepare(const float* taps_dev, std::string& err);

    /// The most drafts a window will use (the engine's widest window - 1, 1..kDrafts; default kDrafts).  The
    /// head, the top-k and the selector's walk run for that many rows only.  Before prepare() / the first
    /// draft(); a later change drops the captured graphs.
    void set_max_drafts(int n);

    uint64_t vram_bytes() const { return vram_; }
    int64_t n_draft_vocab() const { return n_dvocab_; }   ///< the head's rows the top-k walks (the whole vocabulary)
    int n_embd() const { return N_; }
    int mask_token() const { return mask_token_; }
    const std::vector<int>& tap_layers() const { return taps_; }
    double ms_draft = 0;
    int64_t rounds = 0;

private:
    struct Linear {                       ///< one EXL3 group (the checkpoint's .trellis/.suh/.svh/.mul1)
        const uint16_t* trellis = nullptr;
        const uint16_t* suh = nullptr;
        const uint16_t* svh = nullptr;
        int ki = 0, nj = 0;               ///< in/16, out/16 (the fork's Exl3Mat fields, integer K, mul1, Native layout)
    };
    struct Raw16 {                        ///< a raw F16 tensor kept checkpoint-native
        const uint16_t* w = nullptr;
        int64_t rows = 0, cols = 0;       ///< [rows][cols]
    };
    const Linear& lin(const std::string& name) const;
    const float* f32(const std::string& name) const;
    const Raw16& raw16(const std::string& name) const;
    /// y[rows][n_out] = mat . x[rows][n_in]: the EXL3 trellis GEMV (rows <= 64) on this drafter's slot.
    void gemv_exl3(const Linear& m, const float* x, float* y, int rows, cudaStream_t cs);
    void gemv_exl3_pair(const Linear& a, const Linear& b, const float* x, float* ya, float* yb, int rows,
                        cudaStream_t cs, bool fuse_swiglu = false);
    /// The whole forward after `bound_`: the context update (record_context) and the block (record_block).
    bool record_context(const float* taps, int n, cudaStream_t cs, std::string& err);
    bool record_block(cudaStream_t cs, std::string& err);
    bool record_kv(int n, cudaStream_t cs, const float* hctx, const int32_t* pos, std::string& err);
    bool capture(int n, const float* taps, std::string& err);
    bool alloc(std::string& err);
    bool make_streams(std::string& err);

    int device_ = -1;
    cudaStream_t cs_ = nullptr;
    bool bound_ = false;
    uint64_t vram_ = 0;
    uint8_t* blob_ = nullptr;             ///< one arena for every widened (f32) tensor and the raw F16 tensors
    uint64_t blob_bytes_ = 0;
    std::vector<Linear> linears_;         ///< the 36 EXL3 groups, name -> (see names_)
    std::vector<std::string> names_;
    std::vector<int> lin_bits_;           ///< per linear: the trellis bitrate K (integer; validated at load)
    std::vector<Raw16> raws_;             ///< raw F16 tensors and the widened f32 tensors (rows = elements, cols = 1)
    std::vector<std::string> raw_names_;
    int N_ = 2560, L_ = 5, NH_ = 32, NKV_ = 8, HD_ = 128, I_ = 7680, window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 0;
    float theta_ = 10000.0f, eps_ = 1e-6f;
    std::vector<int> taps_;
    int64_t vocab_ = 0;

    // target pieces (bind)
    const uint16_t* embd_ = nullptr;      ///< the target's token_embd table, [vocab][n_embd] bf16 or f16 bits
    int64_t embd_vocab_ = 0;
    bool embd_bf16_ = true;
    const NativeHead* head_ = nullptr;    ///< the borrowed Q8_0 native head (default profile), or null
    const void* head_exl3_ = nullptr;     ///< the target's EXL3 lm_head Exl3Mat (STRATA_EXL3_DENSE=exl3), or null
    int head_exl3_slot_ = 2;              ///< the EXL3 dense-GEMV stream slot this drafter owns (see src/kernels/cuda/exl3.cu)
    int64_t n_dvocab_ = 0;

    // device buffers (upstream's, minus the quantization planes and the ring log)
    int32_t* d_meta_ = nullptr;           ///< [0..7] context positions, [8..15] block positions, [16] anchor token, [17] anchor position, [18] epoch, [24..31] block tokens
    int32_t* h_meta_ = nullptr;           ///< host staging of d_meta_ (mapped; m_meta_ is its device alias)
    int32_t* m_meta_ = nullptr;
    int32_t* h_out_ = nullptr;            ///< pinned: 7 draft tokens then 7 probabilities
    float* hp_out_ = nullptr;
    float *kring_[8] = {}, *vring_[8] = {};
    float *rt_ctx_ = nullptr, *rt_blk_ = nullptr;   ///< rope tables of the context rows and of the block rows
    double* rope_inv_ = nullptr;
    uint8_t* xq_ = nullptr;               ///< the native head's q8_1 activations
    uint8_t* xil_ = nullptr;              ///< their interleaved copy (native_mmvq_il)
    float *fcy_ = nullptr, *hctx_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float *h_ = nullptr, *xn_ = nullptr, *xc_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr, *kblk_ = nullptr;
    float *ao_ = nullptr, *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr, *out_prob_ = nullptr;
    int32_t *toptok_ = nullptr, *out_tok_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    int64_t* tag_ = nullptr;              ///< per ring slot: (epoch << 32 | position) of the row it holds, -1 none
    cudaGraphExec_t exec_[kRows + 1] = {};
    const float* graph_taps_ = nullptr;
    int ndraft_ = kDrafts;                ///< drafts a window can use (set_max_drafts)
    // the lineage's token history (begin_request's pre-log rule; note_rows appends)
    std::vector<int32_t> hist_;
    int64_t ring_hi_ = 0;                 ///< one past the highest position written in this epoch
    int32_t epoch_ = 0;                   ///< stamped into the ring tags: a new epoch makes every older slot invalid
    void invalidate_ring();
};

}  // namespace strata::core
