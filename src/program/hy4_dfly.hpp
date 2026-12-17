#pragma once

#include <cstdint>
#include <string>

namespace strata::hy4dfly {

inline constexpr int kHidden = 3072;
inline constexpr int kLayers = 5;
inline constexpr int kHeads = 32;
inline constexpr int kQLora = 1024;
inline constexpr int kNope = 192;
inline constexpr int kRope = 64;
inline constexpr int kVLora = 512;
inline constexpr int kV = 256;
inline constexpr int kLatent = kVLora + kRope;
inline constexpr int kQHead = kNope + kRope;
inline constexpr int kHeadsV = kHeads * kV;
inline constexpr int kFfn = 9216;
inline constexpr int kCorrection = kHidden;
inline constexpr int kVocab = 120832;
inline constexpr int kMaskToken = 120009;
inline constexpr int kTargetTopk = 2048;
inline constexpr int kMinBlock = 2;
inline constexpr int kMaxBlock = 17;
inline constexpr float kEps = 1e-5f;
inline constexpr float kTheta = 1e7f;
inline constexpr int kTargetLayers[kLayers] = {25, 29, 33, 37, 41};

struct TargetIO {
    void* ctx = nullptr;
    void (*embed)(void* ctx, int64_t token, float* out) = nullptr;
    int64_t (*greedy)(void* ctx, const float* hidden) = nullptr;
};

struct LayerKV {
    const float* rows = nullptr;
    int count = 0;
};

struct DraftInputs {
    int64_t anchor_token = 0;
    int64_t pos0 = 0;
    const float* target_hidden = nullptr;
    LayerKV kv[kLayers];
};

class Drafter {
public:
    struct Options {
        int block = 4;
        int64_t mask_token = kMaskToken;
        int threads = 0;
        int hip_device = -1;
        int hip_vram_reserve_mib = 2048;
        uint64_t max_reconstructed_bytes = 0;
    };

    Drafter();
    explicit Drafter(const Options& options);
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;
    Drafter(Drafter&&) = delete;
    Drafter& operator=(Drafter&&) = delete;

    bool load(const std::string& path, std::string& err);

    bool load_exl3(const std::string& dir, std::string& err);

    bool load_auto(const std::string& path, std::string& err);

    bool propose(const DraftInputs& in, const TargetIO& io, int64_t* out_drafts, std::string& err) const;
    bool propose_width(const DraftInputs& in, const TargetIO& io, int width, int64_t* out_drafts,
                       std::string& err) const;

    enum class Source { none = 0, sidecar_bf16 = 1, checkpoint_exl3 = 2 };
    Source source() const;
    std::string describe() const;
    int block() const { return block_; }
    bool loaded() const { return loaded_; }
    uint64_t weight_bytes() const;
    uint64_t reconstructed_bytes() const;
    bool hip_active() const;
    uint64_t hip_weight_bytes() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    Options options_;
    int block_ = 0;
    bool loaded_ = false;
};

bool numeric_selftest(std::string* report = nullptr);

}
