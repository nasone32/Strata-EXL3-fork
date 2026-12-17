#pragma once
#include "strata/artifact/exl3_model.hpp"
#include <array>
#include <functional>
#include <vector>

namespace strata {

enum class Exl3ResidentRepack : uint8_t { None = 0, ToBand8 = 1, ToAvx2Swz2 = 2 };

class Exl3ResidentBacking : public Exl3ExpertBacking {
public:
    struct Group { int layer, expert; std::array<std::string, 3> projections; };
    struct Options {
        uint64_t available_bytes = 0, headroom_bytes = 4ull << 30;
        std::function<bool(void*, size_t, std::string&)> lock;
        std::function<void(void*, size_t)> unlock;
        bool gpu_registered = false;
        uint64_t max_gpu_register_bytes = UINT64_MAX;
        std::string gpu_register_note;
        std::function<bool(size_t, std::string&)> check_headroom;
        bool direct_io = true;
        int load_threads = 1;
        bool fast_coalesced_load = false;
        std::function<void(size_t, size_t)> progress;
    };
    static std::shared_ptr<Exl3ResidentBacking> create(
        const std::string& model_dir, const std::vector<Group>& groups,
        std::shared_ptr<const Exl3ExpertBacking> source = {},
        Exl3ResidentRepack repack = Exl3ResidentRepack::None);
    ~Exl3ResidentBacking() override;
    Exl3TrellisLayout layout() const noexcept override;
    bool linear(const std::string&, Exl3Linear&) const override;
    bool locate(const std::string&, std::string&, size_t&, size_t&) const override;
    bool memory_only() const noexcept override;
    bool covers_tensor(const std::string&) const override;
    bool direct_dma_pinned(const void* ptr, size_t bytes) const noexcept override;

    void activate(const std::vector<std::pair<int, int>>& gpu_only, Options options);
    bool active() const noexcept;
    bool resident(int layer, int expert) const;
    bool has_gpu_only() const;
    uint64_t required_bytes(const std::vector<std::pair<int, int>>& gpu_only) const;
    bool prepare_return(int layer, int expert);
    void finish_return(int layer, int expert);
    void cancel_return(int layer, int expert);
    void release_to_gpu(int layer, int expert);
    struct Stats { uint64_t virtual_bytes, resident_bytes, locked_bytes, file_reads,
                            file_bytes, returned, released; };
    Stats stats() const;
    uint64_t gpu_registered_bytes() const noexcept;
    std::string gpu_register_note() const;
    size_t avx2_swz2_planes() const noexcept;
    size_t avx2_swz2_experts() const noexcept;
private:
    Exl3ResidentBacking();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
