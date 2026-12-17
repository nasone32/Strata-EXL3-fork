#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "strata/artifact/exl3_expert_backing.hpp"
#include "strata/core/exl3_layout.hpp"

namespace strata {

struct Exl3Band8BuildOptions {
    size_t max_projection_bytes = 32u << 20;
    size_t io_block_bytes = 4u << 20;
    size_t progress_every_triples = 256;
    bool record_payload_checksum = false;
    bool verify_payload = false;
    bool allow_build = true;
    std::function<void()> after_payload_publish_for_tests;
    std::optional<uint64_t> reported_free_bytes_for_tests;
};

class Exl3Band8Store : public Exl3ExpertBacking {
public:
    static std::shared_ptr<const Exl3Band8Store> build_or_open(
        const std::string& model_dir,
        const std::string& cache_dir,
        const std::vector<std::string>& expert_prefixes,
        const Exl3Band8BuildOptions& opts = {});

    ~Exl3Band8Store() override;
    Exl3Band8Store(const Exl3Band8Store&) = delete;
    Exl3Band8Store& operator=(const Exl3Band8Store&) = delete;

    Exl3TrellisLayout layout() const noexcept override { return Exl3TrellisLayout::Band8; }

    bool linear(const std::string& base, Exl3Linear& out) const override;

    bool locate(const std::string& tensor, std::string& path,
                size_t& offset, size_t& bytes) const override;

    size_t record_count() const;
    uint64_t fingerprint() const;
    const std::string& payload_path() const;

private:
    Exl3Band8Store() = default;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
