// src/program/hy4_dfly_hip.hpp - opt-in HIP accelerator for the Hy4 DFly2 drafter's batched
// projections (Drafter::Options::hip_device in hy4_dfly.hpp).
//
// Scope of this first cut (deliberate): the 26 major BF16 matrices - per draft layer q_a, q_b,
// kv_a, o_proj, linear_gate and the three MLP projections, plus mtp_fusion's eh_proj - are
// uploaded ONCE to a single device arena (about 1.49 GiB) and every block forward drives them as
// batched projections (one H2D of the shared activations, one kernel per matrix, one D2H, one
// stream sync per group).  Weights are read from VRAM once per GEMM regardless of the block
// width, which is where the CPU reference spends its time.  The absorbed kv_b projections, the
// sparse attention walk, the norms, the rope and the hidden-correction tail stay on the CPU side
// of the same propose() structure (the correction reads the mmap'd checkpoint; no host clone).
//
// This header is host-safe like hy4_hip.hpp: no HIP types, so hy4_dfly.cpp compiles with plain
// g++.  The implementation - one BF16-weights/F32-activations dense kernel with 32-lane
// cooperative rows and a shuffle reduction, mirroring hy4_hip.hip's type-30 dense kernel - lives
// in hy4_dfly_hip.hip and is compiled by amdclang++.
//
// There is no silent fallback: setup() refuses when free VRAM cannot hold the arena plus scratch
// plus the caller's reserve (>= 2 GiB by default), and any runtime error propagates as a failed
// propose().  The CPU reference path stays byte-identical when hip_device is -1 (the default).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::hy4dfly {

class HipProjections {
public:
    /// One matrix to upload: `bf16_rows` points at a row-major [rows][cols] BF16 tensor (the
    /// mmap'd checkpoint bytes; nothing is staged on the host).
    struct Upload {
        const char* name;          // for error messages
        const uint16_t* bf16_rows;
        size_t rows, cols;
    };
    /// One batched projection per run() group: y[t][r] = sum_c bf16(w[r][c]) * x[t][c], with the
    /// HOST x laid out [batch][cols] row-major and y laid out [batch][rows] row-major.
    struct Gemm {
        const void* device_weights;  // the device pointer handed out by setup()
        int rows, cols;
        const float* x;
        float* y;
    };

    HipProjections();
    ~HipProjections();
    HipProjections(const HipProjections&) = delete;
    HipProjections& operator=(const HipProjections&) = delete;

    /// Selects `device`, checks free VRAM against the arena + scratch + `free_reserve_bytes`,
    /// allocates one weight arena, uploads every matrix once and allocates the transfer scratch.
    /// On any failure *err names it and the object must not be used.
    bool setup(int device, const Upload* matrices, int count, uint64_t free_reserve_bytes,
               std::string& err);
    /// Executes the group on one stream: the inputs are packed into one H2D, one kernel runs per
    /// GEMM, the outputs return in one D2H, then a single sync.  batch <= 32.
    bool run(const Gemm* gemms, int count, int batch, std::string& err);

    uint64_t weight_bytes() const;   ///< the arena size actually allocated
    uint64_t scratch_bytes() const;  ///< the H2D/D2H staging buffers
    int device() const;
    /// The device pointer of uploaded matrix `index` (setup order), for run()'s Gemm entries.
    const void* handle(int index) const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::hy4dfly
