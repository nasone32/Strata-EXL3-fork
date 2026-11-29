// src/program/hy4_dfly_hip.hip - the HIP implementation of hy4_dfly.hpp's opt-in projection
// accelerator.  Compiled by amdclang++ (see tools/test_hy4_dfly.py --build-hip; CMake wiring is
// integration-owned).  Nothing here runs unless Drafter::Options::hip_device >= 0.
//
// One kernel does all the work: a row-major BF16 [rows][cols] weight matrix times a [batch][cols]
// F32 activation block -> [batch][rows] F32.  32 lanes cooperate per row so one weight read
// serves the whole batch (the weight traffic dominates; the block is at most 17 rows), with the
// lane-strided partial sums reduced by a shuffle tree - the same arithmetic shape as hy4_hip.hip's
// type-30 dense kernel, so results carry the same accepted rounding drift class as the CPU
// reference's AVX2 tree rather than any deeper reordering.
#include "hy4_dfly_hip.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::hy4dfly {
namespace {

constexpr int kLanes = 32;      // one warp per weight row
constexpr int kRowsPerBlock = 4;
constexpr int kMaxBatch = 32;   // covers the official block width 2..17 with headroom

void check(hipError_t code, const char* op) {
    if (code != hipSuccess)
        throw std::runtime_error(std::string("Hy4 DFly2 HIP: ") + op + ": " + hipGetErrorString(code));
}

__device__ __forceinline__ float bf16(uint16_t v) {
    return __uint_as_float(uint32_t(v) << 16);
}

template<int Batch>
__global__ void dense_bf16(const uint16_t* __restrict__ w, const float* __restrict__ x,
                           float* __restrict__ y, int cols, int rows, int batch) {
    const int r = int(blockIdx.x) * kRowsPerBlock + int(threadIdx.x) / kLanes;
    if (r >= rows) return;
    const int lane = int(threadIdx.x) % kLanes;
    const uint16_t* wr = w + size_t(r) * cols;
    float acc[Batch]{};
    for (int c = lane; c < cols; c += kLanes) {
        const float wv = bf16(wr[c]);
        #pragma unroll
        for (int t = 0; t < Batch; ++t)
            if (t < batch) acc[t] = fmaf(wv, x[size_t(t) * cols + c], acc[t]);
    }
    #pragma unroll
    for (int t = 0; t < Batch; ++t) {
        if (t >= batch) break;
        float v = acc[t];
        for (int shift = kLanes / 2; shift; shift >>= 1) v += __shfl_down(v, shift, kLanes);
        if (lane == 0) y[size_t(t) * rows + r] = v;
    }
}

template<int Batch>
void launch(const HipProjections::Gemm& g, const float* x, float* y, hipStream_t stream) {
    const dim3 grid((g.rows + kRowsPerBlock - 1) / kRowsPerBlock, 1, 1);
    const dim3 threads(kLanes * kRowsPerBlock, 1, 1);
    dense_bf16<Batch><<<grid, threads, 0, stream>>>(
        static_cast<const uint16_t*>(g.device_weights), x, y, g.cols, g.rows, Batch);
}

void dispatch(const HipProjections::Gemm& g, const float* x, float* y, int batch,
              hipStream_t stream) {
    // The template width is the next power of two >= batch: the extra lanes' work is masked off,
    // and one specialization covers every official block width in 2..17.
    if (batch <= 1) launch<1>(g, x, y, stream);
    else if (batch <= 2) launch<2>(g, x, y, stream);
    else if (batch <= 4) launch<4>(g, x, y, stream);
    else if (batch <= 8) launch<8>(g, x, y, stream);
    else if (batch <= 16) launch<16>(g, x, y, stream);
    else launch<kMaxBatch>(g, x, y, stream);
}

}  // namespace

struct HipProjections::Impl {
    int device = -1;
    hipStream_t stream = nullptr;
    uint8_t* arena = nullptr;
    uint64_t arena_bytes = 0;
    float *x = nullptr, *y = nullptr;  // H2D/D2H staging, packed per run() group
    uint64_t x_bytes = 0, y_bytes = 0;
    std::vector<const void*> handles;  // device pointers handed out by setup(), in upload order
    std::atomic<uint64_t> h2d{0}, d2h{0}, kernels{0};
};

HipProjections::HipProjections() = default;
HipProjections::~HipProjections() {
    if (impl_) {
        if (impl_->stream) (void)hipStreamDestroy(impl_->stream);
        if (impl_->arena) (void)hipFree(impl_->arena);
        if (impl_->x) (void)hipFree(impl_->x);
        if (impl_->y) (void)hipFree(impl_->y);
        (void)hipSetDevice(impl_->device);
        delete impl_;
    }
}

int HipProjections::device() const { return impl_ ? impl_->device : -1; }
uint64_t HipProjections::weight_bytes() const { return impl_ ? impl_->arena_bytes : 0; }
uint64_t HipProjections::scratch_bytes() const {
    return impl_ ? impl_->x_bytes + impl_->y_bytes : 0;
}
const void* HipProjections::handle(int index) const {
    return impl_ && index >= 0 && size_t(index) < impl_->handles.size()
               ? impl_->handles[size_t(index)]
               : nullptr;
}

bool HipProjections::setup(int device, const Upload* matrices, int count,
                           uint64_t free_reserve_bytes, std::string& err) {
    if (device < 0) {
        err = "Hy4 DFly2 HIP: setup() needs a device ordinal >= 0";
        return false;
    }
    uint64_t total = 0;
    for (int i = 0; i < count; ++i) total += size_t(matrices[i].rows) * matrices[i].cols * 2;
    // The staging bound: the largest group is the MLP pair, [batch][9216] in and
    // 2 * [batch][9216] out; 8 MiB each side leaves room for any grouping used by propose().
    constexpr uint64_t kScratch = uint64_t(2) * 8 * 1024 * 1024;
    Impl* impl = nullptr;
    auto teardown = [&impl] {
        if (!impl) return;
        if (impl->stream) (void)hipStreamDestroy(impl->stream);
        if (impl->arena) (void)hipFree(impl->arena);
        if (impl->x) (void)hipFree(impl->x);
        if (impl->y) (void)hipFree(impl->y);
        delete impl;
        impl = nullptr;
    };
    try {
        impl = new Impl();
        impl->device = device;
        check(hipSetDevice(device), "select device");
        size_t free = 0, total_vram = 0;
        check(hipMemGetInfo(&free, &total_vram), "query free VRAM");
        const uint64_t need = total + kScratch + free_reserve_bytes;
        if (uint64_t(free) < need) {
            const auto mib = [](uint64_t b) { return b >> 20; };
            teardown();
            err = "Hy4 DFly2 HIP: device " + std::to_string(device) + " has " +
                  std::to_string(mib(free)) + " MiB free, needs " + std::to_string(mib(total)) +
                  " MiB of weights + " + std::to_string(mib(kScratch)) + " MiB scratch + " +
                  std::to_string(mib(free_reserve_bytes)) + " MiB reserve";
            return false;
        }
        check(hipMalloc(&impl->arena, total), "allocate weight arena");
        impl->arena_bytes = total;
        impl->x_bytes = 8 * 1024 * 1024;
        impl->y_bytes = 8 * 1024 * 1024;
        check(hipMalloc(&impl->x, impl->x_bytes), "allocate activation staging");
        check(hipMalloc(&impl->y, impl->y_bytes), "allocate output staging");
        check(hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking), "create stream");
        uint64_t at = 0;
        for (int i = 0; i < count; ++i) {
            const uint64_t bytes = size_t(matrices[i].rows) * matrices[i].cols * 2;
            check(hipMemcpy(impl->arena + at, matrices[i].bf16_rows, bytes, hipMemcpyHostToDevice),
                  matrices[i].name);
            impl->handles.push_back(impl->arena + at);
            at += bytes;
        }
        impl_ = impl;  // ownership moves only on full success
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        teardown();
        return false;
    }
}

bool HipProjections::run(const Gemm* gemms, int count, int batch, std::string& err) {
    if (!impl_) {
        err = "Hy4 DFly2 HIP: run() before a successful setup()";
        return false;
    }
    if (batch < 1 || batch > kMaxBatch || count < 1) {
        err = "Hy4 DFly2 HIP: run() group out of range";
        return false;
    }
    try {
        Impl& m = *impl_;
        uint64_t x_at = 0, y_at = 0;
        for (int i = 0; i < count; ++i) {
            const uint64_t xb = size_t(batch) * gemms[i].cols * 4;
            const uint64_t yb = size_t(batch) * gemms[i].rows * 4;
            if (x_at + xb > m.x_bytes || y_at + yb > m.y_bytes) {
                err = "Hy4 DFly2 HIP: run() group exceeds the staging bound";
                return false;
            }
            check(hipMemcpyAsync(m.x + x_at / 4, gemms[i].x, xb, hipMemcpyHostToDevice, m.stream),
                  "upload activations");
            x_at += xb;
            y_at += yb;
        }
        x_at = 0, y_at = 0;
        for (int i = 0; i < count; ++i) {
            dispatch(gemms[i], m.x + x_at / 4, m.y + y_at / 4, batch, m.stream);
            check(hipGetLastError(), "launch dense projection");
            x_at += size_t(batch) * gemms[i].cols * 4;
            y_at += size_t(batch) * gemms[i].rows * 4;
        }
        y_at = 0;
        for (int i = 0; i < count; ++i) {
            const uint64_t yb = size_t(batch) * gemms[i].rows * 4;
            check(hipMemcpyAsync(gemms[i].y, m.y + y_at / 4, yb, hipMemcpyDeviceToHost, m.stream),
                  "download results");
            y_at += yb;
        }
        check(hipStreamSynchronize(m.stream), "complete projection group");
        m.h2d += x_at;
        m.d2h += y_at;
        m.kernels += uint64_t(count);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace strata::hy4dfly
