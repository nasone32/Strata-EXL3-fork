#include "hy4_exl3_hip.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "strata/kernels/exl3.hpp"

#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::hy4x {
namespace {
constexpr int MaxRows = 8, MaxIn = 16384, MaxOut = 120832;   // widest input: a sliding layer's o_proj (64 heads x 256)
// The kernels' own workspaces (exl3_gemv_reserve: under 1 MiB here; the row-tiled slabs: at most
// 16 partitions x 8 rows x the widest output, 62 MiB) and this object's activation and result
// scratch (4.3 MiB).
constexpr size_t WorkspaceAllowance = 80u << 20;
using Clock = std::chrono::steady_clock;

void check(hipError_t code, const char* op) {
    if (code != hipSuccess)
        throw std::runtime_error(std::string("Hy4 EXL3 HIP: ") + op + ": " + hipGetErrorString(code));
}

__global__ void fractional_input(const float* x, uint16_t* y, int count) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < count) y[i] = __half_as_ushort(__float2half_rn(x[i]));
}

__global__ void fractional_output(const uint16_t* x, float* y, int count) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < count) y[i] = __half2float(__ushort_as_half(x[i]));
}

// Walk `/sys/bus/pci/devices/DDDD:BB:DD.0` and all upstream PCIe bridge directories to find the
// true bottleneck link width and effective DMA bandwidth (catches x16 endpoints behind x4 chipsets).
void detect_pcie_bottleneck(int domain, int bus, int dev_id, int& out_lanes, double& out_gbps) {
    out_lanes = 16;
    out_gbps = 16.0;
#if defined(_WIN32)
    (void)domain;
    (void)bus;
    (void)dev_id;
#else
    char sys_link[128];
    std::snprintf(sys_link, sizeof sys_link, "/sys/bus/pci/devices/%04x:%02x:%02x.0",
                  domain & 0xffff, bus & 0xff, dev_id & 0x1f);
    char resolved[PATH_MAX];
    if (!::realpath(sys_link, resolved)) return;
    std::string cur(resolved);
    int min_lanes = 64;
    double min_gbps = 1e9;
    bool found = false;
    while (cur.rfind("/sys/devices/", 0) == 0) {
        std::ifstream fw(cur + "/current_link_width");
        std::ifstream fs(cur + "/current_link_speed");
        int w = 0;
        double gt = 0.0;
        if ((fw >> w) && (fs >> gt) && w > 0 && gt > 0.0) {
            // Effective host<->device DMA payload per lane (128b/130b + TLP overhead):
            // Gen3 (8 GT/s) ~0.79 GB/s, Gen4 (16 GT/s) ~1.58 GB/s, Gen5 (32 GT/s) ~3.15 GB/s
            const double per_lane = (gt <= 5.5) ? (gt * 0.08) : (gt * 0.0985);
            min_lanes = std::min(min_lanes, w);
            min_gbps = std::min(min_gbps, double(w) * per_lane);
            found = true;
        }
        const auto slash = cur.find_last_of('/');
        if (slash == std::string::npos || slash == 0) break;
        cur.resize(slash);
    }
    if (found) {
        out_lanes = min_lanes;
        out_gbps = min_gbps;
    }
#endif
}
} // namespace

struct HipExl3::Impl {
    int dev = -1;
    size_t reserve = 0;
    hipStream_t stream = nullptr;
    float* x = nullptr;
    float* y = nullptr;
    uint16_t* fractional_io = nullptr;
    std::vector<void*> blocks;
    std::deque<DeviceLinear> linear;
    ~Impl() {
        if (dev < 0) return;
        (void)hipSetDevice(dev);
        if (stream) (void)hipStreamSynchronize(stream);
        for (auto* b : blocks) if (b) (void)hipFree(b);
        if (x) (void)hipFree(x);
        if (y) (void)hipFree(y);
        if (fractional_io) (void)hipFree(fractional_io);
        if (stream) (void)hipStreamDestroy(stream);
    }
};

HipExl3::HipExl3(int device, size_t weight_bytes, size_t reserve_bytes) : impl(std::make_unique<Impl>()) {
    check(hipSetDevice(device), "select device");
    impl->dev = device;
    impl->reserve = reserve_bytes;
    size_t free = 0, total = 0;
    check(hipMemGetInfo(&free, &total), "VRAM query");
    const size_t scratch = (size_t(MaxRows) * MaxIn + size_t(MaxRows) * MaxOut) * sizeof(float);
    if (weight_bytes + reserve_bytes + scratch + WorkspaceAllowance > free)
        throw std::runtime_error("Hy4 EXL3 HIP: not enough free VRAM for the EXL3 weights plus the "
                                 "reserve (" + std::to_string(reserve_bytes >> 20) + " MiB)");
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, device), "device properties");
    std::cerr << "Hy4 EXL3 HIP: device " << device << " (PCI " << std::hex << prop.pciBusID << std::dec
              << "), trellis upload " << weight_bytes / (1u << 20) << " MiB, reserve "
              << reserve_bytes / (1u << 20) << " MiB, " << (multirow() ? "row-tiled fp32" : "scalar fp16")
              << " GEMV\n";
    check(hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking), "create stream");
    check(hipMalloc(&impl->x, size_t(MaxRows) * MaxIn * sizeof(float)), "allocate activation");
    check(hipMalloc(&impl->y, size_t(MaxRows) * MaxOut * sizeof(float)), "allocate result");
    // Allocated once here, outside any later call: the scalar pipeline's buffers and the permutation
    // table.  Nothing below checks a reserve, so the allowance above was checked first.
    kernels::exl3_gemv_reserve(MaxIn, MaxOut);
    check(hipGetLastError(), "reserve GEMV workspace");
}

HipExl3::~HipExl3() = default;

bool HipExl3::multirow() { return kernels::exl3_dense_mr_available(); }

size_t HipExl3::free_bytes() const {
    size_t free = 0, total = 0;
    if (hipSetDevice(impl->dev) != hipSuccess || hipMemGetInfo(&free, &total) != hipSuccess) return 0;
    return free;
}

const DeviceLinear* HipExl3::upload(const uint16_t* trellis, const uint16_t* suh, const uint16_t* svh,
                                    int ki, int nj, int bits, int cb, int frac) {
    check(hipSetDevice(impl->dev), "select upload device");
    if (ki <= 0 || nj <= 0 || bits <= 0 || bits > 8 || cb < 0 || cb > 2 || ki > MaxIn / 16 || nj > MaxOut / 16)
        throw std::runtime_error("Hy4 EXL3 HIP: linear out of range (ki " + std::to_string(ki) + ", nj " +
                                 std::to_string(nj) + ", bits " + std::to_string(bits) + ", cb " + std::to_string(cb) + ")");
    if (frac && !impl->fractional_io)
        check(hipMalloc(&impl->fractional_io, (MaxIn + MaxOut) * sizeof(uint16_t)), "allocate fractional GEMV scratch");
    const size_t bytes[3] = {size_t(ki) * nj * (16 * bits + 8 * frac) * 2, size_t(ki) * 16 * 2, size_t(nj) * 16 * 2};
    const uint16_t* host[3] = {trellis, suh, svh};
    uint16_t* dev[3]{};
    size_t free = 0, total = 0;
    check(hipMemGetInfo(&free, &total), "VRAM query before upload");
    if (bytes[0] + bytes[1] + bytes[2] + impl->reserve + WorkspaceAllowance > free)
        throw std::runtime_error("Hy4 EXL3 HIP: available VRAM fell below the reserve while uploading EXL3 weights");
    try {
        for (int i = 0; i < 3; ++i) {
            check(hipMalloc(&dev[i], bytes[i]), "allocate EXL3 weights");
            impl->blocks.push_back(dev[i]);
            check(hipMemcpy(dev[i], host[i], bytes[i], hipMemcpyHostToDevice), "upload EXL3 weights");
        }
        // Grow this shape's row-tiled workspace now (bounded by the allowance; no reserve check inside).
        kernels::exl3_dense_mr_reserve_shape(0, ki, nj);
        check(hipGetLastError(), "reserve row-tiled workspace");
    } catch (...) {
        // The descriptors already returned must stay valid: only this call's blocks are released.
        for (void* b : {static_cast<void*>(dev[0]), static_cast<void*>(dev[1]), static_cast<void*>(dev[2])})
            if (b) {
                for (auto it = impl->blocks.begin(); it != impl->blocks.end(); ++it)
                    if (*it == b) { impl->blocks.erase(it); break; }
                (void)hipFree(b);
            }
        throw;
    }
    impl->linear.push_back({dev[0], dev[1], dev[2], ki, nj, bits, cb, frac});
    return &impl->linear.back();
}

void HipExl3::gemv(const DeviceLinear& m, int out, const float* x, float* y, int tokens,
                   hy4::GemvStats* stats) {
    check(hipSetDevice(impl->dev), "select EXL3 device");
    const int k = m.ki * 16, n = m.nj * 16;
    if (tokens < 1 || tokens > MaxRows || out < 1 || out > n || k > MaxIn || n > MaxOut)
        throw std::runtime_error("Hy4 EXL3 HIP: invalid EXL3 product");
    const auto t0 = Clock::now();
    check(hipMemcpyAsync(impl->x, x, size_t(tokens) * k * sizeof(float), hipMemcpyHostToDevice, impl->stream),
          "copy activation");
    if (m.frac) {
        // The shared FP32 wrappers can route to the integer-only multirow kernel.
        // Enter the scalar fractional GEMV directly on the legacy Hy4 path.
        uint16_t* x16 = impl->fractional_io;
        uint16_t* y16 = x16 + MaxIn;
        for (int t = 0; t < tokens; ++t) {
            fractional_input<<<unsigned((k + 255) / 256), 256, 0, impl->stream>>>(impl->x + size_t(t) * k, x16, k);
            kernels::exl3_gemv(x16, m.suh, m.svh, m.trellis, m.ki, m.nj, m.bits, m.cb, y16, impl->stream, m.frac);
            fractional_output<<<unsigned((n + 255) / 256), 256, 0, impl->stream>>>(y16, impl->y + size_t(t) * n, n);
        }
    } else if (multirow())
        kernels::exl3_dense_gemv_multi(0, impl->x, k, m.trellis, m.suh, m.svh, m.ki, m.nj, m.bits,
                                       m.cb, tokens, impl->y, n, impl->stream);
    else
        for (int t = 0; t < tokens; ++t)
            kernels::exl3_gemv_f32(impl->x + size_t(t) * k, m.suh, m.svh, m.trellis, m.ki, m.nj, m.bits,
                                   m.cb, impl->y + size_t(t) * n, impl->stream);
    check(hipGetLastError(), "launch EXL3 product");
    for (int t = 0; t < tokens; ++t)
        check(hipMemcpyAsync(y + size_t(t) * out, impl->y + size_t(t) * n, size_t(out) * sizeof(float),
                             hipMemcpyDeviceToHost, impl->stream), "copy result");
    const auto t1 = Clock::now();
    check(hipStreamSynchronize(impl->stream), "complete EXL3 product");
    if (stats) {
        stats->dispatch.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(),
                                  std::memory_order_relaxed);
        stats->wait.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t1).count(),
                              std::memory_order_relaxed);
        stats->calls.fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace strata::hy4x

// =====================================================================================================
//  Routed-expert cache (HipExl3Experts): hot experts of the checkpoint on one device, their FFN chain
// =====================================================================================================

#include "hy4_weights.hpp"
#include "hy4_exl3.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <hip/hip_fp16.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstddef>

namespace strata::hy4x {

using hy4::TrellisLinear;

static_assert(HipExl3Experts::kDim == hy4::F && HipExl3Experts::kExperts == hy4::E &&
              HipExl3Experts::kLayers == hy4::NL, "HipExl3Experts is written for the Hy4 routed-expert geometry");

namespace {

constexpr int HAD = 128;                       // the Hadamard order of the EXL3 transform
constexpr int Tiles = 4;                       // output tiles per GEMV block: exl3.cu's GEMV_T
constexpr float Unit = 0.08838834764831845f;   // 1/sqrt(128)
constexpr int Dim = HipExl3Experts::kDim, MaxRoutes = HipExl3Experts::kMaxRoutes, MaxTokens = HipExl3Experts::kMaxTokens;
constexpr int kK3Tiles = Dim / 16;             // 96 tiles along K and N
constexpr int kK3Parts = 6;                    // 16 k-tiles (256 dims) per partition


// One trellis linear as the kernels read it: 40 bytes, carried between host and device as bytes.
struct Mat {
    const uint16_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    int ki, nj, words;
};
static_assert(sizeof(Mat) == 40, "the route descriptor's layout is shared with the device by memcpy");

// Grouped expert descriptor for RDNA3 multi-row K3 mul1 execution.
// Routes that hit the same expert within a tile (up to 8 tokens) share one weight decode pass.
struct GroupDesc {
    Mat gate, up, down;
    int32_t first;
    int32_t rows;
};

// What one chain reads: grouped descriptors, sorted route metadata, and the token rows.
struct Input {
    Mat routes[3 * MaxRoutes];       // sorted by expert group: [gate, up, down] per sorted route
    GroupDesc groups[MaxRoutes];     // [0..num_groups)
    int32_t rows[MaxRoutes];         // token row index for each sorted route
    int32_t orig_route[MaxRoutes];   // original caller route index for each sorted route
    float x[MaxTokens * Dim];
};

// The mul1 codebook value of a 16-bit window: h2f(0x6400 + bytesum(w * 0x83DCD12D)) * h2f(0x1eee) +
// h2f(0xc931), rounded once to fp16, which is what tools/exl3's specification and the CPU reference
// compute.
__device__ __forceinline__ float decode_mul1(uint32_t w) {
    const uint32_t x = w * 0x83DCD12Du;
    const uint32_t s = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24) + 0x6400u;
    return kernels::f32_from_f16(kernels::f16_from_f32(fmaf(float(1024 + (s & 0x3FFu)), 0.00676727294921875f, -10.3828125f)));
}

__device__ __forceinline__ float dev_h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// The 128-point Hadamard in place, exl3.cu's butterfly.
__device__ __forceinline__ void hadamard(float* b, int t) {
    for (int step = 1; step < HAD; step <<= 1) {
        if ((t & step) == 0) {
            const float a = b[t], d = b[t | step];
            b[t] = a + d;
            b[t | step] = a - d;
        }
        __syncthreads();
    }
}

// Hy4's routed SwiGLU, the CPU tier's: with a positive clamp silu(min(clamp, g)) * clamp(u, -clamp,
// clamp); otherwise silu(g) * u.
__device__ __forceinline__ float swiglu(float g, float u, float clamp) {
    if (!(clamp > 0.f)) return g / (1.f + expf(-g)) * u;
    const float gv = fminf(clamp, g), uv = fminf(clamp, fmaxf(-clamp, u));
    return gv / (1.f + expf(-gv)) * uv;
}

using HalfPair = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float rdna_dot2(uint32_t a, uint32_t b, float c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(HalfPair, a),
                                  __builtin_bit_cast(HalfPair, b), c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t rdna_raw_pair_mul1(uint32_t w0, uint32_t w1) {
#if defined(__GFX11__)
    const uint32_t ha = (w0 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t hb = (w1 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t s = __builtin_amdgcn_sad_u8(ha, 0u, 0x64006400u);
    return __builtin_amdgcn_sad_hi_u8(hb, 0u, s);
#else
    (void)w0; (void)w1;
    return 0;
#endif
}

__device__ __forceinline__ uint32_t rdna_alignbit(uint32_t a, uint32_t b, uint32_t s) {
#if defined(__GFX11__)
    return __builtin_amdgcn_alignbit(a, b, s);
#else
    (void)a; (void)b; (void)s;
    return 0;
#endif
}

__device__ __forceinline__ void rdna_sched_barrier() {
#if defined(__GFX11__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// RDNA3 native grouped K3 mul1 GEMV:
// - When FUSED_PRE is true (gate|up), gridDim.z = 2 * num_groups (0..G-1 = gate, G..2G-1 = up),
//   and each active warp (0..rows-1) runs the 2-block H128 register-shuffle prologue directly on
//   x_dev[rows_dev[first + r]] * m.suh before packing slices[r] into LDS (saving a kernel launch
//   and global xh write/read).
// - When FUSED_PRE is false (down), gridDim.z = num_groups and slices[r] come from mid_pairs.
// - Decodes each 16x16 K3 mul1 trellis tile ONCE in registers with 4-tile prefetch + v_alignbit_b32
//   + v_sad_u8/hi_u8, and dots it against all live rows (1..MAX_ROWS) in the group via v_dot2_f32_f16.
template <int MAX_ROWS, bool FUSED_PRE, bool BAND8, bool Frac = false>
__global__ __launch_bounds__(256) void rdna_k3_grouped_kernel(
        const float* __restrict__ x_dev, size_t x_stride, const int32_t* __restrict__ rows_dev,
        const uint32_t* __restrict__ xh_pairs, const float* __restrict__ xh_scale,
        const GroupDesc* __restrict__ groups, int num_groups,
        float* __restrict__ z) {
    constexpr int kWords = Frac ? 28 : 24;
    constexpr int last = Frac ? 11 : 9;
    constexpr int second = Frac ? 7 : 6;
    constexpr int third = Frac ? 4 : 3;
    constexpr int kPartTiles = kK3Tiles / kK3Parts; // 16 k-tiles = 256 elements = 128 half2 pairs
    __shared__ uint32_t slices[MAX_ROWS][kPartTiles * 8];
    __shared__ float sh_scale[MAX_ROWS];

    const int tid = int(threadIdx.x);
    const int bz = int(blockIdx.z);
    const int g = (!FUSED_PRE || bz < num_groups) ? bz : (bz - num_groups);
    const GroupDesc gd = groups[g];
    const Mat m = !FUSED_PRE ? gd.down : (bz >= num_groups ? gd.up : gd.gate);
    const int first = gd.first;
    const int rows = gd.rows < MAX_ROWS ? gd.rows : MAX_ROWS;

    const int lane = tid & 31, wave = tid >> 5;
    const int part = int(blockIdx.y);
    const int kt0 = part * kPartTiles, kt1 = kt0 + kPartTiles;
    const int nt = int(blockIdx.x) * 8 + wave;

    if constexpr (FUSED_PRE) {
        (void)xh_pairs;
        (void)xh_scale;
        if (wave < rows) {
            const float* xrow = x_dev + size_t(rows_dev[first + wave]) * x_stride + kt0 * 16;
            const uint16_t* suh = m.suh + kt0 * 16;
            float raw[2][4];
            float amax = 0.f;
            #pragma unroll
            for (int rd = 0; rd < 2; ++rd) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int pos = rd * 128 + lane + 32 * i;
                    float v = xrow[pos] * dev_h2f(suh[pos]);
                    #pragma unroll
                    for (int s = 1; s < 32; s <<= 1) {
                        const float d = __shfl_xor(v, s, 32);
                        v = (lane & s) ? (d - v) : (v + d);
                    }
                    raw[rd][i] = v;
                }
                const float a0 = raw[rd][0], a1 = raw[rd][1], a2 = raw[rd][2], a3 = raw[rd][3];
                raw[rd][0] = a0 + a1;
                raw[rd][1] = a0 - a1;
                raw[rd][2] = a2 + a3;
                raw[rd][3] = a2 - a3;
                const float c0 = raw[rd][0], c1 = raw[rd][1], c2 = raw[rd][2], c3 = raw[rd][3];
                raw[rd][0] = (c0 + c2) * Unit;
                raw[rd][1] = (c1 + c3) * Unit;
                raw[rd][2] = (c0 - c2) * Unit;
                raw[rd][3] = (c1 - c3) * Unit;
                #pragma unroll
                for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(raw[rd][i]));
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float sc = (amax > 0.f) ? (amax * (1.f / 32.f)) : 1.f;
            const float inv = (amax > 0.f) ? (32.f / amax) : 0.f;
            if (lane == 0) sh_scale[wave] = sc;
            #pragma unroll
            for (int rd = 0; rd < 2; ++rd) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = raw[rd][i] * inv;
                    const float nx = __shfl_down(v, 1, 32);
                    if ((lane & 1) == 0) {
                        const uint16_t lo = __half_as_ushort(__float2half_rn(v));
                        const uint16_t hi = __half_as_ushort(__float2half_rn(nx));
                        slices[wave][rd * 64 + (lane >> 1) + 16 * i] = uint32_t(lo) | (uint32_t(hi) << 16);
                    }
                }
            }
        }
    } else {
        (void)x_dev;
        (void)x_stride;
        (void)rows_dev;
        // Stage the group's live rows for this K-partition into LDS (128 uint32 half2 pairs per row).
        for (int mm = 0; mm < rows; ++mm) {
            const uint32_t* src = xh_pairs + size_t(first + mm) * (Dim / 2) + kt0 * 8;
            if (tid < kPartTiles * 8) slices[mm][tid] = src[tid];
        }
        if (tid < rows) sh_scale[tid] = xh_scale[first + tid];
    }
    __syncthreads();

    const uint32_t* tr = reinterpret_cast<const uint32_t*>(m.trellis);
    const int bf0 = 3 * (8 * lane + 1) + int(Frac) * 4 * lane - 16 + kWords * 32;
    const int bf1 = bf0 + (Frac ? 14 : 12);
    const int w0a = (bf0 >> 5) % kWords, w0b = ((bf0 + last + 15) >> 5) % kWords;
    const int w1a = (bf1 >> 5) % kWords, w1b = ((bf1 + last + 15) >> 5) % kWords;
    const uint32_t sh0 = uint32_t(32 * ((bf0 + last + 15) >> 5) + 16 - last - bf0);
    const uint32_t sh1 = uint32_t(32 * ((bf1 + last + 15) >> 5) + 16 - last - bf1);

    uint32_t pf0[4], pf1[4], pf2[4], pf3[4];
    auto load = [&](int kt, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
        a = b = c = d = 0;
        if (kt >= kt1 || nt >= kK3Tiles) return;
        const uint32_t* tw = BAND8
                                 ? (tr + (size_t(blockIdx.x) * kK3Tiles * 8 + size_t(kt) * 8 + size_t(wave)) * kWords)
                                 : (tr + (size_t(kt) * kK3Tiles + size_t(nt)) * kWords);
        a = tw[w0a]; b = tw[w0b];
        c = tw[w1a]; d = tw[w1b];
    };
    #pragma unroll
    for (int p = 0; p < 4; ++p) load(kt0 + p, pf0[p], pf1[p], pf2[p], pf3[p]);

    float acc0[MAX_ROWS], acc1[MAX_ROWS], xsum[MAX_ROWS];
    #pragma unroll
    for (int mm = 0; mm < MAX_ROWS; ++mm) acc0[mm] = acc1[mm] = xsum[mm] = 0.f;

    const int lane_pair = lane & 3;
    for (int kt = kt0; kt < kt1; ++kt) {
        const int at = (kt - kt0) & 3;
        const uint32_t a = pf0[at], b = pf1[at], c = pf2[at], d = pf3[at];
        load(kt + 4, pf0[at], pf1[at], pf2[at], pf3[at]);
        rdna_sched_barrier();

        const uint32_t run0 = rdna_alignbit(a, b, sh0);
        const uint32_t run1 = rdna_alignbit(c, d, sh1);
        const uint32_t w0 = rdna_raw_pair_mul1(run0 >> last, run0 >> second);
        const uint32_t w1 = rdna_raw_pair_mul1(run0 >> third, run0);
        const uint32_t w2 = rdna_raw_pair_mul1(run1 >> last, run1 >> second);
        const uint32_t w3 = rdna_raw_pair_mul1(run1 >> third, run1);

        const int p0 = (kt - kt0) * 8 + lane_pair;
        const int p1 = p0 + 4;
        #pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            const uint32_t x0 = slices[mm][p0];
            const uint32_t x1 = slices[mm][p1];
            acc0[mm] = rdna_dot2(w0, x0, acc0[mm]);
            acc0[mm] = rdna_dot2(w1, x1, acc0[mm]);
            acc1[mm] = rdna_dot2(w2, x0, acc1[mm]);
            acc1[mm] = rdna_dot2(w3, x1, acc1[mm]);
            xsum[mm] += dev_h2f(uint16_t(x0)) + dev_h2f(uint16_t(x0 >> 16)) +
                        dev_h2f(uint16_t(x1)) + dev_h2f(uint16_t(x1 >> 16));
        }
    }

    #pragma unroll
    for (int delta = 1; delta <= 2; delta <<= 1) {
        #pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            acc0[mm] += __shfl_xor(acc0[mm], delta, 32);
            acc1[mm] += __shfl_xor(acc1[mm], delta, 32);
            xsum[mm] += __shfl_xor(xsum[mm], delta, 32);
        }
    }

    if ((lane & 3) == 0 && nt < kK3Tiles) {
        const int col = nt * 16 + (lane >> 2);
        const int route_offset = (FUSED_PRE && bz >= num_groups) ? MaxRoutes : 0;
        #pragma unroll
        for (int mm = 0; mm < MAX_ROWS; ++mm) {
            if (mm >= rows) break;
            const int r_idx = route_offset + first + mm;
            const float sc = sh_scale[mm];
            float* dst = z + (size_t(r_idx) * kK3Parts + part) * Dim + col;
            dst[0] = fmaf(acc0[mm], 0.00676727294921875f, xsum[mm] * -10.3828125f) * sc;
            dst[8] = fmaf(acc1[mm], 0.00676727294921875f, xsum[mm] * -10.3828125f) * sc;
        }
    }
}

template <bool FUSED_PRE>
void launch_rdna_k3_grouped(int max_grows, bool band8, dim3 grid, hipStream_t st,
                            const float* x_dev, size_t x_stride, const int32_t* rows_dev,
                            const uint32_t* xp, const float* xs, const GroupDesc* groups_dev,
                            int num_groups, float* z_out, bool frac) {
    auto go = [&](auto mr, auto b8, auto half_rate) {
        rdna_k3_grouped_kernel<decltype(mr)::value, FUSED_PRE, decltype(b8)::value, decltype(half_rate)::value>
            <<<grid, 256, 0, st>>>(
            x_dev, x_stride, rows_dev, xp, xs, groups_dev, num_groups, z_out);
    };
    auto by_rows = [&](auto b8, auto half_rate) {
        if (max_grows <= 1) go(std::integral_constant<int, 1>{}, b8, half_rate);
        else if (max_grows <= 2) go(std::integral_constant<int, 2>{}, b8, half_rate);
        else if (max_grows <= 4) go(std::integral_constant<int, 4>{}, b8, half_rate);
        else go(std::integral_constant<int, 8>{}, b8, half_rate);
    };
    if (frac) by_rows(std::false_type{}, std::true_type{});
    else if (band8) by_rows(std::true_type{}, std::false_type{});
    else by_rows(std::false_type{}, std::false_type{});
}

__global__ __launch_bounds__(256) void copy_bytes_64_kernel(
        const uint4* __restrict__ src, uint4* __restrict__ dst, int n_vec) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < n_vec) dst[idx] = src[idx];
}

// One 256-thread block per sorted route r: reduces gate and up partitions, runs H128 + svh on both,
// applies Hy4's clamped SwiGLU, scales by down.suh, runs H128, and packs normalized FP16 pairs for down.
__global__ __launch_bounds__(256) void middle_grouped_f16_kernel(
        const float* __restrict__ zg, const float* __restrict__ zu,
        const Mat* __restrict__ mats, float clamp,
        uint32_t* __restrict__ mid_pairs, float* __restrict__ mid_scale) {
    __shared__ float bfly[2][HAD];
    __shared__ float smax[256];
    const int tid = int(threadIdx.x);
    const int r = int(blockIdx.x);
    const int half = tid >> 7, t = tid & 127;
    const uint16_t* g_svh = mats[3 * r].svh;
    const uint16_t* u_svh = mats[3 * r + 1].svh;
    const uint16_t* d_suh = mats[3 * r + 2].suh;

    float vals[6];
    float local_max = 0.f;
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * HAD + t;
        float g = zg[size_t(r) * kK3Parts * Dim + idx];
        float u = zu[size_t(r) * kK3Parts * Dim + idx];
        #pragma unroll
        for (int k = 1; k < kK3Parts; ++k) {
            g += zg[(size_t(r) * kK3Parts + k) * Dim + idx];
            u += zu[(size_t(r) * kK3Parts + k) * Dim + idx];
        }
        #pragma unroll
        for (int step = 1; step < HAD; step <<= 1) {
            __syncthreads();
            bfly[half][t] = g;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            g = (t & step) ? (d - g) : (d + g);
        }
        const float gate = g * Unit * dev_h2f(g_svh[idx]);

        #pragma unroll
        for (int step = 1; step < HAD; step <<= 1) {
            __syncthreads();
            bfly[half][t] = u;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            u = (t & step) ? (d - u) : (d + u);
        }
        const float up = u * Unit * dev_h2f(u_svh[idx]);

        float m = swiglu(gate, up, clamp) * dev_h2f(d_suh[idx]);
        #pragma unroll
        for (int step = 1; step < HAD; step <<= 1) {
            __syncthreads();
            bfly[half][t] = m;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            m = (t & step) ? (d - m) : (d + m);
        }
        m *= Unit;
        vals[p] = m;
        local_max = fmaxf(local_max, fabsf(m));
    }
    smax[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    const float amax = smax[0];
    const float scale = (amax > 0.f) ? (amax * (1.f / 32.f)) : 1.f;
    const float inv_scale = (amax > 0.f) ? (32.f / amax) : 0.f;
    if (tid == 0) mid_scale[r] = scale;

    uint16_t* dst16 = reinterpret_cast<uint16_t*>(mid_pairs + size_t(r) * (Dim / 2));
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * HAD + t;
        dst16[idx] = __half_as_ushort(__float2half_rn(vals[p] * inv_scale));
    }
}

// Reduces down partitions, applies H128 + down.svh, and scatters in caller's original route order,
// packing to normalized FP16 + per-row scale so PCIe D2H transfers half the bytes without overflow.
__global__ __launch_bounds__(256) void postscale_grouped_f16_kernel(
        const float* __restrict__ z_down, const Mat* __restrict__ mats,
        const int32_t* __restrict__ orig_route, uint16_t* __restrict__ out16,
        float* __restrict__ out_scale) {
    __shared__ float bfly[2][HAD];
    __shared__ float smax[256];
    const int tid = int(threadIdx.x);
    const int r = int(blockIdx.x);
    const int dst_r = orig_route[r];
    const int half = tid >> 7, t = tid & 127;
    const uint16_t* svh = mats[3 * r + 2].svh;

    float vals[6];
    float local_max = 0.f;
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * HAD + t;
        float v = z_down[size_t(r) * kK3Parts * Dim + idx];
        #pragma unroll
        for (int k = 1; k < kK3Parts; ++k) v += z_down[(size_t(r) * kK3Parts + k) * Dim + idx];
        #pragma unroll
        for (int step = 1; step < HAD; step <<= 1) {
            __syncthreads();
            bfly[half][t] = v;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            v = (t & step) ? (d - v) : (d + v);
        }
        v = v * Unit * dev_h2f(svh[idx]);
        vals[p] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    smax[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    const float amax = smax[0];
    const float scale = (amax > 0.f) ? (amax * (1.f / 32.f)) : 1.f;
    const float inv_scale = (amax > 0.f) ? (32.f / amax) : 0.f;
    if (tid == 0) out_scale[dst_r] = scale;

    uint16_t* dst = out16 + size_t(dst_r) * Dim;
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * HAD + t;
        dst[idx] = __half_as_ushort(__float2half_rn(vals[p] * inv_scale));
    }
}

// Peer P2P metadata copy + hardware-ordered wait for `xr` BAR1 writes from GPU 0,
// staging `xr` from uncached BAR1 landing VRAM into L2-cached `xr_cached_dst` for grouped GEMV reuse.
__global__ __launch_bounds__(256) void copy_meta_wait_xr_kernel(
        const uint4* __restrict__ src, uint4* __restrict__ dst, int n_vec,
        const uint4* __restrict__ xr_uncached_src, uint4* __restrict__ xr_cached_dst, int xr_vec,
        const uint32_t* __restrict__ xr_seq_dev, uint32_t xr_gen, const uint32_t* abort_dev) {
    __shared__ bool aborted;
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx < n_vec) dst[idx] = src[idx];
    if (xr_seq_dev) {
        if (threadIdx.x == 0) {
            aborted = false;
            uint32_t iter = 0;
            while (__hip_atomic_load(xr_seq_dev, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != xr_gen) {
                if (abort_dev && (((++iter) & 4095u) == 0u) &&
                    __hip_atomic_load(abort_dev, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) {
                    aborted = true;
                    break;
                }
#if defined(__HIP_PLATFORM_AMD__)
                __builtin_amdgcn_s_sleep(2);
#endif
            }
            __threadfence_system();
        }
        __syncthreads();
        for (int j = idx; j < xr_vec; j += int(gridDim.x) * 256) {
            xr_cached_dst[j] = aborted ? uint4{} : xr_uncached_src[j];
        }
    }
}

// Peer P2P postscale: reduces down partitions, applies H128 + down.svh, normalizes to FP16 + scale,
// stages contiguous 16-byte vectors in LDS, pushes them directly to GPU 0 VRAM over BAR1, and signals
// GPU 0's uncached VRAM doorbell once the final block finishes flushing.
__global__ __launch_bounds__(256) void postscale_p2p_f16_signal_kernel(
        const float* __restrict__ z_down, const Mat* __restrict__ mats,
        const int32_t* __restrict__ dst_slots, uint8_t* __restrict__ gpu0_pkt,
        uint32_t* __restrict__ blk_cnt, uint32_t* __restrict__ done_seq_dev, uint32_t done_gen) {
    __shared__ float bfly[2][HAD];
    __shared__ float smax[256];
    alignas(16) __shared__ uint16_t srow[Dim];
    const int tid = int(threadIdx.x);
    const int r = int(blockIdx.x);
    const int half = tid >> 7, t = tid & 127;
    const uint16_t* svh = mats[3 * r + 2].svh;

    float vals[6];
    float local_max = 0.f;
    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * HAD + t;
        float v = z_down[size_t(r) * kK3Parts * Dim + idx];
        #pragma unroll
        for (int k = 1; k < kK3Parts; ++k) v += z_down[(size_t(r) * kK3Parts + k) * Dim + idx];
        #pragma unroll
        for (int step = 1; step < HAD; step <<= 1) {
            __syncthreads();
            bfly[half][t] = v;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            v = (t & step) ? (d - v) : (d + v);
        }
        v = v * Unit * dev_h2f(svh[idx]);
        vals[p] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    smax[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    const float amax = smax[0];
    const float scale = (amax > 0.f) ? (amax * (1.f / 32.f)) : 1.f;
    const float inv_scale = (amax > 0.f) ? (32.f / amax) : 0.f;

    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * HAD + t;
        srow[idx] = __half_as_ushort(__float2half_rn(vals[p] * inv_scale));
    }
    __syncthreads();

    auto* out_scale = reinterpret_cast<float*>(gpu0_pkt);
    auto* out_dst = reinterpret_cast<int32_t*>(gpu0_pkt + MaxRoutes * sizeof(float));
    auto* out16 = reinterpret_cast<uint16_t*>(gpu0_pkt + MaxRoutes * (sizeof(float) + sizeof(int32_t)));
    if (tid == 0) {
        out_scale[r] = scale;
        out_dst[r] = dst_slots[r];
    }
    if (tid < Dim / 8) {
        reinterpret_cast<uint4*>(out16 + size_t(r) * Dim)[tid] = reinterpret_cast<const uint4*>(srow)[tid];
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        bool last = true;
        if (gridDim.x > 1) {
            const uint32_t prev = atomicAdd(blk_cnt, 1u);
            if (prev + 1u == gridDim.x) *blk_cnt = 0u;
            else last = false;
        }
        if (last) {
            __threadfence_system();
            __hip_atomic_store(done_seq_dev, done_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

// Device-resident postscale: reduces down partitions, applies H128 + down.svh, and scatters FP32
// directly into `parts_dev + dst_slots[r] * Dim` in VRAM (matching the FP16-rounded chain arithmetic).
__global__ __launch_bounds__(256) void postscale_scatter_f32_kernel(
        const float* __restrict__ z_down, const Mat* __restrict__ mats,
        const int32_t* __restrict__ dst_slots, float* __restrict__ parts_dev) {
    __shared__ float bfly[2][HAD];
    const int tid = int(threadIdx.x);
    const int r = int(blockIdx.x);
    const int dst_r = dst_slots[r];
    const int half = tid >> 7, t = tid & 127;
    const uint16_t* svh = mats[3 * r + 2].svh;
    float* dst = parts_dev + size_t(dst_r) * Dim;

    #pragma unroll
    for (int p = 0; p < 6; ++p) {
        const int idx = (2 * p + half) * HAD + t;
        float v = z_down[size_t(r) * kK3Parts * Dim + idx];
        #pragma unroll
        for (int k = 1; k < kK3Parts; ++k) v += z_down[(size_t(r) * kK3Parts + k) * Dim + idx];
        #pragma unroll
        for (int step = 1; step < HAD; step <<= 1) {
            __syncthreads();
            bfly[half][t] = v;
            __syncthreads();
            const float d = bfly[half][t ^ step];
            v = (t & step) ? (d - v) : (d + v);
        }
        dst[idx] = v * Unit * dev_h2f(svh[idx]);
    }
}

// xh[e] = H(x[row[e]] * suh) / sqrt(128) for the gate/up launch (non-GFX11 / non-K3 fallback).
__global__ void prescale_kernel(const float* __restrict__ x, const int* __restrict__ rows,
                                const Mat* __restrict__ mats, int routes, float* __restrict__ xh) {
    __shared__ float b[HAD];
    const int e = blockIdx.y, t = threadIdx.x, idx = blockIdx.x * HAD + t;
    const Mat& m = mats[e < routes ? 3 * e : 3 * (e - routes) + 1];
    b[t] = x[size_t(rows[e < routes ? e : e - routes]) * Dim + idx] * kernels::f32_from_f16(m.suh[idx]);
    __syncthreads();
    hadamard(b, t);
    xh[size_t(e) * Dim + idx] = b[t] * Unit;
}

__global__ void __launch_bounds__(256, 6) gemv_kernel(const float* __restrict__ xh, const Mat* __restrict__ mats,
                                                      int routes, int down, int band8, const int* __restrict__ pinv,
                                                      float* __restrict__ z) {
    const int e = blockIdx.z;
    const Mat& m = mats[down ? 3 * e + 2 : (e < routes ? 3 * e : 3 * (e - routes) + 1)];
    const int c = threadIdx.x & 15, sub = threadIdx.x >> 4;
    const int ki = m.ki, nj = m.nj, words = m.words, nw = words >> 1, bits = words >> 4;
    const int ns = gridDim.y * 16;
    const int cid = blockIdx.y * 16 + sub;
    const int k0 = (ki * cid) / ns, k1 = (ki * (cid + 1)) / ns;
    const uint16_t* trellis = m.trellis;
    const float* xhe = xh + size_t(e) * (ki * 16);
    int wo[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int t = pinv[r * 16 + c];
        const int end = (t + 1) * bits + ((words & 8) ? (t + 1) / 2 : 0);
        const int b0 = end - 16 + nw * 32, b2 = b0 + 16;
        const int i0 = b0 >> 5, i1 = (b2 - 1) >> 5;
        wo[r] = (i0 % nw) | ((i1 % nw) << 8) | (((i1 + 1) * 32 - b2) << 16);
    }
    float acc[Tiles];
    #pragma unroll
    for (int t = 0; t < Tiles; ++t) acc[t] = 0.f;
    for (int i = k0; i < k1; ++i) {
        const uint32_t* twp[Tiles];
        #pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int j = blockIdx.x + t * gridDim.x;
            const size_t tile_idx = band8 ? ((size_t(j >> 3) * size_t(ki) + size_t(i)) * 8 + size_t(j & 7))
                                          : (size_t(i) * size_t(nj) + size_t(j));
            twp[t] = j < nj ? reinterpret_cast<const uint32_t*>(trellis + tile_idx * size_t(words)) : nullptr;
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float xr = xhe[i * 16 + r];
            const int g = wo[r];
            #pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                if (!twp[t]) continue;
                const uint64_t both = (uint64_t(twp[t][g & 255]) << 32) | twp[t][(g >> 8) & 255];
                acc[t] = fmaf(xr, decode_mul1(uint16_t(both >> (g >> 16))), acc[t]);
            }
        }
    }
    __shared__ float red[Tiles][16][16];
    #pragma unroll
    for (int t = 0; t < Tiles; ++t) red[t][sub][c] = acc[t];
    __syncthreads();
    if (sub == 0) {
        const int n = nj * 16;
        #pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int j = blockIdx.x + t * gridDim.x;
            if (j >= nj) break;
            float s = 0.f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) s += red[t][k][c];
            z[(size_t(e) * gridDim.y + blockIdx.y) * n + j * 16 + c] = s;
        }
    }
}

__global__ void middle_kernel(const float* __restrict__ zg, const float* __restrict__ zu, int parts,
                              const Mat* __restrict__ mats, float clamp, float* __restrict__ mid) {
    __shared__ float b[HAD];
    const int e = blockIdx.y, t = threadIdx.x, idx = blockIdx.x * HAD + t;
    float g = zg[size_t(e) * parts * Dim + idx], u = zu[size_t(e) * parts * Dim + idx];
    for (int p = 1; p < parts; ++p) {
        g += zg[(size_t(e) * parts + p) * Dim + idx];
        u += zu[(size_t(e) * parts + p) * Dim + idx];
    }
    b[t] = g;
    __syncthreads();
    hadamard(b, t);
    const float gate = b[t] * Unit * kernels::f32_from_f16(mats[3 * e].svh[idx]);
    b[t] = u;
    __syncthreads();
    hadamard(b, t);
    const float up = b[t] * Unit * kernels::f32_from_f16(mats[3 * e + 1].svh[idx]);
    b[t] = swiglu(gate, up, clamp) * kernels::f32_from_f16(mats[3 * e + 2].suh[idx]);
    __syncthreads();
    hadamard(b, t);
    mid[size_t(e) * Dim + idx] = b[t] * Unit;
}

__global__ void postscale_kernel(const float* __restrict__ z, int parts, const Mat* __restrict__ mats,
                                 const int32_t* __restrict__ orig_route, float* __restrict__ out) {
    __shared__ float b[HAD];
    const int e = blockIdx.y, t = threadIdx.x, idx = blockIdx.x * HAD + t;
    const int dst_e = orig_route ? orig_route[e] : e;
    float v = z[size_t(e) * parts * Dim + idx];
    for (int p = 1; p < parts; ++p) v += z[(size_t(e) * parts + p) * Dim + idx];
    b[t] = v;
    __syncthreads();
    hadamard(b, t);
    out[size_t(dst_e) * Dim + idx] = b[t] * Unit * kernels::f32_from_f16(mats[3 * e + 2].svh[idx]);
}

// exl3.cu's build_pinv: the tensor-core permutation of a 16x16 tile, pinv[row * 16 + col] = stored position.
void build_pinv(int* pinv) {
    for (int t = 0; t < 256; ++t) {
        const int g = t >> 3, s = t & 7;
        const int r0 = (g % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9, c0 = g / 4, c1 = c0 + 8;
        const int r = (s & 3) == 0 ? r0 : (s & 3) == 1 ? r1 : (s & 3) == 2 ? r2 : r3;
        const int c = s < 4 ? c0 : c1;
        pinv[r * 16 + c] = t;
    }
}

// Fast AVX2+F16C unpack of scaled FP16 rows to FP32 on host.
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__)
__attribute__((target("avx2,f16c")))
#endif
void unpack_scaled_f16_rows(const uint16_t* src16, const float* scales, float* dst, int count) {
#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__)
    for (int r = 0; r < count; ++r) {
        const __m256 vsc = _mm256_set1_ps(scales[r]);
        const uint16_t* s = src16 + size_t(r) * Dim;
        float* d = dst + size_t(r) * Dim;
        for (int j = 0; j < Dim; j += 8) {
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + j));
            _mm256_storeu_ps(d + j, _mm256_mul_ps(_mm256_cvtph_ps(h), vsc));
        }
    }
#else
    for (int r = 0; r < count; ++r) {
        const float sc = scales[r];
        for (int j = 0; j < Dim; ++j)
            dst[size_t(r) * Dim + j] = kernels::f32_from_f16(src16[size_t(r) * Dim + j]) * sc;
    }
#endif
}

// An expert's record holds its three linears, gate, up and down, in that order.
constexpr int Parts = 3;

} // namespace


struct HipExl3Experts::Impl {
    static constexpr int kMetaRing = 128;
    static constexpr size_t kMetaSlotBytes = offsetof(Input, x) + 64;
    int dev = -1;
    bool is_gfx11 = false;
    bool is_band8 = false;
    bool is_arena_avx2_swz2 = false;
    bool rdna_pending = false;
    bool peer_zero_sdma = true;
    int mapped_meta_mode = 1;    // 0: hipMemcpyAsync, 1: GFX copy kernel, 2: direct mapped read
    uint32_t meta_cursor = 0;
    size_t reserve = 0;
    hipStream_t stream = nullptr;
    hipEvent_t done_ev = nullptr;
    uint8_t* stage = nullptr;          // pinned mapped host: compact packed input packet
    uint8_t* stage_dev = nullptr;      // device view of stage
    uint8_t* in = nullptr;             // device copy of compact input packet
    uint8_t* meta_stage = nullptr;     // pinned mapped host: 128-slot metadata ring for enqueue_device
    uint8_t* meta_stage_dev = nullptr; // device view of meta_stage
    uint8_t* meta_in = nullptr;        // device: 128-slot metadata ring for enqueue_device
    float* xh = nullptr;               // [2 * MaxRoutes][Dim]: fallback gate/up inputs
    float* xh_scale = nullptr;         // [3 * MaxRoutes] scales
    float* z = nullptr;                // [2 * MaxRoutes][parts][Dim]: gate and up partial products
    float* mid = nullptr;              // [MaxRoutes][Dim]: clamped SwiGLU intermediate
    float* z_down = nullptr;           // [MaxRoutes][parts][Dim]
    float* y = nullptr;                // [MaxRoutes][Dim] (or compact OutPacket)
    int* pinv = nullptr;
    uint32_t* p2p_blk_cnt_d = nullptr; // [kLayers] arrival counters for P2P BAR1 completion
    uint8_t* out_pkt = nullptr;        // pinned mapped host: compact fp16 + scales packet
    uint8_t* out_pkt_dev = nullptr;    // device view of out_pkt
    float* out = nullptr;              // pinned/host fp32 rows returned by finish()
    // The cache block and its slots.
    uint8_t* arena = nullptr;    // the reserved block; upload() and the fills write slots in it
    size_t arena_left = 0;
    int layers = 0, slots = 0, lent_ranks = 0, bits = 0, frac = 0;
    size_t record = 0;           // bytes of one expert's record, 0 until the slots are configured
    RecordParts layout{};        // where the nine parts sit in a record of this bitrate
    std::vector<int32_t> owner;  // [slot][layer]: the expert a slot holds or is being filled with, -1 empty
    std::vector<uint8_t> state;  // [slot][layer]: 0 empty, 1 filling, 2 ready
    std::vector<int32_t> where;  // [layer][expert]: the slot of a resident expert, -1
    std::vector<DeviceExpert> table;    // [layer][expert]: valid where the slot is ready
    // Fills: a stream of their own and a ring of pinned staging records.
    hipStream_t fill_stream = nullptr;
    hipEvent_t order_ev = nullptr;   // orders fills behind the host's compute stream (order_fills_after)
    uint8_t* ring = nullptr;     // pinned: kFillRing records
    std::array<hipEvent_t, HipExl3Experts::kFillRing> events{};
    bool ring_busy[HipExl3Experts::kFillRing] = {};
    struct Fill { int ring, layer, slot, expert; };
    std::deque<Fill> fills_pending;
    uint64_t fills = 0;
    size_t fill_bytes = 0;
    size_t cached = 0;           // bytes in slots that hold or are receiving an expert
    int pcie_lanes = 16;
    double pcie_gbps = 16.0;
    int max_adapt_inflight = 4;
    int parts = 1, chain_pending = 0;
    std::vector<void*> blocks;
    hy4::GemvStats* stats = nullptr;
    hy4::GemvStats own;
    hy4::GemvStats& s() { return stats ? *stats : own; }
    // Rank-major slot layout: ((slot * layers) + layer) * record so tail ranks are contiguous across all layers.
    uint8_t* slot_address(int layer, int slot) const {
        return arena + (size_t(slot) * size_t(layers) + size_t(layer)) * record;
    }
    size_t slot_index(int layer, int slot) const { return size_t(slot) * size_t(layers) + size_t(layer); }
    size_t expert_index(int layer, int expert) const { return size_t(layer) * size_t(kExperts) + size_t(expert); }
    bool in_range(int layer, int expert) const { return layer >= 0 && layer < layers && expert >= 0 && expert < kExperts; }
    // Slot `slot` of `layer` now holds `expert`: named by expert() from here on.
    void publish(int layer, int slot, int expert) {
        auto* base = reinterpret_cast<uint16_t*>(slot_address(layer, slot));
        DeviceExpert t{};
        DeviceLinear* out_lin[Parts] = {&t.gate, &t.up, &t.down};
        for (int p = 0; p < Parts; ++p)
            *out_lin[p] = {base + layout.trellis[size_t(p)] / 2, base + layout.suh[size_t(p)] / 2,
                           base + layout.svh[size_t(p)] / 2, kDim / 16, kDim / 16, bits, 2, frac};
        table[expert_index(layer, expert)] = t;
        where[expert_index(layer, expert)] = slot;
        owner[slot_index(layer, slot)] = expert;
        state[slot_index(layer, slot)] = 2;
    }
    ~Impl() {
        if (dev < 0) return;
        (void)hipSetDevice(dev);
        if (stream) (void)hipStreamSynchronize(stream);
        // No fill may still be reading the pinned ring when it is freed.
        if (fill_stream) (void)hipStreamSynchronize(fill_stream);
        for (auto* b : blocks) if (b) (void)hipFree(b);
        for (void* p : {static_cast<void*>(in), static_cast<void*>(meta_in), static_cast<void*>(xh),
                        static_cast<void*>(xh_scale), static_cast<void*>(z), static_cast<void*>(mid),
                        static_cast<void*>(z_down), static_cast<void*>(y), static_cast<void*>(pinv),
                        static_cast<void*>(p2p_blk_cnt_d)})
            if (p) (void)hipFree(p);
        for (void* p : {static_cast<void*>(stage), static_cast<void*>(meta_stage),
                        static_cast<void*>(out_pkt), static_cast<void*>(out), static_cast<void*>(ring)})
            if (p) (void)hipHostFree(p);
        if (fill_stream) {
            for (hipEvent_t& e : events)
                if (e) (void)hipEventDestroy(e);
            (void)hipEventDestroy(order_ev);
            (void)hipStreamDestroy(fill_stream);
        }
        if (done_ev) (void)hipEventDestroy(done_ev);
        if (stream) (void)hipStreamDestroy(stream);
    }
};

HipExl3Experts::HipExl3Experts(int device, size_t reserve_bytes) : impl(std::make_unique<Impl>()) {
    check(hipSetDevice(device), "select expert device");
    impl->dev = device;
    impl->reserve = reserve_bytes;
    impl->parts = kK3Parts;   // 6 partitions x 16 k-tiles = 96 tiles (1536 dims)
    const int parts = impl->parts;
    constexpr size_t kMaxInPkt = sizeof(Input) + 256;
    constexpr size_t kMaxOutPkt = size_t(MaxRoutes) * sizeof(float) + size_t(MaxRoutes) * Dim * sizeof(uint16_t) + 256;
    const size_t meta_ring_bytes = Impl::kMetaRing * Impl::kMetaSlotBytes;
    const size_t scratch = kMaxInPkt + meta_ring_bytes + size_t(2 * MaxRoutes) * Dim * 4 + size_t(3 * MaxRoutes) * 4 +
                           size_t(2 * MaxRoutes) * parts * Dim * 4 +
                           size_t(MaxRoutes) * Dim * 4 * 2 + size_t(MaxRoutes) * parts * Dim * 4 + 256 * 4;
    size_t free = 0, total = 0;
    check(hipMemGetInfo(&free, &total), "VRAM query");
    if (scratch + reserve_bytes > free)
        throw std::runtime_error("Hy4 EXL3 experts: device " + std::to_string(device) + " has " +
                                 std::to_string(free >> 20) + " MiB free; the chain's scratch (" +
                                 std::to_string(scratch >> 20) + " MiB) does not fit above the " +
                                 std::to_string(reserve_bytes >> 20) + " MiB reserve");
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, device), "device properties");
    impl->is_gfx11 = std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
                     std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
    detect_pcie_bottleneck(prop.pciDomainID, prop.pciBusID, prop.pciDeviceID,
                           impl->pcie_lanes, impl->pcie_gbps);
    // Size per-round in-flight fills (~2.55 MiB each) so background DMA finishes within ~0.5-0.8 ms
    // (inside the ~3.6 ms DFly2 draft window) without stalling narrow chipset links during verify.
    impl->max_adapt_inflight = (impl->pcie_gbps >= 20.0) ? 4 : (impl->pcie_gbps >= 10.0 ? 2 : 1);
    if (const char* env_inf = std::getenv("HY4_ADAPT_MAX_INFLIGHT"); env_inf && *env_inf)
        impl->max_adapt_inflight = std::clamp(std::atoi(env_inf), 1, int(kFillRing));
    if (const char* env_p = std::getenv("HY4_PEER_ZERO_SDMA"))
        impl->peer_zero_sdma = std::strcmp(env_p, "0") != 0;
    if (const char* env_m = std::getenv("HY4_MAPPED_META"))
        impl->mapped_meta_mode = std::atoi(env_m);
    std::cerr << "Hy4 EXL3 experts: device " << device << " (PCI " << std::hex << prop.pciBusID << std::dec
              << ", effective PCIe x" << impl->pcie_lanes << " ~" << int(impl->pcie_gbps + 0.5) << " GB/s, adapt inflight<="
              << impl->max_adapt_inflight << ", " << prop.gcnArchName
              << (impl->is_gfx11 ? " RDNA3/4 grouped fdot2" : " scalar")
              << "), chain scratch " << (scratch >> 20) << " MiB, reserve " << (reserve_bytes >> 20) << " MiB\n";
    check(hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking), "create expert stream");
    check(hipEventCreateWithFlags(&impl->done_ev, hipEventDisableTiming), "create expert completion event");
    check(hipMalloc(&impl->in, kMaxInPkt), "allocate expert staging");
    check(hipMalloc(&impl->meta_in, meta_ring_bytes), "allocate expert device metadata ring");
    check(hipMalloc(&impl->xh, size_t(2 * MaxRoutes) * Dim * 4), "allocate expert gate/up inputs");
    check(hipMalloc(&impl->xh_scale, size_t(3 * MaxRoutes) * sizeof(float)), "allocate expert row scales");
    check(hipMalloc(&impl->z, size_t(2 * MaxRoutes) * parts * Dim * 4), "allocate expert gate/up partials");
    check(hipMalloc(&impl->mid, size_t(MaxRoutes) * Dim * 4), "allocate expert intermediates");
    check(hipMalloc(&impl->z_down, size_t(MaxRoutes) * parts * Dim * 4), "allocate expert down partials");
    check(hipMalloc(&impl->y, size_t(MaxRoutes) * Dim * 4), "allocate expert rows");
    check(hipMalloc(&impl->pinv, 256 * 4), "allocate expert permutation");
    check(hipMalloc(&impl->p2p_blk_cnt_d, kLayers * sizeof(uint32_t)), "allocate expert P2P block counters");
    check(hipMemset(impl->p2p_blk_cnt_d, 0, kLayers * sizeof(uint32_t)), "zero expert P2P block counters");
    check(hipHostMalloc(&impl->stage, kMaxInPkt, hipHostMallocPortable | hipHostMallocMapped), "allocate expert host staging");
    check(hipHostGetDevicePointer(reinterpret_cast<void**>(&impl->stage_dev), impl->stage, 0), "map expert host staging");
    check(hipHostMalloc(&impl->meta_stage, meta_ring_bytes, hipHostMallocPortable | hipHostMallocMapped), "allocate expert host metadata ring");
    check(hipHostGetDevicePointer(reinterpret_cast<void**>(&impl->meta_stage_dev), impl->meta_stage, 0), "map expert host metadata ring");
    check(hipHostMalloc(&impl->out_pkt, kMaxOutPkt, hipHostMallocPortable | hipHostMallocMapped), "allocate expert host packet");
    check(hipHostGetDevicePointer(reinterpret_cast<void**>(&impl->out_pkt_dev), impl->out_pkt, 0), "map expert host packet");
    check(hipHostMalloc(&impl->out, size_t(MaxRoutes) * Dim * 4, hipHostMallocPortable), "allocate expert host rows");
    int pinv[256];
    build_pinv(pinv);
    check(hipMemcpy(impl->pinv, pinv, sizeof pinv, hipMemcpyHostToDevice), "upload expert permutation");
}

HipExl3Experts::~HipExl3Experts() = default;

size_t HipExl3Experts::expert_bytes(const TrellisLinear& gate, const TrellisLinear& up, const TrellisLinear& down) {
    return expert_record_bytes(gate, up, down);
}

void HipExl3Experts::gather_expert(uint8_t* dst, const TrellisLinear& gate, const TrellisLinear& up,
                                   const TrellisLinear& down) {
    gather_expert_record(dst, gate, up, down);
}

const DeviceExpert* HipExl3Experts::expert_if_held(int layer, int expert) const {
    const auto& d = *impl;
    if (!d.in_range(layer, expert)) return nullptr;
    const int slot = d.where[d.expert_index(layer, expert)];
    if (slot < 0 || d.state[d.slot_index(layer, slot)] != 2) return nullptr;
    return &d.table[d.expert_index(layer, expert)];
}

const DeviceExpert& HipExl3Experts::expert(int layer, int expert) const {
    static const DeviceExpert none{};
    const DeviceExpert& t = impl->in_range(layer, expert) ? impl->table[impl->expert_index(layer, expert)] : none;
    if (!t.gate.trellis)
        throw std::runtime_error("Hy4 EXL3 experts: expert " + std::to_string(expert) + " of layer " +
                                 std::to_string(layer) + " is not cached on device " + std::to_string(impl->dev));
    return t;
}

void HipExl3Experts::reserve_cache(size_t bytes) {
    auto& d = *impl;
    check(hipSetDevice(d.dev), "select expert device");
    if (d.arena) throw std::runtime_error("Hy4 EXL3 experts: the cache block is reserved twice");
    size_t free = 0, total = 0;
    check(hipMemGetInfo(&free, &total), "VRAM query before reserving the expert cache");
    if (bytes + d.reserve > free)
        throw std::runtime_error("Hy4 EXL3 experts: device " + std::to_string(d.dev) + ": a " +
                                 std::to_string(bytes >> 20) + " MiB expert cache would take the free VRAM (" +
                                 std::to_string(free >> 20) + " MiB) below the " + std::to_string(d.reserve >> 20) +
                                 " MiB reserve");
    check(hipMalloc(&d.arena, bytes), "reserve the expert cache");
    d.blocks.push_back(d.arena);
    d.arena_left = bytes;
}

void HipExl3Experts::configure_slots(int layers, int slots, size_t record_bytes, int bits, int frac) {
    auto& d = *impl;
    check(hipSetDevice(d.dev), "select expert device");
    if (d.slots) throw std::runtime_error("Hy4 EXL3 experts: the slots are configured twice");
    if (layers < 1 || slots < 1 || record_bytes == 0 || bits < 1 || bits > 8)
        throw std::runtime_error("Hy4 EXL3 experts: invalid slot geometry");
    const size_t need = size_t(layers) * size_t(slots) * record_bytes;
    if (need != d.arena_left)
        throw std::runtime_error("Hy4 EXL3 experts: device " + std::to_string(d.dev) + ": the reserved block holds " +
                                 std::to_string(d.arena_left >> 20) + " MiB, the slots need " +
                                 std::to_string(need >> 20) + " MiB");
    d.layers = layers;
    d.slots = slots;
    d.record = record_bytes;
    d.bits = bits;
    d.frac = frac;
    const int tiles = kDim / 16;
    const TrellisLinear probe{nullptr, nullptr, nullptr, tiles, tiles, bits, 2, kDim, frac};
    d.layout = expert_record_layout(probe, probe, probe);
    if (d.layout.bytes != record_bytes)
        throw std::runtime_error("Hy4 EXL3 experts: a record of K" + std::to_string(bits) + " is " +
                                 std::to_string(d.layout.bytes) + " bytes, the slots are sized for " +
                                 std::to_string(record_bytes));
    d.owner.assign(size_t(layers) * size_t(slots), -1);
    d.state.assign(size_t(layers) * size_t(slots), 0);
    d.where.assign(size_t(layers) * kExperts, -1);
    d.table.assign(size_t(layers) * kExperts, DeviceExpert{});
    check(hipStreamCreateWithFlags(&d.fill_stream, hipStreamNonBlocking), "create expert fill stream");
    check(hipHostMalloc(&d.ring, size_t(kFillRing) * record_bytes, hipHostMallocDefault), "allocate expert fill staging");
    for (hipEvent_t& e : d.events) check(hipEventCreateWithFlags(&e, hipEventDisableTiming), "create expert fill event");
    check(hipEventCreateWithFlags(&d.order_ev, hipEventDisableTiming), "create expert fill order event");
}

int HipExl3Experts::slots() const { return impl->slots; }
int HipExl3Experts::active_slots() const { return impl->slots - impl->lent_ranks; }

int HipExl3Experts::free_slot(int layer, int limit) const {
    const auto& d = *impl;
    if (!d.in_range(layer, 0)) return -1;
    const int cap = std::min(limit, d.slots - d.lent_ranks);
    for (int s = 0; s < cap; ++s)
        if (d.state[d.slot_index(layer, s)] == 0) return s;
    return -1;
}

void HipExl3Experts::upload(int layer, const int* expert_ids, int count, const uint8_t* bytes, int bits, int frac) {
    auto& d = *impl;
    check(hipSetDevice(d.dev), "select expert device");
    if (!d.slots || layer < 0 || layer >= d.layers || count < 1 || count > kUploadChunk || !bytes || bits < 1 || bits > 8)
        throw std::runtime_error("Hy4 EXL3 experts: invalid upload");
    for (int i = 0; i < count; ++i) {
        const int e = expert_ids[i];
        if (e < 0 || e >= kExperts || d.where[d.expert_index(layer, e)] >= 0)
            throw std::runtime_error("Hy4 EXL3 experts: expert " + std::to_string(e) + " of layer " +
                                     std::to_string(layer) + " is uploaded twice or out of range");
    }
    if (d.bits != bits || d.frac != frac) throw std::runtime_error("Hy4 EXL3 experts: experts of different bitrates on one device");
    // The records go into the layer's first empty slots, in order (rank-major stride across slots).
    const int cap = d.slots - d.lent_ranks;
    const int first = free_slot(layer, cap);
    if (first < 0 || first + count > cap)
        throw std::runtime_error("Hy4 EXL3 experts: layer " + std::to_string(layer) + " has no " +
                                 std::to_string(count) + " empty slots left");
    for (int i = 0; i < count; ++i) {
        check(hipMemcpy(d.slot_address(layer, first + i), bytes + size_t(i) * d.record, d.record,
                        hipMemcpyHostToDevice), "upload experts");
        d.publish(layer, first + i, expert_ids[i]);
        d.cached += d.record;
    }
}

namespace {
void check_fill(hipError_t code, const char* op) {
    if (code != hipSuccess) throw std::runtime_error(std::string("Hy4 EXL3 experts: ") + op + ": " + hipGetErrorString(code));
}
} // namespace

int HipExl3Experts::fill_room() const {
    int free = 0;
    for (bool busy : impl->ring_busy) free += !busy;
    return free;
}

int HipExl3Experts::adapt_room() const {
    const int budget_left = impl->max_adapt_inflight - int(impl->fills_pending.size());
    return budget_left > 0 ? std::min(fill_room(), budget_left) : 0;
}

double HipExl3Experts::pcie_gbps() const { return impl->pcie_gbps; }
int HipExl3Experts::pcie_lanes() const { return impl->pcie_lanes; }

void HipExl3Experts::submit_fill(int layer, int slot, int expert, const uint8_t* record) {
    auto& d = *impl;
    if (!d.slots) throw std::runtime_error("Hy4 EXL3 experts: submit_fill() before configure_slots()");
    check(hipSetDevice(d.dev), "select expert device");
    // A fill writes the block a chain in flight may be reading: never both.
    if (d.chain_pending) throw std::runtime_error("Hy4 EXL3 experts: submit_fill() while a chain is in flight");
    const size_t index = d.slot_index(layer, slot);
    if (!d.in_range(layer, expert) || slot < 0 || slot >= (d.slots - d.lent_ranks) || d.state[index] != 0 || !record)
        throw std::runtime_error("Hy4 EXL3 experts: an invalid fill (layer " + std::to_string(layer) + ", slot " +
                                 std::to_string(slot) + ", expert " + std::to_string(expert) + ")");
    if (d.where[d.expert_index(layer, expert)] >= 0)
        throw std::runtime_error("Hy4 EXL3 experts: expert " + std::to_string(expert) + " of layer " +
                                 std::to_string(layer) + " already has a slot");
    int ring = -1;
    for (int r = 0; r < kFillRing; ++r)
        if (!d.ring_busy[r]) { ring = r; break; }
    if (ring < 0) throw std::runtime_error("Hy4 EXL3 experts: the fill staging ring is full");
    // Copy the record into pinned staging using non-temporal stores when aligned so 2.55 MiB cold
    // expert trellises bypass CPU caches instead of evicting hot router/Engram state.
    uint8_t* stage_dst = d.ring + size_t(ring) * d.record;
    if (d.is_arena_avx2_swz2) {
        copy_expert_record_for_gpu(stage_dst, record, d.layout, Dim / 16, Dim / 16, d.bits, true);
    } else {
#if defined(__x86_64__) || defined(_M_X64)
        if (((reinterpret_cast<uintptr_t>(stage_dst) & 15u) == 0u) && ((d.record & 63u) == 0u)) {
            const uint8_t* src_p = record;
            uint8_t* dst_p = stage_dst;
            for (size_t off = 0; off < d.record; off += 64) {
                const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_p + off + 0));
                const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_p + off + 16));
                const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_p + off + 32));
                const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_p + off + 48));
                _mm_stream_si128(reinterpret_cast<__m128i*>(dst_p + off + 0), v0);
                _mm_stream_si128(reinterpret_cast<__m128i*>(dst_p + off + 16), v1);
                _mm_stream_si128(reinterpret_cast<__m128i*>(dst_p + off + 32), v2);
                _mm_stream_si128(reinterpret_cast<__m128i*>(dst_p + off + 48), v3);
            }
            _mm_sfence();
        } else {
            std::memcpy(stage_dst, record, d.record);
        }
#else
        std::memcpy(stage_dst, record, d.record);
#endif
    }
    d.ring_busy[ring] = true;
    d.owner[index] = expert;
    d.state[index] = 1;
    try {
        check_fill(hipMemcpyAsync(d.slot_address(layer, slot), d.ring + size_t(ring) * d.record, d.record,
                                  hipMemcpyHostToDevice, d.fill_stream), "enqueue expert fill");
        check_fill(hipEventRecord(d.events[size_t(ring)], d.fill_stream), "record expert fill");
    } catch (...) {
        // Nothing may stay in flight against a failed fill: its staging slot is reused after this.
        (void)hipStreamSynchronize(d.fill_stream);
        d.ring_busy[ring] = false;
        d.owner[index] = -1;
        d.state[index] = 0;
        throw;
    }
    d.fills_pending.push_back({ring, layer, slot, expert});
    ++d.fills;
    d.fill_bytes += d.record;
    d.cached += d.record;
}

void HipExl3Experts::drain_fills(std::vector<std::pair<int,int>>& landed) {
    auto& d = *impl;
    if (!d.slots) return;
    check(hipSetDevice(d.dev), "select expert device");
    if (d.chain_pending) throw std::runtime_error("Hy4 EXL3 experts: drain_fills() while a chain is in flight");
    while (!d.fills_pending.empty()) {
        const auto& fill = d.fills_pending.front();
        check(hipEventSynchronize(d.events[size_t(fill.ring)]), "complete expert fill");
        d.ring_busy[fill.ring] = false;
        d.publish(fill.layer, fill.slot, fill.expert);
        landed.emplace_back(fill.layer, fill.expert);
        d.fills_pending.pop_front();
    }
}

int HipExl3Experts::poll_fills(std::vector<std::pair<int,int>>& landed) {
    auto& d = *impl;
    if (!d.slots) return 0;
    check(hipSetDevice(d.dev), "select expert device");
    if (d.chain_pending) throw std::runtime_error("Hy4 EXL3 experts: poll_fills() while a chain is in flight");
    int published = 0;
    while (!d.fills_pending.empty()) {
        const auto& fill = d.fills_pending.front();
        const hipError_t done = hipEventQuery(d.events[size_t(fill.ring)]);
        if (done == hipErrorNotReady) break;   // in order: nothing behind it has landed either
        if (done != hipSuccess) throw std::runtime_error(std::string("Hy4 EXL3 experts: expert fill: ") + hipGetErrorString(done));
        d.ring_busy[fill.ring] = false;
        d.publish(fill.layer, fill.slot, fill.expert);
        landed.emplace_back(fill.layer, fill.expert);
        d.fills_pending.pop_front();
        ++published;
    }
    return published;   // how many landed; the rest are still in flight
}

int HipExl3Experts::withdraw(int layer, int expert) {
    auto& d = *impl;
    if (!holds(layer, expert)) return -1;
    // The slot is released for a fill here: no chain may still be naming the expert.
    if (d.chain_pending) throw std::runtime_error("Hy4 EXL3 experts: withdraw() while a chain is in flight");
    const int slot = d.where[d.expert_index(layer, expert)];
    const size_t index = d.slot_index(layer, slot);
    d.table[d.expert_index(layer, expert)] = DeviceExpert{};
    d.where[d.expert_index(layer, expert)] = -1;
    d.owner[index] = -1;
    d.state[index] = 0;
    d.cached -= d.record;
    return slot;
}

bool HipExl3Experts::holds(int layer, int expert) const {
    const auto& d = *impl;
    if (!d.in_range(layer, expert)) return false;
    const int slot = d.where[d.expert_index(layer, expert)];
    return slot >= 0 && d.state[d.slot_index(layer, slot)] == 2;
}

int HipExl3Experts::slot_of(int layer, int expert) const { return holds(layer, expert) ? impl->where[impl->expert_index(layer, expert)] : -1; }

int HipExl3Experts::owner(int layer, int slot) const {
    const auto& d = *impl;
    if (!d.in_range(layer, 0) || slot < 0 || slot >= d.slots) return -1;
    return d.state[d.slot_index(layer, slot)] == 2 ? d.owner[d.slot_index(layer, slot)] : -1;
}

bool HipExl3Experts::verify_slot(int layer, int slot, const uint8_t* record) const {
    const auto& d = *impl;
    (void)hipSetDevice(d.dev);
    // A readback is only meaningful on a quiet cache: a chain may be reading, a fill writing.
    if (d.chain_pending || !d.fills_pending.empty())
        throw std::runtime_error("Hy4 EXL3 experts: verify_slot() on a busy cache (finish() the chain, drain_fills() first)");
    if (!d.in_range(layer, 0) || slot < 0 || slot >= d.slots || !record) return false;
    std::vector<uint8_t> back(d.record);
    if (hipMemcpy(back.data(), d.slot_address(layer, slot), d.record, hipMemcpyDeviceToHost) != hipSuccess) return false;
    return std::memcmp(back.data(), record, d.record) == 0;
}

bool HipExl3Experts::verify_bytes(int layer, int expert, const uint8_t* bytes) {
    const int slot = slot_of(layer, expert);
    return slot >= 0 && verify_slot(layer, slot, bytes);
}

uint64_t HipExl3Experts::fills_submitted() const { return impl->fills; }
int HipExl3Experts::fills_in_flight() const { return int(impl->fills_pending.size()); }
size_t HipExl3Experts::fill_bytes() const { return impl->fill_bytes; }
int HipExl3Experts::device() const { return impl->dev; }
size_t HipExl3Experts::record_bytes() const { return impl->record; }

uint8_t* HipExl3Experts::lend_tail(int ranks, size_t* out_bytes, std::vector<LentEntry>& evicted) {
    auto& d = *impl;
    evicted.clear();
    if (out_bytes) *out_bytes = 0;
    if (ranks <= 0 || !d.slots) return nullptr;
    check(hipSetDevice(d.dev), "select expert device");
    if (d.chain_pending) throw std::runtime_error("Hy4 EXL3 experts: lend_tail() while a chain is in flight");
    if (d.lent_ranks > 0) throw std::runtime_error("Hy4 EXL3 experts: lend_tail() called while tail is already lent");
    std::vector<std::pair<int, int>> landed;
    drain_fills(landed);
    const int take = std::min(ranks, d.slots);
    if (take <= 0) return nullptr;
    const int first_slot = d.slots - take;
    for (int s = first_slot; s < d.slots; ++s) {
        for (int l = 0; l < d.layers; ++l) {
            const int e = owner(l, s);
            if (e >= 0) {
                evicted.push_back({l, s, e});
                (void)withdraw(l, e);
            }
        }
    }
    d.lent_ranks = take;
    if (out_bytes) *out_bytes = size_t(take) * size_t(d.layers) * d.record;
    return d.slot_address(0, first_slot);
}

double HipExl3Experts::restore_tail(
        const std::vector<LentEntry>& evicted,
        const uint8_t* (*get_record)(void* ctx, int moe_layer, int expert), void* ctx) {
    auto& d = *impl;
    if (d.lent_ranks <= 0) return 0.0;
    check(hipSetDevice(d.dev), "select expert device");
    if (d.chain_pending) throw std::runtime_error("Hy4 EXL3 experts: restore_tail() while a chain is in flight");
    std::vector<std::pair<int, int>> landed;
    drain_fills(landed);
    const auto t0 = Clock::now();
    d.lent_ranks = 0;
    if (!evicted.empty()) {
        if (!get_record) throw std::runtime_error("Hy4 EXL3 experts: restore_tail() missing record provider");
        std::vector<LentEntry> valid;
        valid.reserve(evicted.size());
        for (const LentEntry& ent : evicted) {
            if (!d.in_range(ent.layer, ent.expert) || ent.slot < 0 || ent.slot >= d.slots)
                throw std::runtime_error("Hy4 EXL3 experts: invalid LentEntry in restore_tail()");
            if (d.where[d.expert_index(ent.layer, ent.expert)] >= 0 ||
                d.state[d.slot_index(ent.layer, ent.slot)] != 0)
                continue;
            valid.push_back(ent);
        }

        constexpr int kHalf = kFillRing / 2; // double-buffer 2 x 8 slots inside the 16-slot pinned ring
        std::array<bool, 2> half_used{false, false};
        int half_idx = 0;
        for (size_t base = 0; base < valid.size(); base += kHalf) {
            const size_t cnt = std::min<size_t>(kHalf, valid.size() - base);
            const int h = half_idx & 1;
            ++half_idx;
            if (half_used[size_t(h)]) {
                while (hipEventQuery(d.events[size_t(h)]) == hipErrorNotReady) _mm_pause();
                check(hipEventQuery(d.events[size_t(h)]), "wait restore staging half");
            }
            uint8_t* stage_base = d.ring + size_t(h * kHalf) * d.record;
            std::array<const uint8_t*, kHalf> srcs{};
            bool distinct_ptrs = true;
            for (size_t j = 0; j < cnt; ++j) {
                srcs[j] = get_record(ctx, valid[base + j].layer, valid[base + j].expert);
                if (!srcs[j]) throw std::runtime_error("Hy4 EXL3 experts: null expert record in restore_tail()");
                if (j > 0 && srcs[j] == srcs[0]) distinct_ptrs = false;
                if (!distinct_ptrs)
                    copy_expert_record_for_gpu(stage_base + j * d.record, srcs[j], d.layout,
                                               Dim / 16, Dim / 16, d.bits, d.is_arena_avx2_swz2);
            }
            if (distinct_ptrs) {
                if (cnt == 1) {
                    copy_expert_record_for_gpu(stage_base, srcs[0], d.layout,
                                               Dim / 16, Dim / 16, d.bits, d.is_arena_avx2_swz2);
                } else if (d.is_arena_avx2_swz2) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                    for (size_t j = 0; j < cnt; ++j)
                        copy_expert_record_for_gpu(stage_base + j * d.record, srcs[j], d.layout,
                                                   Dim / 16, Dim / 16, d.bits, true);
                } else {
                    constexpr size_t kSlice = 256u << 10;
                    const size_t sp = (d.record + kSlice - 1u) / kSlice;
                    const size_t tot = cnt * sp;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
                    for (size_t s = 0; s < tot; ++s) {
                        const size_t j = s / sp;
                        const size_t off = (s % sp) * kSlice;
                        const size_t len = std::min(kSlice, d.record - off);
                        std::memcpy(stage_base + j * d.record + off, srcs[j] + off, len);
                    }
                }
            } else if (cnt > 1) {
                // Re-stage slot 0 too since non-distinct scratch buffer overwrote srcs[0] during probing
                const uint8_t* s0 = get_record(ctx, valid[base].layer, valid[base].expert);
                copy_expert_record_for_gpu(stage_base, s0, d.layout,
                                           Dim / 16, Dim / 16, d.bits, d.is_arena_avx2_swz2);
            }

            // Coalesce contiguous rank-major device addresses into single bulk hipMemcpyAsync transfers
            for (size_t j = 0; j < cnt;) {
                uint8_t* dst0 = d.slot_address(valid[base + j].layer, valid[base + j].slot);
                size_t run = 1;
                while (j + run < cnt &&
                       d.slot_address(valid[base + j + run].layer, valid[base + j + run].slot) ==
                           dst0 + run * d.record) {
                    ++run;
                }
                check(hipMemcpyAsync(dst0, stage_base + j * d.record, run * d.record,
                                     hipMemcpyHostToDevice, d.fill_stream), "restore lent expert run");
                j += run;
            }
            check(hipEventRecord(d.events[size_t(h)], d.fill_stream), "record lent half restore");
            half_used[size_t(h)] = true;
            for (size_t j = 0; j < cnt; ++j) {
                d.publish(valid[base + j].layer, valid[base + j].slot, valid[base + j].expert);
                d.cached += d.record;
            }
        }
        check(hipStreamSynchronize(d.fill_stream), "complete restore_tail");
    }
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void HipExl3Experts::begin(const DeviceExpert* routes, const int* rows, const float* x, size_t x_stride, int tokens,
                           int count, float clamp) {
    auto& d = *impl;
    check(hipSetDevice(d.dev), "select expert device");
    if (d.chain_pending)
        throw std::runtime_error("Hy4 EXL3 experts: begin() while a chain is in flight (finish() it first)");
    if (count < 1 || count > kMaxRoutes || tokens < 1 || tokens > kMaxTokens)
        throw std::runtime_error("Hy4 EXL3 experts: invalid chain (" + std::to_string(count) + " routes, " +
                                 std::to_string(tokens) + " tokens)");
    const int frac = routes[0].gate.frac;
    bool all_k3_mul1 = true;
    for (int r = 0; r < count; ++r) {
        if (rows[r] < 0 || rows[r] >= tokens) throw std::runtime_error("Hy4 EXL3 experts: a route's token row is out of range");
        const DeviceLinear* in_lin[3] = {&routes[r].gate, &routes[r].up, &routes[r].down};
        for (int p = 0; p < 3; ++p) {
            const DeviceLinear& L = *in_lin[p];
            if (!L.trellis || L.ki * 16 != Dim || L.nj * 16 != Dim || L.bits < 1 || L.bits > 8)
                throw std::runtime_error("Hy4 EXL3 experts: a route names a linear that was not uploaded");
            if (L.bits != 3 || L.frac != frac || L.cb != 2) all_k3_mul1 = false;
        }
    }

    // Group routes that name the same expert so multi-token tiles decode each expert's trellis once.
    std::array<int32_t, MaxRoutes> order{};
    for (int r = 0; r < count; ++r) order[size_t(r)] = r;
    std::sort(order.begin(), order.begin() + count, [&](int32_t a, int32_t b) {
        if (routes[a].gate.trellis != routes[b].gate.trellis)
            return routes[a].gate.trellis < routes[b].gate.trellis;
        return a < b;
    });

    auto align16 = [](size_t v) -> size_t { return (v + 15u) & ~size_t(15u); };
    const size_t off_routes = 0;
    const size_t off_groups = align16(off_routes + size_t(3 * count) * sizeof(Mat));
    std::array<GroupDesc, MaxRoutes> grp_tmp{};
    int num_groups = 0, max_grows = 1;
    for (int s_idx = 0; s_idx < count; ) {
        const int r0 = order[size_t(s_idx)];
        int run = 1;
        while (s_idx + run < count && run < 8 &&
               routes[order[size_t(s_idx + run)]].gate.trellis == routes[r0].gate.trellis &&
               routes[order[size_t(s_idx + run)]].up.trellis == routes[r0].up.trellis &&
               routes[order[size_t(s_idx + run)]].down.trellis == routes[r0].down.trellis) {
            ++run;
        }
        auto to_mat = [](const DeviceLinear& L) -> Mat { return {L.trellis, L.suh, L.svh, L.ki, L.nj, L.words()}; };
        grp_tmp[size_t(num_groups)] = {to_mat(routes[r0].gate), to_mat(routes[r0].up), to_mat(routes[r0].down), s_idx, run};
        if (run > max_grows) max_grows = run;
        ++num_groups;
        s_idx += run;
    }

    const size_t off_rows = align16(off_groups + size_t(num_groups) * sizeof(GroupDesc));
    const size_t off_orig = align16(off_rows + size_t(count) * sizeof(int32_t));
    const size_t off_x = align16(off_orig + size_t(count) * sizeof(int32_t));
    const size_t in_bytes = off_x + size_t(tokens) * Dim * sizeof(float);

    auto* st_routes = reinterpret_cast<Mat*>(d.stage + off_routes);
    auto* st_groups = reinterpret_cast<GroupDesc*>(d.stage + off_groups);
    auto* st_rows = reinterpret_cast<int32_t*>(d.stage + off_rows);
    auto* st_orig = reinterpret_cast<int32_t*>(d.stage + off_orig);
    auto* st_x = reinterpret_cast<float*>(d.stage + off_x);

    for (int s_idx = 0; s_idx < count; ++s_idx) {
        const int r = order[size_t(s_idx)];
        const DeviceLinear* in_lin[3] = {&routes[r].gate, &routes[r].up, &routes[r].down};
        for (int p = 0; p < 3; ++p) {
            const DeviceLinear& L = *in_lin[p];
            st_routes[3 * s_idx + p] = {L.trellis, L.suh, L.svh, L.ki, L.nj, L.words()};
        }
        st_rows[s_idx] = rows[r];
        st_orig[s_idx] = r;
    }
    std::memcpy(st_groups, grp_tmp.data(), size_t(num_groups) * sizeof(GroupDesc));
    for (int t = 0; t < tokens; ++t)
        std::memcpy(st_x + size_t(t) * Dim, x + size_t(t) * x_stride, Dim * sizeof(float));

    auto& s = d.s();
    const auto t0 = Clock::now();
    const bool use_rdna = d.is_gfx11 && all_k3_mul1;
    try {
        if (use_rdna && d.peer_zero_sdma) {
            const int n_vec = int((in_bytes + 15u) / 16u);
            copy_bytes_64_kernel<<<unsigned((n_vec + 255) / 256), 256, 0, d.stream>>>(
                reinterpret_cast<const uint4*>(d.stage_dev), reinterpret_cast<uint4*>(d.in), n_vec);
            check(hipGetLastError(), "copy expert routes on GFX");
        } else {
            check(hipMemcpyAsync(d.in, d.stage, in_bytes, hipMemcpyHostToDevice, d.stream), "copy expert routes");
        }
        const auto* mats_dev = reinterpret_cast<const Mat*>(d.in + off_routes);
        const auto* groups_dev = reinterpret_cast<const GroupDesc*>(d.in + off_groups);
        const auto* rows_dev = reinterpret_cast<const int32_t*>(d.in + off_rows);
        const auto* orig_dev = reinterpret_cast<const int32_t*>(d.in + off_orig);
        const auto* x_dev = reinterpret_cast<const float*>(d.in + off_x);

        if (use_rdna) {
            auto* mid_pairs = reinterpret_cast<uint32_t*>(d.mid);
            float* mid_scale = d.xh_scale + 2 * MaxRoutes;

            launch_rdna_k3_grouped<true>(max_grows, d.is_band8, dim3(kK3Tiles / 8, kK3Parts, unsigned(2 * num_groups)),
                                         d.stream, x_dev, Dim, rows_dev, nullptr, nullptr, groups_dev, num_groups, d.z, frac);
            check(hipGetLastError(), "launch expert RDNA gate/up");

            middle_grouped_f16_kernel<<<dim3(unsigned(count)), 256, 0, d.stream>>>(
                d.z, d.z + size_t(MaxRoutes) * kK3Parts * Dim, mats_dev, clamp, mid_pairs, mid_scale);
            check(hipGetLastError(), "launch expert RDNA SwiGLU");

            launch_rdna_k3_grouped<false>(max_grows, d.is_band8, dim3(kK3Tiles / 8, kK3Parts, unsigned(num_groups)),
                                          d.stream, nullptr, 0, nullptr, mid_pairs, mid_scale, groups_dev, num_groups,
                                          d.z_down, frac);
            check(hipGetLastError(), "launch expert RDNA down");

            const size_t scale_bytes = align16(size_t(count) * sizeof(float));
            const size_t out_pkt_bytes = scale_bytes + size_t(count) * Dim * sizeof(uint16_t);
            uint8_t* pkt_target = d.peer_zero_sdma ? d.out_pkt_dev : reinterpret_cast<uint8_t*>(d.y);
            auto* out_scale_dev = reinterpret_cast<float*>(pkt_target);
            auto* out16_dev = reinterpret_cast<uint16_t*>(pkt_target + scale_bytes);

            postscale_grouped_f16_kernel<<<dim3(unsigned(count)), 256, 0, d.stream>>>(
                d.z_down, mats_dev, orig_dev, out16_dev, out_scale_dev);
            check(hipGetLastError(), "launch expert RDNA postscale");

            if (!d.peer_zero_sdma)
                check(hipMemcpyAsync(d.out_pkt, d.y, out_pkt_bytes, hipMemcpyDeviceToHost, d.stream),
                      "read expert RDNA rows");
        } else {
            (void)groups_dev;
            const int parts = d.parts, grid = Dim / 16 / Tiles, b8 = d.is_band8 ? 1 : 0;
            prescale_kernel<<<dim3(Dim / HAD, 2 * count), HAD, 0, d.stream>>>(x_dev, rows_dev, mats_dev, count, d.xh);
            check(hipGetLastError(), "launch expert prescale");
            gemv_kernel<<<dim3(grid, parts, 2 * count), 256, 0, d.stream>>>(d.xh, mats_dev, count, 0, b8, d.pinv, d.z);
            check(hipGetLastError(), "launch expert gate/up");
            middle_kernel<<<dim3(Dim / HAD, count), HAD, 0, d.stream>>>(d.z, d.z + size_t(count) * parts * Dim, parts,
                                                                       mats_dev, clamp, d.mid);
            check(hipGetLastError(), "launch expert SwiGLU");
            gemv_kernel<<<dim3(grid, parts, count), 256, 0, d.stream>>>(d.mid, mats_dev, count, 1, b8, d.pinv, d.z_down);
            check(hipGetLastError(), "launch expert down");
            postscale_kernel<<<dim3(Dim / HAD, count), HAD, 0, d.stream>>>(d.z_down, parts, mats_dev, orig_dev, d.y);
            check(hipGetLastError(), "launch expert postscale");
            check(hipMemcpyAsync(d.out, d.y, size_t(count) * Dim * sizeof(float), hipMemcpyDeviceToHost, d.stream),
                  "read expert rows");
        }
        check(hipEventRecord(d.done_ev, d.stream), "record expert completion");
        const auto t1 = Clock::now();
        s.dispatch.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(), std::memory_order_relaxed);
        s.calls.fetch_add(1, std::memory_order_relaxed);
    } catch (...) {
        const hipError_t left = hipStreamSynchronize(d.stream);
        if (left != hipSuccess)
            std::cerr << "Hy4 EXL3 experts: device " << d.dev << " also reported while completing an "
                         "abandoned chain: " << hipGetErrorString(left) << '\n';
        throw;
    }
    d.rdna_pending = use_rdna;
    d.chain_pending = count;
}

void HipExl3Experts::finish_into(float* dst) {
    auto& d = *impl;
    check(hipSetDevice(d.dev), "select expert device");
    if (d.chain_pending < 1) throw std::runtime_error("Hy4 EXL3 experts: finish() without a chain");
    auto& s = d.s();
    const auto t0 = Clock::now();
    hipError_t q = hipErrorNotReady;
    while ((q = hipEventQuery(d.done_ev)) == hipErrorNotReady) {
        _mm_pause();
    }
    check(q, "complete expert chain");
    const int count = d.chain_pending;
    if (d.rdna_pending) {
        const size_t scale_bytes = (size_t(count) * sizeof(float) + 15u) & ~size_t(15u);
        const auto* scales = reinterpret_cast<const float*>(d.out_pkt);
        const auto* out16 = reinterpret_cast<const uint16_t*>(d.out_pkt + scale_bytes);
        unpack_scaled_f16_rows(out16, scales, dst ? dst : d.out, count);
        d.rdna_pending = false;
    } else if (dst && dst != d.out) {
        std::memcpy(dst, d.out, size_t(count) * Dim * sizeof(float));
    }
    s.wait.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count(), std::memory_order_relaxed);
    d.chain_pending = 0;
}

const float* HipExl3Experts::finish() {
    finish_into(impl->out);
    return impl->out;
}

void HipExl3Experts::set_band8(bool on) {
    if (impl->chain_pending) throw std::runtime_error("Hy4 EXL3 experts: set_band8() while a chain is in flight");
    impl->is_band8 = on;
}
bool HipExl3Experts::is_band8() const { return impl->is_band8; }

void HipExl3Experts::set_arena_avx2_swz2(bool on) {
    if (impl->chain_pending) throw std::runtime_error("Hy4 EXL3 experts: set_arena_avx2_swz2() while a chain is in flight");
    impl->is_arena_avx2_swz2 = on;
}
bool HipExl3Experts::is_arena_avx2_swz2() const { return impl->is_arena_avx2_swz2; }

void HipExl3Experts::enqueue_device(const DeviceExpert* routes, const int* rows, const int* dst_slots,
                                    const float* x_dev, size_t x_stride, int tokens, int count, float clamp,
                                    float* parts_dev, void* compute_stream) {
    auto& d = *impl;
    if (count < 1) return;
    check(hipSetDevice(d.dev), "select expert device");
    if (count > kMaxRoutes || tokens < 1 || tokens > kMaxTokens)
        throw std::runtime_error("Hy4 EXL3 experts: invalid device chain");
    auto st = static_cast<hipStream_t>(compute_stream);

    const int frac = routes[0].gate.frac;
    bool all_k3_mul1 = true;
    for (int r = 0; r < count; ++r) {
        const DeviceLinear* in_lin[3] = {&routes[r].gate, &routes[r].up, &routes[r].down};
        for (int p = 0; p < 3; ++p) {
            const DeviceLinear& L = *in_lin[p];
            if (!L.trellis || L.ki * 16 != Dim || L.nj * 16 != Dim || L.bits < 1 || L.bits > 8)
                throw std::runtime_error("Hy4 EXL3 experts: a route names a linear that was not uploaded");
            if (L.bits != 3 || L.frac != frac || L.cb != 2) all_k3_mul1 = false;
        }
    }

    std::array<int32_t, MaxRoutes> order{};
    for (int r = 0; r < count; ++r) order[size_t(r)] = r;
    std::sort(order.begin(), order.begin() + count, [&](int32_t a, int32_t b) {
        if (routes[a].gate.trellis != routes[b].gate.trellis)
            return routes[a].gate.trellis < routes[b].gate.trellis;
        return a < b;
    });

    auto align16 = [](size_t v) -> size_t { return (v + 15u) & ~size_t(15u); };
    const size_t off_routes = 0;
    const size_t off_groups = align16(off_routes + size_t(3 * count) * sizeof(Mat));
    std::array<GroupDesc, MaxRoutes> grp_tmp{};
    int num_groups = 0, max_grows = 1;
    for (int s_idx = 0; s_idx < count; ) {
        const int r0 = order[size_t(s_idx)];
        int run = 1;
        while (s_idx + run < count && run < 8 &&
               routes[order[size_t(s_idx + run)]].gate.trellis == routes[r0].gate.trellis &&
               routes[order[size_t(s_idx + run)]].up.trellis == routes[r0].up.trellis &&
               routes[order[size_t(s_idx + run)]].down.trellis == routes[r0].down.trellis) {
            ++run;
        }
        auto to_mat = [](const DeviceLinear& L) -> Mat { return {L.trellis, L.suh, L.svh, L.ki, L.nj, L.words()}; };
        grp_tmp[size_t(num_groups)] = {to_mat(routes[r0].gate), to_mat(routes[r0].up), to_mat(routes[r0].down), s_idx, run};
        if (run > max_grows) max_grows = run;
        ++num_groups;
        s_idx += run;
    }

    const size_t off_rows = align16(off_groups + size_t(num_groups) * sizeof(GroupDesc));
    const size_t off_dst = align16(off_rows + size_t(count) * sizeof(int32_t));
    const size_t meta_bytes = align16(off_dst + size_t(count) * sizeof(int32_t));
    if (meta_bytes > Impl::kMetaSlotBytes)
        throw std::runtime_error("Hy4 EXL3 experts: device metadata overflow");

    const uint32_t slot = (d.meta_cursor++) % Impl::kMetaRing;
    uint8_t* h_slot = d.meta_stage + size_t(slot) * Impl::kMetaSlotBytes;
    uint8_t* h_slot_dev = d.meta_stage_dev + size_t(slot) * Impl::kMetaSlotBytes;
    uint8_t* d_slot = d.meta_in + size_t(slot) * Impl::kMetaSlotBytes;

    auto* st_routes = reinterpret_cast<Mat*>(h_slot + off_routes);
    auto* st_groups = reinterpret_cast<GroupDesc*>(h_slot + off_groups);
    auto* st_rows = reinterpret_cast<int32_t*>(h_slot + off_rows);
    auto* st_dst = reinterpret_cast<int32_t*>(h_slot + off_dst);

    for (int s_idx = 0; s_idx < count; ++s_idx) {
        const int r = order[size_t(s_idx)];
        const DeviceLinear* in_lin[3] = {&routes[r].gate, &routes[r].up, &routes[r].down};
        for (int p = 0; p < 3; ++p) {
            const DeviceLinear& L = *in_lin[p];
            st_routes[3 * s_idx + p] = {L.trellis, L.suh, L.svh, L.ki, L.nj, L.words()};
        }
        st_rows[s_idx] = rows[r];
        st_dst[s_idx] = dst_slots[r];
    }
    std::memcpy(st_groups, grp_tmp.data(), size_t(num_groups) * sizeof(GroupDesc));

    const uint8_t* meta_base = d_slot;
    if (d.is_gfx11 && all_k3_mul1 && d.mapped_meta_mode == 2) {
        meta_base = h_slot_dev;
    } else if (d.is_gfx11 && all_k3_mul1 && d.mapped_meta_mode == 1) {
        const int n_vec = int(meta_bytes / 16u);
        copy_bytes_64_kernel<<<unsigned((n_vec + 255) / 256), 256, 0, st>>>(
            reinterpret_cast<const uint4*>(h_slot_dev), reinterpret_cast<uint4*>(d_slot), n_vec);
        check(hipGetLastError(), "copy expert device metadata on GFX");
    } else {
        check(hipMemcpyAsync(d_slot, h_slot, meta_bytes, hipMemcpyHostToDevice, st), "copy expert device metadata");
    }
    const auto* mats_dev = reinterpret_cast<const Mat*>(meta_base + off_routes);
    const auto* groups_dev = reinterpret_cast<const GroupDesc*>(meta_base + off_groups);
    const auto* rows_dev = reinterpret_cast<const int32_t*>(meta_base + off_rows);
    const auto* dst_dev = reinterpret_cast<const int32_t*>(meta_base + off_dst);

    if (d.is_gfx11 && all_k3_mul1) {
        auto* mid_pairs = reinterpret_cast<uint32_t*>(d.mid);
        float* mid_scale = d.xh_scale + 2 * MaxRoutes;

        launch_rdna_k3_grouped<true>(max_grows, d.is_band8, dim3(kK3Tiles / 8, kK3Parts, unsigned(2 * num_groups)),
                                     st, x_dev, x_stride, rows_dev, nullptr, nullptr, groups_dev, num_groups, d.z, frac);
        check(hipGetLastError(), "launch expert device gate/up");

        middle_grouped_f16_kernel<<<dim3(unsigned(count)), 256, 0, st>>>(
            d.z, d.z + size_t(MaxRoutes) * kK3Parts * Dim, mats_dev, clamp, mid_pairs, mid_scale);
        check(hipGetLastError(), "launch expert device SwiGLU");

        launch_rdna_k3_grouped<false>(max_grows, d.is_band8, dim3(kK3Tiles / 8, kK3Parts, unsigned(num_groups)),
                                      st, nullptr, 0, nullptr, mid_pairs, mid_scale, groups_dev, num_groups, d.z_down, frac);
        check(hipGetLastError(), "launch expert device down");

        postscale_scatter_f32_kernel<<<dim3(unsigned(count)), 256, 0, st>>>(
            d.z_down, mats_dev, dst_dev, parts_dev);
        check(hipGetLastError(), "launch expert device postscale");
    } else {
        (void)groups_dev;
        const int parts = d.parts, grid = Dim / 16 / Tiles, b8 = d.is_band8 ? 1 : 0;
        // Fallback path requires contiguous x_stride == Dim
        prescale_kernel<<<dim3(Dim / HAD, 2 * count), HAD, 0, st>>>(x_dev, rows_dev, mats_dev, count, d.xh);
        gemv_kernel<<<dim3(grid, parts, 2 * count), 256, 0, st>>>(d.xh, mats_dev, count, 0, b8, d.pinv, d.z);
        middle_kernel<<<dim3(Dim / HAD, count), HAD, 0, st>>>(d.z, d.z + size_t(count) * parts * Dim, parts, mats_dev, clamp, d.mid);
        gemv_kernel<<<dim3(grid, parts, count), 256, 0, st>>>(d.mid, mats_dev, count, 1, b8, d.pinv, d.z_down);
        postscale_kernel<<<dim3(Dim / HAD, count), HAD, 0, st>>>(d.z_down, parts, mats_dev, dst_dev, parts_dev);
        check(hipGetLastError(), "launch expert device fallback");
    }
}

size_t HipExl3Experts::free_bytes() const {
    size_t free = 0, total = 0;
    if (hipSetDevice(impl->dev) != hipSuccess || hipMemGetInfo(&free, &total) != hipSuccess) return 0;
    return free;
}

void HipExl3Experts::set_stats(hy4::GemvStats* stats) { impl->stats = stats; }

size_t HipExl3Experts::cached_bytes() const { return impl->cached; }

bool HipExl3Experts::is_rdna34() const { return impl->is_gfx11; }

void HipExl3Experts::enqueue_p2p(const DeviceExpert* routes, const int* rows, const int* dst_slots,
                                 const float* peer_xr_dev, const uint32_t* peer_xr_seq_dev, uint32_t xr_gen,
                                 const uint32_t* abort_dev,
                                 int tokens, int count, float clamp,
                                 uint8_t* gpu0_pkt_dev, uint32_t* gpu0_done_seq_dev, uint32_t done_gen) {
    auto& d = *impl;
    if (count < 1) return;
    check(hipSetDevice(d.dev), "select expert device");
    if (count > kMaxRoutes || tokens < 1 || tokens > kMaxTokens)
        throw std::runtime_error("Hy4 EXL3 experts: invalid P2P chain");

    const int frac = routes[0].gate.frac;
    for (int r = 0; r < count; ++r) {
        if (rows[r] < 0 || rows[r] >= tokens)
            throw std::runtime_error("Hy4 EXL3 experts: a P2P route's token row is out of range");
        const DeviceLinear* in_lin[3] = {&routes[r].gate, &routes[r].up, &routes[r].down};
        for (int p = 0; p < 3; ++p) {
            const DeviceLinear& L = *in_lin[p];
            if (!L.trellis || L.ki * 16 != Dim || L.nj * 16 != Dim || L.bits != 3 || L.frac != frac || L.cb != 2)
                throw std::runtime_error("Hy4 EXL3 experts: P2P requires RDNA3/4 K3/K3.5 mul1 experts");
        }
    }
    if (!d.is_gfx11)
        throw std::runtime_error("Hy4 EXL3 experts: P2P requires RDNA3/4");

    std::array<int32_t, MaxRoutes> order{};
    for (int r = 0; r < count; ++r) order[size_t(r)] = r;
    std::sort(order.begin(), order.begin() + count, [&](int32_t a, int32_t b) {
        if (routes[a].gate.trellis != routes[b].gate.trellis)
            return routes[a].gate.trellis < routes[b].gate.trellis;
        return a < b;
    });

    auto align16 = [](size_t v) -> size_t { return (v + 15u) & ~size_t(15u); };
    const size_t off_routes = 0;
    const size_t off_groups = align16(off_routes + size_t(3 * count) * sizeof(Mat));
    std::array<GroupDesc, MaxRoutes> grp_tmp{};
    int num_groups = 0, max_grows = 1;
    for (int s_idx = 0; s_idx < count; ) {
        const int r0 = order[size_t(s_idx)];
        int run = 1;
        while (s_idx + run < count && run < 8 &&
               routes[order[size_t(s_idx + run)]].gate.trellis == routes[r0].gate.trellis &&
               routes[order[size_t(s_idx + run)]].up.trellis == routes[r0].up.trellis &&
               routes[order[size_t(s_idx + run)]].down.trellis == routes[r0].down.trellis) {
            ++run;
        }
        auto to_mat = [](const DeviceLinear& L) -> Mat { return {L.trellis, L.suh, L.svh, L.ki, L.nj, L.words()}; };
        grp_tmp[size_t(num_groups)] = {to_mat(routes[r0].gate), to_mat(routes[r0].up), to_mat(routes[r0].down), s_idx, run};
        if (run > max_grows) max_grows = run;
        ++num_groups;
        s_idx += run;
    }

    const size_t off_rows = align16(off_groups + size_t(num_groups) * sizeof(GroupDesc));
    const size_t off_dst = align16(off_rows + size_t(count) * sizeof(int32_t));
    const size_t meta_bytes = align16(off_dst + size_t(count) * sizeof(int32_t));
    if (meta_bytes > Impl::kMetaSlotBytes)
        throw std::runtime_error("Hy4 EXL3 experts: P2P metadata overflow");

    const uint32_t slot = (d.meta_cursor++) % Impl::kMetaRing;
    uint8_t* h_slot = d.meta_stage + size_t(slot) * Impl::kMetaSlotBytes;
    uint8_t* h_slot_dev = d.meta_stage_dev + size_t(slot) * Impl::kMetaSlotBytes;
    uint8_t* d_slot = d.meta_in + size_t(slot) * Impl::kMetaSlotBytes;

    auto* st_routes = reinterpret_cast<Mat*>(h_slot + off_routes);
    auto* st_groups = reinterpret_cast<GroupDesc*>(h_slot + off_groups);
    auto* st_rows = reinterpret_cast<int32_t*>(h_slot + off_rows);
    auto* st_dst = reinterpret_cast<int32_t*>(h_slot + off_dst);

    for (int s_idx = 0; s_idx < count; ++s_idx) {
        const int r = order[size_t(s_idx)];
        const DeviceLinear* in_lin[3] = {&routes[r].gate, &routes[r].up, &routes[r].down};
        for (int p = 0; p < 3; ++p) {
            const DeviceLinear& L = *in_lin[p];
            st_routes[3 * s_idx + p] = {L.trellis, L.suh, L.svh, L.ki, L.nj, L.words()};
        }
        st_rows[s_idx] = rows[r];
        st_dst[s_idx] = dst_slots[r];
    }
    std::memcpy(st_groups, grp_tmp.data(), size_t(num_groups) * sizeof(GroupDesc));

    auto& s = d.s();
    const auto t0 = Clock::now();
    const int n_vec = int(meta_bytes / 16u);
    const int xr_vec = tokens * (Dim / 4);
    const unsigned grid_blocks = unsigned(std::max((n_vec + 255) / 256, (xr_vec + 255) / 256));
    copy_meta_wait_xr_kernel<<<grid_blocks, 256, 0, d.stream>>>(
        reinterpret_cast<const uint4*>(h_slot_dev), reinterpret_cast<uint4*>(d_slot), n_vec,
        reinterpret_cast<const uint4*>(peer_xr_dev), reinterpret_cast<uint4*>(d.in), xr_vec,
        peer_xr_seq_dev, xr_gen, abort_dev);
    check(hipGetLastError(), "copy P2P metadata + wait xr");

    const auto* mats_dev = reinterpret_cast<const Mat*>(d_slot + off_routes);
    const auto* groups_dev = reinterpret_cast<const GroupDesc*>(d_slot + off_groups);
    const auto* rows_dev = reinterpret_cast<const int32_t*>(d_slot + off_rows);
    const auto* dst_dev = reinterpret_cast<const int32_t*>(d_slot + off_dst);
    const auto* x_cached = reinterpret_cast<const float*>(d.in);
    auto* mid_pairs = reinterpret_cast<uint32_t*>(d.mid);
    float* mid_scale = d.xh_scale + 2 * MaxRoutes;

    launch_rdna_k3_grouped<true>(max_grows, d.is_band8, dim3(kK3Tiles / 8, kK3Parts, unsigned(2 * num_groups)),
                                 d.stream, x_cached, Dim, rows_dev, nullptr, nullptr, groups_dev, num_groups, d.z, frac);
    check(hipGetLastError(), "launch P2P expert gate/up");

    middle_grouped_f16_kernel<<<dim3(unsigned(count)), 256, 0, d.stream>>>(
        d.z, d.z + size_t(MaxRoutes) * kK3Parts * Dim, mats_dev, clamp, mid_pairs, mid_scale);
    check(hipGetLastError(), "launch P2P expert SwiGLU");

    launch_rdna_k3_grouped<false>(max_grows, d.is_band8, dim3(kK3Tiles / 8, kK3Parts, unsigned(num_groups)),
                                  d.stream, nullptr, 0, nullptr, mid_pairs, mid_scale, groups_dev, num_groups, d.z_down, frac);
    check(hipGetLastError(), "launch P2P expert down");

    postscale_p2p_f16_signal_kernel<<<dim3(unsigned(count)), 256, 0, d.stream>>>(
        d.z_down, mats_dev, dst_dev, gpu0_pkt_dev, &d.p2p_blk_cnt_d[slot % kLayers], gpu0_done_seq_dev, done_gen);
    check(hipGetLastError(), "launch P2P expert postscale + BAR1 signal");
    const hipError_t qst = hipStreamQuery(d.stream); // kick ROCm hardware queue before switching back to GPU 0
    if (qst != hipSuccess && qst != hipErrorNotReady) check(qst, "kick P2P peer stream");

    const auto t1 = Clock::now();
    s.dispatch.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(), std::memory_order_relaxed);
    s.calls.fetch_add(1, std::memory_order_relaxed);
}

void HipExl3Experts::order_fills_after(void* compute_stream) {
    auto& d = *impl;
    if (!d.fill_stream) return;
    check(hipSetDevice(d.dev), "select expert device");
    auto st = compute_stream ? static_cast<hipStream_t>(compute_stream) : d.stream;
    check(hipEventRecord(d.order_ev, st), "record the compute stream");
    check(hipStreamWaitEvent(d.fill_stream, d.order_ev, 0), "order the fills after the compute stream");
}

} // namespace strata::hy4x
