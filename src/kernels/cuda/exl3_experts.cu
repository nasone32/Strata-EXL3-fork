#include "strata/kernels/exl3_experts.hpp"
#include "strata/artifact/exl3_model.hpp"
#include "strata/core/exl3_flags.hpp"
#include "strata/core/expert_frequency.hpp"
#include "strata/core/exl3_band8_permute.hpp"
#include "strata/kernels/exl3_route_plan.hpp"
#include "strata/kernels/exl3_arena_layout.hpp"
#include "strata/kernels/cpu/f16_convert.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/stream_pool.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iterator>
#include <limits>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#else
#include "strata/platform/windows_file.hpp"
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define STRATA_EXL3_PAUSE() _mm_pause()
#else
#define STRATA_EXL3_PAUSE() ((void) 0)
#endif

namespace strata::kernels {

struct Exl3ExpertStore::Impl {
    std::vector<Exl3Mat> gate, up, down;
    std::vector<void*> allocs;
    std::unique_ptr<Exl3MoeWorkspace> workspace;
    int device = -1;
    Impl() {
        if (cudaGetDevice(&device) != cudaSuccess) throw std::runtime_error("exl3: no CUDA device");
        workspace = std::make_unique<Exl3MoeWorkspace>();
    }
    ~Impl() {
        int previous = -1;
        (void) cudaGetDevice(&previous); (void) cudaSetDevice(device);
        for (void* p : allocs) (void) cudaFree(p);
        workspace.reset();
        if (previous >= 0) (void) cudaSetDevice(previous);
    }
};

namespace {

Exl3Mat upload(const Exl3Linear& L, std::vector<void*>& allocs, cudaStream_t st, size_t& bytes) {
    auto alloc = [&](size_t n, const void* src) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) { std::fprintf(stderr, "exl3 store: cudaMalloc failed\n"); std::abort(); }
        (void) st;
        if (cudaMemcpy(p, src, n, cudaMemcpyHostToDevice) != cudaSuccess) { std::fprintf(stderr, "exl3 store: memcpy failed\n"); std::abort(); }
        allocs.push_back(p);
        bytes += n;
        return p;
    };
    int words = L.words();
    size_t tr_bytes = (size_t) L.ki * L.nj * words * 2;
    Exl3Mat M;
    M.trellis = (const uint16_t*) alloc(tr_bytes, L.trellis);
    M.suh = (const uint16_t*) alloc((size_t) L.in() * 2, L.suh);
    M.svh = (const uint16_t*) alloc((size_t) L.out() * 2, L.svh);
    M.ki = L.ki; M.nj = L.nj; M.bits = L.bits; M.frac = L.frac; M.cb = L.cb;
    M.layout = L.layout;

    return M;
}

}

Exl3ExpertStore::Exl3ExpertStore(const std::string& model_dir, int layer, int n_experts, void* stream,
                                 const std::string& layer_prefix) {
    if (layer < 0 || layer >= 48 || n_experts <= 0 || n_experts > 512)
        throw std::invalid_argument("exl3: invalid expert store geometry");
    auto pending = std::make_unique<Impl>();
    auto* state = pending.get();
    n_experts_ = n_experts;
    cudaStream_t st = (cudaStream_t) stream;
    Exl3Model m(model_dir);
    const std::string prefix = layer_prefix + std::to_string(layer) + ".mlp.experts.";
    for (int e = 0; e < n_experts; ++e) {
        const std::string b = prefix + std::to_string(e);
        state->gate.push_back(upload(m.linear(b + ".gate_proj"), state->allocs, st, bytes_));
        state->up.push_back(upload(m.linear(b + ".up_proj"), state->allocs, st, bytes_));
        state->down.push_back(upload(m.linear(b + ".down_proj"), state->allocs, st, bytes_));
    }
    state->workspace->reserve(n_experts, state->gate[0].ki * 16, state->gate[0].nj * 16,
                              state->down[0].nj * 16);
    impl_ = pending.release();
}

Exl3ExpertStore::~Exl3ExpertStore() { delete impl_; }

void Exl3ExpertStore::run(const uint16_t* x, const int* ids, const float* weights, int k, uint16_t* out,
                          void* stream) const {
    if (k == 0) return;
    int device = -1;
    if (k < 0 || k > n_experts_ || !x || !ids || !weights || !out ||
        cudaGetDevice(&device) != cudaSuccess || device != impl_->device)
        throw std::invalid_argument("exl3: expert store arguments/device mismatch");
    std::vector<Exl3Mat> g(k), u(k), d(k);
    for (int i = 0; i < k; ++i) {
        int e = ids[i];
        if (e < 0 || e >= n_experts_) throw std::invalid_argument("exl3: expert index out of range");
        g[i] = impl_->gate[e];
        u[i] = impl_->up[e];
        d[i] = impl_->down[e];
    }
    exl3_moe_ffn(g.data(), u.data(), d.data(), weights, k, x, out, stream, impl_->workspace.get());
}

namespace {

template <typename T> struct StreamBuffer {
    T* p = nullptr;
    size_t capacity = 0;
    void reserve(size_t count) {
        if (count <= capacity) return;
        if (count > SIZE_MAX / sizeof(T)) throw std::overflow_error("exl3: stream buffer overflow");
        T* next = nullptr;
        if (cudaMalloc((void**) &next, count * sizeof(T)) != cudaSuccess)
            throw std::runtime_error("exl3: stream buffer allocation failed");
        (void) cudaFree(p); p = next; capacity = count;
    }
    ~StreamBuffer() { if (p) (void) cudaFree(p); }
};

struct MultiBuffers {
    StreamBuffer<float> input, output;
    StreamBuffer<uint16_t> x, rows;
    StreamBuffer<int> input_rows, destinations;
    float* host_output = nullptr;
    size_t host_capacity = 0;
    void reserve(int tokens, int routes, int n, bool host_input = true) {
        if (host_input) input.reserve((size_t) tokens * n);
        x.reserve((size_t) tokens * n);
        output.reserve((size_t) routes * n); rows.reserve((size_t) routes * n);
        input_rows.reserve((size_t) routes);
        destinations.reserve((size_t) routes);
        const size_t count = (size_t) routes * n;
        if (count > host_capacity) {
            float* next = nullptr;
            if (cudaMallocHost((void**) &next, count * sizeof(float)) != cudaSuccess)
                throw std::runtime_error("exl3: pinned route output allocation failed");
            if (host_output) (void) cudaFreeHost(host_output);
            host_output = next; host_capacity = count;
        }
    }
    ~MultiBuffers() { if (host_output) (void) cudaFreeHost(host_output); }
};

template <typename T> struct MappedBuffer {
    T* host = nullptr;
    T* device = nullptr;
    void allocate(size_t count) {
        if (cudaHostAlloc((void**) &host, count * sizeof(T), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &device, host, 0) != cudaSuccess)
            throw std::runtime_error("exl3: verifier mapped allocation failed");
        std::fill_n(host, count, T{});
    }
    ~MappedBuffer() { if (host) (void) cudaFreeHost(host); }
};

constexpr int verify_routes = 8 * 64;
struct VerifyRecord {
    int routes = 0, misses = 0;
    int ids[verify_routes] = {};
    uint8_t hit[verify_routes] = {};
};

struct VerifyGraphBuffers {
    MappedBuffer<float> decode_x;
    MappedBuffer<float> decode_weights;
    MappedBuffer<int32_t> decode_ids;
    MappedBuffer<uint32_t> decode_seq;
    MappedBuffer<uint32_t> decode_done, decode_abort;
    cudaEvent_t decode_ready = nullptr;
    uint32_t decode_ring = 0;
    std::vector<int> native_rates;
    std::vector<int> layer_ff;
    int max_tokens = 0, k = 0, max_ff = 0;
    bool host_active = false;
    MappedBuffer<Exl3Mat> table;
    StreamBuffer<Exl3Mat> device_table;
    MappedBuffer<VerifyRecord> record;
    MappedBuffer<uint32_t> completed;
    bool check = false;
    float* graph_out = nullptr;
    MappedBuffer<float> reference, actual;
    long long checked_rows = 0;

    bool window_hits = false;
    int window_hit_tokens = 0;
    long long window_hit_routes = 0, window_miss_routes = 0, window_layers = 0,
              window_all_hit_layers = 0;
    StreamBuffer<Exl3Mat> gate, up, down;
    StreamBuffer<int> input_rows;
    StreamBuffer<uint32_t> skip;
    StreamBuffer<uint16_t> x;
    Exl3MoeWorkspace workspace;
    long long hit_routes = 0, miss_routes = 0, all_hit_layers = 0, layers = 0;
    ~VerifyGraphBuffers() {
        if (decode_ready) (void) cudaEventDestroy(decode_ready);
        std::fprintf(stderr, "strata EXL3 %s: %lld hit routes stayed on GPU, %lld host routes, "
                      "%lld/%lld all-hit layers bypassed the GPU host wait\n",
                      decode_ready ? "decode handoff" : "verify graph", hit_routes, miss_routes, all_hit_layers, layers);
        if (check) std::fprintf(stderr, "strata EXL3 verify graph: %lld hit rows checked byte-exact against host FFN\n", checked_rows);
        if (window_layers)
            std::fprintf(stderr, "strata EXL3 window hits: %lld multirow-window layers, %lld hit / "
                                 "%lld miss routes, %lld all-hit windows bypassed host service\n",
                         window_layers, window_hit_routes, window_miss_routes, window_all_hit_layers);
    }
};

struct AllResidentGraphBuffers {
    int max_tokens = 0, k = 0, max_ff = 0, n_experts = 0;
    int table_stride = 0;
    bool valid = false;
    int last_active = -1;
    std::vector<uint32_t> last_clock;
    std::vector<int> cached_slot;
    std::vector<int> layer_ff;
    std::vector<int> layer_rate_gu;
    std::vector<int> layer_rate_d;
    MappedBuffer<Exl3Mat> host_table;
    StreamBuffer<Exl3Mat> device_table;
    StreamBuffer<uint16_t> x16;
    StreamBuffer<Exl3Mat> gate, up, down;
    StreamBuffer<int> gfirst, grows, in_rows, dest;
    Exl3MoeWorkspace workspace;
    long long windows_launched = 0;
    ~AllResidentGraphBuffers() {
        if (windows_launched > 0)
            std::fprintf(stderr, "strata EXL3 all-resident graph: %lld layer launches executed 100%% on-GPU (zero host callbacks)\n",
                         windows_launched);
    }
};

struct P2pPendingPromo {
    int layer = 0;
    int expert = -1;
    int scr_slot = -1;
    uint64_t scr_gen = 0;
    int grp_rows = 1;
};

struct P2pInlineHitsBuffers {
    bool inline_armed = false;
    int max_tokens = 0, k = 0, max_ff = 0, n_experts = 0, table_stride = 0;
    const uint8_t* d_peer_bitmap = nullptr;
    int peer_bitmap_stride = 0;
    int last_active = -1;
    uint64_t last_loan_epoch = UINT64_MAX;
    bool initialized = false;
    std::vector<uint32_t> last_clock;
    std::vector<uint32_t> window_start_clock;
    std::vector<int> cached_slot;
    std::vector<int> layer_ff;
    std::vector<int> layer_rate_gu;
    std::vector<int> layer_rate_d;
    MappedBuffer<Exl3Mat> host_table;
    StreamBuffer<Exl3Mat> device_table;
    MappedBuffer<Exl3P2pLayerSummary> summary;
    Exl3ExpertStream::P2pCpu assist;
    MappedBuffer<uint16_t> cpu_x16;
    MappedBuffer<float> cpu_out;
    std::vector<float> cpu_x;
    StreamBuffer<uint32_t> d_non_gpu0_mask;
    StreamBuffer<uint32_t> d_prim_blk_cnt;
    StreamBuffer<uint32_t> d_dummy_done;
    StreamBuffer<uint16_t> x16_cached;
    StreamBuffer<Exl3Mat> gate, up, down;
    StreamBuffer<int> gfirst, grows, in_rows, dest;
    Exl3MoeWorkspace inline_workspace;
    uint8_t* miss_plan_host = nullptr;
    uint8_t* miss_plan_dev = nullptr;
    size_t miss_plan_stride = 0;
    uint64_t scratch_cursor = 0;
    uint64_t scratch_gen_counter = 0;
    std::vector<uint64_t> scratch_slot_gen;
    std::vector<int> scratch_slot_layer;
    std::vector<int> scratch_slot_expert;
    std::vector<P2pPendingPromo> pending_promos;
    std::vector<uint8_t> in_chunk;
    std::vector<uint8_t> keep_until_refresh;
    bool protect_promos = false;
    bool ordered_dma = false;
    long long direct_waves = 0, wrapped_promos = 0;
    long long inline_hit_routes = 0, miss_routes = 0, zero_miss_layers = 0, total_layers = 0;
    long long d2d_promotions = 0, scratch_l2_hits = 0;
    ~P2pInlineHitsBuffers() {
        if (total_layers && inline_armed && std::getenv("STRATA_EXL3_PROF"))
            std::fprintf(stderr, "strata P2P scratch: %lld ordered DMA waves, %lld stale promotions\n",
                         direct_waves, wrapped_promos);
        if (miss_plan_host) (void) cudaFreeHost(miss_plan_host);
        if (miss_plan_dev) (void) cudaFree(miss_plan_dev);
        if (total_layers > 0 && inline_armed)
            std::fprintf(stderr,
                "strata EXL3 P2P inline hits: %lld/%lld zero-miss layers bypassed host launch; "
                "%lld GPU0 inline hit routes, %lld DDR5 miss routes (%lld scratch-L2 hits, %lld D2D cache promotions)\n",
                zero_miss_layers, total_layers, inline_hit_routes, miss_routes, scratch_l2_hits, d2d_promotions);
    }
};

__global__ void decode_wait_kernel(const volatile uint32_t* done,
                                   const volatile uint32_t* abort, const uint32_t* skip, uint32_t ring) {
    if (*skip == ring) return;
    while (*done != ring && !*abort) {
#if defined(__HIP_PLATFORM_AMD__)
        __builtin_amdgcn_s_sleep(1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

__global__ void decode_complete_kernel(uint32_t* done, uint32_t ring) {
    __threadfence_system();
    *(volatile uint32_t*) done = ring;
}

__global__ void verify_gather_kernel(const Exl3Mat* table, const int32_t* ids, int routes, int k,
                                      Exl3Mat* gate, Exl3Mat* up, Exl3Mat* down, int* input_rows,
                                      VerifyRecord* record, uint32_t* skip, uint32_t ring,
                                      const float* x, int elements, float* mapped_x,
                                      int32_t* mapped_ids, uint32_t* seq,
                                      const float* weights, float* mapped_weights) {
    __shared__ int misses;
    if (threadIdx.x == 0) misses = 0;
    __syncthreads();
    for (int r = threadIdx.x; r < routes; r += blockDim.x) {
        const int e = ids[r];
        const bool valid = table && e >= 0 && e < 512;
        gate[r] = valid ? table[e] : Exl3Mat{};
        up[r] = valid ? table[512 + e] : Exl3Mat{};
        down[r] = valid ? table[1024 + e] : Exl3Mat{};
        input_rows[r] = r / k;
        record->ids[r] = e;
        record->hit[r] = gate[r].trellis != nullptr;
        if (!gate[r].trellis) atomicAdd(&misses, 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        record->routes = routes;
        record->misses = misses;
        *skip = misses == 0 ? ring : 0;
    }
    if (misses) {
        for (int i = threadIdx.x; i < elements; i += blockDim.x) mapped_x[i] = x[i];
        for (int i = threadIdx.x; i < routes; i += blockDim.x) mapped_ids[i] = ids[i];
        if (weights && mapped_weights)
            for (int i = threadIdx.x; i < routes; i += blockDim.x) mapped_weights[i] = weights[i];
    }

    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile uint32_t*) seq = ring;
}

template <bool Misses>
__global__ void verify_output_kernel(const Exl3Mat* gate, const uint16_t* rows, const float* mapped,
                                      float* out, int routes, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= routes * n) return;
    const bool hit = gate[i / n].trellis != nullptr;
    if constexpr (Misses) { if (!hit) out[i] = mapped[i]; }
    else { if (hit) out[i] = __half2float(__ushort_as_half(rows[i])); }
}

__global__ void verify_complete_kernel(uint32_t* completed) {
    __threadfence_system();
    *completed = 1;
}

__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ h, float* __restrict__ y, long n) {
    long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(*(const __half*) &h[i]);
}

__global__ void f32_to_f16_rows_kernel(const float* __restrict__ x, uint16_t* __restrict__ h, long n) {
    long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = __half_as_ushort(__float2half_rn(x[i]));
}

__global__ void scatter_route_output(const float* in, const int* destinations, float* out, int rows, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t) rows * n) out[(int64_t) destinations[i / n] * n + i % n] = in[i];
}

__global__ void copy_uncached_x16_rows_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, long n) {
    if ((n & 7) == 0) {
        const long n8 = n >> 3;
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        auto* d4 = reinterpret_cast<uint4*>(dst);
        for (long i = (long) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (long) gridDim.x * blockDim.x)
            d4[i] = s4[i];
    } else {
        const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) dst[i] = src[i];
    }
}

__global__ void scatter_f16_to_f16_route_output(const uint16_t* __restrict__ in, const int* __restrict__ destinations,
                                                uint16_t* __restrict__ out16, int rows, int n) {
    if ((n & 7) == 0) {
        const int n8 = n >> 3;
        const int64_t total8 = (int64_t) rows * n8;
        const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
        if (i < total8) {
            const int r = (int) (i / n8);
            const int col8 = (int) (i % n8);
            reinterpret_cast<uint4*>(out16 + (int64_t) destinations[r] * n)[col8] =
                reinterpret_cast<const uint4*>(in + (int64_t) r * n)[col8];
        }
    } else {
        const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
        if (i < (int64_t) rows * n)
            out16[(int64_t) destinations[i / n] * n + i % n] = in[i];
    }
}

__global__ void scatter_f16_route_output(const uint16_t* __restrict__ in, const int* __restrict__ destinations,
                                         float* __restrict__ out, int rows, int n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t) rows * n)
        out[(int64_t) destinations[i / n] * n + i % n] = __half2float(__ushort_as_half(in[i]));
}

__global__ void signal_p2p_primary_done_kernel(uint32_t* prim_done, uint32_t win_gen,
                                               uint32_t* empty_peer_done) {
    if (threadIdx.x == 0) {
        __threadfence_system();
#if defined(__HIP_PLATFORM_AMD__)
        if (empty_peer_done)
            __hip_atomic_store(empty_peer_done, win_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (prim_done)
            __hip_atomic_store(prim_done, win_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        if (empty_peer_done) *(volatile uint32_t*)empty_peer_done = win_gen;
        if (prim_done) *(volatile uint32_t*)prim_done = win_gen;
        __threadfence_system();
#endif
    }
}

}

struct Exl3ExpertStream::Impl {
    std::string dir;
    std::unique_ptr<Exl3Model> model;

    std::unordered_map<std::string, Exl3Linear> slot_caps;
    Exl3Linear capacity(const std::string& base) {
        auto it = slot_caps.find(base);
        if (it != slot_caps.end()) return it->second;
        Exl3Linear L = model->linear(base);
        L.trellis = nullptr; L.suh = nullptr; L.svh = nullptr;
        slot_caps.emplace(base, L);
        return L;
    }

    Exl3TrellisLayout layout = Exl3TrellisLayout::Native;
    bool swz2_arena = false;
    Exl3TrellisLayout gpu_layout(const Exl3Linear& L) const {
        if (L.layout == layout) return layout;
        if (swz2_arena && L.layout == Exl3TrellisLayout::Avx2Swz2) return Exl3TrellisLayout::Native;
        throw std::runtime_error("exl3: expert trellis layout " +
                                 std::to_string((uint32_t) L.layout) + " but this stream's canonical "
                                 "format is " + std::to_string((uint32_t) layout) +
                                 " - a mixed (packed + native) expert set is refused");
    }
    int device = -1;
    cudaStream_t compute_stream = nullptr;
    std::unique_ptr<Exl3MoeWorkspace> workspace;
    std::unique_ptr<MultiBuffers> multi;
    std::unique_ptr<VerifyGraphBuffers> verify_graph;
    std::unique_ptr<AllResidentGraphBuffers> ar_graph;
    std::unique_ptr<P2pInlineHitsBuffers> p2p_inline;
    Exl3RoutePlan route_plan;
    std::mutex run_mu;
    int n_embd = 2560;
    int n_layers = 48;
    int layer_lo = 0, layer_hi = 48;

    std::string expert_prefix = "model.language_model.layers.";
    std::string expert_base(int layer, int expert) const {
        return expert_prefix + std::to_string(layer) + ".mlp.experts." + std::to_string(expert) + ".";
    }
    int max_k = 64;
    int cache = 0;
    int max_layer_experts = 512;
    uint16_t* d_x = nullptr;
    float* d_input = nullptr;
    uint16_t* d_rows = nullptr;
    float* d_out = nullptr;

    struct Slot { uint16_t* tr = nullptr; uint16_t* suh = nullptr; uint16_t* svh = nullptr;
                  size_t trb = 0, suhb = 0, svhb = 0; };
    struct Blocks {
        std::vector<Slot> g, u, d; std::vector<Exl3Mat> gm, um, dm;

        std::vector<cudaEvent_t> used;
    };

    Blocks scratch;
    struct Layer : Blocks {
        strata::core::ExpertFrequency frequency;
        std::vector<void*> allocs;
        std::vector<int32_t> slot_of = std::vector<int32_t>(512, -1);
        std::vector<int32_t> expert_of;
        int resident_count = 0;
        std::vector<uint32_t> tick;
        int cap = 0;
        int filled = 0;
        uint32_t clock = 0;
        std::vector<int> evicted;
        size_t evicted_at = 0;

        inline int find_slot(int e) const {
            return (unsigned) e < (unsigned) slot_of.size() ? slot_of[(size_t) e] : -1;
        }
        inline bool has_expert(int e) const { return find_slot(e) >= 0; }
        inline void clear_map() {
            std::fill(slot_of.begin(), slot_of.end(), -1);
            std::fill(expert_of.begin(), expert_of.end(), -1);
            resident_count = 0;
        }
        inline void assign_slot(int e, int s) {
            if (e < 0 || s < 0) return;
            if ((size_t) e >= slot_of.size()) slot_of.resize((size_t) e + 1, -1);
            if ((size_t) s >= expert_of.size()) expert_of.resize((size_t) s + 1, -1);
            const int prev_e = expert_of[(size_t) s];
            if (prev_e >= 0 && prev_e != e) {
                if ((size_t) prev_e < slot_of.size() && slot_of[(size_t) prev_e] == s) {
                    slot_of[(size_t) prev_e] = -1;
                    --resident_count;
                }
            }
            const int prev_s = slot_of[(size_t) e];
            if (prev_s >= 0 && prev_s != s) {
                if ((size_t) prev_s < expert_of.size() && expert_of[(size_t) prev_s] == e)
                    expert_of[(size_t) prev_s] = -1;
            } else if (prev_s < 0) {
                ++resident_count;
            }
            slot_of[(size_t) e] = s;
            expert_of[(size_t) s] = e;
        }
        inline void erase_expert(int e) {
            if ((unsigned) e >= (unsigned) slot_of.size()) return;
            const int s = slot_of[(size_t) e];
            if (s >= 0) {
                slot_of[(size_t) e] = -1;
                if ((unsigned) s < (unsigned) expert_of.size() && expert_of[(size_t) s] == e)
                    expert_of[(size_t) s] = -1;
                --resident_count;
            }
        }
        inline int evict_slot(int s) {
            if ((unsigned) s >= (unsigned) expert_of.size()) return -1;
            const int old_e = expert_of[(size_t) s];
            if (old_e >= 0) {
                expert_of[(size_t) s] = -1;
                if ((unsigned) old_e < (unsigned) slot_of.size() && slot_of[(size_t) old_e] == s)
                    slot_of[(size_t) old_e] = -1;
                --resident_count;
            }
            return old_e;
        }
    };
    std::vector<Layer> layers;
    int min_layer_cap = 0;
    int layer_active(int l) const {
        if (l < 0 || l >= (int) layers.size()) return active;
        const int c = layers[(size_t) l].cap;
        return loan.ranks > 0 ? std::max(0, c - loan.ranks) : c;
    }
    bool frequency_policy = false;
    bool frequency_prefill = false;
    bool smart_hybrid = false;
    bool cold_adapt = false;
    bool cold_scratch = false;
    float cold_init_freq = 1.5f;

    bool batch_cold_scratch = false;
    bool batch_cold_tokens_explicit = false;
    bool batch_mtp_interleaved = true;
    int batch_cold_tokens = 4;
    float batch_draft_w = 0.5f;
    float batch_decay = 0.9f;

    void observe_batch(Layer& lay, const int32_t* ids, int tokens, int k) {
        ++lay.frequency.windows;
        for (auto& c : lay.frequency.count) c *= batch_decay;
        for (int t = 0; t < tokens; ++t) {

            const float w = tokens > batch_cold_tokens
                ? ((batch_mtp_interleaved && (t & 1)) ? batch_draft_w : 1.0f)
                : (t == 0) ? 1.0f : (t == 1) ? 0.5f : 0.25f;
            for (int j = 0; j < k; ++j) {
                const int e = ids[t * k + j];
                if (e >= 0 && e < (int) lay.frequency.count.size()) lay.frequency.count[(size_t) e] += w;
            }
        }
    }
    int pre_observed_layer = -1;
    long long cold_scratch_bypasses = 0;
    long long hot_promotions = 0;
    bool cache_statistics = false;
    Exl3ExpertStream::CacheStats cache_statistics_value;
    uint32_t frequency_every = 32;
    float frequency_decay = .5f;
    void observe_frequency(int layer, const int32_t* ids, int count, int tokens = 1) {
        if (frequency_policy && layer >= 0 && layer < (int) layers.size())
            layers[layer].frequency.observe(ids, count, frequency_every, frequency_decay, 1.f / tokens);
    }

    std::array<float, 512> slot_scores(const Layer& layer) const {
        std::array<float, 512> score{};
        if (frequency_policy || batch_cold_scratch) {
            const int lim = std::min<int>(layer.filled, (int) std::min<size_t>(layer.expert_of.size(), 512));
            for (int s = 0; s < lim; ++s) {
                const int e = layer.expert_of[(size_t) s];
                if ((unsigned) e < (unsigned) layer.frequency.count.size())
                    score[(size_t) s] = layer.frequency.count[(size_t) e];
            }
        }
        return score;
    }
    static float promotion_score(const Layer& layer, int expert, int rows) {
        return layer.frequency.count[(size_t) expert] + (rows >= 2 ? 0.75f : 0.f);
    }
    bool prefer_victim(const Layer& layer, const std::array<float, 512>& score, int a, int b,
                       bool by_frequency) const {
        if (b < 0) return true;
        if (by_frequency && score[a] != score[b]) return score[a] < score[b];
        return layer.tick[a] < layer.tick[b];
    }
    bool arena_requested = false;
    bool auto_loan_sizing = false;
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0, arena_rank_bytes = 0;

    int active = 0;
    struct TailRecord { int layer; int expert; int slot; uint32_t tick; };
    struct {
        int ranks = 0;
        uint64_t epoch = 0;
        std::vector<TailRecord> saved;
        std::vector<std::vector<int>> restored;
    } loan;

    std::vector<uint8_t> ram;

    const uint8_t* own_table = nullptr;
    const uint8_t* pending_table = nullptr;
    Exl3ExpertStream::RouteObserver route_observer = nullptr;
    void* route_observer_user = nullptr;
    int64_t own_layers = 0, own_expert = 0;
    std::atomic<int64_t> own_excl{0};
    bool owned_elsewhere(int64_t layer, int32_t expert) const {
        return own_table != nullptr && layer >= 0 && layer < own_layers &&
               expert >= 0 && expert < own_expert &&
               own_table[(size_t) layer * (size_t) own_expert + (size_t) expert] != 0;
    }
    bool admission_excluded(int64_t layer, int32_t expert) const {
        return owned_elsewhere(layer, expert) ||
            (pending_table && layer >= 0 && layer < own_layers && expert >= 0 && expert < own_expert &&
             pending_table[(size_t) layer * own_expert + expert] != 0);
    }

    bool scratch_contiguous = false;
    void scratch_plane_sizes(size_t (&trb)[3], size_t (&suhb)[3], size_t (&svhb)[3], Exl3Linear (&L)[3]) {
        static const char* projs[3] = {"gate_proj", "up_proj", "down_proj"};
        for (int p = 0; p < 3; ++p) {
            L[p] = capacity(expert_prefix + std::to_string(layer_lo) + ".mlp.experts.0." + projs[p]);
            trb[p] = suhb[p] = svhb[p] = 0;
            for (int l = layer_lo; l < layer_hi; ++l) {
                const auto Sz = capacity(expert_prefix + std::to_string(l) + ".mlp.experts.0." + projs[p]);
                trb[p] = std::max(trb[p], (size_t) Sz.ki * Sz.nj * (2 * Sz.words()));
                suhb[p] = std::max(suhb[p], (size_t) Sz.in() * 2);
                svhb[p] = std::max(svhb[p], (size_t) Sz.out() * 2);
            }
        }
    }

    bool alloc_scratch_contiguous(int count, std::string* err) {
        const int from = (int) scratch.g.size();
        if (count <= from) return true;
        size_t trb[3], suhb[3], svhb[3];
        Exl3Linear L[3];
        scratch_plane_sizes(trb, suhb, svhb, L);
        size_t per = 0;
        for (int p = 0; p < 3; ++p) per += trb[p] + suhb[p] + svhb[p];
        std::vector<void*> owned;
        auto release = [&]() { for (void* q : owned) (void) cudaFree(q); };
        try {
            for (int i = from; i < count; ++i) {
                uint16_t* buf = nullptr;
                if (cudaMalloc((void**) &buf, per) != cudaSuccess) { release(); if (err) *err = "exl3: scratch growth failed"; return false; }
                owned.push_back(buf);
                Slot sg{}, su{}, sd{};
                Exl3Mat mg{}, mu{}, md{};
                uint8_t* at = (uint8_t*) buf;
                for (int p = 0; p < 3; ++p) {
                    Slot& s = p == 0 ? sg : p == 1 ? su : sd;
                    Exl3Mat& m = p == 0 ? mg : p == 1 ? mu : md;
                    s.tr = (uint16_t*) at; at += trb[p];
                    s.suh = (uint16_t*) at; at += suhb[p];
                    s.svh = (uint16_t*) at; at += svhb[p];
                    s.trb = trb[p]; s.suhb = suhb[p]; s.svhb = svhb[p];
                    m.trellis = s.tr; m.suh = s.suh; m.svh = s.svh;
                    m.ki = L[p].ki; m.nj = L[p].nj; m.bits = L[p].bits; m.frac = L[p].frac; m.cb = L[p].cb;
                    m.layout = gpu_layout(L[p]);
                }
                scratch.g.push_back(sg); scratch.u.push_back(su); scratch.d.push_back(sd);
                scratch.gm.push_back(mg); scratch.um.push_back(mu); scratch.dm.push_back(md);
            }
        } catch (...) {
            scratch.g.resize((size_t) from); scratch.u.resize((size_t) from); scratch.d.resize((size_t) from);
            scratch.gm.resize((size_t) from); scratch.um.resize((size_t) from); scratch.dm.resize((size_t) from);
            release();
            if (err) *err = "exl3: scratch growth failed";
            return false;
        }
        if (pipe_stage)
            for (size_t i = scratch.used.size(); i < (size_t) count; ++i) {
                cudaEvent_t e = nullptr;
                if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                    if (err) *err = "exl3: scratch slot event failed";
                    return false;
                }
                scratch.used.push_back(e);
            }
        return true;
    }

    bool grow_scratch(int count, std::string* err) {

        if (count <= (int) scratch.g.size()) {
            const bool complete = (int) scratch.u.size() >= count && (int) scratch.d.size() >= count &&
                                  (!pipe_stage || (int) scratch.used.size() >= count);
            if (!complete && err) *err = "exl3: scratch growth incomplete (destroy the stream)";
            return complete;
        }
        if (scratch_contiguous) return alloc_scratch_contiguous(count, err);
        const std::string b0 = expert_prefix + std::to_string(layer_lo) + ".mlp.experts.0.";
        auto grow = [&](std::vector<Slot>& slots, std::vector<Exl3Mat>& mats, const char* proj) -> bool {
            Exl3Linear L = capacity(b0 + proj);
            size_t trb = 0, suhb = 0, svhb = 0;
            for (int l = layer_lo; l < layer_hi; ++l) {
                const auto Sz = capacity(expert_prefix + std::to_string(l) +
                                              ".mlp.experts.0." + proj);
                trb = std::max(trb, (size_t) Sz.ki * Sz.nj * (2 * Sz.words()));
                suhb = std::max(suhb, (size_t) Sz.in() * 2);
                svhb = std::max(svhb, (size_t) Sz.out() * 2);
            }
            for (int i = (int) slots.size(); i < count; ++i) {

                Slot sl{};
                Exl3Mat m{};
                auto release = [&]() {
                    for (void* q : {(void*) sl.tr, (void*) sl.suh, (void*) sl.svh}) if (q) (void) cudaFree(q);
                };
                if (cudaMalloc((void**) &sl.tr, trb) != cudaSuccess ||
                    cudaMalloc((void**) &sl.suh, suhb) != cudaSuccess ||
                    cudaMalloc((void**) &sl.svh, svhb) != cudaSuccess) {
                    release();
                    if (err) *err = "exl3: scratch growth failed";
                    return false;
                }
                sl.trb = trb; sl.suhb = suhb; sl.svhb = svhb;
                m.trellis = sl.tr; m.suh = sl.suh; m.svh = sl.svh;
                m.ki = L.ki; m.nj = L.nj; m.bits = L.bits; m.frac = L.frac; m.cb = L.cb;
                m.layout = gpu_layout(L);
                try {
                    slots.push_back(sl);
                } catch (...) { release(); return false; }
                try {
                    mats.push_back(m);
                } catch (...) {
                    release();
                    slots.pop_back();
                    return false;
                }
            }
            return true;
        };
        if (!grow(scratch.g, scratch.gm, "gate_proj") || !grow(scratch.u, scratch.um, "up_proj") ||
            !grow(scratch.d, scratch.dm, "down_proj")) return false;
        if (pipe_stage) {
            for (size_t i = scratch.used.size(); i < (size_t) count; ++i) {
                cudaEvent_t e = nullptr;
                if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                    if (err) *err = "exl3: scratch slot event failed";
                    return false;
                }
                scratch.used.push_back(e);
            }
        }
        return true;
    }
    std::vector<size_t> ram_base;
    std::vector<size_t> ram_slot_bytes;
    std::vector<std::array<size_t, 9>> ram_off;
    int ram_slots = 0;
    struct RamLayer {
        std::vector<int32_t> slot_of = std::vector<int32_t>(512, -1);
        std::vector<uint32_t> tick;
        std::vector<int> key;
        int resident_count = 0;
        int filled = 0;
        uint32_t clock = 0;
        inline void clear_map() {
            std::fill(slot_of.begin(), slot_of.end(), -1);
            std::fill(key.begin(), key.end(), -1);
            resident_count = 0;
        }
    };
    std::vector<RamLayer> ram_layers;
    std::vector<uint8_t> ram_pinned;
    std::mutex ram_mu;
    long long ram_hits = 0, ram_misses = 0;
    int cur_layer = 0;

    struct CachedExpertMeta {
        Exl3Linear g, u, d;
        bool valid = false;
    };
    static constexpr int kMetaCacheStride = 512;
    std::vector<CachedExpertMeta> meta_cache;
    std::vector<int> layer_ff_cache;
    void clear_meta_cache() {
        for (auto& c : meta_cache) c.valid = false;
    }
    void get_expert_meta(int layer, int expert, Exl3Linear& g, Exl3Linear& u, Exl3Linear& d) {
        const bool can_cache = (unsigned) layer < (unsigned) n_layers &&
                               (unsigned) expert < (unsigned) kMetaCacheStride &&
                               !owned_elsewhere(layer, expert);
        if (can_cache) {
            if (meta_cache.size() < (size_t) n_layers * kMetaCacheStride)
                meta_cache.resize((size_t) n_layers * kMetaCacheStride);
            CachedExpertMeta& cm = meta_cache[(size_t) layer * kMetaCacheStride + (size_t) expert];
            if (cm.valid) {
                g = cm.g; u = cm.u; d = cm.d;
                return;
            }
            const std::string base = expert_base(layer, expert);
            cm.g = model->linear(base + "gate_proj");
            cm.u = model->linear(base + "up_proj");
            cm.d = model->linear(base + "down_proj");
            cm.valid = true;
            g = cm.g; u = cm.u; d = cm.d;
            return;
        }
        const std::string base = expert_base(layer, expert);
        g = model->linear(base + "gate_proj");
        u = model->linear(base + "up_proj");
        d = model->linear(base + "down_proj");
    }

    long long hits = 0, misses = 0;
    long long cpu_refused = 0;
    bool cpu_tier = false;
    double up_ms = 0, ffn_ms = 0, d2h_ms = 0, call_ms = 0;
    uint64_t upload_bytes = 0;
    cudaEvent_t profile[4] = {nullptr, nullptr, nullptr, nullptr};
    bool wmma_group = false;
    bool wave_sync = false;
    long long sync_count = 0;
    double sync_ms = 0.0;
    long long evictions = 0, churn_misses = 0;

    bool prof = false;
    long long prof_routes = 0, prof_groups = 0;
    long long prof_row_hist[8] = {};
    long long prof_arm_routes[5] = {};

    double prof_plan_ms = 0, prof_prep_ms = 0, prof_join_ms = 0;

    bool pipe_stage = false;
    bool expert_batch = false;
    bool prefill_indexed_batch = false;
    long long prefill_indexed_calls = 0, prefill_indexed_groups = 0;
    long long batch_groups = 0, batch_calls = 0, group_hist[5] = {};
    long long ffn_launches = 0, standalone_groups = 0, batch_rejects = 0;
    long long split_stops[4] = {};

    bool recon_batch = false;
    int recon_batch_max = 8;
    long long recon_groups = 0, recon_calls = 0, recon_rows = 0, recon_rejects = 0, recon_singles = 0;

    long long wmma_group_calls = 0, group_gemm_calls = 0;

    int* recon_scratch_rows = nullptr;
    int* recon_scratch_dest = nullptr;
    std::vector<int> recon_rows_host, recon_dest_host;
    std::vector<int> recon_members;

    bool overlap_stage = false;
    long long ov_splits = 0, ov_fallbacks = 0;
    cudaEvent_t ov_ev[2] = {nullptr, nullptr};
    double ov_hit_ms = 0, ov_stage_ms = 0, ov_overlap_ms = 0;

    bool small_m = false;
    int primary_multirow = 0;
    bool skip_empty_stage = false, pinned_plan = false;
    bool primary_pack = false;
    long long primary_packed_calls = 0, primary_packed_routes = 0;
    struct HostPlan {
        void* allocation = nullptr;
        uint8_t* device = nullptr;
        Exl3Mat *gate = nullptr, *up = nullptr, *down = nullptr;
        int *first = nullptr, *rows = nullptr;
        ~HostPlan(){if(allocation) (void)cudaFreeHost(allocation);}
    } host_plan[2];
    int pinned_plan_capacity = 0;
    long long small_m_calls = 0, small_m_routes = 0;
    long long small_m_stays[3] = {};
    int small_m_envelope = 0;
    bool small_m_trace = false;

    std::vector<int> sm_gfirst[2], sm_grows[2];
    bool singleton_grouped = false;
    bool append_small_group(int pass, int& prefix, int rows, const Exl3Mat& g,
                            const Exl3Mat& u, const Exl3Mat& d, int& widest) {
        if (primary_multirow && (g.cb != 2 || u.cb != 2 || d.cb != 2)) return false;
        int width = primary_multirow ? primary_multirow : rows;
        if (primary_multirow > 4 && rows > 4) {
            const char* ng = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
            const char* rn = std::getenv("STRATA_EXL3_RDNA_NATIVE");
            const bool armed = ng && ng[0] != '\0' && ng[0] != '0' && rn && rn[0] == '1';
            int rates[3] = {0, 0, 0}, parts[3] = {0, 0, 0};
            if (!exl3_native_grouped_plan(&g, &u, &d, 1, std::min(rows, width), armed, true, rates, parts)) {
                const size_t max_dim = (size_t) std::max(g.ki * 16, g.nj * 16);
                if (max_dim * 4 * sizeof(float) <= 40 * 1024) width = 4;
                else if (max_dim * 2 * sizeof(float) <= 40 * 1024) width = 2;
                else return false;
            }
        }
        while (rows > 0) {
            const int count = std::min(rows, width);
            sm_gfirst[pass].push_back(prefix); sm_grows[pass].push_back(count);
            sm_gg[pass].push_back(g); sm_gu[pass].push_back(u); sm_gd[pass].push_back(d);
            prefix += count; rows -= count; widest = std::max(widest, count);
        }
        return true;
    }
    std::vector<Exl3Mat> sm_gg[2], sm_gu[2], sm_gd[2];

    struct WaveHost {
        std::vector<Exl3Mat> gates, ups, downs;
        std::vector<Exl3Mat> route_g, route_u, route_d;
        std::vector<int> input_rows;
        std::vector<Exl3Group> groups;
        std::vector<int> ov_dest;
        int* pinned_routes = nullptr;
        size_t pinned_routes_cap = 0;
        Exl3Group* pinned_groups = nullptr;
        Exl3Group* dev_groups = nullptr;
        size_t groups_cap = 0;

        void release(cudaStream_t drain = nullptr) {
            if (pinned_routes == nullptr && pinned_groups == nullptr && dev_groups == nullptr) {
                pinned_routes_cap = groups_cap = 0;
                return;
            }
            if (drain != nullptr) (void) cudaStreamSynchronize(drain);
            if (pinned_routes) { (void) cudaFreeHost(pinned_routes); pinned_routes = nullptr; }
            if (pinned_groups) { (void) cudaFreeHost(pinned_groups); pinned_groups = nullptr; }
            if (dev_groups) { (void) cudaFree(dev_groups); dev_groups = nullptr; }
            pinned_routes_cap = groups_cap = 0;
        }
        WaveHost() = default;
        ~WaveHost() { release(); }
        WaveHost(const WaveHost&) = delete;
        WaveHost& operator=(const WaveHost&) = delete;
        WaveHost(WaveHost&& o) noexcept
            : gates(std::move(o.gates)), ups(std::move(o.ups)), downs(std::move(o.downs)),
              route_g(std::move(o.route_g)), route_u(std::move(o.route_u)), route_d(std::move(o.route_d)),
              input_rows(std::move(o.input_rows)), groups(std::move(o.groups)), ov_dest(std::move(o.ov_dest)),
              pinned_routes(o.pinned_routes), pinned_routes_cap(o.pinned_routes_cap),
              pinned_groups(o.pinned_groups), dev_groups(o.dev_groups), groups_cap(o.groups_cap) {
            o.pinned_routes = nullptr; o.pinned_groups = nullptr; o.dev_groups = nullptr;
            o.pinned_routes_cap = o.groups_cap = 0;
        }
        WaveHost& operator=(WaveHost&& o) noexcept {
            if (this != &o) {
                release();
                gates = std::move(o.gates); ups = std::move(o.ups); downs = std::move(o.downs);
                route_g = std::move(o.route_g); route_u = std::move(o.route_u); route_d = std::move(o.route_d);
                input_rows = std::move(o.input_rows); groups = std::move(o.groups); ov_dest = std::move(o.ov_dest);
                pinned_routes = o.pinned_routes; pinned_routes_cap = o.pinned_routes_cap;
                pinned_groups = o.pinned_groups; dev_groups = o.dev_groups; groups_cap = o.groups_cap;
                o.pinned_routes = nullptr; o.pinned_groups = nullptr; o.dev_groups = nullptr;
                o.pinned_routes_cap = o.groups_cap = 0;
            }
            return *this;
        }
    } wave_host[2], default_host;

    std::vector<uint8_t> tmp_drop, tmp_resident, tmp_pinned, tmp_recon_done, tmp_wave_scratch, tmp_group_hit;
    std::vector<int> tmp_wave_slots, tmp_ne, tmp_noff, tmp_ndest;
    std::vector<uint16_t> tmp_rate_key;
    std::vector<size_t> tmp_perm, tmp_group_job_end;
    std::vector<Exl3Mat> s_gm, s_um, s_dm, s_hg, s_hu, s_hd, s_mg, s_mu, s_md;
    std::vector<int> s_hrow, s_mrow, s_identity;
    cudaEvent_t wave_done[2] = {nullptr, nullptr};

    std::vector<cudaEvent_t> pipe_ev;
    double pipe_stage_ms = 0, pipe_ffn_ms = 0, pipe_overlap_ms = 0;
    long long pipe_waves = 0;

    struct Job { uint16_t* dst; const uint16_t* src; int fd; size_t off; size_t bytes;
                 uint8_t* ram_dst = nullptr;
                 const uint8_t* ram_src = nullptr;
                 cudaEvent_t wait = nullptr;

                 int swz_bits = 0;
                 uint32_t swz_ki = 0, swz_nj = 0;
               };
    struct PackedExpert {
        std::array<const uint16_t*, 9> pieces{};
        std::array<size_t, 9> bytes{};

        std::array<int, 9> swz_bits{};
        std::array<uint32_t, 9> swz_ki{}, swz_nj{};
        bool any_swz() const {
            for (int b : swz_bits) if (b != 0) return true;
            return false;
        }
    };

    std::unique_ptr<std::array<PackedExpert, 512>> packed_sources;
    size_t packed_count = 0;
    long long packed_jobs = 0;
    std::vector<Job> jobs;
    std::vector<std::thread> workers;

    struct Stage { uint8_t* buf[2] = {nullptr, nullptr}; cudaEvent_t done[2] = {nullptr, nullptr}; int turn = 0; };
    std::vector<Stage> stage;
    size_t stage_bytes = 0;
    bool pinned_mmap = false;
    bool pack_stage = false;

    bool resident_direct_dma = false;
    long long direct_dma_jobs = 0;
    long long direct_dma_bytes = 0;
    long long direct_dma_fallback = 0;

    std::atomic<long long> swz2_pieces{0};
    std::map<std::string, int> fds;
    std::mutex api_mu;

    uint16_t* d_hit = nullptr;
    uint16_t* d_miss = nullptr;
    int* d_hit_rows = nullptr;
    int* d_miss_rows = nullptr;
    std::atomic<size_t> job_at{0};
    std::atomic<uint64_t> work_done{0};
    std::atomic<int> stage_error{0};
    std::mutex work_mu;
    std::condition_variable work_cv;
    std::vector<std::unique_ptr<std::condition_variable>> worker_cv;
    uint64_t work_gen = 0;
    int work_target = 0;
    bool work_quit = false;
    int n_workers = 0;
    int stage_inline = 0;

    bool stage_wake_limit = false;
    int stage_inline_memcpy = 1;
    std::atomic<uint32_t> inline_stage_cursor{0};
    long long inline_serial_skips = 0;
    long long limited_waves = 0, skipped_acks = 0;
    long long inline_waves = 0, inline_jobs = 0;
    long long prof_stage_jobs[7] = {};
    cudaStream_t work_stream = nullptr;
    static constexpr int kStageSubStride = 24;
    static constexpr int kMaxStageSubs = 32;
    cudaEvent_t stage_done = nullptr;
    cudaEvent_t stage_sub_ev[kMaxStageSubs] = {};

    static void copy_packed_expert(uint8_t* dst, const PackedExpert& packed, size_t total_bytes) {
        if (packed.any_swz()) {

            size_t at = 0;
            for (size_t p = 0; p < packed.pieces.size(); ++p) {
                if (packed.swz_bits[p] != 0)
                    strata::exl3_avx2_swz2_unpermute(packed.pieces[p], (uint16_t*) (dst + at),
                                                     packed.swz_ki[p], packed.swz_nj[p],
                                                     packed.swz_bits[p]);
                else
                    std::memcpy(dst + at, packed.pieces[p], packed.bytes[p]);
                at += packed.bytes[p];
            }
            return;
        }
        size_t off = 0;
        bool contig = packed.pieces[0] != nullptr;
        for (size_t p = 0; contig && p < packed.pieces.size(); ++p) {
            contig = (uintptr_t) packed.pieces[p] == (uintptr_t) packed.pieces[0] + off;
            off += packed.bytes[p];
        }
        if (contig && off == total_bytes) {
            std::memcpy(dst, packed.pieces[0], total_bytes);
            return;
        }
        off = 0;
        for (size_t p = 0; p < packed.pieces.size(); ++p) {
            std::memcpy(dst + off, packed.pieces[p], packed.bytes[p]);
            off += packed.bytes[p];
        }
    }

    bool staged(cudaError_t e) {
        if (e != cudaSuccess) stage_error.store((int) e, std::memory_order_relaxed);
        return e == cudaSuccess;
    }

    void stage_one(const Job& j, Stage& stg) {
        if (j.bytes == 0) return;
        const uint16_t* src = j.src;
        if (j.fd == -3) {

            const std::lock_guard<std::mutex> lk(api_mu);
            if (j.wait != nullptr && !staged(cudaStreamWaitEvent(work_stream, j.wait, 0))) return;
            staged(cudaMemcpyAsync(j.dst, j.src, j.bytes, cudaMemcpyHostToDevice, work_stream));
            return;
        }

        if ((j.ram_src != nullptr || (pinned_mmap && j.fd < 0) || j.fd == -2 || j.swz_bits != 0) &&
                stg.buf[0] != nullptr) {

            const int b = stg.turn;
            stg.turn ^= 1;
            if (stg.done[b] != nullptr && !staged(cudaEventSynchronize(stg.done[b]))) return;

            const void* host_src = j.ram_src != nullptr ? (const void*) j.ram_src : (const void*) j.src;
            if (j.fd == -2) {
                const PackedExpert& pk = *(const PackedExpert*) j.src;
                if (pk.any_swz()) {
                    int pieces = 0;
                    for (int b2 : pk.swz_bits) pieces += b2 != 0;
                    swz2_pieces.fetch_add(pieces, std::memory_order_relaxed);
                }
                copy_packed_expert(stg.buf[b], pk, j.bytes);
            } else if (j.swz_bits != 0) {

                strata::exl3_avx2_swz2_unpermute((const uint16_t*) host_src, (uint16_t*) stg.buf[b],
                                                 j.swz_ki, j.swz_nj, j.swz_bits);
                swz2_pieces.fetch_add(1, std::memory_order_relaxed);
            } else std::memcpy(stg.buf[b], host_src, j.bytes);
            if (j.ram_dst != nullptr) std::memcpy(j.ram_dst, stg.buf[b], j.bytes);
            const std::lock_guard<std::mutex> lk(api_mu);
            if (j.wait != nullptr && !staged(cudaStreamWaitEvent(work_stream, j.wait, 0))) return;
            staged(cudaMemcpyAsync(j.dst, stg.buf[b], j.bytes, cudaMemcpyHostToDevice, work_stream));
            if (stg.done[b] != nullptr) staged(cudaEventRecord(stg.done[b], work_stream));
            return;
        }
        if (j.fd >= 0 && stg.buf[0] != nullptr) {
            const int b = stg.turn;
            stg.turn ^= 1;
            if (stg.done[b] != nullptr && !staged(cudaEventSynchronize(stg.done[b]))) return;
#if defined(_WIN32)
            const long long got = strata::platform::read_at(j.fd, stg.buf[b], j.bytes, j.off);
#else
            const long long got = (long long) ::pread(j.fd, stg.buf[b], j.bytes, (off_t) j.off);
#endif
            if (got == (long long) j.bytes) {
                src = (const uint16_t*) stg.buf[b];

                if (j.ram_dst != nullptr) {
                    static std::atomic<int> fdbg{0};
                    if (std::getenv("STRATA_EXL3_RAM_DEBUG") != nullptr && fdbg.fetch_add(1) < 10)
                        std::fprintf(stderr, "ram fill: %zu bytes\n", j.bytes);
                    std::memcpy(j.ram_dst, stg.buf[b], j.bytes);
                }
                {

                    const std::lock_guard<std::mutex> lk(api_mu);
                    if (j.wait != nullptr && !staged(cudaStreamWaitEvent(work_stream, j.wait, 0))) return;
                    staged(cudaMemcpyAsync(j.dst, src, j.bytes, cudaMemcpyHostToDevice, work_stream));
                    if (stg.done[b] != nullptr) staged(cudaEventRecord(stg.done[b], work_stream));
                }
                return;
            }
            std::fprintf(stderr, "strata generate: EXL3 expert read: pread %zu B at %zu: %lld\n", j.bytes, j.off, got);
        }
        {
            if (j.swz_bits != 0)

                throw std::runtime_error("exl3: an Avx2Swz2 expert needs the pinned staging buffers");
            if (j.ram_dst) std::memcpy(j.ram_dst, src, j.bytes);
            const std::lock_guard<std::mutex> lk(api_mu);
            if (j.wait != nullptr && !staged(cudaStreamWaitEvent(work_stream, j.wait, 0))) return;
            staged(cudaMemcpyAsync(j.dst, src, j.bytes, cudaMemcpyHostToDevice, work_stream));
        }
    }

    void queue_expert(int expert, const Slot* gs, const Slot* us, const Slot* ds,
                      const Exl3Linear& Lg, const Exl3Linear& Lu, const Exl3Linear& Ld) {
        const uint8_t* ram_src = nullptr;
        uint8_t* ram_dst = nullptr;
        const Slot* slots[] = {gs, us, ds};
        const Exl3Linear* linears[] = {&Lg, &Lu, &Ld};
        std::array<size_t, 9> sizes{};

        bool swz_expert = false;
        for (int i = 0; i < 3; ++i)
            swz_expert = swz_expert || linears[i]->layout == Exl3TrellisLayout::Avx2Swz2;
        bool ram_layout = !swz_expert;
        size_t plane_at = 0;
        for (int i = 0; i < 3; ++i) {
            const auto& L = *linears[i];
            sizes[(size_t) i * 3] = (size_t) L.ki * L.nj * (2 * L.words());
            sizes[(size_t) i * 3 + 1] = (size_t) L.in() * 2;
            sizes[(size_t) i * 3 + 2] = (size_t) L.out() * 2;
            if (sizes[(size_t) i * 3] > slots[i]->trb || sizes[(size_t) i * 3 + 1] > slots[i]->suhb ||
                sizes[(size_t) i * 3 + 2] > slots[i]->svhb)
                throw std::runtime_error("exl3: expert exceeds allocated weight slot");
            for (int p = 0; p < 3; ++p) {
                const size_t piece = (size_t) i * 3 + p;
                if (ram_off[(size_t) cur_layer][piece] != plane_at) ram_layout = false;
                plane_at += sizes[piece];
            }
        }
        ram_layout = ram_layout && plane_at == ram_slot_bytes[(size_t) cur_layer];
        if (ram_slots > 0 && ram_layout) {
            const std::lock_guard<std::mutex> lk(ram_mu);
            RamLayer& rl = ram_layers[(size_t) cur_layer];
            if ((size_t) expert >= rl.slot_of.size()) rl.slot_of.resize((size_t) expert + 1, -1);
            const size_t base = ram_base[(size_t) cur_layer];
            const size_t slot_bytes = ram_slot_bytes[(size_t) cur_layer];
            int s = (expert >= 0) ? rl.slot_of[(size_t) expert] : -1;
            if (s >= 0) {
                ram_src = ram.data() + base + (size_t) s * slot_bytes;
                ++ram_hits;
            } else {
                ++ram_misses;
                if (rl.filled < ram_slots) {
                    s = rl.filled++;
                } else {
                    for (int i = 0; i < ram_slots; ++i)
                        if (!ram_pinned[(size_t) i] && (s < 0 || rl.tick[(size_t) i] < rl.tick[(size_t) s])) s = i;
                    if (s >= 0) {
                        const int old_e = rl.key[(size_t) s];
                        if ((unsigned) old_e < (unsigned) rl.slot_of.size() && rl.slot_of[(size_t) old_e] == s) {
                            rl.slot_of[(size_t) old_e] = -1;
                            --rl.resident_count;
                        }
                    }
                }
                if (s >= 0 && expert >= 0) {
                    rl.slot_of[(size_t) expert] = s;
                    rl.key[(size_t) s] = expert;
                    ++rl.resident_count;
                    ram_dst = ram.data() + base + (size_t) s * slot_bytes;
                }
            }
            if (s >= 0) { rl.tick[(size_t) s] = ++rl.clock; ram_pinned[(size_t) s] = 1; }
            static std::atomic<int> dbg{0};
            const int dn = dbg.fetch_add(1);
            if (std::getenv("STRATA_EXL3_RAM_DEBUG") != nullptr && dn % 500 == 0)
                std::fprintf(stderr, "ram: lookup %d L%d e%d %s slot %d map=%d filled=%d\n", dn, cur_layer, expert,
                             ram_src != nullptr ? "HIT" : "miss", s, rl.resident_count, rl.filled);
        }
        const std::array<size_t, 9>& ro = ram_off[(size_t) cur_layer];
        const size_t job0 = jobs.size();
        if (cache_statistics) {
            ++cache_statistics_value.staged_experts;
            for (const size_t bytes : sizes) cache_statistics_value.staged_bytes += bytes;
        }

        static const bool no_pread = strata::core::exl3_flag("STRATA_EXL3_NO_PREAD", nullptr, true);
        std::string b, bg, bu, bd, path;
        if (!no_pread && ram_src == nullptr) {
            b = expert_base(cur_layer, expert);
            bg = b + "gate_proj"; bu = b + "up_proj"; bd = b + "down_proj";
        }
        size_t off = 0, bytes = 0;
        int piece = 0;
        auto push = [&](uint16_t* dst, const std::string& base, const char* plane, const uint16_t* src, size_t n,
                        const Exl3Linear& L, bool trellis) {
            if (ram_src != nullptr) {
                jobs.push_back({dst, src, -1, 0, n, nullptr, ram_src + ro[(size_t) piece]});
                ++piece;
                return;
            }
            const int fd = (!no_pread && model->locate(base + plane, path, off, bytes) && bytes == n) ? fd_of(path) : -1;
            Job j{dst, src, fd, off, n, ram_dst != nullptr ? ram_dst + ro[(size_t) piece] : nullptr};
            if (trellis && L.layout == Exl3TrellisLayout::Avx2Swz2) {

                j.swz_bits = L.bits;
                j.swz_ki = (uint32_t) L.ki;
                j.swz_nj = (uint32_t) L.nj;
            }
            jobs.push_back(j);
            ++piece;
        };
        push(gs->tr, bg, ".trellis", Lg.trellis, sizes[0], Lg, true);
        push(gs->suh, bg, ".suh", Lg.suh, sizes[1], Lg, false);
        push(gs->svh, bg, ".svh", Lg.svh, sizes[2], Lg, false);
        push(us->tr, bu, ".trellis", Lu.trellis, sizes[3], Lu, true);
        push(us->suh, bu, ".suh", Lu.suh, sizes[4], Lu, false);
        push(us->svh, bu, ".svh", Lu.svh, sizes[5], Lu, false);
        push(ds->tr, bd, ".trellis", Ld.trellis, sizes[6], Ld, true);
        push(ds->suh, bd, ".suh", Ld.suh, sizes[7], Ld, false);
        push(ds->svh, bd, ".svh", Ld.svh, sizes[8], Ld, false);

        if (pack_stage && packed_count < packed_sources->size() &&
            ram_src == nullptr && ram_dst == nullptr && jobs.size() == job0 + 9 &&
            std::all_of(stage.begin(), stage.end(), [](const Stage& s) { return s.buf[0] && s.buf[1]; })) {
            Job packed = jobs[job0];
            PackedExpert sources;
            size_t off = 0;
            bool contiguous = true;
            for (size_t p = 0; p < 9; ++p) {
                const Job& j = jobs[job0 + p];
                contiguous = contiguous && j.fd < 0 &&
                    (uintptr_t) j.dst == (uintptr_t) packed.dst + off;
                sources.pieces[p] = j.src;
                sources.bytes[p] = j.bytes;
                sources.swz_bits[p] = j.swz_bits;
                sources.swz_ki[p] = j.swz_ki;
                sources.swz_nj[p] = j.swz_nj;
                off += j.bytes;
            }
            if (contiguous && off <= stage_bytes) {

                bool direct = false;

                if (resident_direct_dma && sources.any_swz()) ++direct_dma_fallback;
                if (resident_direct_dma && !sources.any_swz()) {
                    size_t src_off = 0;
                    bool src_contiguous = true;
                    for (size_t p = 0; p < 9; ++p) {
                        const Job& j = jobs[job0 + p];

                        src_contiguous = src_contiguous && j.bytes <= SIZE_MAX - src_off &&
                            (uintptr_t) j.src == (uintptr_t) sources.pieces[0] + src_off;
                        src_off += j.bytes;
                    }
                    const Exl3ExpertBacking* backing = model->expert_backing();
                    direct = src_contiguous && src_off == off && backing != nullptr &&
                             backing->direct_dma_pinned(sources.pieces[0], off);
                    if (!direct) ++direct_dma_fallback;
                }
                if (direct) {
                    Job direct_job = jobs[job0];
                    direct_job.bytes = off;
                    direct_job.fd = -3;
                    direct_job.src = sources.pieces[0];
                    jobs.resize(job0);
                    jobs.push_back(direct_job);
                    ++direct_dma_jobs;
                    direct_dma_bytes += (long long) off;
                    return;
                }
                auto* stored = &(*packed_sources)[packed_count++];
                *stored = sources;
                packed.bytes = off;
                packed.fd = -2;
                packed.src = (const uint16_t*) stored;
                jobs.resize(job0);
                jobs.push_back(packed);
                if (profile[0] != nullptr) ++packed_jobs;
            }
        }
    }

    void prepare_expert(Blocks& blocks, int slot, int expert, bool slot_wait = true) {
        Exl3Linear g, u, d;
        get_expert_meta(cur_layer, expert, g, u, d);
        if (g.in() != n_embd || u.in() != n_embd || g.out() != u.out() ||
            d.in() != g.out() || d.out() != n_embd)
            throw std::runtime_error("exl3: incompatible expert FFN dimensions");
        const size_t job0 = jobs.size();
        queue_expert(expert, &blocks.g[(size_t) slot], &blocks.u[(size_t) slot], &blocks.d[(size_t) slot], g, u, d);
        if (pipe_stage && slot_wait) {

            const cudaEvent_t ev = blocks.used[(size_t) slot];
            for (size_t i = job0; i < jobs.size(); ++i) jobs[i].wait = ev;
        }
        auto set = [this](Exl3Mat& m, const Exl3Linear& L) {
            m.ki = L.ki; m.nj = L.nj; m.bits = L.bits; m.frac = L.frac; m.cb = L.cb;
            m.layout = gpu_layout(L);

        };
        set(blocks.gm[(size_t) slot], g); set(blocks.um[(size_t) slot], u); set(blocks.dm[(size_t) slot], d);
    }

    int fd_of(const std::string& path) {
        auto it = fds.find(path);
        if (it != fds.end()) return it->second;
#if defined(_WIN32)
        const int fd = strata::platform::open_read_only(path.c_str());
        fds[path] = fd;
        return fd;
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        fds[path] = fd;
        return fd;
#endif
    }

    void stage_parallel(bool host_decode = false) {
        struct HostSpan {
            Exl3ExpertStream::CacheStats* stats;
            std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
            ~HostSpan() { if (stats) stats->stage_host_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start).count(); }
        } host_span{cache_statistics && !jobs.empty() ? &cache_statistics_value : nullptr};
        if (prof && host_decode) {
            const size_t count = jobs.size();
            ++prof_stage_jobs[count <= 4 ? count : count <= 8 ? 5 : 6];
        }
        if (jobs.empty()) return;
        stage_error.store(0, std::memory_order_relaxed);
        bool all_direct = stage_inline > 0;
        int non_direct_jobs = 0;
        for (const Job& j : jobs) {
            if (j.fd != -3) {
                all_direct = false;
                ++non_direct_jobs;
            }
        }
        const bool over_memcpy_cap = !workers.empty() && non_direct_jobs > stage_inline_memcpy;
        const bool have_all_pinned = !stage.empty() &&
            std::all_of(stage.begin(), stage.end(), [](const Stage& s) { return s.buf[0] && s.buf[1]; });
        bool all_ram_packed = host_decode && stage_inline > 0 && have_all_pinned &&
                              jobs.size() <= stage.size() * 2;

        int inline_memcpy = 0;
        for (size_t i = 0; all_ram_packed && i < jobs.size(); ++i) {
            if (jobs[i].fd != -3 && ++inline_memcpy > stage_inline_memcpy) {
                all_ram_packed = false;
                ++inline_serial_skips;
                break;
            }
            all_ram_packed = (jobs[i].fd == -2 || jobs[i].fd == -3);
        }
        const bool small_inline = (!over_memcpy_cap && host_decode && stage_inline > 0 &&
                                   jobs.size() <= (size_t)stage_inline) ||
                                  all_direct || all_ram_packed;
        if (workers.empty() || small_inline) {

            if (all_direct) {
                for (const Job& j : jobs) {
                    if (j.wait != nullptr && !staged(cudaStreamWaitEvent(work_stream, j.wait, 0))) break;
                    if (!staged(cudaMemcpyAsync(j.dst, j.src, j.bytes, cudaMemcpyHostToDevice, work_stream))) break;
                }
            } else if (!stage.empty()) {
                for (const Job& j : jobs) {
                    const size_t idx = (j.fd == -3)
                        ? 0
                        : (size_t) (inline_stage_cursor.fetch_add(1, std::memory_order_relaxed) % (uint32_t) stage.size());
                    stage_one(j, stage[idx]);
                }
            }
            if (small_inline) { ++inline_waves; inline_jobs += (long long)jobs.size(); }
        } else {
        const bool limited = host_decode && stage_wake_limit;
        const int target = limited ? std::min(n_workers, (int)jobs.size()) : n_workers;
        job_at.store(0, std::memory_order_relaxed);
        work_done.store(0, std::memory_order_relaxed);
        {
            const std::lock_guard<std::mutex> lk(work_mu);
            work_target = target;
            ++work_gen;
        }
        if (stage_wake_limit) {

            for (int i = 0; i < target; ++i) worker_cv[(size_t)i]->notify_one();
            if (limited && target < n_workers) { ++limited_waves; skipped_acks += n_workers - target; }
        } else work_cv.notify_all();
        while (work_done.load(std::memory_order_acquire) < (uint64_t) target) STRATA_EXL3_PAUSE();
        }
        const int error = stage_error.load(std::memory_order_relaxed);
        packed_count = 0;
        if (error != 0) throw std::runtime_error(std::string("exl3: expert staging failed: ") +
                                                cudaGetErrorString((cudaError_t) error));
    }

    void worker_loop(int wid) {
        strata::aux_cpus::pin_current_thread();

        if (cudaSetDevice(device) != cudaSuccess) {
            std::fprintf(stderr, "exl3: staging worker cannot select device %d\n", device);
            std::abort();
        }
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(work_mu);
                auto& cv = stage_wake_limit ? *worker_cv[(size_t)wid] : work_cv;
                cv.wait(lk, [&] { return work_quit || work_gen != seen; });
                if (work_quit) return;
                seen = work_gen;

                if (stage_wake_limit && wid >= work_target) continue;
            }
            for (;;) {
                const size_t i = job_at.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                stage_one(jobs[i], stage[(size_t) wid]);
            }
            work_done.fetch_add(1, std::memory_order_release);
        }
    }

    ~Impl() {
        if (inline_waves)
            std::fprintf(stderr, "exl3 inline stage: cap=%d, %lld host-decode waves / %lld jobs bypassed worker wake/join\n",
                         stage_inline, inline_waves, inline_jobs);
        if (inline_serial_skips)
            std::fprintf(stderr, "exl3 inline stage: %lld multi-gather waves (%d+ host-copy jobs) dispatched to the workers\n",
                         inline_serial_skips, stage_inline_memcpy + 1);
        if (limited_waves)
            std::fprintf(stderr, "exl3 stage wake limit: %lld waves, %lld idle-worker acknowledgements avoided\n",
                         limited_waves, skipped_acks);
        if (primary_packed_calls)
            std::fprintf(stderr, "exl3 primary packed plan: %lld passes / %lld routes, one plan H2D and direct FFN output per pass\n",
                         primary_packed_calls, primary_packed_routes);
        if (prefill_indexed_batch)
            std::fprintf(stderr, "exl3 prefill indexed batch: %lld groups in %lld calls\n",
                         prefill_indexed_groups, prefill_indexed_calls);
        if (resident_direct_dma)
            std::fprintf(stderr, "exl3 resident direct DMA: %lld experts / %.2f MiB uploaded straight from the "
                                 "registered arena (gather memcpy avoided); %lld packed experts kept the gather path "
                                 "(non-contiguous or unproven source)\n",
                         direct_dma_jobs, (double) direct_dma_bytes / 1048576.0, direct_dma_fallback);
        int previous = -1;
        (void) cudaGetDevice(&previous); (void) cudaSetDevice(device);
        {
            const std::lock_guard<std::mutex> lk(work_mu);
            work_quit = true;
        }
        work_cv.notify_all();
        for (auto& cv : worker_cv) cv->notify_all();
        for (std::thread& t : workers) if (t.joinable()) t.join();
        if (arena || pinned_plan) {

            if (compute_stream) (void) cudaStreamSynchronize(compute_stream);
            if (work_stream) (void) cudaStreamSynchronize(work_stream);
        }
        for (Stage& st : stage) {
            for (uint8_t* p : st.buf) if (p != nullptr) (void) cudaFreeHost(p);
            for (cudaEvent_t e : st.done) if (e != nullptr) (void) cudaEventDestroy(e);
        }
#if defined(_WIN32)
        for (auto& kv : fds) if (kv.second >= 0) (void) ::_close(kv.second);
#else
        for (auto& kv : fds) if (kv.second >= 0) (void) ::close(kv.second);
#endif
        for (void* p : { (void*) d_x, (void*) d_input, (void*) d_rows, (void*) d_out, (void*) d_hit, (void*) d_miss,
                         (void*) d_hit_rows, (void*) d_miss_rows }) (void) cudaFree(p);
        if (stage_done != nullptr) (void) cudaEventDestroy(stage_done);
        for (cudaEvent_t e : stage_sub_ev) if (e != nullptr) (void) cudaEventDestroy(e);
        for (auto e : profile) if (e) (void) cudaEventDestroy(e);
        for (cudaEvent_t e : wave_done) if (e != nullptr) (void) cudaEventDestroy(e);
        for (cudaEvent_t e : pipe_ev) if (e != nullptr) (void) cudaEventDestroy(e);
        for (cudaEvent_t e : ov_ev) if (e != nullptr) (void) cudaEventDestroy(e);
        for (cudaEvent_t e : scratch.used) if (e != nullptr) (void) cudaEventDestroy(e);
        for (Layer& l : layers)
            for (cudaEvent_t e : l.used) if (e != nullptr) (void) cudaEventDestroy(e);
        if (work_stream != nullptr) (void) cudaStreamDestroy(work_stream);

        if (scratch_contiguous)
            for (Slot& s : scratch.g) (void) cudaFree(s.tr);
        else
            for (auto& v : { &scratch.g, &scratch.u, &scratch.d })
                for (Slot& s : *v) { (void) cudaFree(s.tr); (void) cudaFree(s.suh); (void) cudaFree(s.svh); }
        for (Layer& l : layers)
            for (void* p : l.allocs) (void) cudaFree(p);
        if (arena) (void) cudaFree(arena);
        if (recon_scratch_rows) { (void) cudaFree(recon_scratch_rows); recon_scratch_rows = nullptr; }
        if (recon_scratch_dest) { (void) cudaFree(recon_scratch_dest); recon_scratch_dest = nullptr; }

        for (WaveHost& b : wave_host) b.release(compute_stream);
        default_host.release(compute_stream);
        workspace.reset();
        for (auto& p : host_plan) if (p.device) { (void)cudaFree(p.device); p.device = nullptr; }
        multi.reset();
        verify_graph.reset();
        ar_graph.reset();
        p2p_inline.reset();
        if (compute_stream) (void) cudaStreamDestroy(compute_stream);
        if (previous >= 0) (void) cudaSetDevice(previous);
    }
};

Exl3ExpertStream::Exl3ExpertStream(const std::string& model_dir, int n_embd, int n_layers, int slots_per_layer,
                                    void* stream, size_t ram_cache_bytes, size_t reserve_device_bytes,
                                    int layer_lo, int layer_hi, int prefill_tokens,
                                    const std::string& layer_prefix,
                                    std::shared_ptr<const Exl3ExpertBacking> expert_backing,
                                    size_t auto_loan_bytes) {
    if (layer_hi < 0) layer_hi = n_layers;
    if (n_embd <= 0 || n_layers <= 0 || n_layers > 48 || slots_per_layer < -1 || slots_per_layer > 512 ||
        layer_lo < 0 || layer_lo >= layer_hi || layer_hi > n_layers)
        throw std::invalid_argument("exl3: invalid expert stream geometry");
    auto pending = std::make_unique<Impl>();
    impl_ = pending.get();
    impl_->cache_statistics = strata::core::exl3_flag("STRATA_EXL3_CACHE_STATS", nullptr, false);
    impl_->smart_hybrid = strata::core::exl3_flag("STRATA_EXL3_SMART_HYBRID", nullptr, true);
    impl_->cold_adapt = strata::core::exl3_flag("STRATA_EXL3_COLD_ADAPT", nullptr, false);
    impl_->cold_scratch = strata::core::exl3_flag("STRATA_EXL3_COLD_SCRATCH", nullptr, impl_->cold_adapt);
    impl_->batch_cold_scratch = strata::core::exl3_flag("STRATA_EXL3_BATCH_COLD_SCRATCH", nullptr, false);
    if (const char* v = std::getenv("STRATA_EXL3_BATCH_COLD_TOKENS")) {
        impl_->batch_cold_tokens = std::max(1, std::atoi(v));
        impl_->batch_cold_tokens_explicit = true;
    }
    if (const char* v = std::getenv("STRATA_EXL3_BATCH_FREQ_DRAFT_W")) impl_->batch_draft_w = std::strtof(v, nullptr);
    if (const char* v = std::getenv("STRATA_EXL3_BATCH_FREQ_DECAY")) impl_->batch_decay = std::strtof(v, nullptr);
    if (!(impl_->batch_decay > 0.f && impl_->batch_decay < 1.f)) {
        impl_->batch_decay = 0.9f;
        std::fprintf(stderr, "exl3 batch cold scratch: STRATA_EXL3_BATCH_FREQ_DECAY must be in (0,1); using 0.9\n");
    }
    if (impl_->cold_adapt) impl_->batch_cold_tokens = std::min(impl_->batch_cold_tokens, 1);
    impl_->scratch_contiguous = (slots_per_layer != 0) &&
        (impl_->batch_cold_scratch || strata::core::exl3_flag("STRATA_EXL3_CONTIGUOUS_SCRATCH", nullptr, true));
    if (impl_->cold_adapt) {
        impl_->frequency_policy = true;
        impl_->frequency_every = 128;
        impl_->frequency_decay = 0.75f;
        if (const char* cif = std::getenv("STRATA_EXL3_COLD_INIT_FREQ")) impl_->cold_init_freq = std::strtof(cif, nullptr);
    }
    if (const char* policy = strata::core::exl3_env("STRATA_EXL3_CACHE_POLICY")) {
        if (std::string(policy) == "lfu") impl_->frequency_policy = true;
        else if (std::string(policy) != "lru") throw std::invalid_argument("exl3: CACHE_POLICY must be lru or lfu");
        else if (!impl_->cold_adapt) impl_->frequency_policy = false;
    }
    if (impl_->frequency_policy) {
        impl_->frequency_prefill = strata::core::exl3_flag("STRATA_EXL3_CACHE_LFU_PREFILL", nullptr, false);
        if (const char* v = std::getenv("STRATA_EXL3_CACHE_DECAY_EVERY")) impl_->frequency_every = std::atoi(v);
        if (const char* v = std::getenv("STRATA_EXL3_CACHE_DECAY")) impl_->frequency_decay = std::strtof(v, nullptr);
        if (!impl_->frequency_every || impl_->frequency_every > 65536 ||
            !(impl_->frequency_decay >= 0 && impl_->frequency_decay <= 1))
            throw std::invalid_argument("exl3: invalid CACHE_DECAY/EVERY");
        std::fprintf(stderr, "exl3: cache policy aging LFU, every=%u decay=%g (LRU tie-break; prefill %s)\n",
                     impl_->frequency_every, impl_->frequency_decay, impl_->frequency_prefill ? "LFU" : "LRU");
    }
    if (cudaGetDevice(&impl_->device) != cudaSuccess ||
        !strata::platform::create_pooled_stream(strata::platform::kExpertComputeStream, &impl_->compute_stream))
        throw std::runtime_error("exl3: cannot create expert execution context");
    impl_->workspace = std::make_unique<Exl3MoeWorkspace>();
    impl_->multi = std::make_unique<MultiBuffers>();
    if (const char* timing = std::getenv("STRATA_EXL3_TIME"); timing && timing[0] && timing[0] != '0')
        for (auto& event : impl_->profile)
            if (cudaEventCreate(&event) != cudaSuccess) throw std::runtime_error("exl3: profiling event creation failed");
    if (const char* wmma = std::getenv("STRATA_EXL3_WMMA"); wmma && wmma[0] && wmma[0] != '0')
        impl_->wmma_group = true;

    impl_->wave_sync = strata::core::exl3_flag("STRATA_EXL3_WAVESYNC", nullptr, true);
    impl_->pipe_stage = strata::core::exl3_flag("STRATA_EXL3_PIPE", nullptr, true);
    if (const char* v = std::getenv("STRATA_EXL3_EXPERT_BATCH"); v && v[0]) {
        impl_->expert_batch = v[0] != '0';
    }
    if (const char* v = std::getenv("STRATA_EXL3_PREFILL_INDEXED_BATCH"))
        impl_->prefill_indexed_batch = (n_embd == 2560 || n_embd == 2048) && v[0] == '1' && !v[1];

    if (const char* v = std::getenv("STRATA_EXL3_RECON_BATCH"); v && v[0]) {
        impl_->recon_batch = v[0] != '0';
        if (const char* m = std::getenv("STRATA_EXL3_RECON_BATCH_MAX"); m && m[0])
            impl_->recon_batch_max = std::max(2, std::min(16, std::atoi(m)));
    }
    impl_->overlap_stage = strata::core::exl3_flag("STRATA_EXL3_OVERLAP", nullptr, true);
    if (const char* v = std::getenv("STRATA_EXL3_SMALL_M"); v && v[0] && v[0] != '0')
        impl_->small_m = true;

    if (const char* v = std::getenv("STRATA_EXL3_PRIMARY_MULTIROW");
        v && ((v[0] == 'a' || v[0] == 'A') || std::atoi(v) > 0)) {
        if (exl3_fused_multirow_supported()) {
            const int req = (v[0] == 'a' || v[0] == 'A') ? (n_embd <= 2048 ? 8 : 4) : std::atoi(v);
            impl_->primary_multirow = std::max(2, std::min(8, req));
            impl_->small_m = true;
            const char* sg = std::getenv("STRATA_EXL3_SINGLETON_GROUPED");
            const char* ng = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
            const char* rn = std::getenv("STRATA_EXL3_RDNA_NATIVE");
            impl_->singleton_grouped = sg && sg[0] == '1' && ng && ng[0] != '0' && rn && rn[0] == '1';
        } else std::fprintf(stderr, "exl3 primary multirow: needs gfx11 RDNA=1/FUSE=3; using established dispatch\n");
    }
    if(const char* v=std::getenv("STRATA_EXL3_SKIP_EMPTY_STAGE");v && v[0] && v[0]!='0') impl_->skip_empty_stage=true;
    if(const char* v=std::getenv("STRATA_EXL3_PINNED_PLAN");v && v[0] && v[0]!='0') impl_->pinned_plan=true;
    if (strata::core::exl3_flag("STRATA_EXL3_PRIMARY_PACK_PLAN", nullptr, true)) {
        impl_->primary_pack = true;
        impl_->pinned_plan = true;
    }
    {
        const char* v = strata::core::exl3_env("STRATA_EXL3_STAGE_INLINE");
        impl_->stage_inline = v != nullptr ? std::max(0, std::min(8, std::atoi(v))) : 2;
    }
    if (const char* v = std::getenv("STRATA_EXL3_STAGE_WAKE_LIMIT"); v && v[0] && v[0] != '0')
        impl_->stage_wake_limit = true;
    if (const char* v = std::getenv("STRATA_EXL3_SMALL_M_TRACE"); v && v[0] && v[0] != '0')
        impl_->small_m_trace = true;
    if (const char* v = std::getenv("STRATA_EXL3_PROF"); v && v[0] && v[0] != '0')
        impl_->prof = true;
#if defined(_WIN32) && defined(STRATA_USE_HIP)
    impl_->pinned_mmap = true;
    if (const char* v = std::getenv("STRATA_EXL3_PINNED_MMAP"); v && v[0])
        impl_->pinned_mmap = v[0] != '0';
#else
    if (const char* v = std::getenv("STRATA_EXL3_PINNED_MMAP"); v && v[0] && v[0] != '0')
        impl_->pinned_mmap = true;
#endif
    impl_->pack_stage = strata::core::exl3_flag("STRATA_EXL3_PACK_STAGE", nullptr, true);
    if (impl_->pack_stage) impl_->packed_sources = std::make_unique<std::array<Impl::PackedExpert, 512>>();
    impl_->resident_direct_dma = strata::core::exl3_flag("STRATA_EXL3_RESIDENT_DIRECT_DMA", nullptr, false);
    if (impl_->overlap_stage && impl_->profile[0] != nullptr)
        for (auto& event : impl_->ov_ev)
            if (cudaEventCreate(&event) != cudaSuccess) throw std::runtime_error("exl3: profiling event creation failed");
    impl_->arena_requested = strata::core::exl3_flag("STRATA_EXL3_PREFILL_BORROW", nullptr, true);
    if (const char* v = std::getenv("STRATA_EXL3_CPU_TIER"); v && v[0] && v[0] != '0')
        impl_->cpu_tier = true;

    impl_->dir = model_dir;
    impl_->expert_prefix = layer_prefix;
    impl_->model = std::make_unique<Exl3Model>(model_dir, std::move(expert_backing));
    const bool variable_bits = strata::core::exl3_flag("STRATA_EXL3_VARIABLE_EXPERT_BITS", nullptr, false);
    if (variable_bits) {
        for (int l = layer_lo; l < layer_hi; ++l) {
            const std::string stem = layer_prefix + std::to_string(l) + ".mlp.experts.";
            for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
                auto largest = impl_->model->linear(stem + "0." + proj);
                for (int e = 1; e < 512; ++e) {
                    const std::string name = stem + std::to_string(e) + "." + proj;
                    if (!impl_->model->has(name)) break;
                    const auto candidate = impl_->model->linear(name);
                    if (candidate.ki != largest.ki || candidate.nj != largest.nj)
                        throw std::runtime_error("exl3: variable-bit expert geometry differs: " + name);
                    if (candidate.words() > largest.words()) largest = candidate;
                }

                largest.trellis = nullptr; largest.suh = nullptr; largest.svh = nullptr;
                impl_->slot_caps.emplace(stem + "0." + proj, largest);
            }
        }
        std::fprintf(stderr, "exl3: variable-bit slot capacities scanned across all routed experts\n");
    }
    impl_->layout = impl_->model->expert_layout();

    impl_->swz2_arena = impl_->layout == Exl3TrellisLayout::Avx2Swz2;
    if (impl_->swz2_arena) impl_->layout = Exl3TrellisLayout::Native;

    impl_->workspace->set_trellis_layout(impl_->layout);
    impl_->n_embd = n_embd;
    impl_->n_layers = n_layers;
    impl_->layer_lo = layer_lo; impl_->layer_hi = layer_hi;
    if(impl_->pinned_plan) {
        impl_->pinned_plan_capacity=8*impl_->max_k;
        const size_t count=impl_->pinned_plan_capacity;
        for(auto& plan:impl_->host_plan) {
            if(cudaHostAlloc(&plan.allocation,count*(3*sizeof(Exl3Mat)+4*sizeof(int)),cudaHostAllocPortable)!=cudaSuccess)
                throw std::runtime_error("exl3: pinned dispatch plan allocation failed");
            plan.gate=(Exl3Mat*)plan.allocation;plan.up=plan.gate+count;plan.down=plan.up+count;
            plan.first=(int*)(plan.down+count);plan.rows=plan.first+count;
            if (impl_->primary_pack && cudaMalloc((void**)&plan.device,
                    count*(3*sizeof(Exl3Mat)+4*sizeof(int))) != cudaSuccess)
                throw std::runtime_error("exl3: device dispatch plan allocation failed");
        }
    }

    if (impl_->small_m) {
        int ff = 0;
        for (int l = layer_lo; l < layer_hi; ++l)
            ff = std::max(ff, impl_->model->linear(impl_->expert_prefix + std::to_string(l) +
                                                   ".mlp.experts.0.gate_proj").out());
        const char* ng_env = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
        const char* rn_env = std::getenv("STRATA_EXL3_RDNA_NATIVE");
        const bool native_grp_on = ng_env && ng_env[0] != '\0' && ng_env[0] != '0' && rn_env && rn_env[0] == '1';
        if (impl_->primary_multirow > 4 && !native_grp_on)
            impl_->primary_multirow = 4;
        if (impl_->primary_multirow && !native_grp_on &&
            (size_t) std::max(n_embd, ff) * (impl_->primary_multirow <= 2 ? 2 : 4) * sizeof(float) > 40*1024) {
            std::fprintf(stderr, "exl3 primary multirow: geometry exceeds fused LDS bound; using indexed dispatch\n");
            impl_->primary_multirow = 0;
            const char* legacy = std::getenv("STRATA_EXL3_SMALL_M");
            impl_->small_m = legacy && legacy[0] && legacy[0] != '0';
        }
        impl_->small_m_envelope = 8 * impl_->max_k;
        impl_->workspace->reserve_small_m((size_t) impl_->small_m_envelope, (size_t) impl_->small_m_envelope,
                                           n_embd, ff, n_embd);
        if (impl_->primary_multirow)
            impl_->workspace->reserve_runtime_scratch(impl_->small_m_envelope, n_embd, ff, n_embd);
        for (int p = 0; p < 2; ++p) {
            impl_->sm_gfirst[p].reserve((size_t) impl_->small_m_envelope);
            impl_->sm_grows[p].reserve((size_t) impl_->small_m_envelope);
            impl_->sm_gg[p].reserve((size_t) impl_->small_m_envelope);
            impl_->sm_gu[p].reserve((size_t) impl_->small_m_envelope);
            impl_->sm_gd[p].reserve((size_t) impl_->small_m_envelope);
        }
    }

    if (!strata::platform::create_pooled_stream(strata::platform::kExpertWorkStream, &impl_->work_stream) ||
        cudaEventCreateWithFlags(&impl_->stage_done, cudaEventDisableTiming) != cudaSuccess) {
        std::fprintf(stderr, "strata generate: EXL3 expert stream: no staging stream\n");
        std::abort();
    }
    for (cudaEvent_t& e : impl_->stage_sub_ev) {
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: EXL3 expert stream: no sub-wave event\n");
            std::abort();
        }
    }
    if (impl_->pipe_stage) for (cudaEvent_t& e : impl_->wave_done)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: EXL3 expert stream: no wave event\n");
            std::abort();
        }
    (void) stream;

    if (const char* v = std::getenv("STRATA_EXL3_STAGE_INLINE_MEMCPY"); v && v[0])
        impl_->stage_inline_memcpy = std::max(0, std::min(64, std::atoi(v)));
    const char* nw = std::getenv("STRATA_EXL3_WORKERS");
    impl_->n_workers = nw != nullptr ? std::atoi(nw) : 4;
    if (impl_->n_workers < 0 || impl_->n_workers > 32)
        throw std::invalid_argument("exl3: STRATA_EXL3_WORKERS must be in [0,32]");

    impl_->ram_slot_bytes.assign((size_t) n_layers, 0);
    impl_->ram_off.assign((size_t) n_layers, {});
    for (int l = layer_lo; l < layer_hi; ++l) {
        const std::string b = impl_->expert_prefix + std::to_string(l) + ".mlp.experts.0.";
        size_t off = 0;
        int piece = 0;
        for (const char* p : {"gate_proj", "up_proj", "down_proj"}) {
            Exl3Linear L = impl_->capacity(b + p);
            (void) impl_->gpu_layout(L);
            const size_t trb = (size_t) L.ki * L.nj * (2 * L.words());
            impl_->stage_bytes = std::max(impl_->stage_bytes, std::max(trb, (size_t) (L.in() + L.out()) * 2));
            for (const size_t n : {trb, (size_t) L.in() * 2, (size_t) L.out() * 2}) {
                impl_->ram_off[(size_t) l][(size_t) piece++] = off;
                off += n;
            }
        }
        impl_->ram_slot_bytes[(size_t) l] = off;
        if (impl_->pack_stage) impl_->stage_bytes = std::max(impl_->stage_bytes, off);
    }
    if (ram_cache_bytes > 0) {

        if (impl_->layout != Exl3TrellisLayout::Native)
            throw std::invalid_argument("exl3: ram_cache_bytes > 0 is not supported beside a packed "
                                        "(band-8) expert backing - the backing is the single host copy; pass 0");
        size_t per_layer = 0;
        for (size_t n : impl_->ram_slot_bytes) per_layer += n;
        if (per_layer > 0) impl_->ram_slots = (int) std::min<size_t>(ram_cache_bytes / per_layer, 1u << 20);
        if (impl_->ram_slots > 0) {
            impl_->ram_base.assign((size_t) n_layers, 0);
            size_t at = 0;
            for (int l = layer_lo; l < layer_hi; ++l) {
                impl_->ram_base[(size_t) l] = at;
                at += (size_t) impl_->ram_slots * impl_->ram_slot_bytes[(size_t) l];
            }
            try { impl_->ram.assign(at, 0); } catch (const std::exception&) { impl_->ram_slots = 0; }
            if (impl_->ram_slots > 0) {
                impl_->ram_layers.resize((size_t) n_layers);
                for (Impl::RamLayer& rl : impl_->ram_layers) {
                    rl.tick.assign((size_t) impl_->ram_slots, 0);
                    rl.key.assign((size_t) impl_->ram_slots, -1);
                }
            }
        }
    }
    impl_->stage.resize((size_t) (impl_->n_workers > 0 ? impl_->n_workers : 1));
    for (Impl::Stage& stg : impl_->stage) {
        for (int b = 0; b < 2; ++b) {
            if (cudaMallocHost((void**) &stg.buf[b], impl_->stage_bytes) != cudaSuccess) stg.buf[b] = nullptr;
            else if (cudaEventCreateWithFlags(&stg.done[b], cudaEventDisableTiming) != cudaSuccess) stg.done[b] = nullptr;
        }
        if (!stg.buf[0] || !stg.buf[1] || !stg.done[0] || !stg.done[1]) {

            for (int b = 0; b < 2; ++b) {
                if (stg.buf[b]) (void) cudaFreeHost(stg.buf[b]);
                if (stg.done[b]) (void) cudaEventDestroy(stg.done[b]);
                stg.buf[b] = nullptr; stg.done[b] = nullptr;
            }
        }
    }
    if (impl_->n_workers > 0) {
        impl_->workers.reserve((size_t) impl_->n_workers);
        if (impl_->stage_wake_limit)
            for (int i = 0; i < impl_->n_workers; ++i)
                impl_->worker_cv.push_back(std::make_unique<std::condition_variable>());
        for (int i = 0; i < impl_->n_workers; ++i) impl_->workers.emplace_back([im = impl_, i] { im->worker_loop(i); });
    }
    const int mk = impl_->max_k;
    auto alloc = [](uint16_t** p, size_t bytes) { if (cudaMalloc((void**) p, bytes ? bytes : 1) != cudaSuccess) std::abort(); };
    alloc(&impl_->d_x, (size_t) n_embd * 2);
    if (cudaMalloc((void**) &impl_->d_input, (size_t) n_embd * sizeof(float)) != cudaSuccess)
        throw std::runtime_error("exl3: input allocation failed");
    alloc(&impl_->d_rows, (size_t) mk * n_embd * 2);
    if (cudaMalloc((void**) &impl_->d_out, (size_t) mk * n_embd * 4) != cudaSuccess) std::abort();
    if (cudaMalloc((void**) &impl_->d_hit, (size_t) mk * n_embd * 2) != cudaSuccess ||
        cudaMalloc((void**) &impl_->d_miss, (size_t) mk * n_embd * 2) != cudaSuccess ||
        cudaMalloc((void**) &impl_->d_hit_rows, (size_t) mk * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void**) &impl_->d_miss_rows, (size_t) mk * sizeof(int)) != cudaSuccess) std::abort();

    const std::string b0 = impl_->expert_prefix + std::to_string(layer_lo) + ".mlp.experts.0.";
    auto setup_scratch = [&](std::vector<Impl::Slot>& slots, std::vector<Exl3Mat>& mats, const char* proj) {
        Exl3Linear L = impl_->capacity(b0 + proj);
        size_t trb = 0, suhb = 0, svhb = 0;
        for (int l = layer_lo; l < layer_hi; ++l) {
            const auto S = impl_->capacity(impl_->expert_prefix + std::to_string(l) +
                                                ".mlp.experts.0." + proj);
            trb = std::max(trb, (size_t) S.ki * S.nj * (2 * S.words()));
            suhb = std::max(suhb, (size_t) S.in() * 2);
            svhb = std::max(svhb, (size_t) S.out() * 2);
        }
        slots.resize((size_t) mk); mats.resize((size_t) mk);
        for (int i = 0; i < mk; ++i) {
            alloc(&slots[(size_t) i].tr, trb);
            alloc(&slots[(size_t) i].suh, suhb);
            alloc(&slots[(size_t) i].svh, svhb);
            slots[(size_t) i].trb = trb; slots[(size_t) i].suhb = suhb; slots[(size_t) i].svhb = svhb;
            mats[(size_t) i].trellis = slots[(size_t) i].tr;
            mats[(size_t) i].suh = slots[(size_t) i].suh;
            mats[(size_t) i].svh = slots[(size_t) i].svh;
            mats[(size_t) i].ki = L.ki; mats[(size_t) i].nj = L.nj; mats[(size_t) i].bits = L.bits;
            mats[(size_t) i].frac = L.frac; mats[(size_t) i].cb = L.cb;
            mats[(size_t) i].layout = impl_->gpu_layout(L);
        }
    };
    if (impl_->scratch_contiguous) {

        if (!impl_->alloc_scratch_contiguous(mk, nullptr)) std::abort();
    } else {
    setup_scratch(impl_->scratch.g, impl_->scratch.gm, "gate_proj");
    setup_scratch(impl_->scratch.u, impl_->scratch.um, "up_proj");
    setup_scratch(impl_->scratch.d, impl_->scratch.dm, "down_proj");
    }

    auto make_used = [](Impl::Blocks& blocks, size_t n) {
        blocks.used.assign(n, nullptr);
        for (cudaEvent_t& e : blocks.used)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                std::fprintf(stderr, "strata generate: EXL3 expert stream: no slot event\n");
                std::abort();
            }
    };
    if (impl_->pipe_stage) make_used(impl_->scratch, (size_t) mk);
    if (impl_->cold_scratch && mk < 32) (void) impl_->grow_scratch(32, nullptr);

    int max_ff = 0;
    impl_->layer_ff_cache.assign((size_t) n_layers, 0);
    for (int l = layer_lo; l < layer_hi; ++l) {
        const int lff = impl_->model->linear(impl_->expert_prefix + std::to_string(l) +
                                             ".mlp.experts.0.gate_proj").out();
        impl_->layer_ff_cache[(size_t) l] = lff;
        max_ff = std::max(max_ff, lff);
    }
    impl_->workspace->reserve(8 * mk, n_embd, max_ff, n_embd, true);
    const auto enabled = [](const char* name) {
        const char* v = std::getenv(name);
        return v && v[0] && v[0] != '0';
    };
    if (strata::core::exl3_flag("STRATA_EXL3_PEER_SPARSE", nullptr, true) ||
        enabled("STRATA_EXL3_RESERVE_FUSED") || impl_->primary_pack)
        impl_->workspace->reserve_runtime_scratch(8 * mk, n_embd, max_ff, n_embd);
    impl_->multi->reserve(8, 8 * mk, n_embd);
    if (prefill_tokens > 0) {

        impl_->multi->reserve(std::max(8, prefill_tokens), 4096, n_embd, false);
        impl_->workspace->reserve(4096, n_embd, max_ff, n_embd);
        if (impl_->expert_batch)
            impl_->workspace->reserve_expert_batch(24, 4096, n_embd, max_ff, n_embd);

        if (impl_->recon_batch) {
            impl_->workspace->reserve_recon_batch(impl_->recon_batch_max, 4096, n_embd, max_ff, n_embd);
            if (cudaMalloc((void**) &impl_->recon_scratch_rows, (size_t) 2 * 4096 * sizeof(int)) != cudaSuccess ||
                cudaMalloc((void**) &impl_->recon_scratch_dest, (size_t) 2 * 4096 * sizeof(int)) != cudaSuccess)
                throw std::runtime_error("exl3: recon batch plan scratch allocation failed");
            impl_->recon_rows_host.reserve(4096);
            impl_->recon_dest_host.reserve(4096);
        }
    }
    (void) stream;

    int slots = slots_per_layer;
    size_t sizing_reserve = reserve_device_bytes;
    int owned_fit = 0;
    auto trim_slot_events = [&](int fit) {
        if (!impl_->pipe_stage) return;
        for (int l = layer_lo; l < layer_hi; ++l) {
            auto& used = impl_->layers[(size_t) l].used;
            for (size_t s = (size_t) fit; s < used.size(); ++s) (void) cudaEventDestroy(used[s]);
            if (used.size() > (size_t) fit) used.resize((size_t) fit);
        }
    };
    {
        size_t per_slot = 0;
        size_t max_layer_experts = 512;
        if (layer_lo < layer_hi) {
            const std::string stem0 = impl_->expert_prefix + std::to_string(layer_lo) + ".mlp.experts.";
            size_t cnt = 0;
            for (int e = 0; e < 512; ++e) {
                if (!impl_->model->has(stem0 + std::to_string(e) + ".gate_proj")) break;
                ++cnt;
            }
            if (cnt > 0) max_layer_experts = cnt;
        }
        impl_->max_layer_experts = (int) max_layer_experts;
        if (impl_->batch_cold_scratch && slots >= (int) max_layer_experts) {
            impl_->batch_cold_scratch = false;
            static const bool reported = (std::fprintf(stderr, "exl3 batch cold scratch: the cache holds a whole layer; off\n"), true);
            (void) reported;
        }
        for (int l = layer_lo; l < layer_hi; ++l) {
            const std::string b = impl_->expert_prefix + std::to_string(l) + ".mlp.experts.0.";
            for (const char* p : {"gate_proj", "up_proj", "down_proj"}) {
                Exl3Linear L = impl_->capacity(b + p);
                per_slot += (size_t) L.ki * L.nj * (2 * L.words()) + (size_t) (L.in() + L.out()) * 2;
            }
        }

        if (impl_->batch_cold_scratch && slots_per_layer != 0) {
            const int have_slots = (int) impl_->scratch.g.size();
            size_t one = 0, free_b = 0, total_b = 0;
            for (const std::vector<Impl::Slot>* v : {&impl_->scratch.g, &impl_->scratch.u, &impl_->scratch.d})
                if (!v->empty()) one += (*v)[0].trb + (*v)[0].suhb + (*v)[0].svhb;
            const int want = std::max(32, 8 * mk);
            (void) cudaMemGetInfo(&free_b, &total_b);
            int fit = have_slots;
            if (one) {
                const size_t budget = std::min(per_slot, free_b > reserve_device_bytes + (256u << 20)
                                               ? free_b - reserve_device_bytes - (256u << 20) : 0);
                fit = (int) std::min<size_t>((size_t) want, (size_t) have_slots + budget / one);
            }
            static bool batch_reported = false;
            const int grown = fit >= want && impl_->grow_scratch(want, nullptr) ? want : have_slots;
            if (grown < 32) {

                impl_->batch_cold_scratch = false;
            }
            if (!batch_reported) {
                batch_reported = true;
                if (impl_->batch_cold_scratch)
                    std::fprintf(stderr, "exl3 batch cold scratch: pool of %d expert slots (%.0f MiB%s); windows of more than %d rows protect the hot experts\n",
                                 grown, double(grown) * double(one) / 1048576.0,
                                 grown >= want ? "" : "; enable_verify_graph tops it up to the routed k",
                                 impl_->batch_cold_tokens);
                else
                    std::fprintf(stderr, "exl3 batch cold scratch: only %d pool slots and no room for 32; off\n", grown);
            }
        }
        const auto fit_with = [&](size_t free, size_t keep) {
            return (per_slot && free > keep) ? (int) std::min<size_t>((free - keep) / per_slot, max_layer_experts) : 0;
        };
        const size_t loan_ranks = per_slot ? auto_loan_bytes / per_slot +
            (auto_loan_bytes % per_slot != 0) : 0;
        if (slots < 0 || variable_bits) {
            size_t free_b = 0, total_b = 0;
            (void) cudaMemGetInfo(&free_b, &total_b);
            const size_t reserve = variable_bits ? std::max(reserve_device_bytes, size_t(1) << 30) : reserve_device_bytes;
            sizing_reserve = reserve;
            owned_fit = fit_with(free_b, reserve);
            if (slots < 0 && !variable_bits && impl_->arena_requested && loan_ranks > 0 &&
                    owned_fit < (int) max_layer_experts && auto_loan_bytes <= reserve &&
                    (size_t) fit_with(free_b, reserve - auto_loan_bytes) > loan_ranks) {
                sizing_reserve = reserve - auto_loan_bytes;
                impl_->auto_loan_sizing = true;
            }
            const int fit = fit_with(free_b, sizing_reserve);
            slots = slots < 0 ? fit : std::min(slots, fit);
            std::fprintf(stderr, "strata generate: EXL3 expert cache auto: %.2f GiB free -> %d slots/layer\n",
                         (double) free_b / 1073741824.0, slots);
        }
        impl_->cache = slots > 0 ? slots : 0;
        std::vector<int> per_layer_cap((size_t) n_layers, impl_->cache);
        impl_->min_layer_cap = impl_->cache;
        const char* ff_env = std::getenv("STRATA_EXL3_FRONT_FULL_MID");
        const int front_mid = (ff_env && std::atoi(ff_env) > layer_lo && std::atoi(ff_env) < layer_hi && !impl_->arena_requested)
            ? std::atoi(ff_env) : 0;
        if (front_mid > 0 && impl_->cache > 0 && impl_->cache < (int) max_layer_experts && slots_per_layer < 0) {
            size_t front_per_slot = 0, back_per_slot = 0;
            for (int l = layer_lo; l < layer_hi; ++l) {
                const std::string b = impl_->expert_prefix + std::to_string(l) + ".mlp.experts.0.";
                size_t lb = 0;
                for (const char* p : {"gate_proj", "up_proj", "down_proj"}) {
                    Exl3Linear L = impl_->capacity(b + p);
                    lb += (size_t) L.ki * L.nj * (2 * L.words()) + (size_t) (L.in() + L.out()) * 2;
                }
                if (l < front_mid) front_per_slot += lb;
                else back_per_slot += lb;
            }
            size_t free_b = 0, total_b = 0;
            (void) cudaMemGetInfo(&free_b, &total_b);
            const size_t full_front_b = front_per_slot * max_layer_experts;
            if (free_b > sizing_reserve + full_front_b && back_per_slot > 0) {
                const int back_fit = (int) std::min<size_t>((free_b - sizing_reserve - full_front_b) / back_per_slot, max_layer_experts);
                if (back_fit >= (int) (max_layer_experts / 2)) {
                    for (int l = layer_lo; l < front_mid; ++l) per_layer_cap[(size_t) l] = (int) max_layer_experts;
                    for (int l = front_mid; l < layer_hi; ++l) per_layer_cap[(size_t) l] = back_fit;
                    impl_->cache = (int) max_layer_experts;
                    impl_->min_layer_cap = back_fit;
                    std::fprintf(stderr, "strata generate: EXL3 asymmetric stage-0-complete cache: %d slots/layer on [0,%d) + %d slots/layer on [%d,%d)\n",
                                 (int) max_layer_experts, front_mid, back_fit, front_mid, layer_hi);
                }
            }
        }
        impl_->layers.resize((size_t) n_layers);
        for (int l = layer_lo; l < layer_hi; ++l) impl_->layers[(size_t) l].cap = per_layer_cap[(size_t) l];
        if (impl_->pipe_stage && impl_->cache > 0) {

            size_t free_before = 0, free_after = 0, total_b = 0;
            (void) cudaMemGetInfo(&free_before, &total_b);
            for (int l = layer_lo; l < layer_hi; ++l) make_used(impl_->layers[(size_t) l], (size_t) impl_->layers[(size_t) l].cap);
            (void) cudaMemGetInfo(&free_after, &total_b);
            if (slots_per_layer < 0 && per_slot > 0 && free_before > free_after && impl_->min_layer_cap == impl_->cache &&
                (free_after > reserve_device_bytes || impl_->auto_loan_sizing)) {
                owned_fit = std::min(owned_fit, fit_with(free_after, reserve_device_bytes));
                int fit = std::min(fit_with(free_after, sizing_reserve), impl_->cache);
                if (impl_->auto_loan_sizing && (size_t) fit <= loan_ranks) {
                    impl_->auto_loan_sizing = false;
                    fit = owned_fit;
                }
                if (fit < impl_->cache) {
                    trim_slot_events(fit);
                    std::fprintf(stderr, "strata generate: EXL3 expert slot events cost %.1f MiB -> %d slots/layer\n",
                                 (double) (free_before - free_after) / 1048576.0, fit);
                    impl_->cache = fit;
                    impl_->min_layer_cap = fit;
                    for (int l = layer_lo; l < layer_hi; ++l) impl_->layers[(size_t) l].cap = fit;
                }
            }
        }
    }
    if (impl_->auto_loan_sizing)
        std::fprintf(stderr, "strata generate: EXL3 main auto sizing: %zu MiB of prefill scratch "
                     "covered by the arena loan, %d slots/layer instead of %d\n",
                     auto_loan_bytes >> 20, impl_->cache, owned_fit);
    if (impl_->cache > 0) {
        std::unique_ptr<Exl3ArenaLayout> arena_layout;
        if (impl_->arena_requested) {
            std::vector<Exl3ArenaLayout::Planes> sizes;
            for (int l = layer_lo; l < layer_hi; ++l) {
                Exl3ArenaLayout::Planes planes{};
                int p = 0;
                for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
                    const auto m = impl_->capacity(impl_->expert_prefix + std::to_string(l) +
                                                       ".mlp.experts.0." + proj);
                    if (m.ki <= 0 || m.nj <= 0 || m.ki > INT32_MAX / 16 || m.nj > INT32_MAX / 16 ||
                        m.bits < 1 || m.bits > 8 || (m.bits == 8 && m.frac != 0) || m.ki % 8 || m.nj % 8)
                        throw std::invalid_argument("exl3: invalid arena matrix geometry");
                    const size_t tiles = (size_t) m.ki * (size_t) m.nj;
                    if (tiles > SIZE_MAX / (size_t) (2 * m.words()))
                        throw std::overflow_error("exl3: arena plane size overflow");
                    planes[(size_t) p++] = tiles * (size_t) (2 * m.words());
                    planes[(size_t) p++] = (size_t) m.in() * 2;
                    planes[(size_t) p++] = (size_t) m.out() * 2;
                }
                const auto gate = impl_->model->linear(impl_->expert_prefix + std::to_string(l) +
                                                       ".mlp.experts.0.gate_proj");
                const auto up = impl_->model->linear(impl_->expert_prefix + std::to_string(l) +
                                                     ".mlp.experts.0.up_proj");
                const auto down = impl_->model->linear(impl_->expert_prefix + std::to_string(l) +
                                                       ".mlp.experts.0.down_proj");
                if (gate.in() != n_embd || up.in() != n_embd || gate.out() != up.out() ||
                    down.in() != gate.out() || down.out() != n_embd)
                    throw std::invalid_argument("exl3: incompatible arena FFN geometry");
                sizes.push_back(planes);
            }
            arena_layout = std::make_unique<Exl3ArenaLayout>(sizes, impl_->cache);

            size_t raw_rank = 0;
            for (const auto& layer : sizes)
                for (size_t bytes : layer) {
                    if (bytes % 256) throw std::logic_error("exl3: arena pricing alignment invariant");
                    raw_rank = Exl3ArenaLayout::add(raw_rank, bytes);
                }
            if (raw_rank != arena_layout->rank_bytes)
                throw std::logic_error("exl3: arena rank differs from auto-cache price");
            cudaError_t status = cudaMalloc((void**) &impl_->arena, arena_layout->bytes);
            if (status != cudaSuccess && impl_->auto_loan_sizing) {
                if (status != cudaErrorMemoryAllocation)
                    throw std::runtime_error(std::string("exl3: loan-sized arena allocation failed: ") +
                                             cudaGetErrorString(status));
                (void) cudaGetLastError();
                impl_->arena = nullptr;
                impl_->auto_loan_sizing = false;
                impl_->cache = owned_fit;
                trim_slot_events(owned_fit);
                std::fprintf(stderr, "strata generate: EXL3 main loan-sized arena did not fit; "
                             "retrying with %d slots/layer and owned-workspace headroom\n", owned_fit);
                if (owned_fit > 0) {
                    arena_layout = std::make_unique<Exl3ArenaLayout>(sizes, owned_fit);
                    status = cudaMalloc((void**) &impl_->arena, arena_layout->bytes);
                }
            }
            if (status != cudaSuccess) {
                impl_->arena = nullptr;
                (void) cudaGetLastError();
                std::fprintf(stderr, "exl3: contiguous arena allocation failed (%s); using original plane backing, no borrowing\n",
                             cudaGetErrorString(status));
                arena_layout.reset();
            } else {
                impl_->arena_bytes = arena_layout->bytes;
                impl_->arena_rank_bytes = arena_layout->rank_bytes;
                std::fprintf(stderr, "exl3: experimental arena-only backing: %zu bytes, rank %zu, %d slots/layer; lending NOT enabled\n",
                             impl_->arena_bytes, impl_->arena_rank_bytes, impl_->cache);
            }
        }
        impl_->layers.resize((size_t) n_layers);
        for (int l = layer_lo; l < layer_hi; ++l) {
            Impl::Layer& L = impl_->layers[(size_t) l];
            const int l_cap = L.cap > 0 ? L.cap : impl_->cache;
            L.cap = l_cap;
            L.tick.assign((size_t) l_cap, 0);
            L.expert_of.assign((size_t) l_cap, -1);
            L.slot_of.assign((size_t) std::max(512, impl_->max_layer_experts), -1);
            L.resident_count = 0;
            const std::string b = impl_->expert_prefix + std::to_string(l) + ".mlp.experts.0.";
            std::vector<Impl::Slot>* vs[3] = { &L.g, &L.u, &L.d };
            std::vector<Exl3Mat>* ms[3] = { &L.gm, &L.um, &L.dm };
            const char* projs[3] = { "gate_proj", "up_proj", "down_proj" };
            for (int i = 0; i < 3; ++i) {
                Exl3Linear S = impl_->capacity(b + projs[i]);
                const size_t trb = (size_t) S.ki * S.nj * (2 * S.words());
                const size_t suhb = (size_t) S.in() * 2, svhb = (size_t) S.out() * 2;
                uint16_t *tr = nullptr, *suh = nullptr, *svh = nullptr;
                if (!arena_layout) {
                    alloc(&tr, trb * (size_t) l_cap);
                    alloc(&suh, suhb * (size_t) l_cap);
                    alloc(&svh, svhb * (size_t) l_cap);
                    L.allocs.push_back(tr); L.allocs.push_back(suh); L.allocs.push_back(svh);
                }
                vs[i]->resize((size_t) l_cap);
                ms[i]->resize((size_t) l_cap);
                for (int s = 0; s < l_cap; ++s) {
                    Impl::Slot& sl = (*vs[i])[(size_t) s];
                    if (arena_layout) {
                        const auto& off = arena_layout->offsets[(size_t) (l - layer_lo)];
                        uint8_t* rank = impl_->arena + (size_t) s * arena_layout->rank_bytes;
                        sl.tr = (uint16_t*) (rank + off[(size_t) i * 3]);
                        sl.suh = (uint16_t*) (rank + off[(size_t) i * 3 + 1]);
                        sl.svh = (uint16_t*) (rank + off[(size_t) i * 3 + 2]);
                    } else {
                        sl.tr = tr + (size_t) s * (trb / 2);
                        sl.suh = suh + (size_t) s * (suhb / 2);
                        sl.svh = svh + (size_t) s * (svhb / 2);
                    }
                    sl.trb = trb; sl.suhb = suhb; sl.svhb = svhb;
                    Exl3Mat& M = (*ms[i])[(size_t) s];
                    M.trellis = sl.tr; M.suh = sl.suh; M.svh = sl.svh;
                    M.ki = S.ki; M.nj = S.nj; M.bits = S.bits; M.frac = S.frac; M.cb = S.cb;
                    M.layout = impl_->gpu_layout(S);
                }
            }
        }
    }
    impl_->active = impl_->cache;
    (void) pending.release();
}

Exl3ExpertStream::~Exl3ExpertStream() {
    if (impl_ && (impl_->cold_adapt || impl_->batch_cold_scratch) &&
        (impl_->hot_promotions > 0 || impl_->cold_scratch_bypasses > 0))
        std::fprintf(stderr, "exl3 cold-adapt: %lld hot promotions admitted to VRAM, %lld cold misses bypassed via scratch\n",
                     impl_->hot_promotions, impl_->cold_scratch_bypasses);
    delete impl_;
}

int Exl3ExpertStream::slots_per_layer() const { return impl_->cache; }
int Exl3ExpertStream::ram_slots_per_layer() const { return impl_->ram_slots; }
size_t Exl3ExpertStream::ram_bytes() const { return impl_->ram.size(); }

bool Exl3ExpertStream::loan_available() const { return impl_->arena != nullptr && impl_->cache > 0; }
bool Exl3ExpertStream::auto_sized_for_loan() const { return impl_->auto_loan_sizing; }
size_t Exl3ExpertStream::loan_rank_bytes() const { return loan_available() ? impl_->arena_rank_bytes : 0; }
int Exl3ExpertStream::loan_max_ranks() const { return loan_available() ? impl_->cache - 1 : 0; }
bool Exl3ExpertStream::loan_active() const { return impl_->loan.ranks > 0; }
int Exl3ExpertStream::loan_active_ranks() const { return impl_->active; }
uint64_t Exl3ExpertStream::loan_epoch() const { return impl_->loan.epoch; }

bool Exl3ExpertStream::loan_dense_invariant() const {
    if (impl_->cache <= 0) return true;
    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
        const Impl::Layer& L = impl_->layers[(size_t) l];
        if (L.filled < 0 || L.filled > impl_->layer_active(l) || L.resident_count != L.filled) return false;
        int counted = 0;
        for (size_t e = 0; e < L.slot_of.size(); ++e) {
            const int s = L.slot_of[e];
            if (s < 0) continue;
            if (s >= L.filled || (size_t) s >= L.expert_of.size() || L.expert_of[(size_t) s] != (int) e) return false;
            ++counted;
        }
        if (counted != L.filled) return false;
        for (int s = 0; s < L.filled; ++s) {
            if ((size_t) s >= L.expert_of.size()) return false;
            const int e = L.expert_of[(size_t) s];
            if (e < 0 || (size_t) e >= L.slot_of.size() || L.slot_of[(size_t) e] != s) return false;
        }
    }
    return true;
}

void Exl3ExpertStream::loan_debug_saved(int layer, std::vector<int>& experts) const {
    experts.clear();
    if (impl_->loan.ranks == 0 || layer < impl_->layer_lo || layer >= impl_->layer_hi) return;
    for (const Impl::TailRecord& r : impl_->loan.saved)
        if (r.layer == layer && std::find(experts.begin(), experts.end(), r.expert) == experts.end())
            experts.push_back(r.expert);
    std::sort(experts.begin(), experts.end());
}

void Exl3ExpertStream::loan_debug_restored(int layer, std::vector<int>& experts) const {
    experts.clear();
    if (impl_->loan.restored.empty() || layer < impl_->layer_lo || layer >= impl_->layer_hi) return;
    experts = impl_->loan.restored[(size_t) (layer - impl_->layer_lo)];
    std::sort(experts.begin(), experts.end());
}

void Exl3ExpertStream::overlap_debug(long long* splits, long long* fallbacks) const {
    if (splits) *splits = impl_->ov_splits;
    if (fallbacks) *fallbacks = impl_->ov_fallbacks;
}

void Exl3ExpertStream::small_m_debug(long long* calls, long long* routes, long long* stays,
                                     size_t* workspace_bytes, bool* enabled) const {

    if (calls) *calls = impl_->small_m_calls;
    if (routes) *routes = impl_->small_m_routes;
    if (stays) std::copy(std::begin(impl_->small_m_stays), std::end(impl_->small_m_stays), stays);
    if (workspace_bytes) *workspace_bytes = impl_->workspace->allocated_bytes();
    if (enabled) *enabled = impl_->small_m;
}

void Exl3ExpertStream::resident_direct_dma_debug(long long* jobs, long long* bytes,
                                                 long long* fallbacks, bool* enabled,
                                                 long long* swz2_pieces) const {

    if (jobs) *jobs = impl_->direct_dma_jobs;
    if (bytes) *bytes = impl_->direct_dma_bytes;
    if (fallbacks) *fallbacks = impl_->direct_dma_fallback;
    if (enabled) *enabled = impl_->resident_direct_dma;
    if (swz2_pieces) *swz2_pieces = impl_->swz2_pieces.load(std::memory_order_relaxed);
}

void Exl3ExpertStream::set_owned_elsewhere(const uint8_t* table, int64_t n_layers, int64_t n_expert) {

    const bool on = table != nullptr && n_layers > 0 && n_expert > 0;
    if (on && impl_->loan.ranks > 0)
        throw std::runtime_error("exl3: ownership exclusion cannot be enabled during an active loan");
    if (on) {
        const int want = std::max(impl_->max_k, impl_->active);
        int prev = -1;
        (void) cudaGetDevice(&prev);
        const bool switched = cudaSetDevice(impl_->device) == cudaSuccess;
        const bool grown = switched && impl_->grow_scratch(want, nullptr);
        (void) cudaSetDevice(prev);
        if (!grown) throw std::runtime_error("exl3: ownership exclusion scratch growth failed");
    }

    impl_->own_table = on ? table : nullptr;
    impl_->own_layers = n_layers;
    impl_->own_expert = n_expert;
    impl_->own_excl.store(0, std::memory_order_relaxed);
    impl_->clear_meta_cache();
    if (on) {

        const std::lock_guard<std::mutex> lk(impl_->api_mu);
        for (int64_t l = 0; l < (int64_t) impl_->layers.size(); ++l) {
            auto& lay = impl_->layers[(size_t) l];
            bool touched = false;
            const int lim = std::min(lay.filled, (int) lay.expert_of.size());
            for (int s = 0; s < lim; ++s) {
                const int e = lay.expert_of[(size_t) s];
                if (e >= 0 && impl_->owned_elsewhere(l, e)) { touched = true; break; }
            }
            if (touched) {
                lay.clear_map();
                lay.filled = 0;
                ++impl_->own_excl;
            }
        }
    }
}

bool Exl3ExpertStream::holds(int64_t layer, int32_t expert) const {
    return layer >= 0 && layer < (int64_t) impl_->layers.size() &&
           impl_->layers[(size_t) layer].has_expert(expert);
}

bool Exl3ExpertStream::excluded_elsewhere(int64_t layer, int32_t expert) const {

    return impl_ != nullptr && impl_->admission_excluded(layer, expert);
}

bool Exl3ExpertStream::warmup_fill(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                   int64_t* n_filled, int64_t* n_bytes, std::string& err) {
    if (n_filled) *n_filled = 0;
    if (n_bytes) *n_bytes = 0;
    if (impl_->cache <= 0) { err = "exl3: the warmup fill needs a slot cache"; return false; }
    if (impl_->loan.ranks > 0) { err = "exl3: the warmup fill runs only with no loan active"; return false; }
    if (ranked.empty()) return true;
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    impl_->clear_meta_cache();
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(impl_->device) != cudaSuccess) {
        err = "exl3: the warmup fill cannot select the stream device";
        return false;
    }
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { (void) cudaSetDevice(previous); }
    } restore{previous};

    std::vector<std::vector<int>> bucket(impl_->layers.size());
    for (const auto& pr : ranked) {
        const int32_t l = pr.first, e = pr.second;
        if (l < 0 || l >= (int32_t) impl_->layers.size() || e < 0 ||
            l < impl_->layer_lo || l >= impl_->layer_hi) continue;
        bucket[(size_t) l].push_back(e);
    }
    int64_t filled = 0, bytes = 0;
    std::pair<int32_t, int32_t> first{-1, -1};
    int first_slot = -1;
    try {
        for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
            Impl::Layer& lay = impl_->layers[(size_t) l];
            impl_->cur_layer = l;
            const int active = impl_->layer_active(l);
            for (const int e : bucket[(size_t) l]) {
                if (lay.filled >= active) break;
                if (lay.has_expert(e)) continue;
                if (impl_->admission_excluded(l, e)) continue;
                const int s = lay.filled++;
                impl_->prepare_expert(lay, s, e, false);
                if (filled == 0 && std::getenv("STRATA_EXL3_FILL_DEBUG") != nullptr) {
                    std::fprintf(stderr, "fill debug: first expert %d jobs=%zu last_fd=%d packed_count=%zu "
                                 "stage_bytes=%zu\n", e, impl_->jobs.size(),
                                 impl_->jobs.empty() ? -99 : impl_->jobs.back().fd, impl_->packed_count,
                                 impl_->stage_bytes);
                    if (!impl_->jobs.empty() && impl_->jobs.back().fd == -2) {
                        const auto& pk = *(const Impl::PackedExpert*) impl_->jobs.back().src;
                        for (size_t p = 0; p < 9; ++p)
                            std::fprintf(stderr, "fill debug: piece %zu bytes=%zu src[0..3]=%02x %02x %02x %02x\n",
                                         p, pk.bytes[p], ((const uint8_t*) pk.pieces[p])[0],
                                         ((const uint8_t*) pk.pieces[p])[1], ((const uint8_t*) pk.pieces[p])[2],
                                         ((const uint8_t*) pk.pieces[p])[3]);
                    }
                }
                lay.assign_slot(e, s);
                lay.tick[(size_t) s] = ++lay.clock;
                if ((impl_->cold_adapt || impl_->batch_cold_scratch) && impl_->cold_init_freq > 0.f &&
                    e >= 0 && e < (int) lay.frequency.count.size()) {
                    const float r_frac = active > 1 ? float(active - 1 - s) / float(active - 1) : 0.f;
                    lay.frequency.count[(size_t) e] = impl_->cold_init_freq * (1.0f + r_frac);
                }
                if (first.first < 0) { first = {l, e}; first_slot = s; }

                for (const Exl3Mat* m : {&lay.gm[(size_t) s], &lay.um[(size_t) s], &lay.dm[(size_t) s]})
                    bytes += (int64_t) m->ki * m->nj * (2 * m->words()) + ((int64_t) m->ki + m->nj) * 32;
                ++filled;
            }
            if (!impl_->jobs.empty()) impl_->stage_parallel();
            impl_->jobs.clear();

            if (l == impl_->layer_lo && std::getenv("STRATA_EXL3_FILL_DEBUG") != nullptr) {
                if (impl_->work_stream) (void) cudaStreamSynchronize(impl_->work_stream);
                uint8_t probe[4] = {0, 0, 0, 0};
                (void) cudaMemcpy(probe, impl_->layers[(size_t) l].g[0].tr, 4, cudaMemcpyDeviceToHost);
                std::fprintf(stderr, "fill debug: after L%lld drain, slot0.tr[0..3]=%02x %02x %02x %02x\n",
                             (long long) l, probe[0], probe[1], probe[2], probe[3]);
            }
        }
    } catch (const std::exception& e) {
        err = std::string("exl3: the warmup fill failed: ") + e.what();
        return false;
    }

    if (impl_->work_stream != nullptr && cudaStreamSynchronize(impl_->work_stream) != cudaSuccess) {
        err = "exl3: the warmup fill's uploads did not complete";
        return false;
    }

    if (first.first >= 0) {
        const int l = first.first, e = first.second;
        const std::string base = impl_->expert_base(l, e);
        const Impl::Layer& lay = impl_->layers[(size_t) l];
        const Impl::Slot* dmm[3] = {&lay.g[(size_t) first_slot], &lay.u[(size_t) first_slot], &lay.d[(size_t) first_slot]};
        const char* proj[3] = {"gate_proj", "up_proj", "down_proj"};
        std::vector<uint8_t> tmp;
        for (int p = 0; p < 3; ++p) {
            const strata::Exl3Linear L = impl_->model->linear(base + proj[p]);
            const size_t sz[3] = {(size_t) L.ki * L.nj * (2 * L.words()), (size_t) L.in() * 2, (size_t) L.out() * 2};
            const void* src[3] = {L.trellis, L.suh, L.svh};
            const void* dst[3] = {dmm[p]->tr, dmm[p]->suh, dmm[p]->svh};
            std::vector<uint16_t> native;
            if (L.layout == Exl3TrellisLayout::Avx2Swz2) {
                native.resize(sz[0] / 2);
                strata::exl3_avx2_swz2_unpermute(L.trellis, native.data(),
                                                 (uint32_t) L.ki, (uint32_t) L.nj, L.bits);
                src[0] = native.data();
            }
            for (int q = 0; q < 3; ++q) {
                tmp.resize(sz[q]);
                if (cudaMemcpy(tmp.data(), dst[q], sz[q], cudaMemcpyDeviceToHost) != cudaSuccess ||
                    std::memcmp(tmp.data(), src[q], sz[q]) != 0) {
                    static const char* plane[3] = {"trellis", "suh", "svh"};
                    size_t at = 0;
                    while (at < sz[q] && tmp[at] == ((const uint8_t*) src[q])[at]) ++at;
                    char got[80] = {0}, want[80] = {0};
                    for (int k = 0; k < 16 && at + k < sz[q]; ++k) {
                        std::snprintf(got + k * 5, 6, " %02x", tmp[at + k]);
                        std::snprintf(want + k * 5, 6, " %02x", ((const uint8_t*) src[q])[at + k]);
                    }
                    err = "exl3: the warmup fill's slot verify failed at layer " + std::to_string(l) +
                          " expert " + std::to_string(e) + " " + proj[p] + " " + plane[q] +
                          " size " + std::to_string(sz[q]) + " first diff at " + std::to_string(at) +
                          " got:" + got + " want:" + want;
                    return false;
                }
            }
        }
    }
    if (n_filled) *n_filled = filled;
    if (n_bytes) *n_bytes = bytes;
    return true;
}

void Exl3ExpertStream::set_pending_elsewhere(const uint8_t* table) { impl_->pending_table = table; }
void Exl3ExpertStream::set_route_observer(RouteObserver observer, void* user) {
    impl_->route_observer = observer; impl_->route_observer_user = user;
}
void Exl3ExpertStream::residency(int layers, int experts, std::vector<int32_t>& out) const {
    out.assign((size_t) layers * experts, -1);
    for (int l = impl_->layer_lo; l < std::min(layers, impl_->layer_hi); ++l)
        if (impl_->cache > 0) {
            const auto& lay = impl_->layers[(size_t) l];
            const int lim = std::min<int>(experts, (int) lay.slot_of.size());
            for (int e = 0; e < lim; ++e) {
                const int s = lay.slot_of[(size_t) e];
                if (s >= 0) out[(size_t) l * experts + e] = s;
            }
        }
}

int64_t Exl3ExpertStream::owned_exclusions() const {
    return impl_->own_excl.load(std::memory_order_relaxed);
}

Exl3ExpertStream::Loan Exl3ExpertStream::lend_tail(int ranks) {
    Loan out;
    if (ranks <= 0 || !loan_available()) return out;
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(impl_->device) != cudaSuccess) return out;
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { (void) cudaSetDevice(previous); }
    } restore{previous};
    if (ranks == impl_->loan.ranks) {
        out.address = impl_->arena + (size_t) (impl_->cache - ranks) * impl_->arena_rank_bytes;
        out.bytes = (size_t) ranks * impl_->arena_rank_bytes;
        out.ranks = ranks;
        out.epoch = impl_->loan.epoch;
        return out;
    }

    if (ranks < impl_->loan.ranks || ranks > impl_->cache - 1) return out;
    const int new_active = impl_->cache - ranks;
    const int was_active = impl_->active;
    if (impl_->compute_stream && cudaStreamSynchronize(impl_->compute_stream) != cudaSuccess) return out;
    if (impl_->work_stream && cudaStreamSynchronize(impl_->work_stream) != cudaSuccess) return out;

    std::vector<Impl::TailRecord> add;
    add.reserve((size_t) (was_active - new_active) * (size_t) (impl_->layer_hi - impl_->layer_lo));
    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
        const auto& L = impl_->layers[(size_t) l];
        for (size_t e = 0; e < L.slot_of.size(); ++e) {
            const int s = L.slot_of[e];
            if (s >= new_active && s < was_active)
                add.push_back({l, (int) e, s, L.tick[(size_t) s]});
        }
    }
    impl_->loan.saved.reserve(impl_->loan.saved.size() + add.size());
    impl_->loan.restored.assign((size_t) (impl_->layer_hi - impl_->layer_lo), {});

    impl_->clear_meta_cache();
    for (const Impl::TailRecord& r : add) impl_->layers[(size_t) r.layer].erase_expert(r.expert);
    impl_->loan.saved.insert(impl_->loan.saved.end(),
                             std::make_move_iterator(add.begin()), std::make_move_iterator(add.end()));
    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l)
        impl_->layers[(size_t) l].filled = std::min(impl_->layers[(size_t) l].filled, new_active);
    impl_->active = new_active;
    impl_->loan.ranks = ranks;
    ++impl_->loan.epoch;
    out.address = impl_->arena + (size_t) new_active * impl_->arena_rank_bytes;
    out.bytes = (size_t) ranks * impl_->arena_rank_bytes;
    out.ranks = ranks;
    out.epoch = impl_->loan.epoch;
    return out;
}

bool Exl3ExpertStream::restore_tail() {
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(impl_->device) != cudaSuccess) return false;
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { (void) cudaSetDevice(previous); }
    } restore{previous};
    if (impl_->loan.ranks == 0) return false;

    if (impl_->compute_stream && cudaStreamSynchronize(impl_->compute_stream) != cudaSuccess) return false;
    if (impl_->work_stream && cudaStreamSynchronize(impl_->work_stream) != cudaSuccess) return false;
    const int owned = impl_->layer_hi - impl_->layer_lo;
    struct Place { int layer; int expert; int slot; };
    std::vector<Place> places;
    std::vector<std::vector<int32_t>> next_slot_of((size_t) owned);
    std::vector<std::vector<int32_t>> next_expert_of((size_t) owned);
    std::vector<int> next_res_cnt((size_t) owned, 0);
    std::vector<int> next_filled((size_t) owned, -1);
    std::vector<std::vector<int>> next_restored((size_t) owned);
    bool ok = true;
    impl_->clear_meta_cache();
    impl_->jobs.clear();
    impl_->ram_pinned.assign((size_t) impl_->ram_slots, 0);
    try {
        for (int li = 0; li < owned; ++li) {
            const int l = impl_->layer_lo + li;
            next_slot_of[(size_t) li] = impl_->layers[(size_t) l].slot_of;
            next_expert_of[(size_t) li] = impl_->layers[(size_t) l].expert_of;
            next_res_cnt[(size_t) li] = impl_->layers[(size_t) l].resident_count;
            next_filled[(size_t) li] = impl_->layers[(size_t) l].filled;
        }
        auto next_has = [&](int li, int e) {
            const auto& so = next_slot_of[(size_t) li];
            return (unsigned) e < (unsigned) so.size() && so[(size_t) e] >= 0;
        };
        auto next_set = [&](int li, int e, int s) {
            auto& so = next_slot_of[(size_t) li];
            auto& eo = next_expert_of[(size_t) li];
            if ((size_t) e >= so.size()) so.resize((size_t) e + 1, -1);
            if ((size_t) s >= eo.size()) eo.resize((size_t) s + 1, -1);
            if (so[(size_t) e] < 0) ++next_res_cnt[(size_t) li];
            so[(size_t) e] = s;
            eo[(size_t) s] = e;
        };
        for (int li = 0; li < owned; ++li) {
            const int l = impl_->layer_lo + li;
            Impl::Layer& L = impl_->layers[(size_t) l];
            std::vector<const Impl::TailRecord*> records;
            for (const Impl::TailRecord& r : impl_->loan.saved) if (r.layer == l) records.push_back(&r);
            std::sort(records.begin(), records.end(),
                      [](const Impl::TailRecord* a, const Impl::TailRecord* b) { return a->slot < b->slot; });
            int slot = next_filled[(size_t) li];
            for (const Impl::TailRecord* rp : records) {
                if (next_has(li, rp->expert)) continue;
                if (impl_->admission_excluded((int64_t) l, rp->expert)) {
                    ++impl_->own_excl;
                    continue;
                }
                if (slot >= impl_->cache) break;
                impl_->cur_layer = l;
                impl_->prepare_expert(L, slot, rp->expert);
                next_set(li, rp->expert, slot);
                next_filled[(size_t) li] = slot + 1;
                places.push_back({l, rp->expert, slot});
                next_restored[(size_t) li].push_back(rp->expert);
                ++slot;
            }
            if (impl_->cache >= impl_->max_layer_experts && slot < impl_->cache) {
                for (int e = 0; e < impl_->max_layer_experts && slot < impl_->cache; ++e) {
                    if (next_has(li, e)) continue;
                    if (impl_->admission_excluded((int64_t) l, e)) continue;
                    impl_->cur_layer = l;
                    impl_->prepare_expert(L, slot, e);
                    next_set(li, e, slot);
                    next_filled[(size_t) li] = slot + 1;
                    places.push_back({l, e, slot});
                    next_restored[(size_t) li].push_back(e);
                    ++slot;
                }
            }
        }
        impl_->stage_parallel();
        if (cudaStreamSynchronize(impl_->work_stream) != cudaSuccess)
            throw std::runtime_error("loan restore drain failed");
    } catch (const std::exception& error) {

        (void) cudaStreamSynchronize(impl_->work_stream);
        std::fprintf(stderr, "exl3 stream: loan restore failed: %s; every layer's residency invalidated\n",
                     error.what());
        ok = false;
    }
    if (ok) {

        for (int li = 0; li < owned; ++li) {
            Impl::Layer& L = impl_->layers[(size_t) (impl_->layer_lo + li)];
            L.slot_of.swap(next_slot_of[(size_t) li]);
            L.expert_of.swap(next_expert_of[(size_t) li]);
            L.resident_count = next_res_cnt[(size_t) li];
            L.filled = next_filled[(size_t) li];
            if ((size_t) li < impl_->loan.restored.size())
                impl_->loan.restored[(size_t) li].swap(next_restored[(size_t) li]);
        }
        for (const Place& p : places)
            impl_->layers[(size_t) p.layer].tick[(size_t) p.slot] = ++impl_->layers[(size_t) p.layer].clock;
    } else {

        for (Impl::Layer& L : impl_->layers) { L.clear_map(); L.filled = 0; }
        for (Impl::RamLayer& rl : impl_->ram_layers) { rl.clear_map(); rl.filled = 0; }
        for (std::vector<int>& r : impl_->loan.restored) r.clear();
    }
    impl_->loan.saved.clear();
    impl_->loan.ranks = 0;
    impl_->active = impl_->cache;
    ++impl_->loan.epoch;
    return ok;
}

size_t Exl3ExpertStream::bytes() const {
    size_t n = (size_t) impl_->n_embd * 2 + (size_t) impl_->max_k * impl_->n_embd * (2 + 4);
    for (auto& s : impl_->scratch.g) n += s.trb + s.suhb + s.svhb;
    for (auto& s : impl_->scratch.u) n += s.trb + s.suhb + s.svhb;
    for (auto& s : impl_->scratch.d) n += s.trb + s.suhb + s.svhb;
    for (const Impl::Layer& l : impl_->layers)
        for (const auto& v : { &l.g, &l.u, &l.d })
            for (const Impl::Slot& s : *v) n += s.trb + s.suhb + s.svhb;
    if (impl_->verify_graph) {
        const auto& v = *impl_->verify_graph;
        n += v.workspace.allocated_bytes() + v.device_table.capacity * sizeof(Exl3Mat) +
             (v.gate.capacity + v.up.capacity + v.down.capacity) * sizeof(Exl3Mat) +
             v.input_rows.capacity * sizeof(int) + v.skip.capacity * sizeof(uint32_t) +
             v.x.capacity * sizeof(uint16_t);
    }
    if (impl_->p2p_inline && impl_->p2p_inline->inline_armed) {
        const auto& p = *impl_->p2p_inline;
        n += p.inline_workspace.allocated_bytes() + p.device_table.capacity * sizeof(Exl3Mat) +
             p.x16_cached.capacity * sizeof(uint16_t) +
             (p.gate.capacity + p.up.capacity + p.down.capacity) * sizeof(Exl3Mat) +
             (p.gfirst.capacity + p.grows.capacity + p.in_rows.capacity + p.dest.capacity) * sizeof(int) +
             (size_t) impl_->n_layers * p.miss_plan_stride;
    }
    return n;
}

Exl3ExpertStream::CacheStats Exl3ExpertStream::cache_stats() const { return impl_->cache_statistics_value; }

std::vector<int32_t> Exl3ExpertStream::cache_lru_order(int layer) const {
    const auto& c = impl_->layers.at(layer);
    std::vector<std::pair<uint32_t, int32_t>> ordered;
    for (size_t e = 0; e < c.slot_of.size(); ++e) {
        const int s = c.slot_of[e];
        if (s >= 0) ordered.emplace_back(c.tick[(size_t) s], (int32_t) e);
    }
    std::sort(ordered.begin(), ordered.end());
    std::vector<int32_t> ids;
    for (const auto& entry : ordered) ids.push_back(entry.second);
    return ids;
}

void Exl3ExpertStream::enable_verify_graph(int max_tokens, int k) {
    if (impl_->verify_graph) return;
    if (max_tokens < 1 || max_tokens > 8 || k < 1 || k > impl_->max_k)
        throw std::invalid_argument("exl3: invalid verifier graph capacity");

    if (impl_->batch_cold_scratch) {
        const int want = std::max(32, 8 * k);
        const int have = (int) impl_->scratch.g.size();
        if (want > have) {
            size_t one = 0, free_b = 0, total_b = 0;
            for (const std::vector<Impl::Slot>* v : {&impl_->scratch.g, &impl_->scratch.u, &impl_->scratch.d})
                if (!v->empty()) one += (*v)[0].trb + (*v)[0].suhb + (*v)[0].svhb;
            (void) cudaMemGetInfo(&free_b, &total_b);
            if (free_b > (size_t) (want - have) * one + (256u << 20)) {
                if (impl_->grow_scratch(want, nullptr))
                    std::fprintf(stderr, "exl3 batch cold scratch: pool topped up to %d expert slots (%.0f MiB) for 8 rows x k=%d\n",
                                 want, double(want) * double(one) / 1048576.0, k);
                else
                    impl_->batch_cold_scratch = false;
            } else
                std::fprintf(stderr, "exl3 batch cold scratch: no room to top the pool up from %d to %d slots; keeping %d\n",
                             have, want, have);
        }
    }
    auto v = std::make_unique<VerifyGraphBuffers>();
    v->max_tokens = max_tokens; v->k = k;
    v->native_rates.resize(impl_->n_layers, 0);
    v->layer_ff.resize(impl_->n_layers, 0);
    const int routes = max_tokens * k, n = impl_->n_embd;
    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
        const auto name = impl_->expert_prefix + std::to_string(l) + ".mlp.experts.0.gate_proj";
        if (impl_->model->has(name)) {
            v->layer_ff[l] = impl_->model->linear(name).out();
            v->max_ff = std::max(v->max_ff, v->layer_ff[l]);
        }
    }
    v->table.allocate((size_t) impl_->n_layers * 3 * 512);
    v->device_table.reserve((size_t) impl_->n_layers * 3 * 512);
    v->record.allocate(impl_->n_layers);
    const char* check = std::getenv("STRATA_EXL3_VERIFY_CHECK");
    v->check = check && check[0] && check[0] != '0';
    if (v->check) {
        v->completed.allocate(impl_->n_layers);
        v->reference.allocate((size_t) routes * n);
        v->actual.allocate((size_t) routes * n);
    }
    v->gate.reserve(routes); v->up.reserve(routes); v->down.reserve(routes);
    v->input_rows.reserve(routes); v->skip.reserve(1);
    v->x.reserve((size_t) max_tokens * n);
    v->workspace.reserve(routes, n, v->max_ff, n, true);
    v->workspace.reserve_runtime_scratch(routes, n, v->max_ff, n);

    v->workspace.set_trellis_layout(impl_->layout);

    impl_->workspace->reserve_runtime_scratch(8 * impl_->max_k, n, v->max_ff, n);
    impl_->verify_graph = std::move(v);
    if (impl_->small_m) {
        impl_->small_m = false;
        std::fprintf(stderr, "strata EXL3: verifier graph uses indexed FFNs; SMALL_M is inactive\n");
    }
    refresh_verify_graph();
    std::fprintf(stderr, "strata EXL3: GPU-resident verifier hits enabled (%d rows, k=%d; one group)\n",
                 max_tokens, k);
}

void Exl3ExpertStream::refresh_verify_graph(void* stream, int window_tokens) {
    auto& v = *impl_->verify_graph;

    if (window_tokens < 0 || window_tokens > v.max_tokens)
        throw std::invalid_argument("exl3: refresh_verify_graph window_tokens must be in "
                                    "[0, " + std::to_string(v.max_tokens) + "] (got " +
                                    std::to_string(window_tokens) + ")");

    v.host_active = false;

    if (v.decode_ready) {
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile uint32_t*) v.decode_abort.host = 0;
    }
    if (v.check) std::fill_n(v.completed.host, impl_->n_layers, 0u);

    v.window_hit_tokens = v.window_hits && window_tokens > 1 &&
                                  impl_->active >= window_tokens * v.k
                              ? window_tokens : 0;
    const int need = window_tokens > 1 ? window_tokens * v.k
                                       : (v.decode_ready ? v.k : v.max_tokens * v.k);

    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
        Exl3Mat* table = v.table.host + (size_t) l * 3 * 512;
        std::fill_n(table, 3 * 512, Exl3Mat{});

        const int lay_act = impl_->layer_active(l);
        if (lay_act < need) continue;
        const auto& c = impl_->layers[l];
        int rates = 0;
        bool eligible = v.decode_ready && strata::core::exl3_flag("STRATA_EXL3_RDNA_NATIVE", nullptr, false);
        const int lim = std::min<int>(512, (int) c.slot_of.size());
        for (int e = 0; e < lim; ++e) {
            const int s = c.slot_of[(size_t) e];
            if (s < 0 || s >= lay_act || impl_->owned_elsewhere(l, e)) continue;
            table[e] = c.gm[s]; table[512 + e] = c.um[s]; table[1024 + e] = c.dm[s];
            for (const auto* m : {&c.gm[s], &c.um[s], &c.dm[s]}) {
                eligible &= m->bits == 2 && m->cb == 2;
                rates |= m->frac ? 2 : 1;
            }
        }
        v.native_rates[l] = eligible ? rates : 0;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (stream && cudaMemcpyAsync(v.device_table.p, v.table.host,
            (size_t) impl_->n_layers * 3 * 512 * sizeof(Exl3Mat),
            cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess)
        throw std::runtime_error("exl3: verifier table upload failed");
}

void Exl3ExpertStream::set_window_graph_hits(bool enabled) {
    if (!impl_->verify_graph)
        throw std::invalid_argument("exl3: window graph hits need the verifier graph");
    auto& v = *impl_->verify_graph;
    if (enabled && !v.decode_ready)
        throw std::invalid_argument("exl3: window graph hits need the multirow decode handoff "
                                    "(enable_decode_handoff with max_tokens >= 2)");
    if (enabled && v.max_tokens < 2)
        throw std::invalid_argument("exl3: window graph hits need handoff capacity for T=2..8");
    v.window_hits = enabled;
    if (!enabled) v.window_hit_tokens = 0;
}

void Exl3ExpertStream::verify_graph_hits(int layer, const float* x, const int32_t*,
                                       int tokens, int k, float* out, uint32_t, void* stream) {
    auto& v = *impl_->verify_graph;
    const int n = impl_->n_embd, routes = tokens * k;
    const auto st = (cudaStream_t) stream;
    f32_to_f16_rows_kernel<<<(tokens * n + 255) / 256, 256, 0, st>>>(x, v.x.p, (long) tokens * n);
    const int ff = v.layer_ff[layer];
    const uint16_t* rows = exl3_moe_rows_masked(v.gate.p, v.up.p, v.down.p, routes, n, ff, n, v.x.p,
                                               v.input_rows.p, stream, v.workspace, v.native_rates[layer]);
    verify_output_kernel<false><<<(routes * n + 255) / 256, 256, 0, st>>>(
        v.gate.p, rows, nullptr, out, routes, n);
    if (v.check) {
        v.graph_out = out;
        verify_complete_kernel<<<1, 1, 0, st>>>(v.completed.device + layer);
    }
}

const uint32_t* Exl3ExpertStream::verify_graph_skip() const { return impl_->verify_graph->skip.p; }

int Exl3ExpertStream::window_hit_tokens() const {
    return impl_->verify_graph ? impl_->verify_graph->window_hit_tokens : 0;
}

void Exl3ExpertStream::verify_graph_publish(int layer, const float* x, const int32_t* ids, int tokens, int k,
                                          float* mapped_x, int32_t* mapped_ids, uint32_t* seq,
                                          uint32_t ring, void* stream, const float* weights) {
    auto& v = *impl_->verify_graph;
    if (tokens < 1 || tokens > v.max_tokens || k != v.k)
        throw std::runtime_error("exl3: verifier graph shape changed");

    const bool window = v.decode_ready && tokens > 1;
    const Exl3Mat* table = v.device_table.p + (size_t) layer * 3 * 512;
    if (window && v.window_hit_tokens < tokens) table = nullptr;
    verify_gather_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(table,
        ids, tokens * k, k, v.gate.p, v.up.p, v.down.p, v.input_rows.p,
        v.record.device + layer, v.skip.p, ring, x, tokens * impl_->n_embd, mapped_x, mapped_ids, seq,
        weights, window ? v.decode_weights.device : nullptr);
}

void Exl3ExpertStream::verify_graph_copy_misses(const float* mapped, float* out, int routes, void* stream) {
    auto& v = *impl_->verify_graph;
    const int n = impl_->n_embd;
    verify_output_kernel<true><<<(routes * n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        v.gate.p, nullptr, mapped, out, routes, n);
}

bool Exl3ExpertStream::verify_graph_begin_host(int layer) {
    auto& v = *impl_->verify_graph;
    const auto& rec = v.record.host[layer];
    impl_->observe_frequency(layer, rec.ids, rec.routes, rec.routes / v.k);
    if (impl_->route_observer) impl_->route_observer(impl_->route_observer_user, layer, rec.ids, rec.routes);
    ++v.layers; v.hit_routes += rec.routes - rec.misses; v.miss_routes += rec.misses;
    v.all_hit_layers += rec.misses == 0;

    if (impl_->cache > 0) {
        auto& c = impl_->layers[layer];
        bool seen[512] = {};
        for (int r = 0; r < rec.routes; ++r) if (rec.hit[r]) seen[rec.ids[r]] = true;
        for (int e = 0; e < 512; ++e) {
            if (!seen[e]) continue;
            const int s = c.find_slot(e);
            if (s < 0) throw std::runtime_error("exl3: graph hit lost residency before host service");
            c.tick[(size_t) s] = ++c.clock;
            ++impl_->hits;
        }
    }
    v.host_active = rec.misses != 0;
    return v.host_active;
}

void Exl3ExpertStream::verify_graph_end_host(int) { impl_->verify_graph->host_active = false; }
bool Exl3ExpertStream::verify_graph_host_active() const {
    return impl_->verify_graph && impl_->verify_graph->host_active;
}

bool Exl3ExpertStream::enable_all_resident_graph(int max_tokens, int k) {
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    if (impl_->ar_graph) return refresh_all_resident_graph(nullptr);
    if (!exl3_ar_device_supported() || max_tokens < 1 || max_tokens > 8 || k < 1 || max_tokens * k > kExl3P2pMaxRoutes)
        return false;
    if (impl_->cache <= 0 || impl_->min_layer_cap < impl_->max_layer_experts ||
        impl_->own_table != nullptr || impl_->pending_table != nullptr ||
        (impl_->n_embd % 128) != 0)
        return false;
    const bool b8 = impl_->layout == Exl3TrellisLayout::Band8;
    auto ar = std::make_unique<AllResidentGraphBuffers>();
    ar->max_tokens = max_tokens;
    ar->k = k;
    ar->n_experts = impl_->max_layer_experts;
    ar->layer_ff.assign((size_t) impl_->n_layers, 0);
    ar->layer_rate_gu.assign((size_t) impl_->n_layers, 0);
    ar->layer_rate_d.assign((size_t) impl_->n_layers, 0);
    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
        int r_gu = 0, r_d = 0, l_ff = 0;
        for (int e = 0; e < ar->n_experts; ++e) {
            const std::string base = impl_->expert_base(l, e);
            if (!impl_->model->has(base + "gate_proj")) break;
            const auto gm = impl_->model->linear(base + "gate_proj");
            const auto um = impl_->model->linear(base + "up_proj");
            const auto dm = impl_->model->linear(base + "down_proj");
            const int bg = exl3_native_rate_bit(gm.bits, gm.frac, b8);
            const int bu = exl3_native_rate_bit(um.bits, um.frac, b8);
            const int bd = exl3_native_rate_bit(dm.bits, dm.frac, b8);
            if (gm.cb != 2 || um.cb != 2 || dm.cb != 2 || !bg || !bu || !bd ||
                gm.in() != impl_->n_embd || um.in() != impl_->n_embd ||
                gm.out() != um.out() || dm.in() != gm.out() || dm.out() != impl_->n_embd ||
                (gm.out() % 128) != 0 || (e > 0 && gm.out() != l_ff))
                return false;
            l_ff = gm.out();
            r_gu |= bg | bu;
            r_d |= bd;
        }
        if (l_ff <= 0 || !r_gu || !r_d) return false;
        ar->layer_ff[(size_t) l] = l_ff;
        ar->layer_rate_gu[(size_t) l] = r_gu;
        ar->layer_rate_d[(size_t) l] = r_d;
        ar->max_ff = std::max(ar->max_ff, l_ff);
    }
    const int max_routes = max_tokens * k;
    ar->last_clock.assign((size_t) impl_->n_layers, UINT32_MAX);
    ar->table_stride = std::max(1, ar->n_experts);
    ar->cached_slot.assign((size_t) impl_->n_layers * ar->table_stride, -1);
    ar->host_table.allocate((size_t) impl_->n_layers * 3 * (size_t) ar->table_stride);
    ar->device_table.reserve((size_t) impl_->n_layers * 3 * (size_t) ar->table_stride);
    ar->x16.reserve((size_t) max_tokens * (size_t) impl_->n_embd);
    ar->gate.reserve((size_t) max_routes);
    ar->up.reserve((size_t) max_routes);
    ar->down.reserve((size_t) max_routes);
    ar->gfirst.reserve((size_t) max_routes);
    ar->grows.reserve((size_t) max_routes);
    ar->in_rows.reserve((size_t) max_routes);
    ar->dest.reserve((size_t) max_routes);
    ar->workspace.set_trellis_layout(impl_->layout);
    exl3_ar_reserve_workspace(ar->workspace, max_routes, impl_->n_embd, ar->max_ff, impl_->n_embd);
    impl_->ar_graph = std::move(ar);
    (void) refresh_all_resident_graph(nullptr);
    std::fprintf(stderr, "strata EXL3: 100%% VRAM all-resident DualGU graph armed (T<=%d, k=%d, %d experts/layer)\n",
                 max_tokens, k, impl_->max_layer_experts);
    return true;
}

bool Exl3ExpertStream::refresh_all_resident_graph(void* stream) {
    if (!impl_->ar_graph) return false;
    auto& ar = *impl_->ar_graph;
    if (impl_->active < ar.n_experts ||
        impl_->own_table != nullptr || impl_->pending_table != nullptr) {
        ar.valid = false;
        ar.last_active = -1;
        return false;
    }
    if (ar.valid && ar.last_active == impl_->active) {
        bool clocks_same = true;
        for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
            if (impl_->layers[(size_t) l].clock != ar.last_clock[(size_t) l] ||
                impl_->layers[(size_t) l].filled < ar.n_experts) {
                clocks_same = false;
                break;
            }
        }
        if (clocks_same) return true;
    }
    bool dirty = !ar.valid;
    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
        const auto& c = impl_->layers[(size_t) l];
        if (c.filled < ar.n_experts) { ar.valid = false; ar.last_active = -1; return false; }
        Exl3Mat* tbl = ar.host_table.host + (size_t) l * 3 * (size_t) ar.table_stride;
        for (int e = 0; e < ar.n_experts; ++e) {
            const int s = c.find_slot(e);
            if (s < 0 || s >= impl_->active || impl_->owned_elsewhere(l, e)) {
                ar.valid = false;
                ar.last_active = -1;
                return false;
            }
            if (ar.cached_slot[(size_t) l * ar.table_stride + e] != s) {
                ar.cached_slot[(size_t) l * ar.table_stride + e] = s;
                tbl[e] = c.gm[(size_t) s];
                tbl[ar.table_stride + e] = c.um[(size_t) s];
                tbl[2 * (size_t) ar.table_stride + e] = c.dm[(size_t) s];
                dirty = true;
            }
        }
        ar.last_clock[(size_t) l] = c.clock;
    }
    if (dirty) {
        const size_t bytes = (size_t) impl_->n_layers * 3 * (size_t) ar.table_stride * sizeof(Exl3Mat);
        const cudaError_t ce = stream
            ? cudaMemcpyAsync(ar.device_table.p, ar.host_table.host, bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream)
            : cudaMemcpy(ar.device_table.p, ar.host_table.host, bytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            ar.valid = false;
            ar.last_active = -1;
            return false;
        }
    }
    ar.last_active = impl_->active;
    ar.valid = true;
    return true;
}

void Exl3ExpertStream::launch_all_resident_graph(int layer, const float* xm, const int32_t* ids,
                                                 int n_tok, int k, float* parts_out, void* stream) {
    auto& ar = *impl_->ar_graph;
    ++ar.windows_launched;
    exl3_ar_launch_grouped_rates(
        ar.device_table.p + (size_t) layer * 3 * (size_t) ar.table_stride,
        ar.layer_rate_gu[(size_t) layer],
        ar.layer_rate_d[(size_t) layer],
        impl_->layout == Exl3TrellisLayout::Band8,
        ar.n_experts,
        xm, ids, n_tok, k,
        impl_->n_embd, ar.layer_ff[(size_t) layer],
        ar.x16.p, ar.gate.p, ar.up.p, ar.down.p,
        ar.gfirst.p, ar.grows.p, ar.in_rows.p, ar.dest.p,
        parts_out, stream, ar.workspace);
}

bool Exl3ExpertStream::enable_p2p_inline_hits(int max_tokens, int k, const uint8_t* d_peer_bitmap,
                                               int peer_bitmap_stride, bool allow_inline_hits, const P2pCpu* cpu) {
    std::unique_lock<std::mutex> lock(impl_->run_mu);
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(impl_->device) != cudaSuccess) return false;
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { (void) cudaSetDevice(previous); }
    } restore{previous};

    if (impl_->p2p_inline) {
        impl_->p2p_inline->d_peer_bitmap = d_peer_bitmap;
        impl_->p2p_inline->peer_bitmap_stride = peer_bitmap_stride;
        return impl_->p2p_inline->inline_armed;
    }
    if (!exl3_ar_device_supported() || max_tokens < 1 || max_tokens > 8 ||
        k < 1 || k > impl_->max_k || max_tokens * k > kExl3P2pMaxRoutes ||
        (impl_->n_embd % 128) != 0)
        return false;

    auto p2p = std::make_unique<P2pInlineHitsBuffers>();
    p2p->max_tokens = max_tokens;
    p2p->k = k;
    p2p->n_experts = impl_->max_layer_experts;
    p2p->table_stride = std::max(1, p2p->n_experts);
    p2p->d_peer_bitmap = d_peer_bitmap;
    p2p->peer_bitmap_stride = peer_bitmap_stride;
    try {
        p2p->summary.allocate((size_t) impl_->n_layers);
    } catch (const std::exception&) {
        (void) cudaGetLastError();
        return false;
    }

    bool can_inline = allow_inline_hits && impl_->cache > 0 && impl_->layer_lo == 0 &&
                      impl_->layer_hi == impl_->n_layers;
    const bool b8 = impl_->layout == Exl3TrellisLayout::Band8;
    if (can_inline) {
        p2p->layer_ff.assign((size_t) impl_->n_layers, 0);
        p2p->layer_rate_gu.assign((size_t) impl_->n_layers, 0);
        p2p->layer_rate_d.assign((size_t) impl_->n_layers, 0);
        for (int l = impl_->layer_lo; l < impl_->layer_hi && can_inline; ++l) {
            int r_gu = 0, r_d = 0, l_ff = 0;
            for (int e = 0; e < p2p->n_experts; ++e) {
                const std::string base = impl_->expert_base(l, e);
                if (!impl_->model->has(base + "gate_proj")) break;
                const auto gm = impl_->model->linear(base + "gate_proj");
                const auto um = impl_->model->linear(base + "up_proj");
                const auto dm = impl_->model->linear(base + "down_proj");
                const int bg = exl3_native_rate_bit(gm.bits, gm.frac, b8);
                const int bu = exl3_native_rate_bit(um.bits, um.frac, b8);
                const int bd = exl3_native_rate_bit(dm.bits, dm.frac, b8);
                if (gm.cb != 2 || um.cb != 2 || dm.cb != 2 || !bg || !bu || !bd ||
                    gm.in() != impl_->n_embd || um.in() != impl_->n_embd ||
                    gm.out() != um.out() || dm.in() != gm.out() || dm.out() != impl_->n_embd ||
                    (gm.out() % 128) != 0 || (e > 0 && gm.out() != l_ff)) {
                    can_inline = false;
                    break;
                }
                l_ff = gm.out();
                r_gu |= bg | bu;
                r_d |= bd;
            }
            if (l_ff <= 0 || !r_gu || !r_d) can_inline = false;
            p2p->layer_ff[(size_t) l] = l_ff;
            p2p->layer_rate_gu[(size_t) l] = r_gu;
            p2p->layer_rate_d[(size_t) l] = r_d;
            p2p->max_ff = std::max(p2p->max_ff, l_ff);
        }
    }

    if (can_inline) {
        const int max_routes = max_tokens * k;
        const size_t raw_plan = (size_t) max_routes * (3 * sizeof(Exl3Mat) + 4 * sizeof(int));
        p2p->miss_plan_stride = (raw_plan + 255u) & ~size_t(255u);
        try {

            while (impl_->scratch.used.size() < impl_->scratch.gm.size()) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess)
                    throw std::runtime_error("scratch reuse event alloc failed");
                impl_->scratch.used.push_back(ev);
            }
            p2p->last_clock.assign((size_t) impl_->n_layers, UINT32_MAX);
            p2p->window_start_clock.assign((size_t) impl_->n_layers, 0);
            p2p->cached_slot.assign((size_t) impl_->n_layers * (size_t) p2p->table_stride, -1);
            p2p->host_table.allocate((size_t) impl_->n_layers * 3 * (size_t) p2p->table_stride);
            p2p->device_table.reserve((size_t) impl_->n_layers * 3 * (size_t) p2p->table_stride);
            p2p->d_non_gpu0_mask.reserve((size_t) impl_->n_layers * 8);
            p2p->d_prim_blk_cnt.reserve((size_t) impl_->n_layers);
            p2p->d_dummy_done.reserve(1);
            (void) cudaMemset(p2p->d_non_gpu0_mask.p, 0xFF, (size_t) impl_->n_layers * 8 * sizeof(uint32_t));
            (void) cudaMemset(p2p->d_prim_blk_cnt.p, 0, (size_t) impl_->n_layers * sizeof(uint32_t));
            p2p->x16_cached.reserve((size_t) impl_->n_layers * (size_t) max_tokens * (size_t) impl_->n_embd);
            p2p->gate.reserve((size_t) max_routes);
            p2p->up.reserve((size_t) max_routes);
            p2p->down.reserve((size_t) max_routes);
            p2p->gfirst.reserve((size_t) max_routes);
            p2p->grows.reserve((size_t) max_routes);
            p2p->in_rows.reserve((size_t) max_routes);
            p2p->dest.reserve((size_t) max_routes);
            if (cudaHostAlloc((void**) &p2p->miss_plan_host,
                              (size_t) impl_->n_layers * p2p->miss_plan_stride,
                              cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc((void**) &p2p->miss_plan_dev,
                           (size_t) impl_->n_layers * p2p->miss_plan_stride) != cudaSuccess)
                throw std::runtime_error("miss plan slab alloc failed");
            p2p->inline_workspace.set_trellis_layout(impl_->layout);
            exl3_ar_reserve_workspace(p2p->inline_workspace, max_routes, impl_->n_embd, p2p->max_ff, impl_->n_embd);
            exl3_ar_reserve_workspace(*impl_->workspace, max_routes, impl_->n_embd, p2p->max_ff, impl_->n_embd);
            const size_t n_scr = impl_->scratch.gm.size();
            p2p->scratch_slot_gen.assign(n_scr, 0);
            p2p->scratch_slot_layer.assign(n_scr, -1);
            p2p->scratch_slot_expert.assign(n_scr, -1);
            p2p->in_chunk.resize(n_scr);
            if (cpu && cpu->quota > 0 && cpu->quota <= 8 && cpu->start && cpu->join) {
                p2p->cpu_x16.allocate((size_t) impl_->n_layers * max_tokens * impl_->n_embd);
                p2p->cpu_x.resize((size_t) max_tokens * impl_->n_embd);
                p2p->cpu_out.allocate((size_t) impl_->n_layers * cpu->quota * impl_->n_embd);
                p2p->assist = *cpu;
            }
            p2p->keep_until_refresh.resize(n_scr);
            p2p->protect_promos = strata::core::exl3_flag("STRATA_EXL3_P2P_PROTECT_PROMOS", nullptr, false);
            p2p->ordered_dma = strata::core::exl3_flag("STRATA_EXL3_P2P_ORDERED_DMA", nullptr, false);
            p2p->pending_promos.reserve(256);
            p2p->inline_armed = true;
        } catch (const std::exception&) {
            (void) cudaGetLastError();
            can_inline = false;
            p2p->inline_armed = false;
        }
    }

    impl_->p2p_inline = std::move(p2p);
    const bool armed = impl_->p2p_inline->inline_armed;
    const size_t n_scr = impl_->scratch.gm.size();
    const double mib = armed
        ? double(impl_->p2p_inline->inline_workspace.allocated_bytes() +
                 impl_->p2p_inline->device_table.capacity * sizeof(Exl3Mat) +
                 impl_->p2p_inline->x16_cached.capacity * sizeof(uint16_t)) / 1048576.0
        : 0.0;
    lock.unlock();
    if (armed) {
        refresh_p2p_inline_hits();
        std::fprintf(stderr,
            "strata EXL3: P2P inline captured-graph GPU0 hits + cached x16 + %zu-slot scratch miss ring armed "
            "(T<=%d, k=%d, %.1f MiB)\n",
            n_scr, max_tokens, k, mib);
    }
    return armed;
}

bool Exl3ExpertStream::p2p_inline_hits_enabled() const {
    return impl_ != nullptr && impl_->p2p_inline != nullptr && impl_->p2p_inline->inline_armed;
}

bool Exl3ExpertStream::p2p_transport_enabled() const {
    return impl_ != nullptr && impl_->p2p_inline != nullptr;
}

const Exl3P2pLayerSummary* Exl3ExpertStream::p2p_layer_summary(int layer) const {
    if (!impl_ || !impl_->p2p_inline || layer < 0 || layer >= impl_->n_layers) return nullptr;
    return impl_->p2p_inline->summary.host + layer;
}

void Exl3ExpertStream::refresh_p2p_inline_hits() {
    if (!impl_ || !impl_->p2p_inline || !impl_->p2p_inline->inline_armed) return;
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    auto& p2p = *impl_->p2p_inline;
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(impl_->device) != cudaSuccess) return;
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { (void) cudaSetDevice(previous); }
    } restore{previous};

    bool enqueued_gpu_work = false;

    if (!p2p.pending_promos.empty() && impl_->cache > 0) {
        const bool freq_sel = impl_->frequency_policy || impl_->batch_cold_scratch;
        for (const P2pPendingPromo& pr : p2p.pending_promos) {
            if (pr.layer < impl_->layer_lo || pr.layer >= impl_->layer_hi) continue;
            if (impl_->admission_excluded(pr.layer, pr.expert)) continue;
            const int act = impl_->layer_active(pr.layer);
            if (act <= 0) continue;
            auto& cache = impl_->layers[(size_t) pr.layer];
            if (cache.has_expert(pr.expert)) continue;
            if (pr.scr_slot < 0 || (size_t) pr.scr_slot >= p2p.scratch_slot_gen.size() ||
                p2p.scratch_slot_gen[(size_t) pr.scr_slot] != pr.scr_gen ||
                p2p.scratch_slot_layer[(size_t) pr.scr_slot] != pr.layer ||
                p2p.scratch_slot_expert[(size_t) pr.scr_slot] != pr.expert) {
                ++p2p.wrapped_promos;
                continue;
            }

            std::array<float, 512> score{};
            if (freq_sel) score = impl_->slot_scores(cache);
            int cache_slot = -1;
            if (cache.filled < act) {
                cache_slot = cache.filled++;
            } else {
                const uint32_t win_clk = p2p.window_start_clock[(size_t) pr.layer];
                for (int s = 0; s < act; ++s) {
                    if (cache.tick[(size_t) s] > win_clk) continue;
                    if (impl_->prefer_victim(cache, score, s, cache_slot, freq_sel))
                        cache_slot = s;
                }
                if (cache_slot < 0) continue;
                if ((impl_->cold_scratch || impl_->batch_cold_scratch) && freq_sel) {
                    const float miss_score = impl_->promotion_score(cache, pr.expert, pr.grp_rows);
                    if (miss_score < score[(size_t) cache_slot]) continue;
                }
                (void) cache.evict_slot(cache_slot);
            }

            Exl3Linear Lg, Lu, Ld;
            impl_->get_expert_meta(pr.layer, pr.expert, Lg, Lu, Ld);
            const auto& sg = impl_->scratch.g[(size_t) pr.scr_slot];
            const auto& su = impl_->scratch.u[(size_t) pr.scr_slot];
            const auto& sd = impl_->scratch.d[(size_t) pr.scr_slot];
            const auto& cg = cache.g[(size_t) cache_slot];
            const auto& cu = cache.u[(size_t) cache_slot];
            const auto& cd = cache.d[(size_t) cache_slot];
            const uint16_t* src_p[9] = {sg.tr, sg.suh, sg.svh, su.tr, su.suh, su.svh, sd.tr, sd.suh, sd.svh};
            uint16_t* dst_p[9]       = {cg.tr, cg.suh, cg.svh, cu.tr, cu.suh, cu.svh, cd.tr, cd.suh, cd.svh};
            const size_t sz[9] = {
                (size_t) Lg.ki * Lg.nj * (2 * Lg.words()), (size_t) Lg.in() * 2, (size_t) Lg.out() * 2,
                (size_t) Lu.ki * Lu.nj * (2 * Lu.words()), (size_t) Lu.in() * 2, (size_t) Lu.out() * 2,
                (size_t) Ld.ki * Ld.nj * (2 * Ld.words()), (size_t) Ld.in() * 2, (size_t) Ld.out() * 2,
            };
            bool copy_ok = true;
            for (int p = 0; p < 9 && copy_ok; ) {
                size_t span = sz[p];
                int q = p + 1;
                while (q < 9 &&
                       (uintptr_t) src_p[q] == (uintptr_t) src_p[p] + span &&
                       (uintptr_t) dst_p[q] == (uintptr_t) dst_p[p] + span) {
                    span += sz[q++];
                }
                if (cudaMemcpyAsync(dst_p[p], src_p[p], span, cudaMemcpyDeviceToDevice,
                                    impl_->compute_stream) != cudaSuccess)
                    copy_ok = false;
                p = q;
            }
            if (!copy_ok) {
                (void) cudaGetLastError();
                break;
            }
            auto set_mat = [this](Exl3Mat& m, const Exl3Linear& L) {
                m.ki = L.ki; m.nj = L.nj; m.bits = L.bits; m.frac = L.frac; m.cb = L.cb;
                m.layout = impl_->gpu_layout(L);
            };
            set_mat(cache.gm[(size_t) cache_slot], Lg);
            set_mat(cache.um[(size_t) cache_slot], Lu);
            set_mat(cache.dm[(size_t) cache_slot], Ld);
            cache.assign_slot(pr.expert, cache_slot);
            cache.tick[(size_t) cache_slot] = ++cache.clock;
            ++p2p.d2d_promotions;
            enqueued_gpu_work = true;
        }
        p2p.pending_promos.clear();
    }
    std::fill(p2p.keep_until_refresh.begin(), p2p.keep_until_refresh.end(), 0u);

    const bool global_rescan = !p2p.initialized ||
                               p2p.last_active != impl_->active ||
                               p2p.last_loan_epoch != impl_->loan.epoch;
    const size_t layer_elems = 3 * (size_t) p2p.table_stride;
    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
        const auto& c = impl_->layers[(size_t) l];
        p2p.window_start_clock[(size_t) l] = c.clock;
        if (!global_rescan && c.clock == p2p.last_clock[(size_t) l]) continue;
        const int lay_act = impl_->layer_active(l);
        Exl3Mat* tbl = p2p.host_table.host + (size_t) l * layer_elems;
        bool layer_dirty = !p2p.initialized;
        for (int e = 0; e < p2p.n_experts; ++e) {
            int s = c.find_slot(e);
            if (s < 0 || s >= lay_act || impl_->owned_elsewhere(l, e)) s = -1;
            const size_t idx = (size_t) l * (size_t) p2p.table_stride + (size_t) e;
            if (!p2p.initialized || p2p.cached_slot[idx] != s) {
                p2p.cached_slot[idx] = s;
                if (s >= 0) {
                    tbl[e] = c.gm[(size_t) s];
                    tbl[p2p.table_stride + e] = c.um[(size_t) s];
                    tbl[2 * (size_t) p2p.table_stride + e] = c.dm[(size_t) s];
                } else {
                    tbl[e] = Exl3Mat{};
                    tbl[p2p.table_stride + e] = Exl3Mat{};
                    tbl[2 * (size_t) p2p.table_stride + e] = Exl3Mat{};
                }
                layer_dirty = true;
            }
        }
        p2p.last_clock[(size_t) l] = c.clock;
        if (layer_dirty) {
            const size_t off = (size_t) l * layer_elems;
            if (cudaMemcpyAsync(p2p.device_table.p + off, p2p.host_table.host + off,
                                layer_elems * sizeof(Exl3Mat), cudaMemcpyHostToDevice,
                                impl_->compute_stream) == cudaSuccess)
                enqueued_gpu_work = true;
        }
    }
    p2p.initialized = true;
    p2p.last_active = impl_->active;
    p2p.last_loan_epoch = impl_->loan.epoch;
    if (enqueued_gpu_work) (void) cudaStreamSynchronize(impl_->compute_stream);
}

void Exl3ExpertStream::capture_p2p_publish_inline(
        int layer, const float* xm, float* parts_out, const int32_t* ids, int n_tok, int k,
        uint16_t* prim_x16_uncached, uint16_t* peer_x16_uncached, int32_t* peer_ids_uncached,
        uint32_t* peer_x_seq_uncached, const uint32_t* dev_gen,
        uint32_t* prim_done_uncached, uint32_t* peer_done_uncached,
        int32_t* m_ids, uint32_t* m_seq, uint32_t ring, bool peer_graph_on, void* stream) {
    auto& p2p = *impl_->p2p_inline;
    const bool inline_on = p2p.inline_armed;
    const Exl3Mat* d_tbl_l = inline_on
        ? (p2p.device_table.p + (size_t) layer * 3 * (size_t) p2p.table_stride)
        : nullptr;
    const uint8_t* d_peer_bm_l = (p2p.d_peer_bitmap != nullptr && p2p.peer_bitmap_stride > 0)
        ? (p2p.d_peer_bitmap + (size_t) layer * (size_t) p2p.peer_bitmap_stride)
        : nullptr;
    uint16_t* d_x16_l = inline_on
        ? (p2p.x16_cached.p + (size_t) layer * (size_t) p2p.max_tokens * (size_t) impl_->n_embd)
        : prim_x16_uncached;
    uint32_t* d_mask_l = inline_on ? (p2p.d_non_gpu0_mask.p + (size_t) layer * 8) : nullptr;
    Exl3P2pLayerSummary* m_sum_l = p2p.summary.device + layer;
    exl3_p2p_publish_inline_hits(
        d_tbl_l, d_peer_bm_l,
        inline_on ? p2p.layer_rate_gu[(size_t) layer] : 0,
        inline_on ? p2p.layer_rate_d[(size_t) layer] : 0,
        impl_->layout == Exl3TrellisLayout::Band8,
        p2p.table_stride, p2p.peer_bitmap_stride,
        xm, ids, n_tok, k, impl_->n_embd,
        inline_on ? p2p.layer_ff[(size_t) layer] : 0,
        d_x16_l, peer_x16_uncached, peer_ids_uncached,
        peer_x_seq_uncached, dev_gen, prim_done_uncached, peer_done_uncached,
        d_mask_l, m_ids, m_sum_l, m_seq, ring, peer_graph_on,
        inline_on ? p2p.gate.p : nullptr,
        inline_on ? p2p.up.p : nullptr,
        inline_on ? p2p.down.p : nullptr,
        inline_on ? p2p.gfirst.p : nullptr,
        inline_on ? p2p.grows.p : nullptr,
        inline_on ? p2p.in_rows.p : nullptr,
        inline_on ? p2p.dest.p : nullptr,
        parts_out, stream, inline_on ? &p2p.inline_workspace : nullptr,
        inline_on && p2p.assist.quota ? p2p.cpu_x16.device + (size_t) layer * p2p.max_tokens * impl_->n_embd : nullptr);
}

void Exl3ExpertStream::capture_p2p_join_inline(
        int layer, const uint16_t* prim_parts16_uncached, const uint32_t* prim_done_uncached,
        const uint32_t* peer_done_uncached, const uint32_t* dev_gen, const uint32_t* m_flag,
        int routes_cap, float* parts_out, void* stream) {
    const uint32_t* d_mask_l = (impl_->p2p_inline && impl_->p2p_inline->inline_armed)
        ? (impl_->p2p_inline->d_non_gpu0_mask.p + (size_t) layer * 8)
        : nullptr;
    exl3_p2p_verify_join_scatter_masked(
        prim_parts16_uncached, prim_done_uncached, peer_done_uncached,
        dev_gen, m_flag, d_mask_l, routes_cap, impl_->n_embd, parts_out, stream);
}

struct CpuDestinations { int route[8]; };
__global__ void scatter_cpu_misses(const float* rows, uint16_t* parts, CpuDestinations dest, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) parts[dest.route[blockIdx.y] * n + i] = __half_as_ushort(__float2half_rn(rows[blockIdx.y * n + i]));
}

bool Exl3ExpertStream::run_p2p_misses_only(
        int layer, const int32_t* ids, int tokens, int k,
        uint16_t* parts16_uncached, uint32_t* prim_done_uncached, uint32_t win_gen) {
    if (!impl_ || !impl_->p2p_inline || !impl_->p2p_inline->inline_armed ||
        !ids || !parts16_uncached || !prim_done_uncached ||
        layer < impl_->layer_lo || layer >= impl_->layer_hi)
        return false;
    auto& p2p = *impl_->p2p_inline;
    const Exl3P2pLayerSummary& sum = p2p.summary.host[(size_t) layer];
    if (sum.n_ram_misses == 0) {
        ++p2p.total_layers;
        p2p.inline_hit_routes += sum.n_gpu0_hits;
        ++p2p.zero_miss_layers;
        return true;
    }
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    const int routes = tokens * k;
    ++p2p.total_layers;
    p2p.inline_hit_routes += sum.n_gpu0_hits;
    p2p.miss_routes += sum.n_ram_misses;

    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(impl_->device) != cudaSuccess) return false;
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { (void) cudaSetDevice(previous); }
    } restore{previous};

    try {

        if (impl_->cache > 0) {
            auto& cache = impl_->layers[(size_t) layer];
            if (impl_->batch_cold_scratch && !impl_->frequency_policy) {
                impl_->observe_batch(cache, ids, tokens, k);
            } else if (impl_->frequency_policy) {
                impl_->observe_frequency(layer, ids, routes, tokens);
            }
            uint8_t hit_seen[512] = {};
            for (int r = 0; r < routes; ++r) {
                if (((sum.non_gpu0_mask[r >> 5] >> (r & 31)) & 1u) == 0u) {
                    const int e = ids[r];
                    if ((unsigned) e < 512u && !hit_seen[e]) {
                        hit_seen[e] = 1u;
                        const int hs = cache.find_slot(e);
                        if (hs >= 0) cache.tick[(size_t) hs] = ++cache.clock;
                        ++impl_->hits;
                    }
                }
            }
        }

        struct MissGroup {
            int expert = -1;
            int first_route = 0;
            int count = 0;
        };
        MissGroup mg[kExl3P2pMaxRoutes];
        int miss_routes_order[kExl3P2pMaxRoutes];
        uint8_t route_done[kExl3P2pMaxRoutes] = {};
        int n_mg = 0, n_mr = 0;
        for (int r = 0; r < routes; ++r) {
            if (((sum.miss_mask[r >> 5] >> (r & 31)) & 1u) == 0u || route_done[r]) continue;
            const int eid = ids[r];
            if (eid < 0 || eid >= p2p.n_experts)
                throw std::runtime_error("exl3: P2P miss expert id out of range");
            const int start = n_mr;
            int cnt = 0;
            for (int j = r; j < routes; ++j) {
                if (!route_done[j] && ((sum.miss_mask[j >> 5] >> (j & 31)) & 1u) != 0u && ids[j] == eid) {
                    route_done[j] = 1u;
                    miss_routes_order[n_mr++] = j;
                    ++cnt;
                }
            }
            mg[n_mg++] = MissGroup{eid, start, cnt};
        }
        if (n_mg == 0 || n_mr == 0) {
            signal_p2p_primary_done_kernel<<<1, 1, 0, impl_->compute_stream>>>(prim_done_uncached, win_gen, nullptr);
            (void) cudaStreamQuery(impl_->compute_stream);
            return cudaGetLastError() == cudaSuccess;
        }

        const int scratch_cap = (int) impl_->scratch.gm.size();
        if (scratch_cap < 1) throw std::runtime_error("exl3: empty scratch pool");
        const int n = impl_->n_embd;
        const int ff = p2p.layer_ff[(size_t) layer];
        const bool b8 = (impl_->layout == Exl3TrellisLayout::Band8);
        const int max_w = (n <= 2048) ? 8 : 4;
        const uint16_t* d_x16_l = p2p.x16_cached.p + (size_t) layer * (size_t) p2p.max_tokens * (size_t) n;
        const auto st = impl_->compute_stream;

        const bool protect = p2p.protect_promos && impl_->cache > 0 &&
            (impl_->cold_scratch || impl_->batch_cold_scratch) &&
            (impl_->frequency_policy || impl_->batch_cold_scratch);
        float threshold = 0.f;
        if (protect) {
            const auto& cache = impl_->layers[(size_t) layer];
            const int active = impl_->layer_active(layer);
            if (cache.filled >= active) {
                threshold = std::numeric_limits<float>::max();
                const auto scores = impl_->slot_scores(cache);
                for (int s = 0; s < active; ++s)
                    if (cache.tick[s] <= p2p.window_start_clock[layer])
                        threshold = std::min(threshold, scores[s]);
            }
        }

        int cpu_ids[8], cpu_tok[8], cpu_rows[8], nc = 0;
        CpuDestinations dest{};
        auto& assist = p2p.assist;
        struct Join {
            P2pCpu& svc;
            bool running = false;
            void finish() { if (running) { running = false; svc.join(svc.user); } }
            ~Join() { finish(); }
        } job{assist};
        const size_t out_off = (size_t) layer * assist.quota * n;
        if (assist.quota) {
            const auto& cache = impl_->layers[layer];
            int candidates[kExl3P2pMaxRoutes], count = 0, uploads = 0;
            for (int i = 0; i < n_mg; ++i) {
                const int e = mg[i].expert;
                bool hit = false;
                for (int s = 0; s < scratch_cap; ++s)
                    if (p2p.scratch_slot_layer[s] == layer && p2p.scratch_slot_expert[s] == e) { hit = true; break; }
                if (hit) continue;
                ++uploads;
                if (mg[i].count == 1 && !impl_->admission_excluded(layer, e) &&
                    (!protect || impl_->promotion_score(cache, e, 1) < threshold))
                    candidates[count++] = i;
            }
            const int limit = std::min({assist.quota, count, (uploads + 1) / 2});
            if (limit) {
                std::partial_sort(candidates, candidates + limit, candidates + count, [&](int a, int b) {
                    return impl_->promotion_score(cache, mg[a].expert, 1) < impl_->promotion_score(cache, mg[b].expert, 1);
                });
                const auto* x = p2p.cpu_x16.host + (size_t) layer * p2p.max_tokens * n;
                for (; nc < limit; ++nc) {
                    auto& group = mg[candidates[nc]];
                    dest.route[nc] = miss_routes_order[group.first_route];
                    cpu_ids[nc] = group.expert;
                    cpu_tok[nc] = dest.route[nc] / k;
                    cpu_rows[nc] = nc;
                    const int off = cpu_tok[nc] * n;
                    cpu::f16_to_f32_exact(x + off, p2p.cpu_x.data() + off, n);
                    group.count = 0;
                }
                n_mg = std::remove_if(mg, mg + n_mg, [](const MissGroup& g) { return !g.count; }) - mg;
                assist.start(assist.user, layer, p2p.cpu_x.data(), cpu_ids, cpu_tok, cpu_rows, nc, p2p.cpu_out.host + out_off);
                job.running = true;
            }
        }
        for (int c0 = 0; c0 < n_mg; c0 += scratch_cap) {
            const int c1 = std::min(c0 + scratch_cap, n_mg);
            const bool final_chunk = (c1 == n_mg);
            if (c0 > 0) {

                if (cudaStreamSynchronize(st) != cudaSuccess)
                    throw std::runtime_error("exl3: multi-chunk P2P miss sync failed");
            }
            impl_->jobs.clear();
            impl_->cur_layer = layer;
            auto& in_chunk = p2p.in_chunk;
            if (in_chunk.size() != (size_t) scratch_cap)
                throw std::runtime_error("exl3: P2P scratch capacity changed");
            std::fill(in_chunk.begin(), in_chunk.end(), 0u);
            int slot_of_mg[kExl3P2pMaxRoutes];
            for (int gi = c0; gi < c1; ++gi) {
                slot_of_mg[gi] = -1;
                for (int s = 0; s < scratch_cap; ++s) {
                    if (p2p.scratch_slot_layer[(size_t) s] == layer &&
                        p2p.scratch_slot_expert[(size_t) s] == mg[gi].expert) {
                        slot_of_mg[gi] = s;
                        in_chunk[(size_t) s] = 1u;
                        ++p2p.scratch_l2_hits;
                        break;
                    }
                }
            }
            for (int gi = c0; gi < c1; ++gi) {
                int scr_s = slot_of_mg[gi];
                const int eid = mg[gi].expert;
                if (scr_s < 0) {
                    while (in_chunk[(size_t) (p2p.scratch_cursor % (uint64_t) scratch_cap)])
                        ++p2p.scratch_cursor;
                    scr_s = (int) (p2p.scratch_cursor++ % (uint64_t) scratch_cap);
                    if (protect && p2p.keep_until_refresh[scr_s]) {
                        for (int step = 1; step < scratch_cap; ++step) {
                            const int alt = (scr_s + step) % scratch_cap;
                            if (!in_chunk[alt] && !p2p.keep_until_refresh[alt]) {
                                scr_s = alt;
                                p2p.scratch_cursor += step;
                                break;
                            }
                        }
                    }
                    p2p.keep_until_refresh[scr_s] = 0;
                    in_chunk[(size_t) scr_s] = 1u;
                    slot_of_mg[gi] = scr_s;
                    p2p.scratch_slot_layer[(size_t) scr_s] = -1;
                    p2p.scratch_slot_expert[(size_t) scr_s] = -1;

                    const size_t job0 = impl_->jobs.size();
                    impl_->prepare_expert(impl_->scratch, scr_s, eid, false);
                    const cudaEvent_t wait_ev = impl_->scratch.used[(size_t) scr_s];
                    for (size_t ji = job0; ji < impl_->jobs.size(); ++ji)
                        impl_->jobs[ji].wait = wait_ev;

                    const uint64_t sgen = ++p2p.scratch_gen_counter;
                    p2p.scratch_slot_layer[(size_t) scr_s] = layer;
                    p2p.scratch_slot_expert[(size_t) scr_s] = eid;
                    p2p.scratch_slot_gen[(size_t) scr_s] = sgen;
                    ++impl_->misses;
                }
                if (impl_->cache > 0 && !impl_->admission_excluded(layer, eid)) {
                    if (protect) {
                        p2p.keep_until_refresh[scr_s] =
                            impl_->promotion_score(impl_->layers[layer], eid, mg[gi].count) >= threshold;
                    }
                    p2p.pending_promos.push_back(P2pPendingPromo{
                        layer, eid, scr_s, p2p.scratch_slot_gen[(size_t) scr_s], mg[gi].count});
                }
            }

            if (p2p.ordered_dma && !impl_->jobs.empty() &&
                std::all_of(impl_->jobs.begin(), impl_->jobs.end(), [](const auto& j) { return j.fd == -3; })) {
                for (const auto& j : impl_->jobs)
                    if (cudaMemcpyAsync(j.dst, j.src, j.bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
                        throw std::runtime_error("exl3: P2P direct upload failed");
                ++p2p.direct_waves;
            } else if (!impl_->jobs.empty()) {
                impl_->stage_parallel(true);
                if (cudaEventRecord(impl_->stage_done, impl_->work_stream) != cudaSuccess ||
                    cudaStreamWaitEvent(st, impl_->stage_done, 0) != cudaSuccess)
                    throw std::runtime_error("exl3: P2P miss upload event failed");
            }

            Exl3Mat sub_g[kExl3P2pMaxRoutes], sub_u[kExl3P2pMaxRoutes], sub_d[kExl3P2pMaxRoutes];
            int sub_first[kExl3P2pMaxRoutes], sub_rows[kExl3P2pMaxRoutes];
            int sub_in[kExl3P2pMaxRoutes], sub_dest[kExl3P2pMaxRoutes];
            int n_sub = 0, chunk_routes = 0, widest = 1, rate_gu = 0, rate_d = 0;
            for (int gi = c0; gi < c1; ++gi) {
                const int scr_s = slot_of_mg[gi];
                const Exl3Mat& gm = impl_->scratch.gm[(size_t) scr_s];
                const Exl3Mat& um = impl_->scratch.um[(size_t) scr_s];
                const Exl3Mat& dm = impl_->scratch.dm[(size_t) scr_s];
                rate_gu |= exl3_native_rate_bit(gm.bits, gm.frac, b8) |
                           exl3_native_rate_bit(um.bits, um.frac, b8);
                rate_d  |= exl3_native_rate_bit(dm.bits, dm.frac, b8);
                int rem = mg[gi].count, at = mg[gi].first_route;
                while (rem > 0) {
                    const int cnt = std::min(rem, max_w);
                    sub_g[n_sub] = gm;
                    sub_u[n_sub] = um;
                    sub_d[n_sub] = dm;
                    sub_first[n_sub] = chunk_routes;
                    sub_rows[n_sub] = cnt;
                    ++n_sub;
                    widest = std::max(widest, cnt);
                    for (int q = 0; q < cnt; ++q) {
                        const int orig_r = miss_routes_order[at + q];
                        sub_in[chunk_routes] = orig_r / k;
                        sub_dest[chunk_routes] = orig_r;
                        ++chunk_routes;
                    }
                    at += cnt;
                    rem -= cnt;
                }
            }

            uint8_t* h_base = p2p.miss_plan_host + (size_t) layer * p2p.miss_plan_stride;
            uint8_t* d_base = p2p.miss_plan_dev + (size_t) layer * p2p.miss_plan_stride;
            const size_t b_mat = (size_t) n_sub * sizeof(Exl3Mat);
            const size_t b_grp = (size_t) n_sub * sizeof(int);
            const size_t b_rt  = (size_t) chunk_routes * sizeof(int);
            const size_t total_b = 3 * b_mat + 2 * b_grp + 2 * b_rt;
            if (total_b > p2p.miss_plan_stride)
                throw std::runtime_error("exl3: P2P miss plan overflow");
            std::memcpy(h_base, sub_g, b_mat);
            std::memcpy(h_base + b_mat, sub_u, b_mat);
            std::memcpy(h_base + 2 * b_mat, sub_d, b_mat);
            std::memcpy(h_base + 3 * b_mat, sub_first, b_grp);
            std::memcpy(h_base + 3 * b_mat + b_grp, sub_rows, b_grp);
            std::memcpy(h_base + 3 * b_mat + 2 * b_grp, sub_in, b_rt);
            std::memcpy(h_base + 3 * b_mat + 2 * b_grp + b_rt, sub_dest, b_rt);
            if (cudaMemcpyAsync(d_base, h_base, total_b, cudaMemcpyHostToDevice, st) != cudaSuccess)
                throw std::runtime_error("exl3: P2P miss plan H2D failed");

            exl3_p2p_launch_miss_grouped(
                (const Exl3Mat*) d_base,
                (const Exl3Mat*) (d_base + b_mat),
                (const Exl3Mat*) (d_base + 2 * b_mat),
                (const int*) (d_base + 3 * b_mat),
                (const int*) (d_base + 3 * b_mat + b_grp),
                (const int*) (d_base + 3 * b_mat + 2 * b_grp),
                (const int*) (d_base + 3 * b_mat + 2 * b_grp + b_rt),
                n_sub, chunk_routes, widest, rate_gu, rate_d, b8,
                d_x16_l, n, ff,
                parts16_uncached,
                p2p.d_prim_blk_cnt.p + layer,
                final_chunk && !nc ? prim_done_uncached : p2p.d_dummy_done.p,
                win_gen, (void*) st, *impl_->workspace);
            if (cudaGetLastError() != cudaSuccess)
                throw std::runtime_error("exl3: P2P miss FFN launch failed");

            for (int gi = c0; gi < c1; ++gi) {
                if (cudaEventRecord(impl_->scratch.used[(size_t) slot_of_mg[gi]], st) != cudaSuccess)
                    throw std::runtime_error("exl3: P2P scratch slot event record failed");
            }
        }
        if (nc) {
            job.finish();
            scatter_cpu_misses<<<dim3((n + 255) / 256, nc), 256, 0, st>>>(
                p2p.cpu_out.device + out_off, parts16_uncached, dest, n);
            if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("P2P CPU scatter failed");
            signal_p2p_primary_done_kernel<<<1, 1, 0, st>>>(prim_done_uncached, win_gen, nullptr);
            if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("P2P CPU signal failed");
        }
        (void) cudaStreamQuery(st);
        return true;
    } catch (const std::exception& e) {
        (void) cudaStreamSynchronize(impl_->compute_stream);
        (void) cudaStreamSynchronize(impl_->work_stream);
        std::fill(p2p.scratch_slot_layer.begin(), p2p.scratch_slot_layer.end(), -1);
        p2p.pending_promos.clear();
        std::fprintf(stderr, "exl3 p2p_misses(layer=%d): %s\n", layer, e.what());
        return false;
    }
}

void Exl3ExpertStream::verify_graph_check(int layer, const float* x, const int32_t* ids, int tokens, int k) {
    if (!impl_->verify_graph || !impl_->verify_graph->check) return;
    auto& v = *impl_->verify_graph;
    v.host_active = false;
    if (!run_multi(layer, x, ids, tokens, k, v.reference.host, nullptr))
        throw std::runtime_error("exl3: verify check oracle failed");
    v.host_active = true;
    const auto started = std::chrono::steady_clock::now();
    while (!*(volatile uint32_t*) (v.completed.host + layer)) {
        if (std::chrono::steady_clock::now() - started > std::chrono::seconds(10))
            throw std::runtime_error("exl3: verify check completion timeout");
        std::this_thread::yield();
    }
    const size_t elements = (size_t) tokens * k * impl_->n_embd;
    if (cudaMemcpyAsync(v.actual.host, v.graph_out, elements * sizeof(float), cudaMemcpyDeviceToHost,
                        impl_->compute_stream) != cudaSuccess || cudaStreamSynchronize(impl_->compute_stream) != cudaSuccess)
        throw std::runtime_error("exl3: verify check readback failed");
    const auto& rec = v.record.host[layer];
    for (int r = 0; r < tokens * k; ++r) if (rec.hit[r]) {
        const size_t base = (size_t) r * impl_->n_embd;
        if (std::memcmp(v.reference.host + base, v.actual.host + base, impl_->n_embd * sizeof(float))) {
            int different = 0; float worst = 0;
            for (int i = 0; i < impl_->n_embd; ++i) {
                different += v.reference.host[base+i] != v.actual.host[base+i];
                worst = std::max(worst, std::abs(v.reference.host[base+i] - v.actual.host[base+i]));
            }
            std::fprintf(stderr, "exl3 verify check: L%d T%d row%d expert%d differs in %d lanes maxabs=%g\n",
                         layer, tokens, r, ids[r], different, worst);
            throw std::runtime_error("exl3: graph hit differs from host oracle");
        }
        ++v.checked_rows;
    }
}

bool Exl3ExpertStream::run(int layer, const float* x_f32, const int* ids, int k, float* out, void* stream,
                            uint8_t* cpu_rows) {
    return run_single_impl(layer, x_f32, ids, k, out, stream, cpu_rows, false);
}

bool Exl3ExpertStream::run_decode_device(int layer, const float* x_device, const int* ids, int k,
                                        float* out_device, void* stream, uint8_t* cpu_rows) {
    if (!impl_->primary_pack || !impl_->pinned_plan || k > impl_->pinned_plan_capacity) return false;
    return run_single_impl(layer, x_device, ids, k, out_device, stream, cpu_rows, true);
}

void Exl3ExpertStream::enable_decode_handoff(int k, int max_tokens) {
    if (max_tokens < 1 || max_tokens > 8 || k < 1 || k > 64 / max_tokens)
        throw std::invalid_argument("exl3: invalid handoff capacity");
    const bool small_m = impl_->small_m;
    enable_verify_graph(max_tokens, k);

    if (max_tokens > 1) impl_->small_m = small_m;
    auto& v = *impl_->verify_graph;
    if (v.max_tokens != max_tokens || v.k != k) throw std::invalid_argument("exl3: incompatible handoff capacity");
    if (v.decode_ready) return;
    v.decode_x.allocate((size_t) max_tokens * impl_->n_embd);
    v.decode_ids.allocate(max_tokens * k);
    if (max_tokens > 1) v.decode_weights.allocate(max_tokens * k);
    v.decode_seq.allocate(impl_->n_layers);
    v.decode_done.allocate(impl_->n_layers);
    v.decode_abort.allocate(1);
    if (cudaEventCreateWithFlags(&v.decode_ready, cudaEventDisableTiming) != cudaSuccess)
        throw std::runtime_error("exl3: decode handoff event allocation failed");
}

void Exl3ExpertStream::prepare_decode_handoff_t1() {
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    if (!impl_->verify_graph || !impl_->verify_graph->decode_ready || impl_->verify_graph->host_active)
        throw std::runtime_error("exl3: T1 handoff preparation needs an idle frame");
    impl_->small_m = false;
}

void Exl3ExpertStream::decode_handoff(int layer, const float* x, const int32_t* ids, int k,
                                     float* out, void* stream, const int32_t*& host_ids,
                                     const float*& host_x, const uint8_t*& hits) {
    auto& v = *impl_->verify_graph;
    if (!v.decode_ready || v.host_active) throw std::runtime_error("exl3: overlapping decode handoff");

    const uint32_t ring = ++v.decode_ring;
    verify_graph_publish(layer, x, ids, 1, k, v.decode_x.device, v.decode_ids.device,
                         v.decode_seq.device + layer, ring, stream);
    if (cudaEventRecord(v.decode_ready, (cudaStream_t) stream) != cudaSuccess)
        throw std::runtime_error("exl3: decode publication event failed");
    verify_graph_hits(layer, x, ids, 1, k, out, ring, stream);
    const auto started = std::chrono::steady_clock::now();
    while (*(volatile uint32_t*) (v.decode_seq.host + layer) != ring) {

        const auto status = cudaEventQuery(v.decode_ready);
        if (status != cudaSuccess && status != cudaErrorNotReady)
            throw std::runtime_error("exl3: decode publication failed");
        if (std::chrono::steady_clock::now() - started > std::chrono::seconds(30))
            throw std::runtime_error("exl3: decode publication timeout");
        std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    verify_graph_begin_host(layer);
    host_ids = v.record.host[layer].ids;
    host_x = v.decode_x.host;
    hits = v.record.host[layer].hit;
}

void Exl3ExpertStream::enqueue_decode_handoff(int layer, const float* x, const int32_t* ids, int k,
                                             float* out, uint32_t ring, void* stream,
                                             int tokens, const float* weights) {
    auto& v = *impl_->verify_graph;
    if (!v.decode_ready || ring == 0 || layer < impl_->layer_lo || layer >= impl_->layer_hi ||
        v.layer_ff[layer] == 0 || !x || !ids || !out || tokens < 1 || tokens > v.max_tokens ||
        k != v.k || (tokens > 1 && !weights))
        throw std::invalid_argument("exl3: invalid decode handoff publication");
    verify_graph_publish(layer, x, ids, tokens, k, v.decode_x.device, v.decode_ids.device,
                         v.decode_seq.device + layer, ring, stream, weights);
    verify_graph_hits(layer, x, ids, tokens, k, out, ring, stream);
    decode_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(v.decode_done.device + layer,
                                                        v.decode_abort.device, v.skip.p, ring);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("exl3: decode enqueue failed");
}

void Exl3ExpertStream::collect_decode_handoff(int layer, uint32_t ring, void* poll_stream,
                                             const int32_t*& ids, const float*& x, const uint8_t*& hits,
                                             int* tokens, const float** weights) {
    auto& v = *impl_->verify_graph;
    const auto started = std::chrono::steady_clock::now();
    while (*(volatile uint32_t*) (v.decode_seq.host + layer) != ring) {
        if (*(volatile uint32_t*) v.decode_abort.host) throw std::runtime_error("exl3: decode handoff aborted");
        const auto status = cudaStreamQuery((cudaStream_t) poll_stream);
        if (status != cudaSuccess && status != cudaErrorNotReady)
            throw std::runtime_error("exl3: decode producer failed");
        if (std::chrono::steady_clock::now() - started > std::chrono::seconds(30))
            throw std::runtime_error("exl3: decode producer timeout");
        std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const int rows = v.record.host[layer].routes;
    if (rows < v.k || rows % v.k || rows > v.max_tokens * v.k)
        throw std::runtime_error("exl3: invalid handoff record");
    if (rows == v.k) verify_graph_begin_host(layer);
    else {

        const auto& rec = v.record.host[layer];
        bool any_hit = false;
        for (int r = 0; r < rows; ++r) any_hit |= rec.hit[r] != 0;
        if (any_hit) {
            verify_graph_begin_host(layer);
            ++v.window_layers;
            v.window_hit_routes += rec.routes - rec.misses;
            v.window_miss_routes += rec.misses;
            v.window_all_hit_layers += rec.misses == 0;
        } else {
            ++v.layers; v.miss_routes += rows;
        }
    }
    if (tokens) *tokens = rows / v.k;
    if (weights) *weights = rows > v.k ? v.decode_weights.host : nullptr;
    ids = v.record.host[layer].ids;
    x = v.decode_x.host;
    hits = v.record.host[layer].hit;
}

void Exl3ExpertStream::complete_decode_handoff(int layer, uint32_t ring, void* service_stream) {
    auto& v = *impl_->verify_graph;
    verify_graph_end_host(layer);
    if (service_stream) {
        decode_complete_kernel<<<1, 1, 0, (cudaStream_t) service_stream>>>(v.decode_done.device + layer, ring);
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("exl3: decode completion failed");
        return;
    }
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile uint32_t*) (v.decode_done.host + layer) = ring;
}

void Exl3ExpertStream::abort_decode_handoff() {

    std::atomic_thread_fence(std::memory_order_release);
    *(volatile uint32_t*) impl_->verify_graph->decode_abort.host = 1;
}

void Exl3ExpertStream::recover_host_service() {

    if (impl_->verify_graph) impl_->verify_graph->host_active = false;
}

bool Exl3ExpertStream::run_single_impl(int layer, const float* x_f32, const int* ids, int k, float* out,
                                      void* stream, uint8_t* cpu_rows, bool device_io) {
    if (k == 0) return true;
    if (k < 0 || k > impl_->max_k || layer < impl_->layer_lo || layer >= impl_->layer_hi ||
        x_f32 == nullptr || ids == nullptr || out == nullptr) return false;

    if (cpu_rows != nullptr && !impl_->cpu_tier) cpu_rows = nullptr;
    if (cpu_rows != nullptr) std::memset(cpu_rows, 0, (size_t) k);
    for (int i = 0; i < k; ++i) if (ids[i] < 0 || ids[i] >= 512) return false;
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < i; ++j)
            if (ids[i] == ids[j]) return device_io ? false : run_multi(layer, x_f32, ids, 1, k, out, stream, cpu_rows);
    const std::lock_guard<std::mutex> run_lock(impl_->run_mu);
    if (impl_->p2p_inline) {
        std::fill(impl_->p2p_inline->scratch_slot_layer.begin(), impl_->p2p_inline->scratch_slot_layer.end(), -1);
        impl_->p2p_inline->pending_promos.clear();
    }
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(impl_->device) != cudaSuccess) return false;
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { (void) cudaSetDevice(previous); }
    } restore{previous};
    try {
    if (stream == nullptr) stream = (void*) impl_->compute_stream;
    cudaStream_t st = (cudaStream_t) stream;
    const long n = impl_->n_embd;
    static const bool timing_env = std::getenv("STRATA_EXL3_TIME") != nullptr;
    const bool timing = timing_env && !device_io;

    static const bool run_stage = strata::core::exl3_flag("STRATA_EXL3_RUN_STAGE", nullptr, false);
    const auto t_call0 = std::chrono::steady_clock::now();
    const auto t_up0 = std::chrono::steady_clock::now();
    if (!device_io && cudaMemcpyAsync(impl_->d_input, x_f32, (size_t) n * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
    f32_to_f16_rows_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(device_io ? x_f32 : impl_->d_input, impl_->d_x, n);

    const int* device_maps[2] = {impl_->d_hit_rows, impl_->d_miss_rows};
    auto dispatch = [&](int pass, const std::vector<Exl3Mat>& g, const std::vector<Exl3Mat>& u,
                        const std::vector<Exl3Mat>& d, const std::vector<int>& destinations, uint16_t* output) {
        if (!device_io) {
            exl3_moe_rows_part(g.data(), u.data(), d.data(), (int) g.size(), impl_->d_x,
                               output, stream, impl_->workspace.get());
            return;
        }
        const int rows = (int) g.size();
        const size_t bytes = (size_t) rows * sizeof(Exl3Mat);
        auto& p = impl_->host_plan[pass];
        auto* base = (uint8_t*) p.allocation;
        std::memcpy(base, g.data(), bytes);
        std::memcpy(base + bytes, u.data(), bytes);
        std::memcpy(base + 2 * bytes, d.data(), bytes);
        std::memset(base + 3 * bytes, 0, (size_t) rows * sizeof(int));
        std::memcpy(base + 3 * bytes + (size_t) rows * sizeof(int), destinations.data(), (size_t) rows * sizeof(int));
        if (cudaMemcpyAsync(p.device, base, 3 * bytes + 2 * (size_t) rows * sizeof(int),
                            cudaMemcpyHostToDevice, st) != cudaSuccess)
            throw std::runtime_error("exl3: decode device plan upload failed");
        const Exl3MoeDevicePlan plan{(const Exl3Mat*) p.device, (const Exl3Mat*) (p.device + bytes),
                                     (const Exl3Mat*) (p.device + 2 * bytes), nullptr, nullptr};
        device_maps[pass] = (const int*) (p.device + 3 * bytes + (size_t) rows * sizeof(int));
        exl3_moe_rows_indexed_device_plan(g.data(), u.data(), d.data(), rows, impl_->d_x,
            (const int*) (p.device + 3 * bytes), output, plan, stream, *impl_->workspace);
    };

    impl_->jobs.clear();
    impl_->ram_pinned.assign((size_t) impl_->ram_slots, 0);

    const int active = (impl_->cache > 0 && layer >= 0 && layer < (int) impl_->layers.size())
        ? impl_->layer_active(layer) : impl_->active;
    auto& gm = impl_->s_gm; auto& um = impl_->s_um; auto& dm = impl_->s_dm;
    auto& hg = impl_->s_hg; auto& hu = impl_->s_hu; auto& hd = impl_->s_hd;
    auto& mg = impl_->s_mg; auto& mu = impl_->s_mu; auto& md = impl_->s_md;
    auto& hrow = impl_->s_hrow; auto& mrow = impl_->s_mrow;
    gm.clear(); um.clear(); dm.clear();
    hg.clear(); hu.clear(); hd.clear();
    mg.clear(); mu.clear(); md.clear();
    hrow.clear(); mrow.clear();
    Impl::Layer* cache = (impl_->cache > 0 && layer >= 0 && layer < (int) impl_->layers.size() &&
                          k <= active) ? &impl_->layers[(size_t) layer] : nullptr;
    impl_->cur_layer = layer;
    if (device_io) {

        const int ff = ((size_t) layer < impl_->layer_ff_cache.size() && impl_->layer_ff_cache[(size_t) layer] > 0)
            ? impl_->layer_ff_cache[(size_t) layer]
            : impl_->model->linear(impl_->expert_base(layer, ids[0]) + "gate_proj").out();
        impl_->workspace->reserve_runtime_scratch(k, (int) n, ff, (int) n);
    }
    if (cache != nullptr) {
        if (!verify_graph_host_active()) impl_->observe_frequency(layer, ids, k);
        auto score = impl_->slot_scores(*cache);
        hg.reserve((size_t) k); hu.reserve((size_t) k); hd.reserve((size_t) k);
        mg.reserve((size_t) k); mu.reserve((size_t) k); md.reserve((size_t) k);
        hrow.reserve((size_t) k); mrow.reserve((size_t) k);
        for (int i = 0; i < k; ++i) {
            const int e = ids[i];
            int s = cache->find_slot(e);
            const bool resident = s >= 0;
            if (resident) {
                ++impl_->hits;
            } else if (impl_->admission_excluded(layer, e)) {

                ++impl_->misses;
                ++impl_->own_excl;
                mrow.push_back(i);
                impl_->prepare_expert(impl_->scratch, i, e);
                mg.push_back(impl_->scratch.gm[(size_t) i]);
                mu.push_back(impl_->scratch.um[(size_t) i]);
                md.push_back(impl_->scratch.dm[(size_t) i]);
                continue;
            } else {
                ++impl_->misses;

                if (cpu_rows != nullptr && cache->filled >= active) {
                    static const int cpu_cap = [] {
                        const char* v = std::getenv("STRATA_EXL3_CPU_MAX_PER_CALL");
                        return (v != nullptr && std::atoi(v) > 0) ? std::atoi(v) : 0;
                    }();
                    int refused = 0;
                    for (int q = 0; q < i; ++q) refused += cpu_rows[q] != 0;
                    if (cpu_cap == 0 || refused < cpu_cap) {
                        cpu_rows[i] = 1;
                        ++impl_->cpu_refused;
                        continue;
                    }
                }
                if (cache->filled < active) {
                    s = cache->filled++;
                } else {
                    s = -1;
                    if (!verify_graph_host_active() && !impl_->frequency_policy) {
                        s = (int) (std::min_element(cache->tick.begin(), cache->tick.begin() + active) -
                                   cache->tick.begin());
                    }
                    for (int candidate = 0; (verify_graph_host_active() || impl_->frequency_policy) && candidate < active; ++candidate) {
                        bool pinned = false;

                        for (int q = 0; q < k; ++q) {
                            pinned |= cache->find_slot(ids[q]) == candidate;
                        }
                        if (verify_graph_host_active()) {
                            const auto& rec = impl_->verify_graph->record.host[layer];
                            for (int q = 0; q < rec.routes; ++q) if (rec.hit[q]) {
                                pinned |= cache->find_slot(rec.ids[q]) == candidate;
                            }
                        }

                        if (!pinned && impl_->prefer_victim(*cache, score, candidate, s, impl_->frequency_policy)) s = candidate;
                    }
                    if (s < 0) throw std::runtime_error("exl3: no unpinned decode admission slot");
                    (void) cache->evict_slot(s);
                }
                impl_->prepare_expert(*cache, s, e);
                cache->assign_slot(e, s);
                if (impl_->frequency_policy) score[s] = cache->frequency.count[e];
            }
            cache->tick[(size_t) s] = ++cache->clock;
            if (resident) {
                hrow.push_back(i);
                hg.push_back(cache->gm[(size_t) s]); hu.push_back(cache->um[(size_t) s]); hd.push_back(cache->dm[(size_t) s]);
            } else {
                mrow.push_back(i);
                mg.push_back(cache->gm[(size_t) s]); mu.push_back(cache->um[(size_t) s]); md.push_back(cache->dm[(size_t) s]);
            }
        }
    } else {
        gm.resize((size_t) k); um.resize((size_t) k); dm.resize((size_t) k);
        for (int i = 0; i < k; ++i) {
            impl_->prepare_expert(impl_->scratch, i, ids[i]);
            gm[(size_t) i] = impl_->scratch.gm[(size_t) i];
            um[(size_t) i] = impl_->scratch.um[(size_t) i];
            dm[(size_t) i] = impl_->scratch.dm[(size_t) i];
        }

        impl_->stage_parallel(run_stage || device_io);

        if (!impl_->jobs.empty() &&
            (cudaEventRecord(impl_->stage_done, impl_->work_stream) != cudaSuccess ||
             cudaStreamWaitEvent(st, impl_->stage_done, 0) != cudaSuccess))
            throw std::runtime_error("exl3: expert upload event failed");
        if (device_io) {
            auto& identity = impl_->s_identity;
            identity.resize((size_t) k);
            for (int i = 0; i < k; ++i) identity[(size_t) i] = i;
            dispatch(0, gm, um, dm, identity, impl_->d_rows);
        } else {
            exl3_moe_rows(gm.data(), um.data(), dm.data(), ids, k, impl_->d_x, impl_->d_rows, stream, impl_->workspace.get());
        }

        impl_->jobs.clear();
    }

    if (!hrow.empty())
        dispatch(0, hg, hu, hd, hrow, impl_->d_hit);
    impl_->stage_parallel(run_stage || device_io);
    const auto t_up1 = std::chrono::steady_clock::now();

    if (!impl_->jobs.empty()) {
        (void) cudaEventRecord(impl_->stage_done, impl_->work_stream);
        (void) cudaStreamWaitEvent(st, impl_->stage_done, 0);
    }
    if (!mrow.empty()) {
        if (!device_io) {
            (void) cudaMemcpyAsync(impl_->d_hit_rows, hrow.data(), hrow.size() * sizeof(int), cudaMemcpyHostToDevice, st);
            (void) cudaMemcpyAsync(impl_->d_miss_rows, mrow.data(), mrow.size() * sizeof(int), cudaMemcpyHostToDevice, st);
        }
        dispatch(1, mg, mu, md, mrow, impl_->d_miss);
        exl3_rows_scatter(impl_->d_hit, device_maps[0], (int) hrow.size(), impl_->d_miss, device_maps[1],
                          (int) mrow.size(), (int) n, impl_->d_rows, stream);
    } else if (!hrow.empty()) {
        if (!device_io)
            (void) cudaMemcpyAsync(impl_->d_hit_rows, hrow.data(), hrow.size() * sizeof(int), cudaMemcpyHostToDevice, st);
        exl3_rows_scatter(impl_->d_hit, device_maps[0], (int) hrow.size(), nullptr, nullptr, 0, (int) n,
                          impl_->d_rows, stream);
    }
    const auto t_ffn1 = std::chrono::steady_clock::now();
    if (device_io && cpu_rows) for (int i = 0; i < k; ++i) if (cpu_rows[i])
        if (cudaMemsetAsync(impl_->d_rows + (size_t) i * n, 0, (size_t) n * sizeof(uint16_t), st) != cudaSuccess)
            throw std::runtime_error("exl3: cannot clear CPU-refused device row");
    f16_to_f32_rows_kernel<<<(unsigned)((n * k + 255) / 256), 256, 0, st>>>(impl_->d_rows, device_io ? out : impl_->d_out, n * k);
    if (device_io) return cudaGetLastError() == cudaSuccess;
    if (cudaMemcpyAsync(out, impl_->d_out, (size_t) n * k * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
    const cudaError_t se = cudaStreamSynchronize(st);

    if (impl_->work_stream != nullptr && !impl_->jobs.empty())
        (void) cudaStreamSynchronize(impl_->work_stream);
    if (se != cudaSuccess) std::fprintf(stderr, "exl3 stream run(layer=%d): %s\n", layer, cudaGetErrorString(se));

    if (cpu_rows != nullptr)
        for (int i = 0; i < k; ++i)
            if (cpu_rows[i] != 0) std::memset(out + (size_t) i * n, 0, (size_t) n * sizeof(float));
    if (timing) {
        const auto t_d2h1 = std::chrono::steady_clock::now();
        impl_->up_ms += std::chrono::duration<double, std::milli>(t_up1 - t_up0).count();
        impl_->ffn_ms += std::chrono::duration<double, std::milli>(t_ffn1 - t_up1).count();
        impl_->d2h_ms += std::chrono::duration<double, std::milli>(t_d2h1 - t_ffn1).count();
        impl_->call_ms += std::chrono::duration<double, std::milli>(t_d2h1 - t_call0).count();
        if (layer == impl_->n_layers - 1) {
            const long long uses = impl_->hits + impl_->misses;
            std::fprintf(stderr, "exl3 stream: %lld experts, %.1f%% cached, cpu %lld, host %.1f%% (%lld reads) | "
                                 "upload %.1f ms, ffn %.1f ms, d2h %.1f ms, pool %.1f ms per token\n", uses,
                         100.0 * (double) impl_->hits / (double) std::max<long long>(uses, 1),
                         impl_->cpu_refused,
                         100.0 * (double) impl_->ram_hits / (double) std::max<long long>(impl_->ram_hits + impl_->ram_misses, 1),
                         impl_->ram_misses, impl_->up_ms, impl_->ffn_ms, impl_->d2h_ms, impl_->call_ms);
            impl_->hits = impl_->misses = 0;
            impl_->cpu_refused = 0;
            impl_->ram_hits = impl_->ram_misses = 0;
            impl_->up_ms = impl_->ffn_ms = impl_->d2h_ms = impl_->call_ms = 0;
        }
    }
    return se == cudaSuccess;
    } catch (const std::exception& error) {
        (void) cudaStreamSynchronize(stream ? (cudaStream_t) stream : impl_->compute_stream);
        (void) cudaStreamSynchronize(impl_->work_stream);
        for (auto& layer_cache : impl_->layers) { layer_cache.clear_map(); layer_cache.filled = 0; }
        for (auto& layer_cache : impl_->ram_layers) { layer_cache.clear_map(); layer_cache.filled = 0; }
        std::fprintf(stderr, "exl3 stream(layer=%d): %s\n", layer, error.what());
        return false;
    }
}

bool Exl3ExpertStream::run_multi(int layer, const float* x_f32, const int32_t* ids, int tokens, int k,
                                float* out, void* stream, uint8_t* cpu_rows) {
    return run_multi_impl(layer, x_f32, ids, tokens, k, out, stream, false, cpu_rows, false, nullptr, false);
}

bool Exl3ExpertStream::batch_cold_armed() const { return impl_ != nullptr && impl_->batch_cold_scratch; }

void Exl3ExpertStream::configure_batch_cold_scratch(bool interleaved_drafts, int routed_k) {
    if (!impl_) return;
    impl_->batch_mtp_interleaved = interleaved_drafts;
    if (!impl_->batch_cold_scratch) return;
    if (!impl_->batch_cold_tokens_explicit)
        impl_->batch_cold_tokens = 2;
    if (routed_k >= 1 && routed_k <= impl_->max_k) {
        const int want = std::max(32, 8 * routed_k);
        const int have = (int) impl_->scratch.g.size();
        if (want > have) {
            size_t one = 0, free_b = 0, total_b = 0;
            for (const std::vector<Impl::Slot>* v : {&impl_->scratch.g, &impl_->scratch.u, &impl_->scratch.d})
                if (!v->empty()) one += (*v)[0].trb + (*v)[0].suhb + (*v)[0].svhb;
            (void) cudaMemGetInfo(&free_b, &total_b);
            if (one > 0 && free_b > (size_t) (want - have) * one + (256u << 20)) {
                if (impl_->grow_scratch(want, nullptr))
                    std::fprintf(stderr, "exl3 batch cold scratch: pool topped up to %d expert slots (%.0f MiB) for 8 rows x k=%d (protecting >%d rows)\n",
                                 want, double(want) * double(one) / 1048576.0, routed_k, impl_->batch_cold_tokens);
                else
                    impl_->batch_cold_scratch = false;
            }
        }
    }
}

bool Exl3ExpertStream::cold_adapt_enabled() const {
    return impl_ != nullptr && (impl_->cold_adapt || impl_->smart_hybrid);
}

float Exl3ExpertStream::expert_frequency(int layer, int expert) const {
    if (!impl_ || layer < 0 || layer >= (int) impl_->layers.size() || expert < 0 || expert >= 512) return 0.f;
    return impl_->layers[(size_t) layer].frequency.count[(size_t) expert];
}

void Exl3ExpertStream::observe_decode_window(int layer, const int32_t* ids, int tokens, int k, float* min_res_freq) {
    if (min_res_freq) *min_res_freq = 0.f;
    if (!impl_ || (!impl_->frequency_policy && !impl_->smart_hybrid) || !ids || tokens <= 0 || k <= 0 ||
        layer < impl_->layer_lo || layer >= impl_->layer_hi || layer >= (int) impl_->layers.size())
        return;
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    Impl::Layer& lay = impl_->layers[(size_t) layer];
    const uint32_t ev = impl_->smart_hybrid ? 64u : impl_->frequency_every;
    const float dec = impl_->smart_hybrid ? 0.5f : impl_->frequency_decay;
    if (++lay.frequency.windows % ev == 0)
        for (auto& c : lay.frequency.count) c *= dec;
    for (int t = 0; t < tokens; ++t) {
        const float w = (t == 0) ? 1.0f : (t == 1 ? 0.5f : 0.25f);
        for (int j = 0; j < k; ++j) {
            const int e = ids[t * k + j];
            if (e >= 0 && e < (int) lay.frequency.count.size()) lay.frequency.count[(size_t) e] += w;
        }
    }
    impl_->pre_observed_layer = layer;
    if (min_res_freq) {
        if (impl_->smart_hybrid && !impl_->cold_adapt) {
            static const float hot_th = [] {
                const char* v = std::getenv("STRATA_EXL3_SMART_HOT_TH");
                return v && v[0] ? std::strtof(v, nullptr) : 1.75f;
            }();
            *min_res_freq = hot_th;
            return;
        }
        const int act = impl_->layer_active(layer);
        if (lay.filled >= act && act > 0) {
            float mn = 1e30f;
            const int lim = std::min(act, (int) lay.expert_of.size());
            for (int s = 0; s < lim; ++s) {
                const int e = lay.expert_of[(size_t) s];
                if ((unsigned) e < (unsigned) lay.frequency.count.size())
                    mn = std::min(mn, lay.frequency.count[(size_t) e]);
            }
            *min_res_freq = mn < 1e29f ? mn : 0.f;
        }
    }
}

void Exl3ExpertStream::classify(int layer, const int32_t* ids, int tokens, int k, uint8_t* flags) const
{

    if (flags == nullptr || tokens <= 0 || k <= 0) return;
    const int64_t routes = (int64_t) tokens * k;
    if (routes <= 0 || routes > (1 << 20)) return;
    std::memset(flags, 0, (size_t) routes);
    if (!impl_->cpu_tier) return;
    const int active = impl_->active;
    const bool single = tokens == 1;
    const bool layer_ok = layer >= impl_->layer_lo && layer < impl_->layer_hi &&
                          layer >= 0 && layer < (int) impl_->layers.size();
    const Impl::Layer* cache = (impl_->cache > 0 && layer_ok && (!single || k <= active))
                                   ? &impl_->layers[(size_t) layer] : nullptr;
    if (cache == nullptr) return;
    static const int cpu_cap = [] {
        const char* v = std::getenv("STRATA_EXL3_CPU_MAX_PER_CALL");
        return (v != nullptr && std::atoi(v) > 0) ? std::atoi(v) : 0;
    }();
    if (single)
    {
        int fill_room = active - cache->filled;
        int refused = 0;
        std::vector<int> admitted;
        admitted.reserve((size_t) k);
        for (int i = 0; i < k; ++i)
        {
            const int e = ids[i];
            const bool resident = cache->has_expert(e) ||
                                  std::find(admitted.begin(), admitted.end(), e) != admitted.end();
            if (resident || impl_->admission_excluded(layer, e)) continue;
            if (fill_room > 0) { --fill_room; admitted.push_back(e); continue; }
            if (cpu_cap > 0 && refused + 1 > cpu_cap) continue;
            flags[i] = 1;
            ++refused;
        }
        return;
    }

    std::vector<int> present;
    present.reserve((size_t) routes);
    for (int64_t i = 0; i < routes; ++i)
        if (std::find(present.begin(), present.end(), ids[i]) == present.end())
            present.push_back(ids[i]);
    std::sort(present.begin(), present.end());
    int fill_room = active - cache->filled;
    int refused_routes = 0;
    for (int e : present)
    {
        if (cache->has_expert(e) || impl_->admission_excluded(layer, e)) continue;
        if (fill_room > 0) { --fill_room; continue; }
        int rows = 0;
        for (int64_t i = 0; i < routes; ++i) rows += ids[i] == e;
        if (cpu_cap > 0 && refused_routes + rows > cpu_cap) continue;
        refused_routes += rows;
        for (int64_t i = 0; i < routes; ++i)
            if (ids[i] == e) flags[i] = 1;
    }
}

bool Exl3ExpertStream::run_device(int layer, const float* x_f32, const int32_t* ids, int tokens, int k,
                                 float* out, void* stream, const uint8_t* skip) {
    return run_multi_impl(layer, x_f32, ids, tokens, k, out, stream, true, nullptr, false, skip, false);
}

bool Exl3ExpertStream::run_multi_complement(int layer, const float* x_f32, const int32_t* ids,
                                          int tokens, int k, float* out, void* stream, const uint8_t* cpu_skip) {
    return run_multi_impl(layer, x_f32, ids, tokens, k, out, stream, false, nullptr, true, cpu_skip, false);
}

bool Exl3ExpertStream::window_complement_device_ready(int tokens, int k) const {

    return impl_ != nullptr && impl_->primary_pack && impl_->pinned_plan &&
           tokens > 0 && k > 0 && (int64_t) tokens * k <= impl_->pinned_plan_capacity;
}

bool Exl3ExpertStream::run_multi_complement_device(int layer, const float* x_device, const int32_t* ids,
                                                   int tokens, int k, float* out_device, void* stream,
                                                   const uint8_t* cpu_skip) {
    if (!window_complement_device_ready(tokens, k)) return false;
    return run_multi_impl(layer, x_device, ids, tokens, k, out_device, stream, true, nullptr, true,
                          cpu_skip, true);
}

bool Exl3ExpertStream::run_multi_complement_p2p(int layer, const uint16_t* x16_uncached, const int32_t* ids,
                                                int tokens, int k, uint16_t* parts16_uncached,
                                                uint32_t* prim_done_uncached, uint32_t win_gen,
                                                uint32_t* empty_peer_done_uncached) {
    if (!window_complement_device_ready(tokens, k) || !prim_done_uncached) return false;
    return run_multi_impl(layer, nullptr, ids, tokens, k, nullptr, nullptr, true, nullptr, true,
                          nullptr, true, true, x16_uncached, parts16_uncached,
                          prim_done_uncached, win_gen, empty_peer_done_uncached);
}

bool Exl3ExpertStream::run_multi_impl(int layer, const float* x_f32, const int32_t* ids, int tokens, int k,
                                     float* out, void* stream, bool device_io, uint8_t* cpu_rows, bool skip_owned,
                                     const uint8_t* cpu_skip, bool window_device,
                                     bool p2p_async, const uint16_t* p2p_x16_in,
                                     uint16_t* p2p_parts16_out, uint32_t* p2p_prim_done,
                                     uint32_t p2p_gen, uint32_t* p2p_empty_peer_done) {
    if (tokens == 0) return true;
    const bool io_ok = p2p_async ? (p2p_x16_in != nullptr && p2p_parts16_out != nullptr)
                                 : (x_f32 != nullptr && out != nullptr);
    if (tokens < 0 || k <= 0 || k > impl_->max_k || layer < impl_->layer_lo || layer >= impl_->layer_hi ||
        !io_ok || !ids || tokens > INT32_MAX / k) return false;

    if (cpu_rows != nullptr && (!impl_->cpu_tier || device_io)) cpu_rows = nullptr;
    if (cpu_rows != nullptr) std::memset(cpu_rows, 0, (size_t) tokens * (size_t) k);
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    if (impl_->p2p_inline) {
        std::fill(impl_->p2p_inline->scratch_slot_layer.begin(), impl_->p2p_inline->scratch_slot_layer.end(), -1);
        impl_->p2p_inline->pending_promos.clear();
    }
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(impl_->device) != cudaSuccess) return false;
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { (void) cudaSetDevice(previous); }
    } restore{previous};
    const auto st = stream ? (cudaStream_t) stream : impl_->compute_stream;
    const bool timing = impl_->profile[0] != nullptr;
    const auto call_started = std::chrono::steady_clock::now();
    try {
        auto& plan = impl_->route_plan;
        const bool prof = impl_->prof;
        const auto prof_t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        plan.build(ids, tokens, k, 512);
        if (cpu_skip) {

            auto& drop = impl_->tmp_drop;
            drop.assign(plan.experts.size(), 0);
            for (size_t g = 0; g < plan.experts.size(); ++g) {
                const bool skip = cpu_skip[plan.destinations[plan.offsets[g]]] != 0;
                for (int r = plan.offsets[g]; r < plan.offsets[g + 1]; ++r)
                    if ((cpu_skip[plan.destinations[r]] != 0) != skip)
                        throw std::invalid_argument("exl3: CPU skip mask splits an expert group");
                drop[g] = skip;
            }
            plan.drop_groups(drop);
            if (plan.experts.empty()) return true;
        }
        if ((!device_io || window_device) && verify_graph_host_active()) {

            const auto& rec = impl_->verify_graph->record.host[layer];
            auto& drop = impl_->tmp_drop;
            drop.assign(plan.experts.size(), 0);
            for (size_t g = 0; g < plan.experts.size(); ++g)
                for (int r = 0; r < rec.routes; ++r)
                    if (rec.ids[r] == plan.experts[g] && rec.hit[r]) { drop[g] = 1; break; }
            plan.drop_groups(drop);
            if (plan.experts.empty()) return true;
        }
        if (skip_owned && impl_->own_table != nullptr) {
            auto& drop = impl_->tmp_drop;
            drop.assign(plan.experts.size(), 0);
            for (size_t g = 0; g < plan.experts.size(); ++g)
                drop[g] = impl_->owned_elsewhere(layer, plan.experts[g]);
            plan.drop_groups(drop);
            if (plan.experts.empty()) {
                if (p2p_async) {
                    signal_p2p_primary_done_kernel<<<1, 1, 0, st>>>(
                        p2p_prim_done, p2p_gen, p2p_empty_peer_done);
                    if (cudaGetLastError() != cudaSuccess) return false;
                    (void) cudaStreamQuery(st);
                }
                return true;
            }
        }
        if (prof) impl_->prof_plan_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - prof_t0).count();
        constexpr int tile_limit = 4096;
        const int tile = std::min(tokens * k, tile_limit);
        const int n = impl_->n_embd;
        auto& batch = *impl_->multi;
        batch.reserve(tokens, tile, n, !device_io);
        if (!device_io && cudaMemcpyAsync(batch.input.p, x_f32, (size_t) tokens * n * sizeof(float),
                                          cudaMemcpyHostToDevice, st) != cudaSuccess)
            throw std::runtime_error("exl3: multi input upload failed");
        const long input_elements = (long) tokens * n;
        if (p2p_async) {
            copy_uncached_x16_rows_kernel<<<1, 1024, 0, st>>>(p2p_x16_in, batch.x.p, input_elements);
        } else {
            f32_to_f16_rows_kernel<<<(unsigned) ((input_elements + 255) / 256), 256, 0, st>>>(
                device_io ? x_f32 : batch.input.p, batch.x.p, input_elements);
        }

        const bool device_small = device_io && tokens <= 8 &&
            strata::core::exl3_flag("STRATA_EXL3_DEVICE_SMALL_M", nullptr, false);

        const bool small_m_on = impl_->small_m && (!device_io || device_small || window_device) &&
                                (impl_->own_table == nullptr || skip_owned || (device_small && cpu_skip)) &&
                                std::min(tile, tokens * k) <= impl_->small_m_envelope;
        if (impl_->small_m_trace)
            std::fprintf(stderr, "smtrace call layer=%d tokens=%d k=%d groups=%zu small_m_on=%d\n",
                         layer, tokens, k, plan.experts.size(), (int) small_m_on);
        impl_->cur_layer = layer;
        auto* cache = impl_->cache > 0 ? &impl_->layers[(size_t) layer] : nullptr;

        const bool batch_cold = cache != nullptr && impl_->batch_cold_scratch;
        const bool batch_select = batch_cold && tokens > impl_->batch_cold_tokens;
        const bool frequency_selection = batch_select ||
            (impl_->frequency_policy && (!device_io || impl_->frequency_prefill || window_device));
        if (cache && batch_cold && !impl_->frequency_policy) {

            if (!device_io && impl_->pre_observed_layer == layer) impl_->pre_observed_layer = -1;
            impl_->observe_batch(*cache, ids, tokens, k);
        } else if (cache && impl_->frequency_policy) {
            bool observed = false;
            if (!device_io && impl_->pre_observed_layer == layer) {
                impl_->pre_observed_layer = -1;
                observed = true;
            } else if (!device_io && impl_->cold_adapt && !verify_graph_host_active()) {
                if (++cache->frequency.windows % impl_->frequency_every == 0)
                    for (auto& c : cache->frequency.count) c *= impl_->frequency_decay;
                for (int t = 0; t < tokens; ++t) {
                    const float w = (t == 0) ? 1.0f : (t == 1 ? 0.5f : 0.25f);
                    for (int j = 0; j < k; ++j) {
                        const int e = ids[t * k + j];
                        if (e >= 0 && e < (int) cache->frequency.count.size()) cache->frequency.count[(size_t) e] += w;
                    }
                }
                observed = true;
            } else if (impl_->frequency_policy && !verify_graph_host_active()) {
                impl_->observe_frequency(layer, ids, tokens * k, tokens);
                observed = true;
            }
            if (batch_cold && !observed) impl_->observe_batch(*cache, ids, tokens, k);
        }

        const int active = cache ? impl_->layer_active(layer) : impl_->active;
        if (cache && cache->resident_count > 0) {
            const auto prof_t1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            auto& resident = impl_->tmp_resident;
            resident.assign(plan.experts.size(), 0);
            for (size_t g = 0; g < plan.experts.size(); ++g)
                resident[g] = cache->has_expert(plan.experts[g]) ? 1 : 0;
            plan.prioritize_resident(resident);
            if (prof) impl_->prof_plan_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - prof_t1).count();
        }

        if (cpu_rows != nullptr && cache != nullptr) {
            int fill_room = active - cache->filled;
            static const int cpu_cap = [] {
                const char* v = std::getenv("STRATA_EXL3_CPU_MAX_PER_CALL");
                return (v != nullptr && std::atoi(v) > 0) ? std::atoi(v) : 0;
            }();
            int refused_routes = 0;
            auto& drop = impl_->tmp_drop;
            drop.assign(plan.experts.size(), 0);
            bool any = false;
            for (size_t g = 0; g < plan.experts.size(); ++g) {
                const int e = plan.experts[g];
                if (cache->has_expert(e)) continue;
                if (impl_->admission_excluded(layer, e)) continue;
                if (fill_room > 0) { --fill_room; continue; }
                const int rows = plan.offsets[g + 1] - plan.offsets[g];
                if (cpu_cap > 0 && refused_routes + rows > cpu_cap) continue;
                drop[g] = 1;
                refused_routes += rows;
                for (int r = plan.offsets[g]; r < plan.offsets[g + 1]; ++r)
                    cpu_rows[plan.destinations[(size_t) r]] = 1;
                impl_->cpu_refused += rows;
                any = true;
            }
            if (any) plan.drop_groups(drop);
        }
        const int wave_size = cache ? active : impl_->max_k;

        Impl::WaveHost& default_host = impl_->default_host;

        const bool pipeline = device_io && !window_device && impl_->pipe_stage && !device_small;
        auto reserve_host = [&](Impl::WaveHost& bank) {
            bank.input_rows.reserve((size_t) tile);
            bank.route_g.reserve((size_t) tile); bank.route_u.reserve((size_t) tile); bank.route_d.reserve((size_t) tile);
        };
        if (pipeline) for (Impl::WaveHost& bank : impl_->wave_host) reserve_host(bank);
        else reserve_host(default_host);
        auto small_m_take = [&](int pass, long long routes_pass, int groups_pass, int widest) {
            if (!small_m_on) return false;
            if (!impl_->singleton_grouped && tokens < 2) { ++impl_->small_m_stays[0]; return false; }
            if (widest > (impl_->primary_multirow ? impl_->primary_multirow : 6)) { ++impl_->small_m_stays[1]; return false; }
            if (impl_->primary_multirow && widest > 4 && groups_pass >= 1) {
                const char* ng = std::getenv("STRATA_EXL3_NATIVE_GROUPED");
                const char* rn = std::getenv("STRATA_EXL3_RDNA_NATIVE");
                const bool armed = ng && ng[0] != '\0' && ng[0] != '0' && rn && rn[0] == '1';
                int rates[3] = {0, 0, 0}, parts[3] = {0, 0, 0};
                if (!exl3_native_grouped_plan(impl_->sm_gg[pass].data(), impl_->sm_gu[pass].data(),
                                              impl_->sm_gd[pass].data(), groups_pass, widest, armed, true,
                                              rates, parts)) {
                    ++impl_->small_m_stays[1];
                    return false;
                }
            }
            const double min_reuse = impl_->singleton_grouped ? 1.0 : 1.2;
            if (groups_pass < 1 || (double) routes_pass / (double) groups_pass < min_reuse) {
                ++impl_->small_m_stays[2]; return false;
            }
            return true;
        };
        const bool pin_plan=impl_->pinned_plan && (!device_io || device_small || window_device) && tokens*k<=impl_->pinned_plan_capacity;
        const bool pack_primary = impl_->primary_pack && pin_plan;
        auto indexed_entry=[&](int pass,const Exl3Mat* g,const Exl3Mat* u,const Exl3Mat* d,int rows,
                               const int* row_index,const int* host_rows,uint16_t* output) {
            if (pack_primary) {
                auto& p = impl_->host_plan[pass];
                const size_t bytes = (size_t)rows * sizeof(Exl3Mat);
                auto* base = (uint8_t*)p.allocation;
                std::memcpy(base, g, bytes); std::memcpy(base + bytes, u, bytes);
                std::memcpy(base + 2*bytes, d, bytes);
                std::memcpy(base + 3*bytes, host_rows, (size_t)rows * sizeof(int));
                if (cudaMemcpyAsync(p.device, base, 3*bytes + (size_t)rows*sizeof(int),
                                    cudaMemcpyHostToDevice, st) != cudaSuccess)
                    throw std::runtime_error("exl3: packed primary plan upload failed");
                const Exl3MoeDevicePlan plan{(const Exl3Mat*)p.device,
                    (const Exl3Mat*)(p.device + bytes), (const Exl3Mat*)(p.device + 2*bytes), nullptr, nullptr};
                exl3_moe_rows_indexed_device_plan(g,u,d,rows,batch.x.p,
                    (const int*)(p.device + 3*bytes),output,plan,(void*)st,*impl_->workspace);
                ++impl_->primary_packed_calls; impl_->primary_packed_routes += rows;
                return;
            }
            if(pin_plan) {
                auto& p=impl_->host_plan[pass];const size_t bytes=(size_t)rows*sizeof(Exl3Mat);
                std::memcpy(p.gate,g,bytes);std::memcpy(p.up,u,bytes);std::memcpy(p.down,d,bytes);
                g=p.gate;u=p.up;d=p.down;
            }
            exl3_moe_rows_indexed(g,u,d,rows,batch.x.p,row_index,output,(void*)st,*impl_->workspace);
        };
        auto grouped_entry=[&](int pass,int groups,int rows,const int* row_index,const int* host_rows,uint16_t* output) {
            const Exl3Mat *g=impl_->sm_gg[pass].data(),*u=impl_->sm_gu[pass].data(),*d=impl_->sm_gd[pass].data();
            const int *first=impl_->sm_gfirst[pass].data(),*counts=impl_->sm_grows[pass].data();
            if (pack_primary) {
                auto& p = impl_->host_plan[pass];
                const size_t bytes = (size_t)groups * sizeof(Exl3Mat), table = (size_t)groups * sizeof(int);
                auto* base = (uint8_t*)p.allocation;
                std::memcpy(base,g,bytes); std::memcpy(base+bytes,u,bytes); std::memcpy(base+2*bytes,d,bytes);
                std::memcpy(base+3*bytes,first,table); std::memcpy(base+3*bytes+table,counts,table);
                std::memcpy(base+3*bytes+2*table,host_rows,(size_t)rows*sizeof(int));
                if (cudaMemcpyAsync(p.device,base,3*bytes+2*table+(size_t)rows*sizeof(int),
                                    cudaMemcpyHostToDevice,st) != cudaSuccess)
                    throw std::runtime_error("exl3: packed primary group plan upload failed");
                const Exl3MoeDevicePlan plan{(const Exl3Mat*)p.device,
                    (const Exl3Mat*)(p.device+bytes),(const Exl3Mat*)(p.device+2*bytes),
                    (const int*)(p.device+3*bytes),(const int*)(p.device+3*bytes+table)};
                (void)exl3_moe_rows_grouped_device_plan(g,u,d,first,counts,groups,rows,batch.x.p,
                    (const int*)(p.device+3*bytes+2*table),plan,(void*)st,*impl_->workspace,
                    impl_->primary_multirow!=0,output);
                ++impl_->primary_packed_calls; impl_->primary_packed_routes += rows;
                return;
            }
            if(pin_plan) {
                auto& p=impl_->host_plan[pass];const size_t bytes=(size_t)groups*sizeof(Exl3Mat);
                std::memcpy(p.gate,g,bytes);std::memcpy(p.up,u,bytes);std::memcpy(p.down,d,bytes);
                std::memcpy(p.first,first,(size_t)groups*sizeof(int));std::memcpy(p.rows,counts,(size_t)groups*sizeof(int));
                g=p.gate;u=p.up;d=p.down;first=p.first;counts=p.rows;
            }
            exl3_moe_rows_grouped(g,u,d,first,counts,groups,rows,batch.x.p,row_index,output,
                                   (void*)st,*impl_->workspace,impl_->primary_multirow!=0);
        };

        const bool wave_arm = device_io && !window_device && !device_small && (impl_->wave_sync || impl_->pipe_stage);
        const bool indexed_batch = wave_arm && impl_->prefill_indexed_batch;
        constexpr int indexed_batch_rows = 64;
        if (wave_arm) {
            size_t max_wave_routes = 0;
            int max_group_rows = 0;
            for (size_t first = 0; first < plan.experts.size(); first += (size_t) wave_size) {
                const size_t end = std::min(first + (size_t) wave_size, plan.experts.size());
                max_wave_routes = std::max(max_wave_routes, (size_t) (plan.offsets[end] - plan.offsets[first]));
            }
            for (size_t g = 0; g < plan.experts.size(); ++g)
                max_group_rows = std::max(max_group_rows, std::min(tile, plan.offsets[g + 1] - plan.offsets[g]));
            const int ff = ((size_t) layer < impl_->layer_ff_cache.size() && impl_->layer_ff_cache[(size_t) layer] > 0)
                ? impl_->layer_ff_cache[(size_t) layer]
                : impl_->model->linear(impl_->expert_prefix + std::to_string(layer) +
                                       ".mlp.experts.0.gate_proj").out();
            impl_->workspace->reserve(std::max(1, std::min(15, max_group_rows)), n, ff, n, true);
            if (indexed_batch && (ff == 640 || ff == 512))
                impl_->workspace->reserve_runtime_scratch(std::min(tile, indexed_batch_rows), n, ff, n);
            if (max_group_rows >= 16) {
                impl_->workspace->reserve(max_group_rows, n, ff, n, false);
                impl_->workspace->reserve_group_scratch(max_group_rows, n, ff, n, impl_->wmma_group);
            }
            batch.input_rows.reserve(max_wave_routes);
            batch.destinations.reserve(max_wave_routes);
            auto ensure_wave_pinned = [&](Impl::WaveHost& b) {
                const size_t rwant = std::max<size_t>(max_wave_routes, (size_t) tokens * k);
                if (rwant > b.pinned_routes_cap) {
                    if (b.pinned_routes) { (void) cudaFreeHost(b.pinned_routes); b.pinned_routes = nullptr; }
                    b.pinned_routes_cap = 0;
                    const size_t cap = std::max<size_t>(rwant, 81920);
                    if (cudaHostAlloc((void**) &b.pinned_routes, 2 * cap * sizeof(int), cudaHostAllocDefault) == cudaSuccess)
                        b.pinned_routes_cap = cap;
                    else {
                        (void) cudaGetLastError();
#if defined(_WIN32) && defined(STRATA_USE_HIP)

                        throw std::runtime_error("exl3: pinned route staging failed");
#endif
                    }
                }
                const size_t gwant = 24 * std::max<size_t>(plan.experts.size(), 512);
                if (impl_->expert_batch && impl_->wmma_group && gwant > b.groups_cap) {
                    if (b.pinned_groups) { (void) cudaFreeHost(b.pinned_groups); b.pinned_groups = nullptr; }
                    if (b.dev_groups) { (void) cudaFree(b.dev_groups); b.dev_groups = nullptr; }
                    b.groups_cap = 0;
                    if (cudaHostAlloc((void**) &b.pinned_groups, gwant * sizeof(Exl3Group), cudaHostAllocDefault) == cudaSuccess &&
                        cudaMalloc((void**) &b.dev_groups, gwant * sizeof(Exl3Group)) == cudaSuccess) {
                        b.groups_cap = gwant;
                    } else {
                        (void) cudaGetLastError();
                        if (b.pinned_groups) { (void) cudaFreeHost(b.pinned_groups); b.pinned_groups = nullptr; }
                        if (b.dev_groups) { (void) cudaFree(b.dev_groups); b.dev_groups = nullptr; }
                    }
                }
            };
            if (pipeline) for (auto& b : impl_->wave_host) ensure_wave_pinned(b);
            else ensure_wave_pinned(default_host);
            if (impl_->expert_batch && impl_->wmma_group) {
                impl_->workspace->reserve_expert_batch(24, tile, n, ff, n);

                for (auto& b : impl_->wave_host) b.groups.reserve(24 * plan.experts.size());
                default_host.groups.reserve(24 * plan.experts.size());
            }
            if (impl_->recon_batch) {
                for (auto& b : impl_->wave_host) b.groups.reserve((size_t) impl_->recon_batch_max * plan.experts.size());
                if (!impl_->expert_batch)
                    default_host.groups.reserve((size_t) impl_->recon_batch_max * plan.experts.size());
            }
        }

        struct StreamDrain {
            cudaStream_t stream;
            bool armed = true;
            ~StreamDrain() { if (armed) (void) cudaStreamSynchronize(stream); }
        } drain{st};

        const auto sync_compute = [&]() {
            const auto started = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const cudaError_t se = cudaStreamSynchronize(st);
            if (timing) {
                ++impl_->sync_count;
                impl_->sync_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - started).count();
            }
            return se;
        };
        if (timing && pipeline) {

            const size_t want = (plan.experts.size() + (size_t) wave_size - 1) / (size_t) wave_size * 4;
            while (impl_->pipe_ev.size() < want) {
                cudaEvent_t e = nullptr;
                if (cudaEventCreate(&e) != cudaSuccess) throw std::runtime_error("exl3: pipe profiling event failed");
                impl_->pipe_ev.push_back(e);
            }
        }
        for (size_t first = 0, wave = 0; first < plan.experts.size(); first += (size_t) wave_size, ++wave) {
            const size_t end = std::min(first + (size_t) wave_size, plan.experts.size());
            if (impl_->small_m_trace)
                std::fprintf(stderr, "smtrace wave first=%zu end=%zu routes=%d\n",
                             first, end, plan.offsets[end] - plan.offsets[first]);

            if (pipeline && cudaEventSynchronize(impl_->wave_done[wave & 1]) != cudaSuccess)
                throw std::runtime_error("exl3: wave bank release failed");
            Impl::WaveHost& bank = pipeline ? impl_->wave_host[wave & 1] : default_host;
            auto& gates = bank.gates; auto& ups = bank.ups; auto& downs = bank.downs;
            auto& route_g = bank.route_g; auto& route_u = bank.route_u; auto& route_d = bank.route_d;
            auto& input_rows = bank.input_rows;
            gates.clear(); ups.clear(); downs.clear(); bank.groups.clear(); impl_->jobs.clear();

            impl_->ram_pinned.assign((size_t) impl_->ram_slots, 0);

            auto& pinned = impl_->tmp_pinned;
            pinned.assign(cache ? (size_t) active : 0, 0);
            std::array<float, 512> score{};
            if (cache && frequency_selection) score = impl_->slot_scores(*cache);
            if (cache && verify_graph_host_active()) {

                const auto& rec = impl_->verify_graph->record.host[layer];
                for (int r = 0; r < rec.routes; ++r) if (rec.hit[r]) {
                    const int s = cache->find_slot(rec.ids[r]);
                    if (s < 0) throw std::runtime_error("exl3: graph hit slot was evicted");
                    pinned[(size_t) s] = 1;
                }
            }
            int scratch_slot = 0;

            auto& wave_slots = impl_->tmp_wave_slots;
            wave_slots.assign(pipeline ? end - first : 0, 0);

            auto& recon_done = impl_->tmp_recon_done;
            recon_done.assign(wave_arm && impl_->recon_batch ? end - first : 0, 0);
            auto& wave_scratch = impl_->tmp_wave_scratch;
            if (impl_->own_table != nullptr && pipeline) wave_scratch.assign(end - first, 0);
            else wave_scratch.clear();

            const bool want_split = impl_->overlap_stage && (!device_io || p2p_async) && cache != nullptr &&
                                    !verify_graph_host_active();
            auto& group_hit = impl_->tmp_group_hit;
            group_hit.assign(want_split ? end - first : 0, 0);
            Impl::Blocks* wave_blocks = cache != nullptr ? static_cast<Impl::Blocks*>(cache) : &impl_->scratch;
            const size_t wg_count = end - first;
            if (wave_arm && !want_split && impl_->expert_batch && impl_->wmma_group &&
                !impl_->recon_batch && wg_count > 1) {

                if (cache != nullptr) {
                    for (size_t g = first; g < end; ++g) {
                        if (impl_->admission_excluded(layer, plan.experts[g])) continue;
                        const int hs = cache->find_slot(plan.experts[g]);
                        if (hs >= 0) pinned[(size_t) hs] = 1;
                    }
                }
                auto& rate_key = impl_->tmp_rate_key;
                rate_key.assign(wg_count, 0);
                for (size_t i = 0; i < wg_count; ++i) {
                    Exl3Linear gl, ul, dl;
                    impl_->get_expert_meta(layer, plan.experts[first + i], gl, ul, dl);
                    rate_key[i] = (uint16_t) ((gl.bits << 2) | (gl.frac & 3));
                }
                auto& perm = impl_->tmp_perm;
                perm.resize(wg_count);
                for (size_t i = 0; i < wg_count; ++i) perm[i] = i;
                std::stable_sort(perm.begin(), perm.end(), [&](size_t a, size_t b) {
                    if (rate_key[a] != rate_key[b]) return rate_key[a] < rate_key[b];
                    const int ra = plan.offsets[first + a + 1] - plan.offsets[first + a];
                    const int rb = plan.offsets[first + b + 1] - plan.offsets[first + b];
                    return ra > rb;
                });
                bool sorted_already = true;
                for (size_t i = 0; i < wg_count; ++i) if (perm[i] != i) { sorted_already = false; break; }
                if (!sorted_already) {
                    const int rbase = plan.offsets[first], rend = plan.offsets[end];
                    auto& ne = impl_->tmp_ne; ne.resize(wg_count);
                    auto& noff = impl_->tmp_noff; noff.resize(wg_count + 1);
                    auto& ndest = impl_->tmp_ndest; ndest.resize((size_t) (rend - rbase));
                    int cur = rbase;
                    for (size_t i = 0; i < wg_count; ++i) {
                        const size_t src_i = perm[i];
                        ne[i] = plan.experts[first + src_i];
                        noff[i] = cur;
                        const int s0 = plan.offsets[first + src_i], cnt = plan.offsets[first + src_i + 1] - s0;
                        std::memcpy(ndest.data() + (cur - rbase), plan.destinations.data() + s0,
                                    (size_t) cnt * sizeof(int));
                        cur += cnt;
                    }
                    noff[wg_count] = cur;
                    for (size_t i = 0; i < wg_count; ++i) {
                        plan.experts[first + i] = ne[i];
                        plan.offsets[first + i] = noff[i];
                    }
                    std::memcpy(plan.destinations.data() + rbase, ndest.data(),
                                (size_t) (rend - rbase) * sizeof(int));
                }
            }
            auto& group_job_end = impl_->tmp_group_job_end;
            group_job_end.assign(wave_arm ? wg_count : 0, 0);
            const auto prof_t2 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (size_t group = first; group < end; ++group) {
                const int expert = plan.experts[group];
                if (prof) {
                    const int gr = plan.offsets[group + 1] - plan.offsets[group];
                    ++impl_->prof_row_hist[gr <= 5 ? gr - 1 : gr <= 8 ? 5 : gr <= 15 ? 6 : 7];
                }
                int slot = (int) (group - first);
                Impl::Blocks* blocks = &impl_->scratch;
                const bool own = cache != nullptr && impl_->admission_excluded(layer, expert);
                bool used_cold_scratch = false;
                if (cache && !own) {
                    blocks = cache;
                    const int hit_slot = cache->find_slot(expert);
                    if (hit_slot >= 0) {
                        slot = hit_slot; ++impl_->hits;
                        if (want_split) group_hit[group - first] = 1;
                        pinned[(size_t) slot] = 1;
                        cache->tick[(size_t) slot] = ++cache->clock;
                    }
                    else {
                        ++impl_->misses;
                        if (timing && !cache->evicted.empty())
                            for (const int e : cache->evicted) if (e == expert) { ++impl_->churn_misses; break; }
                        if (cache->filled < active) {
                            slot = cache->filled++;
                            impl_->prepare_expert(*cache, slot, expert, !skip_owned && !verify_graph_host_active());
                            cache->assign_slot(expert, slot);
                            if (frequency_selection) score[slot] = cache->frequency.count[expert];
                            pinned[(size_t) slot] = 1;
                            cache->tick[(size_t) slot] = ++cache->clock;
                        } else {
                            slot = -1;
                            for (int s = 0; s < active; ++s)
                                if (!pinned[(size_t) s] && impl_->prefer_victim(*cache, score, s, slot, frequency_selection))
                                    slot = s;
                            if (slot < 0) throw std::runtime_error("exl3: all expert slots pinned");
                            const int grp_rows = plan.offsets[group + 1] - plan.offsets[group];
                            const float miss_score = frequency_selection
                                ? cache->frequency.count[expert] + (grp_rows >= 2 ? 0.75f : 0.f) : 0.f;

                            if ((!device_io || window_device) && (impl_->cold_scratch || batch_select) &&
                                frequency_selection &&
                                miss_score < score[(size_t) slot] &&
                                scratch_slot < (int) impl_->scratch.gm.size()) {
                                blocks = &impl_->scratch;
                                slot = scratch_slot++;
                                used_cold_scratch = true;
                                ++impl_->cold_scratch_bypasses;
                                impl_->prepare_expert(impl_->scratch, slot, expert, !skip_owned && !verify_graph_host_active());
                            } else {
                                const int old_e = cache->evict_slot(slot);
                                if (timing && old_e >= 0) {
                                    if (cache->evicted.empty()) cache->evicted.assign(16, -1);
                                    cache->evicted[cache->evicted_at++ % cache->evicted.size()] = old_e;
                                    ++impl_->evictions;
                                }
                                impl_->prepare_expert(*cache, slot, expert, !skip_owned && !verify_graph_host_active());
                                cache->assign_slot(expert, slot);
                                if (frequency_selection) score[slot] = cache->frequency.count[expert];
                                pinned[(size_t) slot] = 1;
                                cache->tick[(size_t) slot] = ++cache->clock;
                                ++impl_->hot_promotions;
                            }
                        }
                    }
                } else {
                    ++impl_->misses;
                    if (own) {
                        ++impl_->own_excl;

                        if (scratch_slot >= (int) impl_->scratch.gm.size())
                            throw std::runtime_error("exl3: a window has more non-cache groups than scratch slots");
                        slot = scratch_slot++;
                    }
                    impl_->prepare_expert(impl_->scratch, slot, expert, !skip_owned && !verify_graph_host_active());
                }
                gates.push_back(blocks->gm[(size_t) slot]); ups.push_back(blocks->um[(size_t) slot]);
                downs.push_back(blocks->dm[(size_t) slot]);
                if (pipeline) {
                    wave_slots[group - first] = slot;
                    if (!wave_scratch.empty()) wave_scratch[group - first] = (own || used_cold_scratch) ? 1 : 0;
                }
                if (!group_job_end.empty()) group_job_end[group - first] = impl_->jobs.size();
            }
            if (prof) {
                impl_->prof_prep_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - prof_t2).count();
                impl_->prof_groups += (long long) (end - first);
                impl_->prof_routes += (long long) (plan.offsets[end] - plan.offsets[first]);
            }

            const int route_base = plan.offsets[first];
            const int route_end = plan.offsets[end];
            const int total_routes = route_end - route_base;
            bool overlap_arm = want_split && total_routes > 0 && total_routes <= tile;
            int nh = 0;
            if (overlap_arm) {
                size_t wg = first;
                for (int r = route_base; r < route_end; ++r) {
                    while (r >= plan.offsets[wg + 1]) ++wg;
                    if (group_hit[wg - first]) ++nh;
                }
                overlap_arm = nh > 0 && nh < total_routes;
            }
            if (want_split && !overlap_arm) ++impl_->ov_fallbacks;

            int sm_groups[2] = {0, 0}, sm_widest[2] = {0, 0};
            const bool sm_candidate = small_m_on && (tokens >= 2 || impl_->singleton_grouped);
            if (overlap_arm) {
                input_rows.clear(); route_g.clear(); route_u.clear(); route_d.clear(); bank.ov_dest.clear();
                for (int pass = 0; pass < 2; ++pass) {
                    size_t wg = first;
                    for (int r = route_base; r < route_end; ++r) {
                        while (r >= plan.offsets[wg + 1]) ++wg;
                        if ((group_hit[wg - first] ? 0 : 1) != pass) continue;
                        input_rows.push_back(plan.destinations[(size_t) r] / k);
                        route_g.push_back(gates[wg - first]);
                        route_u.push_back(ups[wg - first]);
                        route_d.push_back(downs[wg - first]);
                        bank.ov_dest.push_back(plan.destinations[(size_t) r]);
                    }
                }
                if (sm_candidate)
                    for (int p = 0; p < 2; ++p) {
                        auto& gf = impl_->sm_gfirst[p]; auto& gr = impl_->sm_grows[p];
                        auto& gg = impl_->sm_gg[p]; auto& gu = impl_->sm_gu[p]; auto& gd = impl_->sm_gd[p];
                        gf.clear(); gr.clear(); gg.clear(); gu.clear(); gd.clear();
                        int prefix = 0, widest = 0;
                        bool valid = true;
                        for (size_t wg = first; wg < end; ++wg) {
                            if ((group_hit[wg - first] ? 0 : 1) != p) continue;
                            const int rows = plan.offsets[wg + 1] - plan.offsets[wg];
                            if (!impl_->append_small_group(p, prefix, rows, gates[wg-first], ups[wg-first],
                                                           downs[wg-first], widest)) { valid = false; break; }
                        }
                        if (!valid || prefix != (p == 0 ? nh : total_routes - nh)) {
                            gf.clear(); gr.clear(); gg.clear(); gu.clear(); gd.clear();
                        } else { sm_groups[p] = (int) gf.size(); sm_widest[p] = widest; }
                    }
                if (timing)
                    for (size_t wg = first; wg < end; ++wg) {
                        const int rows = plan.offsets[wg + 1] - plan.offsets[wg];
                        ++impl_->group_hist[rows < 16 ? 0 : rows < 24 ? 1 : rows < 64 ? 2 : rows < 256 ? 3 : 4];
                    }

                const int n_in = (int) gates[0].ki * 16, n_ff = (int) gates[0].nj * 16;
                impl_->workspace->reserve(std::max(nh, total_routes - nh), n_in, n_ff, n, true);
            }
            if (timing) {
                for (const auto& job : impl_->jobs) impl_->upload_bytes += job.bytes;
                (void) cudaEventRecord(impl_->profile[0], impl_->work_stream);
                if (pipeline) (void) cudaEventRecord(impl_->pipe_ev[wave * 4 + 0], impl_->work_stream);
            }
            if (overlap_arm) {

                if (!pack_primary && cudaMemcpyAsync(batch.input_rows.p, input_rows.data(), (size_t) total_routes * sizeof(int),
                                    cudaMemcpyHostToDevice, st) != cudaSuccess)
                    throw std::runtime_error("exl3: overlap route upload failed");
                if (timing) {
                    (void) cudaEventRecord(impl_->profile[2], st);
                    if (impl_->ov_ev[0] != nullptr) (void) cudaEventRecord(impl_->ov_ev[0], st);
                }
                const bool sm_hit = small_m_take(0, nh, sm_groups[0], sm_widest[0]);
                if (impl_->small_m_trace)
                    std::fprintf(stderr, "smtrace overlap-hit nh=%d sm=%d groups=%d widest=%d\n",
                                 nh, (int) sm_hit, sm_groups[0], sm_widest[0]);
                if (sm_hit) {
                    if (prof) impl_->prof_arm_routes[3] += nh;
                    ++impl_->small_m_calls; impl_->small_m_routes += nh;
                    grouped_entry(0,sm_groups[0],nh,batch.input_rows.p,input_rows.data(),batch.rows.p);
                } else {
                    if (prof) impl_->prof_arm_routes[0] += nh;
                    indexed_entry(0,route_g.data(),route_u.data(),route_d.data(),nh,batch.input_rows.p,input_rows.data(),batch.rows.p);
                }
                if (timing && impl_->ov_ev[1] != nullptr) (void) cudaEventRecord(impl_->ov_ev[1], st);
            }
            const size_t n_stage_subs = (wg_count + Impl::kStageSubStride - 1) / Impl::kStageSubStride;
            bool can_subpipe = wave_arm && !overlap_arm && !impl_->recon_batch &&
                               impl_->stage_inline > 0 && !impl_->jobs.empty() &&
                               n_stage_subs > 1 && n_stage_subs <= (size_t) Impl::kMaxStageSubs;
            for (size_t ji = 0; can_subpipe && ji < impl_->jobs.size(); ++ji)
                can_subpipe = (impl_->jobs[ji].fd == -3);
            bool sub_has_ev[Impl::kMaxStageSubs] = {};
            size_t next_wait_sub = 0;
            if (can_subpipe) {
                const auto prof_t3 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                size_t j_prev = 0;
                for (size_t s = 0; s < n_stage_subs; ++s) {
                    const size_t g_last = std::min((s + 1) * (size_t) Impl::kStageSubStride, wg_count) - 1;
                    const size_t j_end = group_job_end[g_last];
                    if (j_end > j_prev) {
                        for (size_t ji = j_prev; ji < j_end; ++ji) {
                            const auto& jb = impl_->jobs[ji];
                            if (jb.wait != nullptr && cudaStreamWaitEvent(impl_->work_stream, jb.wait, 0) != cudaSuccess)
                                throw std::runtime_error("exl3: sub-wave slot wait failed");
                            if (cudaMemcpyAsync(jb.dst, jb.src, jb.bytes, cudaMemcpyHostToDevice, impl_->work_stream) != cudaSuccess)
                                throw std::runtime_error("exl3: sub-wave direct DMA failed");
                        }
                        if (cudaEventRecord(impl_->stage_sub_ev[s], impl_->work_stream) != cudaSuccess)
                            throw std::runtime_error("exl3: sub-wave upload event failed");
                        sub_has_ev[s] = true;
                        j_prev = j_end;
                    }
                }
                ++impl_->inline_waves;
                impl_->inline_jobs += (long long) impl_->jobs.size();
                impl_->packed_count = 0;
                if (prof) impl_->prof_join_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - prof_t3).count();
            } else {
                const auto prof_t3 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (impl_->small_m_trace) std::fprintf(stderr, "smtrace stage-join begin\n");
                impl_->stage_parallel(!device_io || p2p_async);
                if (impl_->small_m_trace) std::fprintf(stderr, "smtrace stage-join done\n");
                if (prof) impl_->prof_join_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - prof_t3).count();
            }
            if (timing) {
                (void) cudaEventRecord(impl_->profile[1], impl_->work_stream);
                if (pipeline) (void) cudaEventRecord(impl_->pipe_ev[wave * 4 + 1], impl_->work_stream);
            }
            if (!can_subpipe &&
                (!impl_->skip_empty_stage || (device_io && !window_device) || !impl_->jobs.empty()) &&
                (cudaEventRecord(impl_->stage_done, impl_->work_stream) != cudaSuccess ||
                 cudaStreamWaitEvent(st, impl_->stage_done, 0) != cudaSuccess))
                throw std::runtime_error("exl3: expert upload event failed");
            auto wait_stage_up_to = [&](size_t last_local) {
                if (!can_subpipe) return;
                const size_t max_s = std::min<size_t>(last_local / (size_t) Impl::kStageSubStride, n_stage_subs - 1);
                while (next_wait_sub <= max_s) {
                    if (sub_has_ev[next_wait_sub]) {
                        if (cudaStreamWaitEvent(st, impl_->stage_sub_ev[next_wait_sub], 0) != cudaSuccess)
                            throw std::runtime_error("exl3: sub-wave upload stream wait failed");
                    }
                    ++next_wait_sub;
                }
            };

            if (wave_arm) {
                const bool use_pinned_routes = bank.pinned_routes != nullptr &&
                                               (size_t) total_routes <= bank.pinned_routes_cap;
                int* out_in_rows = use_pinned_routes ? bank.pinned_routes : nullptr;
                if (!use_pinned_routes) input_rows.resize((size_t) total_routes);
                else input_rows.clear();
                route_g.resize((size_t) total_routes);
                route_u.resize((size_t) total_routes);
                route_d.resize((size_t) total_routes);
                for (size_t wg = first; wg < end; ++wg) {
                    const int g0 = plan.offsets[wg], g1 = plan.offsets[wg + 1], rows = g1 - g0;
                    const size_t local = wg - first;
                    int* ir_dst = (use_pinned_routes ? out_in_rows : input_rows.data()) + (g0 - route_base);
                    const int* d_src = plan.destinations.data() + g0;
                    for (int i = 0; i < rows; ++i) ir_dst[i] = d_src[i] / k;
                    if (rows < 16 || !impl_->wmma_group || impl_->recon_batch) {
                        for (int r = g0; r < g1; ++r) {
                            const size_t at = (size_t) (r - route_base);
                            route_g[at] = gates[local]; route_u[at] = ups[local]; route_d[at] = downs[local];
                        }
                    } else {
                        for (int r = g0; r < g1; r += tile) {
                            if (g1 - r < 16) {
                                for (int rr = r; rr < g1; ++rr) {
                                    const size_t at = (size_t) (rr - route_base);
                                    route_g[at] = gates[local]; route_u[at] = ups[local]; route_d[at] = downs[local];
                                }
                            } else {
                                const size_t at = (size_t) (r - route_base);
                                route_g[at] = gates[local]; route_u[at] = ups[local]; route_d[at] = downs[local];
                            }
                        }
                    }
                }
                if (route_end > route_base) {
                    if (use_pinned_routes) {
                        int* pinned_dest = bank.pinned_routes + bank.pinned_routes_cap;
                        std::memcpy(pinned_dest, plan.destinations.data() + route_base,
                                    (size_t) total_routes * sizeof(int));
                        if (cudaMemcpyAsync(batch.input_rows.p, out_in_rows, (size_t) total_routes * sizeof(int),
                                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaMemcpyAsync(batch.destinations.p, pinned_dest, (size_t) total_routes * sizeof(int),
                                            cudaMemcpyHostToDevice, st) != cudaSuccess)
                            throw std::runtime_error("exl3: pinned route upload failed");
                    } else if (cudaMemcpyAsync(batch.input_rows.p, input_rows.data(), (size_t) total_routes * sizeof(int),
                                               cudaMemcpyHostToDevice, st) != cudaSuccess ||
                               cudaMemcpyAsync(batch.destinations.p, plan.destinations.data() + route_base,
                                               (size_t) total_routes * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess) {
                        throw std::runtime_error("exl3: route upload failed");
                    }
                }
            }
            if (overlap_arm) {

                const int nm = total_routes - nh;
                const bool sm_miss = small_m_take(1, nm, sm_groups[1], sm_widest[1]);
                if (impl_->small_m_trace)
                    std::fprintf(stderr, "smtrace overlap-miss nh=%d nm=%d sm=%d groups=%d widest=%d\n",
                                 nh, nm, (int) sm_miss, sm_groups[1], sm_widest[1]);
                if (sm_miss) {
                    if (prof) impl_->prof_arm_routes[3] += nm;
                    ++impl_->small_m_calls; impl_->small_m_routes += nm;
                    grouped_entry(1,sm_groups[1],nm,batch.input_rows.p+nh,input_rows.data()+nh,batch.rows.p+(size_t)nh*n);
                } else {
                    if (prof) impl_->prof_arm_routes[0] += nm;
                    indexed_entry(1,route_g.data()+nh,route_u.data()+nh,route_d.data()+nh,nm,
                                  batch.input_rows.p+nh,input_rows.data()+nh,batch.rows.p+(size_t)nh*n);
                }
                if (timing) (void) cudaEventRecord(impl_->profile[3], st);
                const long total_elements = (long) total_routes * n;
                if (device_io) {
                    auto& p = impl_->host_plan[0];
                    const size_t cap = (size_t) impl_->pinned_plan_capacity;
                    const size_t dest_off = cap * (3 * sizeof(Exl3Mat) + 3 * sizeof(int));
                    uint8_t* host = (uint8_t*) p.allocation + dest_off;
                    uint8_t* dev = p.device + dest_off;
                    std::memcpy(host, bank.ov_dest.data(), (size_t) total_routes * sizeof(int));
                    if (cudaMemcpyAsync(dev, host, (size_t) total_routes * sizeof(int),
                                        cudaMemcpyHostToDevice, st) != cudaSuccess)
                        throw std::runtime_error("exl3: overlap window device destination upload failed");
                    if (p2p_async) {
                        const long units = (n & 7) == 0 ? (total_elements >> 3) : total_elements;
                        scatter_f16_to_f16_route_output<<<(unsigned) ((units + 255) / 256), 256, 0, st>>>(
                            batch.rows.p, (const int*) dev, p2p_parts16_out, total_routes, n);
                    } else {
                        scatter_f16_route_output<<<(unsigned) ((total_elements + 255) / 256), 256, 0, st>>>(
                            batch.rows.p, (const int*) dev, out, total_routes, n);
                    }
                    const bool final_wave = (end == plan.experts.size());
                    if ((!p2p_async || !final_wave || timing) && sync_compute() != cudaSuccess)
                        throw std::runtime_error("exl3: overlap window device FFN failed");
                    if (timing) {
                        float ms = 0;
                        if (cudaEventElapsedTime(&ms, impl_->profile[2], impl_->profile[3]) == cudaSuccess)
                            impl_->ffn_ms += ms;
                    }
                } else {

                auto* host_rows16 = reinterpret_cast<uint16_t*>(batch.host_output);
                if (impl_->small_m_trace) std::fprintf(stderr, "smtrace overlap-flush begin\n");
                if (cudaMemcpyAsync(host_rows16, batch.rows.p, (size_t) total_elements * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, st) != cudaSuccess)
                    throw std::runtime_error("exl3: multi FFN D2H enqueue failed");
                {
                    cudaError_t qe;
                    while ((qe = cudaStreamQuery(st)) == cudaErrorNotReady) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
                        _mm_pause();
#endif
                    }
                    if (qe != cudaSuccess) throw std::runtime_error("exl3: multi FFN execution failed");
                }
                if (impl_->small_m_trace) std::fprintf(stderr, "smtrace overlap-flush done\n");
                if (timing) {
                    float ms = 0;
                    if (cudaEventElapsedTime(&ms, impl_->profile[2], impl_->profile[3]) == cudaSuccess)
                        impl_->ffn_ms += ms;
                }
                for (int i = 0; i < total_routes; ++i)
                    cpu::f16_to_f32_exact(host_rows16 + (size_t) i * n,
                                          out + (size_t) bank.ov_dest[(size_t) i] * n, (size_t) n);
                }
                ++impl_->ov_splits;

                if (timing && impl_->ov_ev[0] != nullptr && impl_->ov_ev[1] != nullptr) {
                    auto since0 = [&](cudaEvent_t e) {
                        float ms = -1;
                        return cudaEventElapsedTime(&ms, impl_->profile[0], e) == cudaSuccess ? (double) ms : -1.0;
                    };
                    const double a0 = since0(impl_->ov_ev[0]), a1 = since0(impl_->ov_ev[1]),
                                 b1 = since0(impl_->profile[1]);
                    if (a0 >= 0 && a1 >= 0 && b1 >= 0) {
                        impl_->ov_hit_ms += a1 - a0;
                        impl_->ov_stage_ms += b1;
                        impl_->ov_overlap_ms += std::max(0.0, std::min(a1, b1) - std::max(a0, 0.0));
                    }
                }
            } else {

            size_t group = first;
            if (timing && wave_arm) {
                (void) cudaEventRecord(impl_->profile[2], st);
                if (pipeline) (void) cudaEventRecord(impl_->pipe_ev[wave * 4 + 2], st);
            }
            for (int route = route_base; route < route_end;) {
                while (route >= plan.offsets[group + 1]) ++group;
                if (timing && route == plan.offsets[group]) {
                    const int rows = plan.offsets[group+1]-route;
                    ++impl_->group_hist[rows<16?0:rows<24?1:rows<64?2:rows<256?3:4];
                }

                if (wave_arm && impl_->recon_batch && route == plan.offsets[group] &&
                    recon_done[(size_t) (group - first)]) {
                    route = plan.offsets[group + 1];
                    ++group;
                    continue;
                }
                if (wave_arm && impl_->expert_batch && impl_->wmma_group && route == plan.offsets[group]) {
                    const size_t begin = bank.groups.size();
                    int total = 0;
                    const int first_rows = plan.offsets[group + 1] - route;
                    for (size_t g = group; g < end && g < group + 24; ++g) {
                        const int rows = plan.offsets[g + 1] - plan.offsets[g];
                        if (rows < 16) {
                            if (timing) ++impl_->split_stops[0];
                            break;
                        }
                        if (rows > tile - total) {
                            if (timing) ++impl_->split_stops[1];
                            break;
                        }
                        if ((rows >= 24) != (first_rows >= 24) || (rows >= 56) != (first_rows >= 56)) {
                            if (timing) ++impl_->split_stops[2];
                            break;
                        }

                        if (gates[g - first].bits != gates[group - first].bits ||
                            gates[g - first].frac != gates[group - first].frac) {
                            if (timing) ++impl_->split_stops[2];
                            break;
                        }
                        bank.groups.push_back({gates[g - first], ups[g - first], downs[g - first], total, rows});
                        total += rows;
                    }
                    const int groups = (int) (bank.groups.size() - begin);
                    if (timing && groups == 24 && group + 24 < end) ++impl_->split_stops[3];
                    const Exl3Group* d_grp_slice = nullptr;
                    if (groups >= 2 && bank.pinned_groups && bank.dev_groups &&
                        begin + (size_t) groups <= bank.groups_cap) {
                        std::memcpy(bank.pinned_groups + begin, bank.groups.data() + begin,
                                    (size_t) groups * sizeof(Exl3Group));
                        if (cudaMemcpyAsync(bank.dev_groups + begin, bank.pinned_groups + begin,
                                            (size_t) groups * sizeof(Exl3Group),
                                            cudaMemcpyHostToDevice, st) != cudaSuccess)
                            throw std::runtime_error("exl3: pinned expert batch descriptor upload failed");
                        d_grp_slice = bank.dev_groups + begin;
                    }
                    if (groups >= 2) wait_stage_up_to((group + (size_t) groups - 1) - first);
                    if (groups >= 2 && exl3_moe_expert_batch(bank.groups.data() + begin, groups, batch.x.p,
                            batch.input_rows.p + (route - route_base), batch.destinations.p + (route - route_base),
                            out, (void*) st, *impl_->workspace, false, d_grp_slice)) {
                        if (prof) impl_->prof_arm_routes[2] += total;
                        if (timing) {
                            impl_->batch_groups += groups;
                            ++impl_->batch_calls;
                            impl_->ffn_launches += 10;
                            for (int g = 1; g < groups; ++g) {
                                const int rows = bank.groups[begin + g].rows;
                                ++impl_->group_hist[rows < 24 ? 1 : rows < 64 ? 2 : rows < 256 ? 3 : 4];
                            }
                        }

                        for (int g = 0; pipeline && g < groups; ++g)
                            if (cudaEventRecord((!wave_scratch.empty() && wave_scratch[group + g - first]
                                                     ? &impl_->scratch : wave_blocks)
                                                    ->used[(size_t) wave_slots[group + g - first]], st) != cudaSuccess)
                                throw std::runtime_error("exl3: batched slot release failed");
                        route += total;
                        group += (size_t) groups - 1;
                        continue;
                    }
                    if (timing) {
                        if (groups >= 2) ++impl_->batch_rejects;
                        else ++impl_->standalone_groups;
                    }
                }

                if (wave_arm && impl_->recon_batch && route == plan.offsets[group] &&
                    !recon_done[(size_t) (group - first)]) {
                    const size_t begin = bank.groups.size();
                    int total = 0, widest = 0;
                    impl_->recon_rows_host.clear();
                    impl_->recon_dest_host.clear();
                    impl_->recon_members.clear();
                    for (size_t g = group; g < end; ++g) {
                        const int rows = plan.offsets[g + 1] - plan.offsets[g];
                        const int take = (int) (bank.groups.size() - begin);
                        if (recon_done[(size_t) (g - first)] || rows < 16 || rows > 4096) continue;
                        if (take >= impl_->recon_batch_max) break;
                        if (widest > 0 && (rows < (widest + 1) / 2 || rows > 2 * widest)) continue;
                        if ((take + 1) * std::max(widest, rows) > 4096) break;
                        if (gates[g - first].ki != gates[group - first].ki ||
                            gates[g - first].nj != gates[group - first].nj ||
                            downs[g - first].nj != downs[group - first].nj) break;
                        for (int r = plan.offsets[g]; r < plan.offsets[g + 1]; ++r) {
                            impl_->recon_rows_host.push_back(plan.destinations[(size_t) r] / k);
                            impl_->recon_dest_host.push_back(plan.destinations[(size_t) r]);
                        }
                        bank.groups.push_back({gates[g - first], ups[g - first], downs[g - first], total, rows});
                        impl_->recon_members.push_back((int) (g - first));
                        total += rows;
                        widest = std::max(widest, rows);
                    }
                    const int groups = (int) (bank.groups.size() - begin);
                    if (groups >= 2) {

                        if (cudaMemcpyAsync(impl_->recon_scratch_rows, impl_->recon_rows_host.data(),
                                            (size_t) total * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaMemcpyAsync(impl_->recon_scratch_dest, impl_->recon_dest_host.data(),
                                            (size_t) total * sizeof(int), cudaMemcpyHostToDevice, st) != cudaSuccess)
                            throw std::runtime_error("exl3: recon batch plan upload failed");
                    }
                    if (groups >= 2 && exl3_moe_recon_batch(bank.groups.data() + begin, groups, batch.x.p,
                            impl_->recon_scratch_rows, impl_->recon_scratch_dest,
                            out, (void*) st, *impl_->workspace)) {
                        if (prof) impl_->prof_arm_routes[4] += total;
                        if (timing) {
                            impl_->recon_groups += groups;
                            impl_->recon_rows += total;
                            ++impl_->recon_calls;

                            impl_->ffn_launches += 9 - (exl3_gemm_fp16_out_enabled() ? 1 : 0);

                        }

                        for (int g = 0; pipeline && g < groups; ++g) {
                            const size_t member = (size_t) impl_->recon_members[(size_t) g];
                            if (cudaEventRecord((!wave_scratch.empty() && wave_scratch[member]
                                                     ? &impl_->scratch : wave_blocks)
                                                    ->used[(size_t) wave_slots[member]], st) != cudaSuccess)
                                throw std::runtime_error("exl3: recon batch slot release failed");
                        }
                        for (int g = 0; g < groups; ++g) recon_done[(size_t) impl_->recon_members[(size_t) g]] = 1;
                        route = plan.offsets[group + 1];
                        group += 1;
                        continue;
                    }
                    bank.groups.resize(begin);
                    if (timing) {
                        if (groups >= 2) ++impl_->recon_rejects;
                        else ++impl_->recon_singles;
                    }
                }

                int count = std::min(tile, ((device_io && !window_device) ? plan.offsets[group + 1] : route_end) - route);
                size_t indexed_end = group + 1;
                if (indexed_batch && count < 16 && route == plan.offsets[group]) {

                    const Exl3TrellisLayout ref_lay = gates[group - first].layout;
                    auto eligible = [&](size_t g) {
                        const auto& a = gates[g-first];
                        const auto& b = ups[g-first];
                        const auto& d = downs[g-first];
                        const bool qwen_dims = (a.ki == 160 && a.nj == 40 && b.ki == 160 && b.nj == 40 && d.ki == 40 && d.nj == 160) ||
                                               (a.ki == 128 && a.nj == 32 && b.ki == 128 && b.nj == 32 && d.ki == 32 && d.nj == 128);
                        if (!qwen_dims) return false;
                        for (const auto* m : {&a, &b, &d})
                            if ((m->bits < 3 || m->bits > 5) ||
                                (m->frac != 0 && (m->frac != 1 || m->bits > 4)) || m->cb != 2 ||
                                m->layout != ref_lay ||
                                (m->layout != Exl3TrellisLayout::Native &&
                                 m->layout != Exl3TrellisLayout::Band8)) return false;
                        return true;
                    };
                    if (eligible(group))
                        while (indexed_end < end && indexed_end < group + 24 && eligible(indexed_end)) {
                            const int more = plan.offsets[indexed_end+1] - plan.offsets[indexed_end];
                            if (more >= 16 || more > std::min(tile, indexed_batch_rows) - count) break;
                            count += more;
                            ++indexed_end;
                        }
                    if (indexed_end > group + 1) {
                        ++impl_->prefill_indexed_calls;
                        impl_->prefill_indexed_groups += indexed_end - group;
                        if (timing) impl_->group_hist[0] += indexed_end - group - 1;
                    }
                }
                const bool indexed_coalesced = indexed_end > group + 1;
                const size_t tile_off = wave_arm ? (size_t) (route - route_base) : 0;

                const size_t tile_group0 = group;
                if (!wave_arm) {
                    input_rows.clear(); route_g.clear(); route_u.clear(); route_d.clear();
                    for (int r = route; r < route + count; ++r) {
                        while (r >= plan.offsets[group + 1]) ++group;
                        const size_t local = group - first;
                        input_rows.push_back(plan.destinations[(size_t) r] / k);
                        route_g.push_back(gates[local]); route_u.push_back(ups[local]); route_d.push_back(downs[local]);
                    }
                    if (!pack_primary && cudaMemcpyAsync(batch.input_rows.p, input_rows.data(), (size_t) count * sizeof(int),
                                        cudaMemcpyHostToDevice, st) != cudaSuccess)
                        throw std::runtime_error("exl3: route upload failed");
                }
                const Exl3Mat* tile_g = route_g.data() + tile_off;
                const Exl3Mat* tile_u = route_u.data() + tile_off;
                const Exl3Mat* tile_d = route_d.data() + tile_off;
                const int* tile_rows = batch.input_rows.p + tile_off;
                const int* host_tile_rows = ((wave_arm && bank.pinned_routes != nullptr &&
                                              (size_t) total_routes <= bank.pinned_routes_cap)
                                                 ? bank.pinned_routes : input_rows.data()) + tile_off;
                const long elements = (long) count * n;
                wait_stage_up_to((indexed_end - 1) - first);
                if (timing && !wave_arm) (void) cudaEventRecord(impl_->profile[2], st);
                if (device_io && !window_device && count >= 16 && !indexed_coalesced) {
                    if (prof) impl_->prof_arm_routes[1] += count;

                    if (wave_arm && !impl_->workspace->group_tile_fits(count, tile_g[0].ki * 16, tile_g[0].nj * 16,
                                                                      n, impl_->wmma_group))

                        throw std::runtime_error("exl3: wave-arm workspace would grow under queued tiles");
                    if (impl_->wmma_group &&
                        exl3_moe_group_wmma(tile_g[0], tile_u[0], tile_d[0], count, batch.x.p,
                                            tile_rows, batch.output.p, (void*) st, *impl_->workspace))
                        ++impl_->wmma_group_calls;
                    else {
                        exl3_moe_group_gemm(tile_g[0], tile_u[0], tile_d[0], count, batch.x.p,
                                            tile_rows, batch.output.p, (void*) st, *impl_->workspace);
                        ++impl_->group_gemm_calls;
                    }
                } else {

                    bool sm_tile = false;
                    if (impl_->small_m_trace)
                        std::fprintf(stderr, "smtrace tile route=%d count=%d group0=%d\n",
                                     route, count, (int) (route == plan.offsets[tile_group0]));
                    if (small_m_on && (!device_io || device_small || window_device) && route == plan.offsets[tile_group0]) {
                        auto& gf = impl_->sm_gfirst[0]; auto& gr = impl_->sm_grows[0];
                        auto& gg = impl_->sm_gg[0]; auto& gu = impl_->sm_gu[0]; auto& gd = impl_->sm_gd[0];
                        gf.clear(); gr.clear(); gg.clear(); gu.clear(); gd.clear();
                        int prefix = 0, widest = 0;
                        bool valid = true;
                        size_t g = tile_group0;
                        while (g < end && prefix + (plan.offsets[g + 1] - plan.offsets[g]) <= count) {
                            const int rows = plan.offsets[g + 1] - plan.offsets[g];
                            if (!impl_->append_small_group(0, prefix, rows, gates[g-first], ups[g-first],
                                                           downs[g-first], widest)) { valid = false; break; }
                            ++g;
                        }
                        if (valid && prefix == count)
                            sm_tile = small_m_take(0, count, (int) gf.size(), widest);
                        else {
                            gf.clear(); gr.clear(); gg.clear(); gu.clear(); gd.clear();
                            ++impl_->small_m_stays[1];
                        }
                    }
                    if (sm_tile) {
                        if (impl_->small_m_trace)
                            std::fprintf(stderr, "smtrace tile-grouped count=%d groups=%zu\n",
                                         count, impl_->sm_grows[0].size());
                        if (prof) impl_->prof_arm_routes[3] += count;
                        ++impl_->small_m_calls; impl_->small_m_routes += count;
                        grouped_entry(0,(int)impl_->sm_grows[0].size(),count,tile_rows,host_tile_rows,batch.rows.p);
                    } else {
                        if (prof) impl_->prof_arm_routes[0] += count;
                        indexed_entry(0,tile_g,tile_u,tile_d,count,tile_rows,host_tile_rows,batch.rows.p);
                    }
                    if (device_io && !p2p_async)
                        f16_to_f32_rows_kernel<<<(unsigned) ((elements + 255) / 256), 256, 0, st>>>(batch.rows.p, batch.output.p, elements);
                }
                if (timing && !wave_arm) (void) cudaEventRecord(impl_->profile[3], st);
                if (device_io) {
                    const int* scatter_dest = batch.destinations.p + tile_off;
                    if (window_device) {
                        auto& p = impl_->host_plan[0];
                        const size_t cap = (size_t) impl_->pinned_plan_capacity;
                        const size_t dest_off = cap * (3 * sizeof(Exl3Mat) + 3 * sizeof(int));
                        uint8_t* host = (uint8_t*) p.allocation + dest_off;
                        uint8_t* dev = p.device + dest_off;
                        std::memcpy(host, plan.destinations.data() + route, (size_t) count * sizeof(int));
                        if (cudaMemcpyAsync(dev, host, (size_t) count * sizeof(int),
                                            cudaMemcpyHostToDevice, st) != cudaSuccess)
                            throw std::runtime_error("exl3: window device destination upload failed");
                        scatter_dest = (const int*) dev;
                    } else if (!wave_arm &&
                        cudaMemcpyAsync(batch.destinations.p, plan.destinations.data() + route, (size_t) count * sizeof(int),
                                        cudaMemcpyHostToDevice, st) != cudaSuccess)
                        throw std::runtime_error("exl3: destination upload failed");
                    if (p2p_async) {
                        const long units = (n & 7) == 0 ? (elements >> 3) : elements;
                        scatter_f16_to_f16_route_output<<<(unsigned) ((units + 255) / 256), 256, 0, st>>>(
                            batch.rows.p, scatter_dest, p2p_parts16_out, count, n);
                    } else {
                        scatter_route_output<<<(unsigned) ((elements + 255) / 256), 256, 0, st>>>(
                            batch.output.p, scatter_dest, out, count, n);
                    }
                    const bool final_tile = (end == plan.experts.size()) && (route + count >= route_end);
                    if (!wave_arm && (!p2p_async || !final_tile || timing) && sync_compute() != cudaSuccess)
                        throw std::runtime_error("exl3: device FFN failed");
                } else {
                auto* host_rows16 = reinterpret_cast<uint16_t*>(batch.host_output);
                if (impl_->small_m_trace) std::fprintf(stderr, "smtrace tile-flush begin\n");
                if (cudaMemcpyAsync(host_rows16, batch.rows.p, (size_t) elements * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, st) != cudaSuccess)
                    throw std::runtime_error("exl3: multi FFN D2H enqueue failed");
                {
                    cudaError_t qe;
                    while ((qe = cudaStreamQuery(st)) == cudaErrorNotReady) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__HIP_DEVICE_COMPILE__)
                        _mm_pause();
#endif
                    }
                    if (qe != cudaSuccess) throw std::runtime_error("exl3: multi FFN execution failed");
                }
                if (impl_->small_m_trace) std::fprintf(stderr, "smtrace tile-flush done\n");
                for (int r = 0; r < count; ++r)
                    cpu::f16_to_f32_exact(host_rows16 + (size_t) r * n,
                                          out + (size_t) plan.destinations[(size_t) route + r] * n, (size_t) n);
                }
                if (timing && !wave_arm) {
                    float ms = 0;
                    if (cudaEventElapsedTime(&ms, impl_->profile[2], impl_->profile[3]) == cudaSuccess) impl_->ffn_ms += ms;
                }
                route += count;

                if (pipeline && route >= plan.offsets[group + 1])
                    for (size_t g = group; g < indexed_end; ++g)
                        if (cudaEventRecord((!wave_scratch.empty() && wave_scratch[g - first] ? &impl_->scratch : wave_blocks)
                                                ->used[(size_t) wave_slots[g - first]], st) != cudaSuccess)
                            throw std::runtime_error("exl3: slot last-reader event failed");
            }
            }
            if (wg_count > 0) wait_stage_up_to(wg_count - 1);
            if (wave_arm) {
                if (timing) {
                    (void) cudaEventRecord(impl_->profile[3], st);
                    if (pipeline) (void) cudaEventRecord(impl_->pipe_ev[wave * 4 + 3], st);
                }
                if (pipeline) {

                    if (cudaEventRecord(impl_->wave_done[wave & 1], st) != cudaSuccess)
                        throw std::runtime_error("exl3: wave event failed");
                } else {

                    const cudaError_t se = sync_compute();
                    if (se != cudaSuccess) throw std::runtime_error("exl3: device FFN failed");
                }
                if (timing && !pipeline) {

                    float ms = 0;
                    if (cudaEventElapsedTime(&ms, impl_->profile[2], impl_->profile[3]) == cudaSuccess) impl_->ffn_ms += ms;
                }
            }
            if (timing && !pipeline) {
                float ms = 0;
                if (cudaEventElapsedTime(&ms, impl_->profile[0], impl_->profile[1]) == cudaSuccess) impl_->up_ms += ms;
            }
        }
        if (pipeline) {

            if (sync_compute() != cudaSuccess) throw std::runtime_error("exl3: device FFN failed");
            if (cudaStreamSynchronize(impl_->work_stream) != cudaSuccess)
                throw std::runtime_error("exl3: staging stream drain failed");
        }
        if (timing && pipeline && !plan.experts.empty()) {

            const size_t waves = (plan.experts.size() + (size_t) wave_size - 1) / (size_t) wave_size;
            auto at = [&](size_t idx) {
                float ms = 0;
                return cudaEventElapsedTime(&ms, impl_->pipe_ev[0], impl_->pipe_ev[idx]) == cudaSuccess ? (double) ms
                                                                                                        : -1.0;
            };
            double stagems = 0, ffnms = 0, ovms = 0;
            for (size_t w = 0; w < waves; ++w) {
                const double s0 = at(w * 4 + 0), s1 = at(w * 4 + 1);
                const double c0 = at(w * 4 + 2), c1 = at(w * 4 + 3);
                if (s0 < 0 || s1 < 0 || c0 < 0 || c1 < 0) continue;
                stagems += s1 - s0;
                ffnms += c1 - c0;
                if (w > 0) {
                    const double p0 = at((w - 1) * 4 + 2), p1 = at((w - 1) * 4 + 3);
                    if (p0 >= 0 && p1 >= 0) ovms += std::max(0.0, std::min(s1, p1) - std::max(s0, p0));
                }
            }
            impl_->pipe_stage_ms += stagems;
            impl_->pipe_ffn_ms += ffnms;
            impl_->pipe_overlap_ms += ovms;
            impl_->pipe_waves += (long long) waves;

            impl_->up_ms += stagems;
            impl_->ffn_ms += ffnms;
        }
        if (timing) {
            impl_->call_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - call_started).count();
            if (layer + 1 == impl_->layer_hi) {
                std::fprintf(stderr, "exl3 CUDA%d [%d,%d) rows=%d: pool %.2f ms, upload %.2f ms (%.2f MiB), FFN %.2f ms, "
                                 "syncs %lld (%.2f ms), cache %lld/%lld, evict %lld (churn %lld), cpu-refused %lld\n",
                    impl_->device, impl_->layer_lo, impl_->layer_hi, tokens, impl_->call_ms, impl_->up_ms,
                    (double) impl_->upload_bytes / (1 << 20), impl_->ffn_ms, impl_->sync_count, impl_->sync_ms,
                    impl_->hits, impl_->hits + impl_->misses, impl_->evictions, impl_->churn_misses,
                    impl_->cpu_refused);
                if (impl_->pipe_waves > 0)
                    std::fprintf(stderr, "exl3 pipe [%d,%d) rows=%d: %lld waves, staging %.2f ms, FFN %.2f ms, "
                                         "staging-overlapping-prior-FFN %.2f ms\n",
                        impl_->layer_lo, impl_->layer_hi, tokens, impl_->pipe_waves, impl_->pipe_stage_ms,
                        impl_->pipe_ffn_ms, impl_->pipe_overlap_ms);
                if (impl_->pack_stage) {
                    std::fprintf(stderr, "exl3 packed stage: %lld experts uploaded as one DMA each\n", impl_->packed_jobs);
                    impl_->packed_jobs = 0;
                }
                if (impl_->ov_splits > 0 || impl_->ov_fallbacks > 0)
                    std::fprintf(stderr, "exl3 overlap [%d,%d) rows=%d: %lld split waves, %lld fallbacks; "
                                         "hit pass %.2f ms, staging %.2f ms, hit-during-staging %.2f ms "
                                         "(the FFN counter above spans both passes incl. the staging wait)\n",
                        impl_->layer_lo, impl_->layer_hi, tokens, impl_->ov_splits, impl_->ov_fallbacks,
                        impl_->ov_hit_ms, impl_->ov_stage_ms, impl_->ov_overlap_ms);
                if (impl_->small_m_calls > 0 || impl_->small_m_stays[0] != 0 || impl_->small_m_stays[1] != 0 ||
                    impl_->small_m_stays[2] != 0)
                    std::fprintf(stderr, "exl3 smallm [%d,%d) rows=%d: grouped calls=%lld routes=%lld; "
                                         "stays on the indexed GEMV window<2:%lld group>6-or-cut:%lld reuse<1.2:%lld\n",
                        impl_->layer_lo, impl_->layer_hi, tokens, impl_->small_m_calls, impl_->small_m_routes,
                        impl_->small_m_stays[0], impl_->small_m_stays[1], impl_->small_m_stays[2]);
                impl_->small_m_calls = impl_->small_m_routes = 0;
                std::fill(std::begin(impl_->small_m_stays), std::end(impl_->small_m_stays), 0);
                impl_->call_ms = impl_->up_ms = impl_->ffn_ms = 0;
                impl_->ov_hit_ms = impl_->ov_stage_ms = impl_->ov_overlap_ms = 0;
                impl_->sync_count = 0; impl_->sync_ms = 0;
                impl_->hits = impl_->misses = 0; impl_->upload_bytes = 0;
                impl_->evictions = impl_->churn_misses = 0;
                impl_->cpu_refused = 0;
                std::fprintf(stderr,"exl3 groups: <16=%lld 16..23=%lld 24..63=%lld 64..255=%lld >=256=%lld; batched=%lld subgroups=%lld (10 dispatches/subgroup, grid z<=8)\n",
                    impl_->group_hist[0],impl_->group_hist[1],impl_->group_hist[2],impl_->group_hist[3],impl_->group_hist[4],impl_->batch_groups,impl_->batch_calls);
                std::fill(std::begin(impl_->group_hist),std::end(impl_->group_hist),0);
                if (device_io) std::fprintf(stderr,"exl3 workspace requested bytes=%zu (cache bytes via expert stream separately)\n",impl_->workspace->allocated_bytes());
                if (device_io) std::fprintf(stderr,"exl3 batch dispatch: gather=%lld wmma=%lld postscale=%lld silu=%lld (total=%lld); standalone=%lld rejected=%lld; stops small=%lld routes=%lld rowtiles=%lld cap8=%lld\n",
                    3*impl_->batch_calls,3*impl_->batch_calls,3*impl_->batch_calls,impl_->batch_calls,impl_->ffn_launches,
                    impl_->standalone_groups,impl_->batch_rejects,impl_->split_stops[0],impl_->split_stops[1],impl_->split_stops[2],impl_->split_stops[3]);
                impl_->batch_groups=impl_->batch_calls=impl_->ffn_launches=impl_->standalone_groups=impl_->batch_rejects=0;
                std::fill(std::begin(impl_->split_stops),std::end(impl_->split_stops),0);
                if (impl_->recon_calls > 0 || impl_->recon_rejects > 0 || impl_->recon_singles > 0)
                    std::fprintf(stderr, "exl3 recon batch: %lld subgroups, %lld experts / %lld routes "
                                 "(8-9 dispatches/subgroup - 8 when STRATA_EXL3_GEMM_FP16_OUT drops "
                                 "the round kernel; the ffn_launches estimate above tracks it); "
                                 "rejected=%lld single-group starts=%lld\n",
                                 impl_->recon_calls, impl_->recon_groups, impl_->recon_rows,
                                 impl_->recon_rejects, impl_->recon_singles);
                std::fprintf(stderr, "exl3 >=16-row group arms: wmma=%lld group_gemm=%lld "
                             "(STRATA_EXL3_GEMM_FP16_OUT applies to group_gemm and the recon batch)\n",
                             impl_->wmma_group_calls, impl_->group_gemm_calls);
                impl_->wmma_group_calls = impl_->group_gemm_calls = 0;
                impl_->recon_groups = impl_->recon_calls = impl_->recon_rows = 0;
                impl_->recon_rejects = impl_->recon_singles = 0;
                impl_->pipe_stage_ms = impl_->pipe_ffn_ms = impl_->pipe_overlap_ms = 0;
                impl_->pipe_waves = 0;
            }
        }
        if (prof && layer + 1 == impl_->layer_hi) {
            std::fprintf(stderr,
                "exl3 prof [%d,%d) M=%d routes=%lld groups=%lld (groups==distinct experts, expert-major plan; "
                "route reuse %.2fx): per-expert route rows 1:%lld 2:%lld 3:%lld 4:%lld 5:%lld 6-8:%lld 9-15:%lld "
                ">=16:%lld; arm routes indexed:%lld group:%lld batch:%lld grouped-smallm:%lld recon-batch:%lld; host elapsed "
                "plan %.3f prep %.3f join %.3f ms\n",
                impl_->layer_lo, impl_->layer_hi, tokens,
                (long long) impl_->prof_routes, (long long) impl_->prof_groups,
                impl_->prof_groups > 0 ? (double) impl_->prof_routes / (double) impl_->prof_groups : 0.0,
                (long long) impl_->prof_row_hist[0], (long long) impl_->prof_row_hist[1],
                (long long) impl_->prof_row_hist[2], (long long) impl_->prof_row_hist[3],
                (long long) impl_->prof_row_hist[4], (long long) impl_->prof_row_hist[5],
                (long long) impl_->prof_row_hist[6], (long long) impl_->prof_row_hist[7],
                (long long) impl_->prof_arm_routes[0], (long long) impl_->prof_arm_routes[1],
                (long long) impl_->prof_arm_routes[2], (long long) impl_->prof_arm_routes[3],
                (long long) impl_->prof_arm_routes[4],
                impl_->prof_plan_ms, impl_->prof_prep_ms, impl_->prof_join_ms);
            std::fprintf(stderr, "exl3 prof staging: jobs0:%lld 1:%lld 2:%lld 3:%lld 4:%lld 5..8:%lld >8:%lld\n",
                impl_->prof_stage_jobs[0], impl_->prof_stage_jobs[1], impl_->prof_stage_jobs[2],
                impl_->prof_stage_jobs[3], impl_->prof_stage_jobs[4], impl_->prof_stage_jobs[5], impl_->prof_stage_jobs[6]);
            std::fill(std::begin(impl_->prof_stage_jobs), std::end(impl_->prof_stage_jobs), 0);
            impl_->prof_routes = impl_->prof_groups = 0;
            std::fill(std::begin(impl_->prof_row_hist), std::end(impl_->prof_row_hist), 0);
            std::fill(std::begin(impl_->prof_arm_routes), std::end(impl_->prof_arm_routes), 0);
            impl_->prof_plan_ms = impl_->prof_prep_ms = impl_->prof_join_ms = 0;
        }
        if (p2p_async) {
            signal_p2p_primary_done_kernel<<<1, 1, 0, st>>>(
                p2p_prim_done, p2p_gen, p2p_empty_peer_done);
            if (cudaGetLastError() != cudaSuccess)
                throw std::runtime_error("exl3: P2P primary done signal failed");
            (void) cudaStreamQuery(st);
        }
        drain.armed = false;

        return true;
    } catch (const std::exception& e) {

        (void) cudaStreamSynchronize(st);
        (void) cudaStreamSynchronize(impl_->work_stream);
        for (auto& cache : impl_->layers) { cache.clear_map(); cache.filled = 0; }
        for (auto& cache : impl_->ram_layers) { cache.clear_map(); cache.filled = 0; }
        std::fprintf(stderr, "exl3 multi(layer=%d): %s\n", layer, e.what());
        return false;
    }
}

}
