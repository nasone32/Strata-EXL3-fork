// src/kernels/cuda/exl3_experts.cu - one layer's routed EXL3 experts on the GPU (see the header).
#include "strata/kernels/exl3_experts.hpp"
#include "strata/artifact/exl3_model.hpp"
#include "strata/core/exl3_flags.hpp"
#include "strata/core/expert_frequency.hpp"
#include "strata/core/exl3_band8_permute.hpp"
#include "strata/kernels/exl3_route_plan.hpp"
#include "strata/kernels/exl3_arena_layout.hpp"
#include "strata/kernels/cpu/f16_convert.hpp"
#include "strata/platform/aux_cpus.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iterator>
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
    M.layout = L.layout;   // the store's own model has no backing (always Native today), but the
                           // descriptor's tag must always describe the bytes it points at
    return M;
}

}  // namespace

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


// ================================ streaming experts ================================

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
    MappedBuffer<float> decode_weights; // multirow only, [token*k + route]
    MappedBuffer<int32_t> decode_ids;
    MappedBuffer<uint32_t> decode_seq;
    MappedBuffer<uint32_t> decode_done, decode_abort;
    cudaEvent_t decode_ready = nullptr;
    uint32_t decode_ring = 0;
    std::vector<int> native_rates;
    std::vector<int> layer_ff;
    int max_tokens = 0, k = 0, max_ff = 0;
    bool host_active = false;
    MappedBuffer<Exl3Mat> table; // [layer, projection, expert], published only between readers
    StreamBuffer<Exl3Mat> device_table;
    MappedBuffer<VerifyRecord> record;
    MappedBuffer<uint32_t> completed;
    bool check = false;
    float* graph_out = nullptr;
    MappedBuffer<float> reference, actual;
    long long checked_rows = 0;
    // The multirow window-hit opt-in (set_window_graph_hits): `window_hits` is the armed
    // mode; `window_hit_tokens` is what the LAST refresh declared valid (0 = windows
    // publish the null table and stay on the all-miss handoff).
    bool window_hits = false;
    int window_hit_tokens = 0;
    long long window_hit_routes = 0, window_miss_routes = 0, window_layers = 0,
              window_all_hit_layers = 0;
    StreamBuffer<Exl3Mat> gate, up, down;
    StreamBuffer<int> input_rows;
    StreamBuffer<uint32_t> skip;
    StreamBuffer<uint16_t> x;
    Exl3MoeWorkspace workspace; // never shared with callback/prefill workspaces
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
    int table_stride = 0;   // Exl3Mat per projection: the layer's real expert count (>= 1), no 512
    bool valid = false;
    int last_active = -1;
    std::vector<uint32_t> last_clock;
    std::vector<int> cached_slot;
    std::vector<int> layer_ff;
    std::vector<int> layer_bits;
    std::vector<int> layer_frac;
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

__global__ void decode_wait_kernel(const volatile uint32_t* done,
                                   const volatile uint32_t* abort, const uint32_t* skip, uint32_t ring) {
    if (*skip == ring) return; // all resident: GPU progress does not depend on host bookkeeping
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
    // Every lane's mapped stores precede the sequence. Hits run behind this kernel while
    // the callback protects their slots and stages only the missing experts elsewhere.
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

}  // namespace

struct Exl3ExpertStream::Impl {
    std::string dir;
    std::unique_ptr<Exl3Model> model;
    // Opt-in for checkpoints with mixed bitrates WITHIN a layer. Capacity views
    // select the largest physical plane, never the weights used for execution.
    // NO HOST POINTERS ARE EVER CACHED: an Exl3ResidentBacking built before its
    // deferred (peer-complement) activation serves source-mmap pointers here, and
    // the activation retires that mmap - a cached pointer would dangle silently.
    // The capacity views' readers use dims/layout only; a future reader that
    // dereferences gets a null fault, never a stale mapping.
    std::unordered_map<std::string, Exl3Linear> slot_caps;
    Exl3Linear capacity(const std::string& base) {
        auto it = slot_caps.find(base);
        if (it != slot_caps.end()) return it->second;
        Exl3Linear L = model->linear(base);
        L.trellis = nullptr; L.suh = nullptr; L.svh = nullptr;
        slot_caps.emplace(base, L);
        return L;
    }
    // The stream's ONE canonical expert format (the model's expert_layout(), probed at
    // construction).  Every Exl3Linear loaded later must carry exactly this layout - a mixed
    // record (backing covers only part of the stream's experts) throws instead of letting
    // packed bytes reach a native reader or vice versa.
    //
    // The one exception is the HOST-only Avx2Swz2 order (STRATA_QWEN_AVX2_SWZ2, an
    // Exl3ResidentRepack::ToAvx2Swz2 arena): no GPU kernel reads it, so the stream's device
    // format stays Native and every such trellis plane is unpermuted into the pinned staging
    // buffer before its H2D copy (queue_expert/stage_one).  Such an arena legitimately mixes
    // Avx2Swz2 (integer-rate) and Native (half-rate) EXPERTS, so gpu_layout() accepts both
    // tags and every device descriptor is tagged Native.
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
    Exl3RoutePlan route_plan;
    std::mutex run_mu;
    int n_embd = 2560;
    int n_layers = 48;
    int layer_lo = 0, layer_hi = 48;
    // Every expert tensor name is `<expert_prefix><layer>.mlp.experts.<e>.<proj>_proj`.  The default
    // is the Qwen family's `model.language_model.layers.`; a MiMo v2 dir is opened with
    // `model.layers.` (the names strata::mimo_expert_tensor builds).  One field, so the cache, the
    // staging, the arena and the verify graph cannot drift apart.
    std::string expert_prefix = "model.language_model.layers.";
    std::string expert_base(int layer, int expert) const {
        return expert_prefix + std::to_string(layer) + ".mlp.experts." + std::to_string(expert) + ".";
    }
    int max_k = 64;
    int cache = 0;                     // slots per layer; 0 = the per-token scratch
    int max_layer_experts = 512;
    uint16_t* d_x = nullptr;
    float* d_input = nullptr;
    uint16_t* d_rows = nullptr;
    float* d_out = nullptr;

    struct Slot { uint16_t* tr = nullptr; uint16_t* suh = nullptr; uint16_t* svh = nullptr;
                  size_t trb = 0, suhb = 0, svhb = 0; };
    struct Blocks {
        std::vector<Slot> g, u, d; std::vector<Exl3Mat> gm, um, dm;
        // Per slot, the "last reader" event of the native staging ring's algorithm (prefill.cpp's
        // `used`): recorded on the compute stream after the slot's last queued reader, so the
        // staging stream may overwrite the slot (a new expert's upload) without a wave-end sync.
        // STRATA_EXL3_PIPE only; a stale/never-recorded event waits as already complete.
        std::vector<cudaEvent_t> used;
    };

    Blocks scratch;                    // cache == 0: `max_k` slots, every use overwrites them
    struct Layer : Blocks {
        strata::core::ExpertFrequency frequency;
        std::vector<void*> allocs;         // one block per (projection, plane), `cap` slots in it
        std::unordered_map<int, int> at;   // expert -> slot
        std::vector<uint32_t> tick;        // per slot: the last use, for the LRU
        int cap = 0;                       // allocated slot capacity of this layer
        int filled = 0;                    // slots handed out so far; the map's size does not track it after an eviction
        uint32_t clock = 0;
        std::vector<int> evicted;          // STRATA_EXL3_TIME: ids of the last 16 evictions, for churn accounting
        size_t evicted_at = 0;
    };
    std::vector<Layer> layers;         // cache > 0: resident slots per layer across tokens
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
    // STRATA_EXL3_BATCH_COLD_SCRATCH: wide (multi-slot / speculative) windows protect the
    // globally hot experts.  The stream keeps a cheap per-window frequency count for every
    // window, and a window with more than `batch_cold_tokens` rows serves a miss colder than
    // the least-used resident expert from the pre-sized scratch instead of evicting it; a
    // repeatedly requested expert's count climbs and it is admitted ("promoted") as today.
    bool batch_cold_scratch = false;     // armed: the flag is on and the cache cannot hold a layer
    bool batch_cold_tokens_explicit = false;
    bool batch_mtp_interleaved = true;   // true when odd rows in wide batch windows are MTP drafts
    int batch_cold_tokens = 4;           // STRATA_EXL3_BATCH_COLD_TOKENS: rows a window may have untouched
    float batch_draft_w = 0.5f;          // STRATA_EXL3_BATCH_FREQ_DRAFT_W: an odd (draft) row's weight
    float batch_decay = 0.9f;            // STRATA_EXL3_BATCH_FREQ_DECAY: every window's aging of the count
    // A RECENCY x FREQUENCY count: every window ages all 512 counts by `batch_decay`, then adds
    // this window's rows.  A one-off sits at 1.0 when it is requested and falls under a fresh
    // miss after ONE window (0.9), so it is replaced, never frozen in the cache; an expert used
    // every window settles at 1/(1 - decay) and one used every p windows at 1/(1 - decay^p),
    // which stays above a fresh one-off for any period.  (Without the per-window aging a
    // resident keeps the score it was admitted with, every later one-off is "colder", and the
    // cache stops turning over: measured, hit rate 80.4% -> 75.4%.)
    void observe_batch(Layer& lay, const int32_t* ids, int tokens, int k) {
        ++lay.frequency.windows;
        for (auto& c : lay.frequency.count) c *= batch_decay;
        for (int t = 0; t < tokens; ++t) {
            // With --batch-mtp, wide windows interleave (committed, draft) row pairs; without
            // --batch-mtp every row in a multi-slot window is a committed slot token (weight 1.0).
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
    // (batch_cold_scratch too: an armed stream's wide window selects by these scores, and
    // they must be real for its bypass test - an all-zero array can never be colder than a miss)
    std::array<float, 512> slot_scores(const Layer& layer) const {
        std::array<float, 512> score{};
        if (frequency_policy || batch_cold_scratch)
            for (const auto& entry : layer.at) score[entry.second] = layer.frequency.count[entry.first];
        return score;
    }
    bool prefer_victim(const Layer& layer, const std::array<float, 512>& score, int a, int b,
                       bool by_frequency) const {
        if (b < 0) return true;
        if (by_frequency && score[a] != score[b]) return score[a] < score[b];
        return layer.tick[a] < layer.tick[b];
    }
    bool arena_requested = false;      // PREFILL_BORROW currently selects backing only, no loan
    bool auto_loan_sizing = false;     // the cache consumes the owned prompt-buffer budget
    uint8_t* arena = nullptr;          // single owner; Layer::allocs stays empty in this arm
    size_t arena_bytes = 0, arena_rank_bytes = 0;
    // ---- the stream loan (contract in the header).  `active` is the routable slot prefix: without
    // a loan it is `cache`.  INVARIANT, every owned layer, between calls: the layer's mapped slots
    // are EXACTLY [0, filled) - `at` is a bijection onto that prefix and filled <= active.  The run
    // paths' dense fill/evict preserve it; lend clamps it; restore extends it into the tail.
    int active = 0;
    struct TailRecord { int layer; int expert; int slot; uint32_t tick; };   // what a lent rank held
    struct {
        int ranks = 0;                 // 0: no active loan (an empty saved list is still a loan)
        uint64_t epoch = 0;            // bumps per successful lend/restore; never on a rejection
        std::vector<TailRecord> saved; // appended at lend; an (layer, expert) may repeat across growths
        std::vector<std::vector<int>> restored;   // per owned layer: the LAST restore's placements
    } loan;

    // ---- the host-side cache (see the header).  Per layer, like the VRAM one: the routing is layer-specific,
    // and a slot holds that layer's nine pieces at fixed offsets, so a hit is a memcpy into the staging buffer.
    std::vector<uint8_t> ram;                     // pageable: pinning this much needs a memlock limit
    // STATIC ownership exclusion (peer tier): byte per (layer, expert); never admitted here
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
    // STRATA_EXL3_BATCH_COLD_SCRATCH: the scratch pool with ONE allocation per slot, the nine
    // planes of gate, up and down consecutive in the order queue_expert pushes them - the
    // cache arena's layout.  queue_expert collapses an expert into one packed job (or one
    // direct-arena DMA) only when those destinations are consecutive; with the three separate
    // per-projection allocations every scratch-staged expert was nine copy-and-DMA jobs
    // (measured, 8-row windows: upload 101 -> 121 ms per window for 13% FEWER bytes).  Set
    // only when the flag is on beside a slot cache; every other stream keeps its allocations.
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
    // the contiguous pool's slots [g.size(), count): all-or-nothing like grow_scratch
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
    // grow the scratch blocks to `count` slots (owned-elsewhere fallback compute needs a whole
    // wave's worth; setup time only - never in a callback).  On failure the stream requires
    // DESTRUCTION (partial successful allocations are retained until then; there is no
    // rollback), and an incomplete earlier growth is reported rather than skipped.
    bool grow_scratch(int count, std::string* err) {
        // COMPLETE-or-nothing: an earlier partial growth (g longer than u/d, or missing slot
        // events) leaves the stream unusable rather than silently skipping those components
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
                // one slot's planes are owned locally until BOTH vectors publish them; any
                // failure - allocation or a throwing push_back - frees exactly what it holds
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
                m.layout = gpu_layout(L);   // the canonical tag travels with the scratch descriptor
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
    std::vector<size_t> ram_base;                 // per layer: where its slots start in `ram`
    std::vector<size_t> ram_slot_bytes;           // per layer: one expert's nine pieces
    std::vector<std::array<size_t, 9>> ram_off;   // per layer: the nine piece offsets inside a slot
    int ram_slots = 0;                            // slots per layer
    struct RamLayer {
        std::unordered_map<int, int> at;          // expert -> slot
        std::vector<uint32_t> tick;               // per slot: the last use, for the LRU
        std::vector<int> key;                     // slot -> expert
        int filled = 0;
        uint32_t clock = 0;
    };
    std::vector<RamLayer> ram_layers;
    std::vector<uint8_t> ram_pinned;
    std::mutex ram_mu;
    long long ram_hits = 0, ram_misses = 0;
    int cur_layer = 0;                            // the layer `run` is on (the queue is host-side, single-threaded)

    // STRATA_EXL3_TIME=1: per-token upload/ffn/d2h milliseconds and the cache hit rate
    long long hits = 0, misses = 0;
    long long cpu_refused = 0;   // routes handed to the caller's CPU tier (STRATA_EXL3_CPU_TIER)
    bool cpu_tier = false;       // the env switch; a null cpu_rows buffer keeps today's behavior
    double up_ms = 0, ffn_ms = 0, d2h_ms = 0, call_ms = 0;
    uint64_t upload_bytes = 0;
    cudaEvent_t profile[4] = {nullptr, nullptr, nullptr, nullptr};
    bool wmma_group = false;   // STRATA_EXL3_WMMA=1: the gfx11 matrix-core group FFN (opt-in, A/B)
    bool wave_sync = false;    // STRATA_EXL3_WAVESYNC=1: one device-FFN stream sync per wave, not per tile
    long long sync_count = 0;  // device-FFN stream syncs and the host time spent waiting in them
    double sync_ms = 0.0;
    long long evictions = 0, churn_misses = 0;   // cache diagnostics under STRATA_EXL3_TIME

    // STRATA_EXL3_PROF=1 (opt-in, verification-profile milestone): window-service profile.
    // HOST COUNTERS ONLY - no events, no GPU buffers, no allocation anywhere: the fine
    // per-(layer,expert)-group route-row histogram, dispatch-arm route counts, and host-elapsed
    // phase spans (route planning / admission+preparation / staging-worker join).  One line per
    // verify window next to the STRATA_EXL3_TIME line (counters accumulate over the window's
    // per-layer calls and print after the range's last layer, like that line).  Unset = the
    // default path does no extra work.
    bool prof = false;
    long long prof_routes = 0, prof_groups = 0;
    long long prof_row_hist[8] = {};   // per-group route rows: 1,2,3,4,5,6-8,9-15,>=16
    long long prof_arm_routes[5] = {}; // routes dispatched: 0 = indexed GEMV, 1 = group (wmma|gemm),
                                       // 2 = expert-batch, 3 = grouped small-M (STRATA_EXL3_SMALL_M),
                                       // 4 = recon-batch (STRATA_EXL3_RECON_BATCH, C2)
    double prof_plan_ms = 0, prof_prep_ms = 0, prof_join_ms = 0;

    // STRATA_EXL3_PIPE (default on, "0" off): prefill wave pipelining (A/B).  While wave W's FFN
    // runs on the compute stream, wave W+1's expert reads and H2D uploads run on the staging stream
    // into slots wave W is done with (per-slot `used` events order the reuse - the native prefill
    // ring's algorithm on these slots), so PCIe transfers overlap compute instead of queueing
    // behind a wave-end sync.  Implies the per-wave barrier.
    bool pipe_stage = false;
    bool expert_batch = false;  // temporary STRATA_EXL3_EXPERT_BATCH: bounded multi-expert launches
    bool prefill_indexed_batch = false;
    long long prefill_indexed_calls = 0, prefill_indexed_groups = 0;
    long long batch_groups = 0, batch_calls = 0, group_hist[5] = {};
    long long ffn_launches = 0, standalone_groups = 0, batch_rejects = 0;
    long long split_stops[4] = {}; // small next group, route cap, row-tile/K-mix boundary, eight-group cap

    // STRATA_EXL3_RECON_BATCH (opt-in; audit item C2, the batched weight reconstruction): the
    // wave arm's reconstruct+BLAS group tiles (every >=16-row group the WMMA arm rejects -
    // MiMo's fractional/low-K experts) batch into bounded subgroups through exl3_moe_recon_batch
    // - one fused reconstruct launch and one strided-batched GEMM per projection instead of ~17
    // launches and ~432 MiB of reconstruct traffic per expert.  `recon_batch_max` bounds a
    // subgroup's expert count (the F16 weight slab is 2 x max matrices; STRATA_EXL3_RECON_BATCH_MAX).
    bool recon_batch = false;
    int recon_batch_max = 8;
    long long recon_groups = 0, recon_calls = 0, recon_rows = 0, recon_rejects = 0, recon_singles = 0;
    // STRATA_EXL3_GEMM_FP16_OUT's dispatch question: which of the >=16-row group arms actually
    // runs.  Incremented UNCONDITIONALLY (two integer adds per group tile), printed only under
    // STRATA_EXL3_TIME with the other counters.
    long long wmma_group_calls = 0, group_gemm_calls = 0;
    // C2's non-consecutive member tables: a batch may skip the small groups between its members
    // (expert-ID order interleaves >=16-row and <16-row groups freely), so its compacted
    // input-row/destination arrays live in their own scratch instead of the wave's contiguous table.
    int* recon_scratch_rows = nullptr;
    int* recon_scratch_dest = nullptr;
    std::vector<int> recon_rows_host, recon_dest_host;   // a batch's compacted [rows | dests]
    std::vector<int> recon_members;   // per attempt: the member groups' indices into the wave

    // STRATA_EXL3_OVERLAP=1: the HOST-IO arm's waves (run_multi - the verifier decode windows and
    // run()'s duplicate-id redirect; never run_device/prefill) issue the resident routes' FFN
    // BEFORE the miss staging joins, the same split the single-token run() path has always had.
    // The wave's routes are partitioned into a hit pass and a miss pass that SHARE the route
    // buffers by offset (hit rows [0, nh), miss rows [nh, total)), so no mid-call drain and no
    // extra device memory are needed; the miss pass is ordered after the staging by the existing
    // stage_done event.  STRATA_EXL3_OVERLAP=0 keeps the original all-after-staging order.
    bool overlap_stage = false;
    long long ov_splits = 0, ov_fallbacks = 0;   // lifetime split/fallback wave counts (overlap_debug)
    cudaEvent_t ov_ev[2] = {nullptr, nullptr};   // STRATA_EXL3_TIME + OVERLAP: the hit pass' span on st
    double ov_hit_ms = 0, ov_stage_ms = 0, ov_overlap_ms = 0;   // per-window, reset with the others

    // STRATA_EXL3_SMALL_M=1 (opt-in, primary-only milestone): the prototype grouped small-M FFN
    // (`exl3_moe_rows_grouped`, docs/EXL3-HIP-BENCH.md) replaces the indexed GEMV on the HOST-IO
    // arms' decode windows whose shape measured a per-call win: window tokens >= 3, every group of
    // the pass at most 6 rows (the prototype's compiled width), and the pass's route reuse >= 1.4
    // (measured on gfx1100: mix-M3 reuse 1.43 won -9.4% e2e; mix-M2 reuse 1.25 LOST +8.9%, mix-M1
    // 1.00 lost +4..7% - so M1/M2-shaped passes stay on the indexed GEMV).  A simple transparent
    // threshold, not a heuristic grid; every stay is counted and printed.  The device/prefill arms
    // and all default paths are untouched.  An active ownership-elsewhere tier (peer or remote
    // helper -> own_table set) bypasses the new path for the whole primary service, preserving
    // those baselines; whether the peer tier adopts it is a later milestone's decision.
    bool small_m = false;
    int primary_multirow = 0;           // opt-in fused groups, retaining three projection launches
    bool skip_empty_stage = false, pinned_plan = false;
    bool primary_pack = false;
    long long primary_packed_calls = 0, primary_packed_routes = 0;
    struct HostPlan {
        void* allocation = nullptr;
        uint8_t* device = nullptr;  // freed under Impl's owning device, after stream drain
        Exl3Mat *gate = nullptr, *up = nullptr, *down = nullptr;
        int *first = nullptr, *rows = nullptr;
        ~HostPlan(){if(allocation) (void)cudaFreeHost(allocation);}
    } host_plan[2];
    int pinned_plan_capacity = 0;
    long long small_m_calls = 0, small_m_routes = 0;
    long long small_m_stays[3] = {};     // passes kept on the indexed GEMV: window<2 / group>6 rows / reuse<1.2
    int small_m_envelope = 0;            // routes pre-reserved at SETUP for the flag's whole device budget
    bool small_m_trace = false;          // STRATA_EXL3_SMALL_M_TRACE=1: unbuffered stderr breadcrumbs,
                                         // a stall-debug aid (finds the exact blocking call); no default output
    // STRATA_EXL3_SMALL_M's per-pass plan sources, FLAG-OWNED and PERSISTENT for the stream's
    // life, preallocated once at construction: the host callback must not allocate, and the
    // flag-off path must not even construct them.  [0] = the hit pass of a split wave / the
    // default arm's tile, [1] = the miss pass - separate sets so a miss-pass rebuild never
    // overwrites a hit pass's tables while its pageable uploads are being consumed.  Host-IO
    // flag calls are never pipelined (pipeline is device_io) and every flag-on wave/tile ends
    // with a full stream barrier, so rebuilding between waves/tiles is safe under the same
    // pageable-source contract the route arrays use.
    std::vector<int> sm_gfirst[2], sm_grows[2];
    bool singleton_grouped = false;
    bool append_small_group(int pass, int& prefix, int rows, const Exl3Mat& g,
                            const Exl3Mat& u, const Exl3Mat& d, int& widest) {
        if (primary_multirow && (g.cb != 2 || u.cb != 2 || d.cb != 2)) return false;
        const int width = primary_multirow ? primary_multirow : rows;
        while (rows > 0) {
            const int count = std::min(rows, width);
            sm_gfirst[pass].push_back(prefix); sm_grows[pass].push_back(count);
            sm_gg[pass].push_back(g); sm_gu[pass].push_back(u); sm_gd[pass].push_back(d);
            prefix += count; rows -= count; widest = std::max(widest, count);
        }
        return true;
    }
    std::vector<Exl3Mat> sm_gg[2], sm_gu[2], sm_gd[2];
    // The per-wave host sources (route/matrix arrays the FFN entry points upload from pageable
    // memory).  Two banks, alternating per wave: the pipeline reuses bank (W-2)'s vectors only
    // after wave W-2's `wave_done` event (recorded after its last enqueue on the compute stream)
    // has fired, so no source is overwritten while a queued upload may still read it.
    struct WaveHost {
        std::vector<Exl3Mat> gates, ups, downs;    // one entry per group of the wave
        std::vector<Exl3Mat> route_g, route_u, route_d;
        std::vector<int> input_rows;
        std::vector<Exl3Group> groups;  // wave-long descriptor sources, never mutate queued slices
        std::vector<int> ov_dest;       // STRATA_EXL3_OVERLAP: destinations in the permuted (hits-first) order
        int* pinned_routes = nullptr;   // pinned [in_rows | dests] so ROCm hipMemcpyAsync never syncs st
        size_t pinned_routes_cap = 0;   // capacity in routes (each slab is 2 * cap ints)
        Exl3Group* pinned_groups = nullptr;
        Exl3Group* dev_groups = nullptr;
        size_t groups_cap = 0;

        // RAII: the three device/pinned blocks are released exactly once, whether the owner is
        // Impl's two pipeline banks (explicitly, before ~Impl tears the device down) or the
        // non-pipelined arm's call-local `default_host` (which used to leak its pinned routes,
        // pinned groups and dev_groups on EVERY call, and on every early return/throw).
        // `drain`: an optional stream to synchronize first, for a release that may race queued
        // uploads from these buffers.  Idempotent: the second release is a no-op (no double free).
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
    } wave_host[2];
    cudaEvent_t wave_done[2] = {nullptr, nullptr};
    // STRATA_EXL3_TIME + STRATA_EXL3_PIPE: four timestamp events per wave (staging begin/end on the
    // staging stream, FFN begin/end on the compute stream) - measured at the call-end barrier to
    // show the staging-vs-FFN overlap directly, not inferred from stream counts.
    std::vector<cudaEvent_t> pipe_ev;
    double pipe_stage_ms = 0, pipe_ffn_ms = 0, pipe_overlap_ms = 0;
    long long pipe_waves = 0;

    // ---- the miss reads
    //
    // **A MISS IS READ WITH `pread`, NOT OUT OF THE MMAP.**  Copying a tensor out of the mmap faults every
    // 4 KiB page on the way in: measured on 60 real expert tensors, 0.3 GB/s through the mmap against
    // 10.4 GB/s with `preadv` into a reused buffer, both from the page cache.  The read is the whole of the
    // doorbell: the token graph spins while the host fetches the expert.
    //
    // The destination is pinned staging, one buffer per worker, so the kernel writes straight into memory
    // the H2D can DMA from: no pageable staging copy, and the buffer's own pages never fault again.
    struct Job { uint16_t* dst; const uint16_t* src; int fd; size_t off; size_t bytes;
                 uint8_t* ram_dst = nullptr;       // a miss: fill this slot as a side effect of the read
                 const uint8_t* ram_src = nullptr; // a hit: copy this out of RAM through the pinned staging
                 cudaEvent_t wait = nullptr;       // STRATA_EXL3_PIPE: the destination slot's used event
                 // Avx2Swz2 trellis piece (a ToAvx2Swz2 resident arena): `src` holds the
                 // CPU tier's HOST order, so stage_one writes exl3_avx2_swz2_unpermute()
                 // into the pinned buffer instead of a memcpy.  0 = plain bytes.
                 int swz_bits = 0;
                 uint32_t swz_ki = 0, swz_nj = 0;
               };
    struct PackedExpert {
        std::array<const uint16_t*, 9> pieces{};
        std::array<size_t, 9> bytes{};
        // per piece: Avx2Swz2 trellis bits (0 = verbatim copy) and its tile geometry
        std::array<int, 9> swz_bits{};
        std::array<uint32_t, 9> swz_ki{}, swz_nj{};
        bool any_swz() const {
            for (int b : swz_bits) if (b != 0) return true;
            return false;
        }
    };
    // Only allocated by PACK_STAGE. Job fd=-2/src points here; the default Job layout is unchanged.
    // fd=-3 (STRATA_EXL3_RESIDENT_DIRECT_DMA) instead points src at the backing's arena span:
    // no PackedExpert is stored, the nine sources were proven contiguous and the single DMA
    // reads them in place.
    std::unique_ptr<std::array<PackedExpert, 512>> packed_sources;
    size_t packed_count = 0;
    long long packed_jobs = 0;        // TIME evidence: experts actually coalesced
    std::vector<Job> jobs;
    std::vector<std::thread> workers;
    // **TWO BUFFERS PER WORKER, WITH AN EVENT ON EACH.**  The DMA out of a staging buffer is asynchronous,
    // so the next pread into the same buffer would overwrite data the DMA has not read yet (that is how the
    // first version produced NaNs).  Two buffers let a worker read into one while the other drains, and the
    // event orders the reuse.
    struct Stage { uint8_t* buf[2] = {nullptr, nullptr}; cudaEvent_t done[2] = {nullptr, nullptr}; int turn = 0; };
    std::vector<Stage> stage;          // one per worker (one for the sequential fallback)
    size_t stage_bytes = 0;
    bool pinned_mmap = false;          // opt-in: mmap misses use the existing double-buffered stage
    bool pack_stage = false;           // STRATA_EXL3_PACK_STAGE (default on, "0" off): gather an
                                       // arena expert's nine planes into one DMA
    // STRATA_EXL3_RESIDENT_DIRECT_DMA (R1 prototype, DEFAULT OFF, "0"/unset identical to the
    // last release): when the packed form's nine-piece gather engages AND the nine SOURCE
    // planes are themselves contiguous by ACTUAL bytes AND the whole span lies in a range the
    // expert backing itself declared GPU-registered, immutable RAM (Exl3ExpertBacking::
    // direct_dma_pinned - an ownership answer, never a pointer-shape guess), ONE
    // cudaMemcpyAsync reads the arena directly and the host memcpy into the pinned staging
    // slab is skipped.  Sources that cannot prove all three (file/pread, mmap, the managed
    // RAM cache, mixed-bit capacity-strided DESTINATIONS, a peer/exchange arena that mutates,
    // no backing at all) keep today's exact transport - gather for the packed form, the
    // per-plane direct branch otherwise.  The staging buffers, the api_mu enqueue
    // serialization, the slot wait events and every lifetime rule are unchanged: the direct
    // source range is immutable for the DMA's lifetime, exactly the contract the existing
    // per-plane direct branch already relies on for the same arena.
    bool resident_direct_dma = false;
    long long direct_dma_jobs = 0;         // experts uploaded as ONE direct arena DMA
    long long direct_dma_bytes = 0;        // gather-memcpy bytes avoided (== DMA bytes)
    long long direct_dma_fallback = 0;     // packed-form experts that kept the gather while armed
    // Avx2Swz2 TRELLIS PIECES unpermuted into the pinned staging for the GPU (STRATA_QWEN_AVX2_SWZ2
    // arenas): 3 per expert and upload, warm fill or miss.  Diagnostic evidence that the host
    // order never reached a device reader (direct_dma_jobs stays at the Native experts' count).
    std::atomic<long long> swz2_pieces{0};
    std::map<std::string, int> fds;    // shard path -> fd, opened once
    std::mutex api_mu;                 // concurrent enqueues to one stream are not safe on the null stream
    // the resident/miss split: two output blocks (the FFN of each part writes its own) and the row maps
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
    uint64_t work_gen = 0;             // guarded by work_mu
    int work_target = 0;              // generation participants, guarded by work_mu
    bool work_quit = false;            // guarded by work_mu
    int n_workers = 0;
    int stage_inline = 0;            // STRATA_EXL3_STAGE_INLINE (default 2, "0" off): small host-decode
                                      // waves avoid waking the full pool
    bool stage_wake_limit = false;
    int stage_inline_memcpy = 1;       // STRATA_EXL3_STAGE_INLINE_MEMCPY: host-gather jobs allowed inline
    long long inline_serial_skips = 0; // multi-gather waves handed to the worker pool instead
    long long limited_waves = 0, skipped_acks = 0;
    long long inline_waves = 0, inline_jobs = 0;
    long long prof_stage_jobs[7] = {}; // 0,1,2,3,4,5..8,>8 jobs per host wave
    cudaStream_t work_stream = nullptr;   // the staging copies' own stream (see the ctor)
    static constexpr int kStageSubStride = 24;
    static constexpr int kMaxStageSubs = 32;
    cudaEvent_t stage_done = nullptr;     // recorded on it, waited on the FFN's stream
    cudaEvent_t stage_sub_ev[kMaxStageSubs] = {}; // fine-grained 24-expert sub-wave upload events

    static void copy_packed_expert(uint8_t* dst, const PackedExpert& packed, size_t total_bytes) {
        if (packed.any_swz()) {
            // GPU kernels read Native tiles only: an Avx2Swz2 trellis piece is unpermuted
            // (exact inverse, same byte count) straight into the staging slab; every other
            // piece - the suh/svh scales included - is a verbatim copy.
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
            // STRATA_EXL3_RESIDENT_DIRECT_DMA's direct form: ONE DMA out of the expert
            // backing's GPU-registered, immutable arena span (queue_expert proved the nine
            // source planes contiguous by actual bytes and asked the backing, which answered
            // for bytes it owns).  No staging buffer is touched, so there is no per-buffer
            // reuse event to record - the source cannot be overwritten by this stream and
            // outlives the DMA under the same drained-window contract the per-piece direct
            // branch below already relies on for the same arena.  api_mu still serializes the
            // enqueue (the recorded null-stream race), and a slot wait still orders the copy
            // behind an earlier wave's queued readers.
            const std::lock_guard<std::mutex> lk(api_mu);
            if (j.wait != nullptr && !staged(cudaStreamWaitEvent(work_stream, j.wait, 0))) return;
            staged(cudaMemcpyAsync(j.dst, j.src, j.bytes, cudaMemcpyHostToDevice, work_stream));
            return;
        }
        // (an Avx2Swz2 piece ALWAYS takes this branch: the per-plane mmap-pointer form would
        // otherwise DMA the CPU tier's host order straight from the arena - see copy_packed_expert)
#if defined(_WIN32)
        const bool win_mmap_src = j.fd >= 0;
#else
        const bool win_mmap_src = false;
#endif
        if ((j.ram_src != nullptr || (pinned_mmap && j.fd < 0) || j.fd == -2 || j.swz_bits != 0 || win_mmap_src) &&
                stg.buf[0] != nullptr) {
            // **A HIT GOES THROUGH THE PINNED BUFFER TOO.**  `cudaMemcpyAsync` from pageable memory is
            // synchronous: it would stall each worker for the length of the copy, which is exactly what the
            // double buffer and the events exist to avoid.
            const int b = stg.turn;
            stg.turn ^= 1;
            if (stg.done[b] != nullptr && !staged(cudaEventSynchronize(stg.done[b]))) return;
            // NO_PREAD used to fall straight through to a pageable hipMemcpyAsync under
            // api_mu, serializing workers and potentially waiting behind a slot event.
            // The same pinned pair used by RAM hits/pread also works for mmap sources.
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
                // a ToAvx2Swz2 arena's trellis plane: restore the native tile order for the GPU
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
#if !defined(_WIN32)
        if (j.fd >= 0 && stg.buf[0] != nullptr) {
            const int b = stg.turn;
            stg.turn ^= 1;
            if (stg.done[b] != nullptr && !staged(cudaEventSynchronize(stg.done[b]))) return;
            const ssize_t got = ::pread(j.fd, stg.buf[b], j.bytes, (off_t) j.off);
            if (got == (ssize_t) j.bytes) {
                src = (const uint16_t*) stg.buf[b];
                // the host cache is filled as a side effect of the read that had to happen anyway; the copy is
                // synchronous, so it is complete before this buffer is read into again (the double buffer's
                // event only guards the DMA)
                if (j.ram_dst != nullptr) {
                    static std::atomic<int> fdbg{0};
                    if (std::getenv("STRATA_EXL3_RAM_DEBUG") != nullptr && fdbg.fetch_add(1) < 10)
                        std::fprintf(stderr, "ram fill: %zu bytes\n", j.bytes);
                    std::memcpy(j.ram_dst, stg.buf[b], j.bytes);
                }
                {
                    // **ONE ENQUEUE AT A TIME.**  The workers read in parallel, but two threads enqueueing
                    // `cudaMemcpyAsync` on the same (legacy default) stream raced: the same run produced
                    // different tokens with 4 workers and identical ones with 1.  The copies are asynchronous,
                    // so serialising only the call costs nothing.
                    const std::lock_guard<std::mutex> lk(api_mu);
                    if (j.wait != nullptr && !staged(cudaStreamWaitEvent(work_stream, j.wait, 0))) return;
                    staged(cudaMemcpyAsync(j.dst, src, j.bytes, cudaMemcpyHostToDevice, work_stream));
                    if (stg.done[b] != nullptr) staged(cudaEventRecord(stg.done[b], work_stream));
                }
                return;
            }
            std::fprintf(stderr, "strata generate: EXL3 expert read: pread %zu B at %zu: %zd\n", j.bytes, j.off, got);
        }
#endif
        {
            if (j.swz_bits != 0)
                // never reachable: the ctor requires every staging buffer to exist.  Refuse
                // rather than DMA the CPU tier's permuted order to a native GPU reader.
                throw std::runtime_error("exl3: an Avx2Swz2 expert needs the pinned staging buffers");
            if (j.ram_dst) std::memcpy(j.ram_dst, src, j.bytes);
            const std::lock_guard<std::mutex> lk(api_mu);
            if (j.wait != nullptr && !staged(cudaStreamWaitEvent(work_stream, j.wait, 0))) return;
            staged(cudaMemcpyAsync(j.dst, src, j.bytes, cudaMemcpyHostToDevice, work_stream));
        }
    }

    // Queue one expert's nine pieces: the FILE location (for the pread), the mmap pointer (the fallback), and
    // the host cache: on a hit the pieces come out of RAM, on a miss the read fills the slot as a side effect.
    void queue_expert(int expert, const Slot* gs, const Slot* us, const Slot* ds,
                      const Exl3Linear& Lg, const Exl3Linear& Lu, const Exl3Linear& Ld) {
        const std::string b = expert_base(cur_layer, expert);
        const uint8_t* ram_src = nullptr;
        uint8_t* ram_dst = nullptr;
        const Slot* slots[] = {gs, us, ds};
        const Exl3Linear* linears[] = {&Lg, &Lu, &Ld};
        std::array<size_t, 9> sizes{};
        // An Avx2Swz2 expert's trellis is in the CPU tier's HOST order: the stream's managed
        // RAM cache holds verbatim plane bytes, so it is simply not used for this expert
        // (resident arenas run with ram_cache_bytes == 0 anyway - the exclusion is
        // structural, not a policy the caller could get wrong).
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
            const size_t base = ram_base[(size_t) cur_layer];
            const size_t slot_bytes = ram_slot_bytes[(size_t) cur_layer];
            auto it = rl.at.find(expert);
            int s = -1;
            if (it != rl.at.end()) {
                s = it->second;
                ram_src = ram.data() + base + (size_t) s * slot_bytes;
                ++ram_hits;
            } else {
                ++ram_misses;
                if (rl.filled < ram_slots) {
                    s = rl.filled++;
                } else {
                    for (int i = 0; i < ram_slots; ++i)
                        if (!ram_pinned[(size_t) i] && (s < 0 || rl.tick[(size_t) i] < rl.tick[(size_t) s])) s = i;
                    if (s >= 0) rl.at.erase(rl.key[(size_t) s]);
                }
                if (s >= 0) {
                    rl.at[expert] = s;
                    rl.key[(size_t) s] = expert;
                    ram_dst = ram.data() + base + (size_t) s * slot_bytes;
                }
            }
            if (s >= 0) { rl.tick[(size_t) s] = ++rl.clock; ram_pinned[(size_t) s] = 1; }
            static std::atomic<int> dbg{0};
            const int dn = dbg.fetch_add(1);
            if (std::getenv("STRATA_EXL3_RAM_DEBUG") != nullptr && dn % 500 == 0)
                std::fprintf(stderr, "ram: lookup %d L%d e%d %s slot %d map=%zu filled=%d\n", dn, cur_layer, expert,
                             ram_src != nullptr ? "HIT" : "miss", s, rl.at.size(), rl.filled);
        }
        const std::array<size_t, 9>& ro = ram_off[(size_t) cur_layer];
        const size_t job0 = jobs.size();
        if (cache_statistics) {
            ++cache_statistics_value.staged_experts;
            for (const size_t bytes : sizes) cache_statistics_value.staged_bytes += bytes;
        }
        std::string path; size_t off = 0, bytes = 0;
        int piece = 0;
        auto push = [&](uint16_t* dst, const std::string& base, const char* plane, const uint16_t* src, size_t n,
                        const Exl3Linear& L, bool trellis) {
            // STRATA_EXL3_NO_PREAD=0 keeps the pread path; default and 1 read through the mmap
            static const bool no_pread = strata::core::exl3_flag("STRATA_EXL3_NO_PREAD", nullptr, true);
            if (ram_src != nullptr) {   // a hit: no file read at all
                jobs.push_back({dst, src, -1, 0, n, nullptr, ram_src + ro[(size_t) piece]});
                ++piece;
                return;
            }
            const int fd = (!no_pread && model->locate(base + plane, path, off, bytes) && bytes == n) ? fd_of(path) : -1;
            Job j{dst, src, fd, off, n, ram_dst != nullptr ? ram_dst + ro[(size_t) piece] : nullptr};
            if (trellis && L.layout == Exl3TrellisLayout::Avx2Swz2) {
                // the HOST order reaches no GPU reader: stage_one restores native tiles
                j.swz_bits = L.bits;
                j.swz_ki = (uint32_t) L.ki;
                j.swz_nj = (uint32_t) L.nj;
            }
            jobs.push_back(j);
            ++piece;
        };
        const std::string bg = b + "gate_proj", bu = b + "up_proj", bd = b + "down_proj";
        push(gs->tr, bg, ".trellis", Lg.trellis, sizes[0], Lg, true);
        push(gs->suh, bg, ".suh", Lg.suh, sizes[1], Lg, false);
        push(gs->svh, bg, ".svh", Lg.svh, sizes[2], Lg, false);
        push(us->tr, bu, ".trellis", Lu.trellis, sizes[3], Lu, true);
        push(us->suh, bu, ".suh", Lu.suh, sizes[4], Lu, false);
        push(us->svh, bu, ".svh", Lu.svh, sizes[5], Lu, false);
        push(ds->tr, bd, ".trellis", Ld.trellis, sizes[6], Ld, true);
        push(ds->suh, bd, ".suh", Ld.suh, sizes[7], Ld, false);
        push(ds->svh, bd, ".svh", Ld.svh, sizes[8], Ld, false);
        // Arena-backed slots place the nine planes consecutively. Gather the mmap pieces
        // into one pinned slab, then issue ONE upload/event instead of nine small ones.
        // Other layouts/read modes retain the ordinary jobs, as does a pinned allocation failure.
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
                // STRATA_EXL3_RESIDENT_DIRECT_DMA (opt-in, default off): with the packed
                // form's destination contiguity proven, ALSO prove the nine SOURCE planes are
                // contiguous by ACTUAL bytes and that the whole span lies in a range the
                // expert backing itself declared GPU-registered immutable RAM - then ONE DMA
                // reads the arena in place and the gather memcpy below is skipped.  The
                // backing answers for bytes it owns (Exl3ResidentBacking commits exactly one
                // registration per expert and arms the answer only for the full, unmutated
                // arena); nothing here infers pinnability from a pointer's value.  Any
                // unproven condition keeps the established packed job, and the flag-off path
                // produces byte-identical jobs to the last release.
                bool direct = false;
                // A direct arena DMA ships the HOST bytes verbatim: an Avx2Swz2 trellis
                // (any piece) must go through the gather, which unpermutes it.
                if (resident_direct_dma && sources.any_swz()) ++direct_dma_fallback;   // kept the gather
                if (resident_direct_dma && !sources.any_swz()) {
                    size_t src_off = 0;
                    bool src_contiguous = true;
                    for (size_t p = 0; p < 9; ++p) {
                        const Job& j = jobs[job0 + p];
                        // INTEGER arithmetic with an explicit overflow guard: the two
                        // pointers may belong to different allocations, and the running
                        // offset must never wrap uintptr_t (it cannot here - `off` already
                        // accumulated the same sizes below stage_bytes - but the guard
                        // makes that a checked fact rather than an assumption).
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
        const std::string base = expert_base(cur_layer, expert);
        const auto g = model->linear(base + "gate_proj");
        const auto u = model->linear(base + "up_proj");
        const auto d = model->linear(base + "down_proj");
        if (g.in() != n_embd || u.in() != n_embd || g.out() != u.out() ||
            d.in() != g.out() || d.out() != n_embd)
            throw std::runtime_error("exl3: incompatible expert FFN dimensions");
        const size_t job0 = jobs.size();
        queue_expert(expert, &blocks.g[(size_t) slot], &blocks.u[(size_t) slot], &blocks.d[(size_t) slot], g, u, d);
        if (pipe_stage && slot_wait) {
            // STRATA_EXL3_PIPE: this wave's upload may target a slot an earlier wave's queued kernels
            // are still reading - the staging stream waits the slot's last-reader event before the copy.
            const cudaEvent_t ev = blocks.used[(size_t) slot];
            for (size_t i = job0; i < jobs.size(); ++i) jobs[i].wait = ev;
        }
        auto set = [this](Exl3Mat& m, const Exl3Linear& L) {
            m.ki = L.ki; m.nj = L.nj; m.bits = L.bits; m.frac = L.frac; m.cb = L.cb;
            m.layout = gpu_layout(L);   // the tag says what the staged bytes physically are
                                        // (Native: an Avx2Swz2 plane was unpermuted on upload)
        };
        set(blocks.gm[(size_t) slot], g); set(blocks.um[(size_t) slot], u); set(blocks.dm[(size_t) slot], d);
    }

    int fd_of(const std::string& path) {
#if defined(_WIN32)
        (void) path;
        return -1;
#else
        auto it = fds.find(path);
        if (it != fds.end()) return it->second;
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
        for (size_t i = 0; all_direct && i < jobs.size(); ++i) all_direct = (jobs[i].fd == -3);
        const bool have_all_pinned = !stage.empty() &&
            std::all_of(stage.begin(), stage.end(), [](const Stage& s) { return s.buf[0] && s.buf[1]; });
        bool all_ram_packed = host_decode && stage_inline > 0 && have_all_pinned &&
                              jobs.size() <= stage.size() * 2;
        // Only a direct-arena DMA job (fd == -3, see stage_one) is a bare enqueue.  Every
        // other job gathers ~2.4 MiB on the calling thread first (an unregistered plane, a
        // packed expert, an Avx2Swz2 unpermute): inline-staging several of those serialises
        // them on ONE core where the worker pool would run them in parallel.  At most
        // STRATA_EXL3_STAGE_INLINE_MEMCPY (default 1) such jobs go inline.
        int inline_memcpy = 0;
        for (size_t i = 0; all_ram_packed && i < jobs.size(); ++i) {
            if (jobs[i].fd != -3 && ++inline_memcpy > stage_inline_memcpy) {
                all_ram_packed = false;
                ++inline_serial_skips;
                break;
            }
            all_ram_packed = (jobs[i].fd == -2 || jobs[i].fd == -3);
        }
        const bool small_inline = (host_decode && stage_inline > 0 && jobs.size() <= (size_t)stage_inline) ||
                                  all_direct || all_ram_packed;
        if (workers.empty() || small_inline) {
            // Every preceding wave joined all participating workers. No new generation is
            // published here, so stage[0..N-1] and work_stream are exclusively ours (zero CV wake / mutex contention).
            if (all_direct) {
                for (const Job& j : jobs) {
                    if (j.wait != nullptr && !staged(cudaStreamWaitEvent(work_stream, j.wait, 0))) break;
                    if (!staged(cudaMemcpyAsync(j.dst, j.src, j.bytes, cudaMemcpyHostToDevice, work_stream))) break;
                }
            } else if (all_ram_packed && !stage.empty()) {
                for (size_t i = 0; i < jobs.size(); ++i) stage_one(jobs[i], stage[i % stage.size()]);
            } else {
                for (const Job& j : jobs) stage_one(j, stage[0]);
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
            // A separate CV per worker prevents a fast participant from taking
            // a second notification meant for a still-sleeping participant.
            for (int i = 0; i < target; ++i) worker_cv[(size_t)i]->notify_one();
            if (limited && target < n_workers) { ++limited_waves; skipped_acks += n_workers - target; }
        } else work_cv.notify_all();
        while (work_done.load(std::memory_order_acquire) < (uint64_t) target) STRATA_EXL3_PAUSE();
        }
        const int error = stage_error.load(std::memory_order_relaxed);
        packed_count = 0;   // workers have consumed every source pointer; DMA reads pinned slabs
        if (error != 0) throw std::runtime_error(std::string("exl3: expert staging failed: ") +
                                                cudaGetErrorString((cudaError_t) error));
    }

    void worker_loop(int wid) {
        strata::aux_cpus::pin_current_thread();
        // CUDA's current device is thread-local; a stage on GPU1 cannot use a worker's default GPU0.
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
                // A spurious/late wake can see a generation without its own
                // notification. Only its fixed participant prefix may read jobs.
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
            // Also covers constructor unwinding after arena allocation. Pinned sources and arena
            // backing outlive all readers; do not rely on cudaFree's implicit synchronization.
            if (compute_stream) (void) cudaStreamSynchronize(compute_stream);
            if (work_stream) (void) cudaStreamSynchronize(work_stream);
        }
        for (Stage& st : stage) {
            for (uint8_t* p : st.buf) if (p != nullptr) (void) cudaFreeHost(p);
            for (cudaEvent_t e : st.done) if (e != nullptr) (void) cudaEventDestroy(e);
        }
#if !defined(_WIN32)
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
        // the contiguous pool carves every plane of a slot out of ONE allocation, owned by the
        // gate slot's `tr`: free that once per slot (the up/down `tr` pointers are interior)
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
        // explicit, ahead of the stream/event teardown below; ~WaveHost's own release() is then a no-op
        for (WaveHost& b : wave_host) b.release(compute_stream);
        workspace.reset();
        for (auto& p : host_plan) if (p.device) { (void)cudaFree(p.device); p.device = nullptr; }
        multi.reset();
        verify_graph.reset();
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
    impl_->scratch_contiguous = impl_->batch_cold_scratch && slots_per_layer != 0;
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
        cudaStreamCreateWithFlags(&impl_->compute_stream, cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("exl3: cannot create expert execution context");
    impl_->workspace = std::make_unique<Exl3MoeWorkspace>();
    impl_->multi = std::make_unique<MultiBuffers>();
    if (const char* timing = std::getenv("STRATA_EXL3_TIME"); timing && timing[0] && timing[0] != '0')
        for (auto& event : impl_->profile)
            if (cudaEventCreate(&event) != cudaSuccess) throw std::runtime_error("exl3: profiling event creation failed");
    if (const char* wmma = std::getenv("STRATA_EXL3_WMMA"); wmma && wmma[0] && wmma[0] != '0')
        impl_->wmma_group = true;   // opt-in (RDNA/WMMA group FFN, launcher-set): the reconstruct+BLAS
                                     // path stays the default without it
    // The RDNA-independent measured switches are ON by default (explicit "0" off) - see
    // strata/core/exl3_flags.hpp and notes/05-measured-numbers.md for each one's A/B.
    impl_->wave_sync = strata::core::exl3_flag("STRATA_EXL3_WAVESYNC", nullptr, true);
    impl_->pipe_stage = strata::core::exl3_flag("STRATA_EXL3_PIPE", nullptr, true);
    if (const char* v = std::getenv("STRATA_EXL3_EXPERT_BATCH"); v && v[0]) {
        impl_->expert_batch = v[0] != '0';   // opt-in (RDNA/WMMA batched group FFN, launcher-set)
    }
    if (const char* v = std::getenv("STRATA_EXL3_PREFILL_INDEXED_BATCH"))
        impl_->prefill_indexed_batch = (n_embd == 2560 || n_embd == 2048) && v[0] == '1' && !v[1];
    // STRATA_EXL3_RECON_BATCH (opt-in, the C2 batched weight reconstruction for the frac/low-K
    // experts - the Qwen-side EXPERT_BATCH's fraternal twin for the reconstruct+BLAS arm).  The
    // subgroup cap defaults to 8 experts; STRATA_EXL3_RECON_BATCH_MAX overrides (1..16).
    if (const char* v = std::getenv("STRATA_EXL3_RECON_BATCH"); v && v[0]) {
        impl_->recon_batch = v[0] != '0';
        if (const char* m = std::getenv("STRATA_EXL3_RECON_BATCH_MAX"); m && m[0])
            impl_->recon_batch_max = std::max(2, std::min(16, std::atoi(m)));
    }
    impl_->overlap_stage = strata::core::exl3_flag("STRATA_EXL3_OVERLAP", nullptr, true);
    if (const char* v = std::getenv("STRATA_EXL3_SMALL_M"); v && v[0] && v[0] != '0')
        impl_->small_m = true;   // opt-in: grouped small-M FFN on the HOST-IO decode windows whose
                                  // shape measured a win (see Impl); device arms and defaults untouched
    if (const char* v = std::getenv("STRATA_EXL3_PRIMARY_MULTIROW"); v && std::atoi(v) > 0) {
        if (exl3_fused_multirow_supported()) {
            impl_->primary_multirow = std::max(2, std::min(4, std::atoi(v)));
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
        impl_->primary_pack = true;   // default on: data transport only (pinned plan slabs); the
        impl_->pinned_plan = true;    // RDNA fused kernels stay gated by PRIMARY_MULTIROW
    }
    {   // numeric parse kept: unset -> the measured default 2, "0" -> off, N -> clamp [0,8]
        const char* v = strata::core::exl3_env("STRATA_EXL3_STAGE_INLINE");
        impl_->stage_inline = v != nullptr ? std::max(0, std::min(8, std::atoi(v))) : 2;
    }
    if (const char* v = std::getenv("STRATA_EXL3_STAGE_WAKE_LIMIT"); v && v[0] && v[0] != '0')
        impl_->stage_wake_limit = true;
    if (const char* v = std::getenv("STRATA_EXL3_SMALL_M_TRACE"); v && v[0] && v[0] != '0')
        impl_->small_m_trace = true;
    if (const char* v = std::getenv("STRATA_EXL3_PROF"); v && v[0] && v[0] != '0')
        impl_->prof = true;   // opt-in window-service profile (host counters only; see Impl)
    if (const char* v = std::getenv("STRATA_EXL3_PINNED_MMAP"); v && v[0] && v[0] != '0')
        impl_->pinned_mmap = true;
    impl_->pack_stage = strata::core::exl3_flag("STRATA_EXL3_PACK_STAGE", nullptr, true);
    if (impl_->pack_stage) impl_->packed_sources = std::make_unique<std::array<Impl::PackedExpert, 512>>();
    impl_->resident_direct_dma = strata::core::exl3_flag("STRATA_EXL3_RESIDENT_DIRECT_DMA", nullptr, false);
    if (impl_->overlap_stage && impl_->profile[0] != nullptr)   // the overlap-evidence events, TIME only
        for (auto& event : impl_->ov_ev)
            if (cudaEventCreate(&event) != cudaSuccess) throw std::runtime_error("exl3: profiling event creation failed");
    impl_->arena_requested = strata::core::exl3_flag("STRATA_EXL3_PREFILL_BORROW", nullptr, true);
    if (const char* v = std::getenv("STRATA_EXL3_CPU_TIER"); v && v[0] && v[0] != '0')
        impl_->cpu_tier = true;   // opt-in (B1): a caller's cpu_rows buffer switches the full-cache
                                  // policy from evict-and-admit to REFUSE (the GGUF pool's overflow)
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
                // Capacity views are METADATA ONLY (see capacity()): a resident backing built
                // before its deferred peer-complement activation serves source-mmap pointers
                // here, and that activation retires the mmap - never cache a host pointer.
                largest.trellis = nullptr; largest.suh = nullptr; largest.svh = nullptr;
                impl_->slot_caps.emplace(stem + "0." + proj, largest);
            }
        }
        std::fprintf(stderr, "exl3: variable-bit slot capacities scanned across all routed experts\n");
    }
    impl_->layout = impl_->model->expert_layout();
    // A ToAvx2Swz2 arena is Native ON THE DEVICE: the host order is the CPU tier's, and the
    // staging path converts on upload.  Workspaces/descriptors stay Native (see gpu_layout).
    impl_->swz2_arena = impl_->layout == Exl3TrellisLayout::Avx2Swz2;
    if (impl_->swz2_arena) impl_->layout = Exl3TrellisLayout::Native;
    // The ONE canonical format for this stream: all experts it will ever load share it (the
    // backing either covers every requested prefix or the mixed record refuses below, at the
    // first linear whose tag disagrees).  The workspace mode is set exactly once here, on a
    // fresh, drained workspace (nothing is enqueued or captured yet) - the device-only
    // descriptor tables (verify/handoff masked hits) read it from there.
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
    // STRATA_EXL3_SMALL_M: the flag's ENTIRE device and host budget is pre-reserved HERE, at
    // setup, before any window or graph exists - a device allocation inside run_multi deadlocks
    // under the verify graph's host-flag spin (measured; docs/EXL3-HIP-BENCH.md).  The envelope
    // is the worst graph-coexisting window (M <= 8 x k <= max_k) at the widest layer FFN; calls
    // exceeding it simply stay on the indexed GEMV.
    if (impl_->small_m) {
        int ff = 0;
        for (int l = layer_lo; l < layer_hi; ++l)
            ff = std::max(ff, impl_->model->linear(impl_->expert_prefix + std::to_string(l) +
                                                   ".mlp.experts.0.gate_proj").out());
        if (impl_->primary_multirow &&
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
        for (int p = 0; p < 2; ++p) {   // the flag-owned persistent plan sources: allocated ONCE
            impl_->sm_gfirst[p].reserve((size_t) impl_->small_m_envelope);
            impl_->sm_grows[p].reserve((size_t) impl_->small_m_envelope);
            impl_->sm_gg[p].reserve((size_t) impl_->small_m_envelope);
            impl_->sm_gu[p].reserve((size_t) impl_->small_m_envelope);
            impl_->sm_gd[p].reserve((size_t) impl_->small_m_envelope);
        }
    }
    // **THE STAGING COPIES GET THEIR OWN STREAM.**  They used to share the caller's, which put them behind
    // the resident experts' FFN: the double-buffered workers then blocked on their own DMA events for the
    // length of that FFN (measured: the staging went from 24 to 37 ms/token).  With a stream of their own
    // the copies start at once, and the miss FFN waits on one event instead.
    if (cudaStreamCreateWithFlags(&impl_->work_stream, cudaStreamNonBlocking) != cudaSuccess ||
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
    if (impl_->pipe_stage) for (cudaEvent_t& e : impl_->wave_done)   // the host bank's last enqueue
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            std::fprintf(stderr, "strata generate: EXL3 expert stream: no wave event\n");
            std::abort();
        }
    (void) stream;
    // The staging workers: enough to saturate the host's memory bandwidth on the miss reads, not more.
    if (const char* v = std::getenv("STRATA_EXL3_STAGE_INLINE_MEMCPY"); v && v[0])
        impl_->stage_inline_memcpy = std::max(0, std::min(64, std::atoi(v)));
    const char* nw = std::getenv("STRATA_EXL3_WORKERS");
    impl_->n_workers = nw != nullptr ? std::atoi(nw) : 4;
    if (impl_->n_workers < 0 || impl_->n_workers > 32)
        throw std::invalid_argument("exl3: STRATA_EXL3_WORKERS must be in [0,32]");
    // the largest piece any layer's expert has (the bitrate can differ per layer), and one expert's nine
    // pieces per layer for the host cache's slot layout
    impl_->ram_slot_bytes.assign((size_t) n_layers, 0);
    impl_->ram_off.assign((size_t) n_layers, {});
    for (int l = layer_lo; l < layer_hi; ++l) {
        const std::string b = impl_->expert_prefix + std::to_string(l) + ".mlp.experts.0.";
        size_t off = 0;
        int piece = 0;
        for (const char* p : {"gate_proj", "up_proj", "down_proj"}) {
            Exl3Linear L = impl_->capacity(b + p);
            (void) impl_->gpu_layout(L);   // refuses any tag this stream cannot stage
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
        // One backing, one copy: the managed RAM cache would hold a SECOND copy of the packed
        // planes beside the backing's immutable mmap.  Refuse loudly (the caller's explicit
        // byte count is not silently lowered), instead of doubling host memory behind it.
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
            // Without an event the DMA may still read a buffer when its next pread overwrites it.
            // Fall back as one pair, rather than running half of a double-buffered stage.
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
    // size the per-slot weight buffers from expert 0 of layer 0 (all experts in a layer share a shape)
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
        // STRATA_EXL3_BATCH_COLD_SCRATCH's pool (see Impl::scratch_contiguous); same abort as `alloc`
        if (!impl_->alloc_scratch_contiguous(mk, nullptr)) std::abort();
    } else {
    setup_scratch(impl_->scratch.g, impl_->scratch.gm, "gate_proj");
    setup_scratch(impl_->scratch.u, impl_->scratch.um, "up_proj");
    setup_scratch(impl_->scratch.d, impl_->scratch.dm, "down_proj");
    }
    // STRATA_EXL3_PIPE: the slots' last-reader events (the native prefill ring's `used`).  Created
    // only when the arm is on: the default path allocates nothing new and stays byte-identical.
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
    // Verify graphs wait for this pool. Allocating on that callback would synchronise the device
    // behind the waiting graph, so reserve the whole 8-token, max-k window before any launch.
    int max_ff = 0;
    for (int l = layer_lo; l < layer_hi; ++l)
        max_ff = std::max(max_ff, impl_->model->linear(impl_->expert_prefix + std::to_string(l) +
                                                      ".mlp.experts.0.gate_proj").out());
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
        // Price EXL3 prompt scratch before auto-sizing the cache; device inputs need no FP32 copy.
        impl_->multi->reserve(std::max(8, prefill_tokens), 4096, n_embd, false);
        impl_->workspace->reserve(4096, n_embd, max_ff, n_embd);
        if (impl_->expert_batch) // charge subgroup scratch before automatic cache sizing
            impl_->workspace->reserve_expert_batch(24, 4096, n_embd, max_ff, n_embd);
        // C2's slab is charged here too (2 x cap F16 matrices + the padded activations), so the
        // arena's auto-fill budget shrinks around it exactly like the other prompt scratch.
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

    // ---- the resident cache.  `-1` sizes it from the free VRAM: one slot in every layer costs
    // `per_slot` bytes, and what is left after this instance's own buffers is the budget.  The GGUF
    // path's `--expert-cache` is a global count because its blobs are one pool; here the stream is per
    // layer, so the count is per layer.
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
            impl_->batch_cold_scratch = false;   // a complete cache never evicts: nothing to protect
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
        // STRATA_EXL3_BATCH_COLD_SCRATCH: the bypass pool is sized HERE, at construction, BEFORE
        // the cache auto-sizing below reads the free VRAM - the cache absorbs its bytes and a
        // decode window never allocates (a cudaMalloc under the verify graph's host-flag spin
        // deadlocks; a window's bypasses are bounded by the pool they find).  One pool serves
        // every layer: a slot is one expert's planes, reused layer to layer behind each window's
        // barrier.  The envelope is the widest graph-coexisting window (8 rows x k).  k is the
        // model's routed count, which the stream learns only from enable_verify_graph; until
        // then the k-independent envelope (8 rows x max_k = 512) is taken ONLY where it costs
        // less than one cache rank (a one-layer model): on a 48-layer model it is 1209 MiB, ten
        // slots per layer of cache, for a k=10 window that needs 80 slots (189 MiB).  Else the
        // stream stays armed with at least 32 slots and enable_verify_graph tops the pool up to
        // 8 rows x k, still at setup.  Armed only where the cache cannot hold a whole layer; an
        // auto-sized cache is unknown here, so the flag is disarmed above if it is complete.
        if (impl_->batch_cold_scratch && slots_per_layer != 0) {
            const int have_slots = (int) impl_->scratch.g.size();
            size_t one = 0, free_b = 0, total_b = 0;
            for (const std::vector<Impl::Slot>* v : {&impl_->scratch.g, &impl_->scratch.u, &impl_->scratch.d})
                if (!v->empty()) one += (*v)[0].trb + (*v)[0].suhb + (*v)[0].svhb;   // ONE slot's three planes
            const int want = std::max(32, 8 * mk);
            (void) cudaMemGetInfo(&free_b, &total_b);
            int fit = have_slots;
            if (one) {
                const size_t budget = std::min(per_slot, free_b > reserve_device_bytes + (256u << 20)
                                               ? free_b - reserve_device_bytes - (256u << 20) : 0);
                fit = (int) std::min<size_t>((size_t) want, (size_t) have_slots + budget / one);
            }
            static bool batch_reported = false;   // one line per process: every stream sizes the same pool
            const int grown = fit >= want && impl_->grow_scratch(want, nullptr) ? want : have_slots;
            if (grown < 32) {
                // nothing was allocated: the pool is all-or-nothing, never a partial growth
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
            // STRATA_EXL3_PIPE: create the slots' last-reader events now and, when the cache was
            // auto-sized, give their bytes back from the slot count (a re-probe of the free VRAM):
            // the pipelined arm runs under the SAME total VRAM budget as the default one, not on
            // top of it.  With an explicit --expert-cache the count is the operator's call and the
            // event bytes (~1 MiB total) are simply reported by the A/B's vram_free_mib.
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
            // Validated ki/nj multiples of8 make scales32*ki/32*nj and trellis2*words*ki*nj
            // exact multiples of256. Therefore rank alignment adds ZERO bytes, including mixed K
            // (integer or half-integer: ki*nj is a multiple of 64 and a tile is 32*bits+16*frac
            // bytes, both factors multiples of 16) and hidden widths: the existing raw per-rank
            // auto/cache-event pricing is exact.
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
                    M.layout = impl_->gpu_layout(S);   // per-slot descriptors carry the STAGED bytes' tag
                }
            }
        }
    }
    impl_->active = impl_->cache;      // the whole cache is routable until a loan opens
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

// ================================ the stream loan ================================
// Contract in the header.  Both entry points hold `run_mu` (a loan never opens, grows or closes
// while a run is in flight) and drain the compute and staging streams first; a FAILED drain
// rejects the request with no state change - a failed sync means the context is unusable, and no
// loan is opened on top of it (nor any recovery claimed for it).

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
        if (L.filled < 0 || L.filled > impl_->layer_active(l) || L.at.size() != (size_t) L.filled) return false;
        std::vector<uint8_t> seen((size_t) L.filled, 0);
        for (const auto& kv : L.at) {
            if (kv.second < 0 || kv.second >= L.filled || seen[(size_t) kv.second]) return false;
            seen[(size_t) kv.second] = 1;
        }
    }
    return true;
}

// Validation seams (header): the ACTIVE loan's saved experts, and the LAST restore's placements,
// per owned layer, unique and ascending.  Call between run calls.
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
    // Lifetime counters unless STRATA_EXL3_TIME is printing per-window summaries (its resets make
    // deltas, not absolutes, the stable read).  Test evidence for the opt-in's real dispatch
    // coverage and the pre-reserve contract, not a control.
    if (calls) *calls = impl_->small_m_calls;
    if (routes) *routes = impl_->small_m_routes;
    if (stays) std::copy(std::begin(impl_->small_m_stays), std::end(impl_->small_m_stays), stays);
    if (workspace_bytes) *workspace_bytes = impl_->workspace->allocated_bytes();
    if (enabled) *enabled = impl_->small_m;
}

void Exl3ExpertStream::resident_direct_dma_debug(long long* jobs, long long* bytes,
                                                 long long* fallbacks, bool* enabled,
                                                 long long* swz2_pieces) const {
    // STRATA_EXL3_RESIDENT_DIRECT_DMA test evidence (lifetime counters, no reset): the
    // fast path must not be vacuous - `jobs` proves experts actually DMA'd straight from
    // the backing's registered arena, `bytes` the gather memcpy avoided, `fallbacks` the
    // packed-form experts that kept the gather while the flag was armed.
    if (jobs) *jobs = impl_->direct_dma_jobs;
    if (bytes) *bytes = impl_->direct_dma_bytes;
    if (fallbacks) *fallbacks = impl_->direct_dma_fallback;
    if (enabled) *enabled = impl_->resident_direct_dma;
    if (swz2_pieces) *swz2_pieces = impl_->swz2_pieces.load(std::memory_order_relaxed);
}

void Exl3ExpertStream::set_owned_elsewhere(const uint8_t* table, int64_t n_layers, int64_t n_expert) {
    // SETUP-ONLY and TRANSACTIONAL: call once at startup before any request (run paths read the
    // table lock-free afterwards; the table must outlive the stream - it is never read during
    // destruction).  On any failure nothing changes; on success any already-resident owned
    // expert is ERASED (run() consults residency before the exclusion, so a retained entry
    // would compute from cache and duplicate the owner's weights).
    const bool on = table != nullptr && n_layers > 0 && n_expert > 0;
    if (on && impl_->loan.ranks > 0)
        throw std::runtime_error("exl3: ownership exclusion cannot be enabled during an active loan");
    if (on) {
        const int want = std::max(impl_->max_k, impl_->active);   // scratch covers one full wave
        int prev = -1;
        (void) cudaGetDevice(&prev);
        const bool switched = cudaSetDevice(impl_->device) == cudaSuccess;
        const bool grown = switched && impl_->grow_scratch(want, nullptr);
        (void) cudaSetDevice(prev);
        if (!grown) throw std::runtime_error("exl3: ownership exclusion scratch growth failed");
    }
    // publish the table last, then drop any resident owned entries
    impl_->own_table = on ? table : nullptr;
    impl_->own_layers = n_layers;
    impl_->own_expert = n_expert;
    impl_->own_excl.store(0, std::memory_order_relaxed);
    if (on) {
        // A retained owned entry would compute from cache (run() checks residency first) and
        // duplicate the owner's weights.  Erasing one entry alone would leave the dense
        // [0, filled) slot layout with a hole (and confuse the loan machinery), so ANY owned
        // resident entry INVALIDATES its whole layer: map cleared, filled = 0.
        const std::lock_guard<std::mutex> lk(impl_->api_mu);
        for (int64_t l = 0; l < (int64_t) impl_->layers.size(); ++l) {
            auto& lay = impl_->layers[(size_t) l];
            bool touched = false;
            for (const auto& kv : lay.at)
                if (impl_->owned_elsewhere(l, kv.first)) { touched = true; break; }
            if (touched) {
                lay.at.clear();
                lay.filled = 0;
                ++impl_->own_excl;
            }
        }
    }
}

bool Exl3ExpertStream::holds(int64_t layer, int32_t expert) const {
    return layer >= 0 && layer < (int64_t) impl_->layers.size() &&
           impl_->layers[(size_t) layer].at.count(expert) != 0;
}

bool Exl3ExpertStream::excluded_elsewhere(int64_t layer, int32_t expert) const {
    // admission_excluded is the static own_table OR the pending-incoming reservation - the
    // exact union the admission loop refuses on (see the header comment for why callers
    // partitioning against the peer need this union and not owned_elsewhere alone).
    return impl_ != nullptr && impl_->admission_excluded(layer, expert);
}

// `--expert-profile` on the EXL3 cache: the GGUF R4.2e profile fill (generate.cpp) with the same
// file - each owned layer takes its hottest ranked pairs into its free slots, dense [0, filled)
// order, through the ordinary staging path.  The initial state only: the LRU keeps adapting (the
// EXL3 A/B #6 froze the cache and measured it badly hurt).  One filled slot is read back and
// compared against the source before returning - a residency right about indices and wrong about
// bytes produces a plausible token, which is this project's most expensive failure mode.
bool Exl3ExpertStream::warmup_fill(const std::vector<std::pair<int32_t, int32_t>>& ranked,
                                   int64_t* n_filled, int64_t* n_bytes, std::string& err) {
    if (n_filled) *n_filled = 0;
    if (n_bytes) *n_bytes = 0;
    if (impl_->cache <= 0) { err = "exl3: the warmup fill needs a slot cache"; return false; }
    if (impl_->loan.ranks > 0) { err = "exl3: the warmup fill runs only with no loan active"; return false; }
    if (ranked.empty()) return true;
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(impl_->device) != cudaSuccess) {
        err = "exl3: the warmup fill cannot select the stream device";
        return false;
    }
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { (void) cudaSetDevice(previous); }
    } restore{previous};
    // Per-layer buckets keep the ranking's order: each layer takes its hottest pairs first.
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
                if (lay.at.count(e) != 0) continue;                  // a duplicate rank or a resident
                if (impl_->admission_excluded(l, e)) continue;       // another tier's pair
                const int s = lay.filled++;                          // dense fill, like a miss
                impl_->prepare_expert(lay, s, e, false);             // startup: no queued readers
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
                lay.at[e] = s;
                lay.tick[(size_t) s] = ++lay.clock;
                if ((impl_->cold_adapt || impl_->batch_cold_scratch) && impl_->cold_init_freq > 0.f &&
                    e >= 0 && e < (int) lay.frequency.count.size()) {
                    const float r_frac = active > 1 ? float(active - 1 - s) / float(active - 1) : 0.f;
                    lay.frequency.count[(size_t) e] = impl_->cold_init_freq * (1.0f + r_frac);
                }
                if (first.first < 0) { first = {l, e}; first_slot = s; }
                // nine planes per expert: trellis ki*nj*2*words, suh ki*32, svh nj*32 bytes
                for (const Exl3Mat* m : {&lay.gm[(size_t) s], &lay.um[(size_t) s], &lay.dm[(size_t) s]})
                    bytes += (int64_t) m->ki * m->nj * (2 * m->words()) + ((int64_t) m->ki + m->nj) * 32;
                ++filled;
            }
            if (!impl_->jobs.empty()) impl_->stage_parallel();       // this layer's planes land
            impl_->jobs.clear();   // run paths clear at entry; a multi-drain caller MUST clear here -
                                   // re-running a drained packed job re-reads its reused descriptor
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
    // stage_parallel waits for the ENQUEUES, not the DMAs, and work_stream is non-blocking: sync
    // it here or the verify - and a first request's hit-path FFN - could read an unfinished upload.
    if (impl_->work_stream != nullptr && cudaStreamSynchronize(impl_->work_stream) != cudaSuccess) {
        err = "exl3: the warmup fill's uploads did not complete";
        return false;
    }
    // ---- one slot verified: every plane read back and compared against its source bytes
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
            std::vector<uint16_t> native;   // an Avx2Swz2 plane's native-order twin
            if (L.layout == Exl3TrellisLayout::Avx2Swz2) {
                native.resize(sz[0] / 2);
                strata::exl3_avx2_swz2_unpermute(L.trellis, native.data(),
                                                 (uint32_t) L.ki, (uint32_t) L.nj, L.bits);
                src[0] = native.data();     // the device holds the UNPERMUTED tiles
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
        if (impl_->cache > 0)
            for (const auto& entry : impl_->layers[l].at)
                if (entry.first < experts) out[(size_t) l * experts + entry.first] = entry.second;
}

int64_t Exl3ExpertStream::owned_exclusions() const {
    return impl_->own_excl.load(std::memory_order_relaxed);
}

Exl3ExpertStream::Loan Exl3ExpertStream::lend_tail(int ranks) {
    Loan out;   // address == nullptr: the request changed nothing
    if (ranks <= 0 || !loan_available()) return out;
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(impl_->device) != cudaSuccess) return out;
    struct RestoreDevice {
        int previous;
        ~RestoreDevice() { (void) cudaSetDevice(previous); }
    } restore{previous};
    if (ranks == impl_->loan.ranks) {          // a repeat of the current size: the same range again
        out.address = impl_->arena + (size_t) (impl_->cache - ranks) * impl_->arena_rank_bytes;
        out.bytes = (size_t) ranks * impl_->arena_rank_bytes;
        out.ranks = ranks;
        out.epoch = impl_->loan.epoch;
        return out;
    }
    // A shrink would have to hand ranks back selectively (restore first); one active rank stays
    // the floor (below it the cache degenerates into scratch while its bytes sit unreachable).
    if (ranks < impl_->loan.ranks || ranks > impl_->cache - 1) return out;
    const int new_active = impl_->cache - ranks;
    const int was_active = impl_->active;
    if (impl_->compute_stream && cudaStreamSynchronize(impl_->compute_stream) != cudaSuccess) return out;
    if (impl_->work_stream && cudaStreamSynchronize(impl_->work_stream) != cudaSuccess) return out;
    // Snapshot first, mutate last: everything that can throw runs while the loan is untouched.
    std::vector<Impl::TailRecord> add;
    add.reserve((size_t) (was_active - new_active) * (size_t) (impl_->layer_hi - impl_->layer_lo));
    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l)
        for (const auto& kv : impl_->layers[(size_t) l].at)
            if (kv.second >= new_active && kv.second < was_active)
                add.push_back({l, kv.first, kv.second, impl_->layers[(size_t) l].tick[(size_t) kv.second]});
    impl_->loan.saved.reserve(impl_->loan.saved.size() + add.size());   // may throw; still untouched
    impl_->loan.restored.assign((size_t) (impl_->layer_hi - impl_->layer_lo), {});   // ditto
    // Commit (noexcept): erase, append the records, clamp the dense watermark per layer.  The
    // mapped set stays exactly [0, filled) with filled <= new_active.
    for (const Impl::TailRecord& r : add) impl_->layers[(size_t) r.layer].at.erase(r.expert);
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
    if (impl_->loan.ranks == 0) return false;   // no loan: an invalid request, not a no-op
    // A failed drain leaves the loan exactly as it was: the stream makes no "safe cold retry"
    // claim for a context whose syncs already fail.
    if (impl_->compute_stream && cudaStreamSynchronize(impl_->compute_stream) != cudaSuccess) return false;
    if (impl_->work_stream && cudaStreamSynchronize(impl_->work_stream) != cudaSuccess) return false;
    const int owned = impl_->layer_hi - impl_->layer_lo;
    struct Place { int layer; int expert; int slot; };
    std::vector<Place> places;
    std::vector<std::unordered_map<int, int>> next_at((size_t) owned);
    std::vector<int> next_filled((size_t) owned, -1);
    std::vector<std::vector<int>> next_restored((size_t) owned);   // the placements, precomputed here
    bool ok = true;
    impl_->jobs.clear();
    impl_->ram_pinned.assign((size_t) impl_->ram_slots, 0);
    try {
        // Plan: per layer (deterministic order = layer order, then the record's original slot),
        // survivors extend that layer's OWN occupied prefix into its own tail.  `next_at` starts as
        // a copy of the layer's map, so a record whose expert is resident - or already placed by an
        // earlier record of the same expert (growth can re-lend a re-admitted expert) - is skipped
        // exactly once; a hot prefix copy always wins over the overwritten tail bytes.
        for (int li = 0; li < owned; ++li) {
            const int l = impl_->layer_lo + li;
            next_at[(size_t) li] = impl_->layers[(size_t) l].at;    // copy; may throw, nothing mutated
            next_filled[(size_t) li] = impl_->layers[(size_t) l].filled;
        }
        for (int li = 0; li < owned; ++li) {
            const int l = impl_->layer_lo + li;
            Impl::Layer& L = impl_->layers[(size_t) l];
            std::vector<const Impl::TailRecord*> records;
            for (const Impl::TailRecord& r : impl_->loan.saved) if (r.layer == l) records.push_back(&r);
            std::sort(records.begin(), records.end(),
                      [](const Impl::TailRecord* a, const Impl::TailRecord* b) { return a->slot < b->slot; });
            int slot = next_filled[(size_t) li];    // the layer's occupied prefix: [filled, active) is
            for (const Impl::TailRecord* rp : records) {   // unused, the tail is [active, cache)
                if (next_at[(size_t) li].count(rp->expert) != 0) continue;
            if (impl_->admission_excluded((int64_t) l, rp->expert)) {   // peer-owned or reserved incoming
                ++impl_->own_excl;
                continue;
            }
                // Bounded admission, not an overflow error: one loan's records all come from the
                // DISJOINT rank increments of its lends, so their count (and unique experts) never
                // exceeds the lent ranks and slot < cache always holds under the dense invariant -
                // filled <= active = cache - ranks.  Should that bound ever be violated, the excess
                // records in this deterministic order are DROPPED (not resident; ordinary misses
                // re-admit them) rather than failing a valid loan's restore.
                if (slot >= impl_->cache) break;
                impl_->cur_layer = l;
                impl_->prepare_expert(L, slot, rp->expert);   // queue the re-read (pread/pinned staging)
                next_at[(size_t) li][rp->expert] = slot;      // may throw; still only the copy
                next_filled[(size_t) li] = slot + 1;
                places.push_back({l, rp->expert, slot});
                next_restored[(size_t) li].push_back(rp->expert);
                ++slot;
            }
            if (impl_->cache >= impl_->max_layer_experts && slot < impl_->cache) {
                for (int e = 0; e < impl_->max_layer_experts && slot < impl_->cache; ++e) {
                    if (next_at[(size_t) li].count(e) != 0) continue;
                    if (impl_->admission_excluded((int64_t) l, e)) continue;
                    impl_->cur_layer = l;
                    impl_->prepare_expert(L, slot, e);
                    next_at[(size_t) li][e] = slot;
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
        // Drain the partial uploads (their pinned/fd sources must be released), publish nothing.
        (void) cudaStreamSynchronize(impl_->work_stream);
        std::fprintf(stderr, "exl3 stream: loan restore failed: %s; every layer's residency invalidated\n",
                     error.what());
        ok = false;
    }
    if (ok) {
        // Publish only after every copy completed, and only with operations that cannot throw or
        // allocate: swap the prepared maps, placements and all in one noexcept sequence.
        for (int li = 0; li < owned; ++li) {
            Impl::Layer& L = impl_->layers[(size_t) (impl_->layer_lo + li)];
            L.at.swap(next_at[(size_t) li]);
            L.filled = next_filled[(size_t) li];
            if ((size_t) li < impl_->loan.restored.size())
                impl_->loan.restored[(size_t) li].swap(next_restored[(size_t) li]);
        }
        for (const Place& p : places)
            impl_->layers[(size_t) p.layer].tick[(size_t) p.slot] = ++impl_->layers[(size_t) p.layer].clock;
    } else {
        // The run error paths' rule: a slot that may hold half-uploaded bytes - device or host RAM
        // cache alike - must never be advertised.  Capacity is still returned; the next calls
        // rebuild residency with ordinary misses.  A restore that RAN and failed placed nothing.
        for (Impl::Layer& L : impl_->layers) { L.at.clear(); L.filled = 0; }
        for (Impl::RamLayer& rl : impl_->ram_layers) { rl.at.clear(); rl.filled = 0; }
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
    return n;
}

Exl3ExpertStream::CacheStats Exl3ExpertStream::cache_stats() const { return impl_->cache_statistics_value; }

std::vector<int32_t> Exl3ExpertStream::cache_lru_order(int layer) const {
    const auto& c = impl_->layers.at(layer);
    std::vector<std::pair<uint32_t, int32_t>> ordered;
    for (const auto& entry : c.at) ordered.emplace_back(c.tick[entry.second], entry.first);
    std::sort(ordered.begin(), ordered.end());
    std::vector<int32_t> ids;
    for (const auto& entry : ordered) ids.push_back(entry.second);
    return ids;
}

void Exl3ExpertStream::enable_verify_graph(int max_tokens, int k) {
    if (impl_->verify_graph) return;
    if (max_tokens < 1 || max_tokens > 8 || k < 1 || k > impl_->max_k)
        throw std::invalid_argument("exl3: invalid verifier graph capacity");
    // STRATA_EXL3_BATCH_COLD_SCRATCH: the constructor sized the pool for the k-independent
    // envelope (8 rows x max_k) or kept at least 32 slots; now the real window is known, so
    // top the pool up to 8 rows x this k - SETUP time, before any graph exists, never in a
    // window.  A top-up that would not leave 256 MiB is skipped: the window's bypasses are
    // bounded by the pool they find, so a short pool only means fewer protected misses.
    if (impl_->batch_cold_scratch) {
        const int want = std::max(32, 8 * k);
        const int have = (int) impl_->scratch.g.size();
        if (want > have) {
            size_t one = 0, free_b = 0, total_b = 0;
            for (const std::vector<Impl::Slot>* v : {&impl_->scratch.g, &impl_->scratch.u, &impl_->scratch.d})
                if (!v->empty()) one += (*v)[0].trb + (*v)[0].suhb + (*v)[0].svhb;   // ONE slot's three planes
            (void) cudaMemGetInfo(&free_b, &total_b);
            if (free_b > (size_t) (want - have) * one + (256u << 20)) {
                if (impl_->grow_scratch(want, nullptr))
                    std::fprintf(stderr, "exl3 batch cold scratch: pool topped up to %d expert slots (%.0f MiB) for 8 rows x k=%d\n",
                                 want, double(want) * double(one) / 1048576.0, k);
                else
                    impl_->batch_cold_scratch = false;   // incomplete growth: the stream needs destruction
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
    // The graph's OWN workspace: its masked-hit/slot tables are device-only descriptors, so
    // their physical format is workspace state.  This whole buffer set is BRAND NEW here
    // (nothing captured, nothing queued - enable_verify_graph returns early if one exists),
    // which is exactly the drained init window set_trellis_layout requires.  The table content
    // is published right after by refresh_verify_graph from the cache slots' tagged mats.
    v->workspace.set_trellis_layout(impl_->layout);
    // The callback's miss count can grow after the first captured window too.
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
    // API contract (set_window_graph_hits/refresh): window_tokens is validated BEFORE any
    // use - negative values are illegal, and anything above the frame's max_tokens would
    // publish tables for windows the frame cannot carry. With window_tokens bounded to
    // [0, max_tokens <= 8] and k <= 64, the tokens*k product below cannot overflow int;
    // the range check is deliberately first so that property holds by construction.
    if (window_tokens < 0 || window_tokens > v.max_tokens)
        throw std::invalid_argument("exl3: refresh_verify_graph window_tokens must be in "
                                    "[0, " + std::to_string(v.max_tokens) + "] (got " +
                                    std::to_string(window_tokens) + ")");
    // Quiescent seam (the documented "no verifier window in flight" contract): a frame
    // that ABORTED never reached complete_decode_handoff's end_host, so its host bracket
    // may still be open here. This thread owns the table once the frame is drained; close
    // any stale bracket so no later host-IO call can drop groups against a stale record.
    v.host_active = false;
    // The STICKY abort flag also clears at this drained seam: a caller that has observed
    // the failfast release and drained both streams may resume the handoff protocol on a
    // fresh ring. The engine itself never does (its worker error is sticky - every later
    // forward rethrows); this is the API-level recovery point, deliberately not in
    // abort_decode_handoff (that one stays publish-only and concurrent-safe). Graph-only
    // streams have no handoff buffers - the event is the arm marker.
    if (v.decode_ready) {
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile uint32_t*) v.decode_abort.host = 0;
    }
    if (v.check) std::fill_n(v.completed.host, impl_->n_layers, 0u);
    // A multirow window's hit snapshot is armed only when the opt-in is on AND the ACTIVE
    // cache holds window_tokens*k slots: every distinct expert of a T-row window then fits
    // beside its hits, so the service side's miss admission can always find an unpinned
    // victim slot and no descriptor a hit still reads is ever evicted mid-window. Failing
    // either condition, windows fall back to the null table (all-miss handoff).
    v.window_hit_tokens = v.window_hits && window_tokens > 1 &&
                                  impl_->active >= window_tokens * v.k
                              ? window_tokens : 0;
    const int need = window_tokens > 1 ? window_tokens * v.k
                                       : (v.decode_ready ? v.k : v.max_tokens * v.k);
    // Called with no verifier window in flight. Prefill, loans and other request paths may
    // have changed residency since the previous window; rebuild from the authoritative map.
    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
        Exl3Mat* table = v.table.host + (size_t) l * 3 * 512;
        std::fill_n(table, 3 * 512, Exl3Mat{});
        // With a smaller active cache, preserve the existing bounded host waves. A hit
        // snapshot is used only when a whole window's distinct experts fits beside its hits.
        const int lay_act = impl_->layer_active(l);
        if (lay_act < need) continue;
        const auto& c = impl_->layers[l];
        int rates = 0;
        bool eligible = v.decode_ready && strata::core::exl3_flag("STRATA_EXL3_RDNA_NATIVE", nullptr, false);
        for (const auto& entry : c.at) {
            const int e = entry.first, s = entry.second;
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
    if (!enabled) v.window_hit_tokens = 0;   // later refreshes keep the null-table default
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
    // A1a: window handoffs have NO GPU hits unless the opt-in armed them AND the last
    // refresh declared this window's tables valid (refresh's active >= T*k gate). The
    // null table keeps every route a host-served miss - the original byte path.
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
    const auto& rec = v.record.host[layer]; // doorbell's system fence published this record
    impl_->observe_frequency(layer, rec.ids, rec.routes, rec.routes / v.k);
    if (impl_->route_observer) impl_->route_observer(impl_->route_observer_user, layer, rec.ids, rec.routes);
    ++v.layers; v.hit_routes += rec.routes - rec.misses; v.miss_routes += rec.misses;
    v.all_hit_layers += rec.misses == 0;
    // Preserve hits' LRU use before any miss admissions, once per expert in ascending order,
    // matching the host route planner. Miss service pins these slots until staging is done.
    if (impl_->cache > 0) {
        auto& c = impl_->layers[layer];
        bool seen[512] = {};
        for (int r = 0; r < rec.routes; ++r) if (rec.hit[r]) seen[rec.ids[r]] = true;
        for (int e = 0; e < 512; ++e) {
            if (!seen[e]) continue;
            const auto it = c.at.find(e);
            if (it == c.at.end()) throw std::runtime_error("exl3: graph hit lost residency before host service");
            c.tick[it->second] = ++c.clock;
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
    if (!exl3_ar_device_supported() || max_tokens < 1 || max_tokens > 8 || k < 1 || max_tokens * k > 256)
        return false;
    if (impl_->cache <= 0 || impl_->min_layer_cap < impl_->max_layer_experts ||
        impl_->own_table != nullptr || impl_->pending_table != nullptr)
        return false;
    const bool b8 = impl_->layout == Exl3TrellisLayout::Band8;
    auto ar = std::make_unique<AllResidentGraphBuffers>();
    ar->max_tokens = max_tokens;
    ar->k = k;
    ar->n_experts = impl_->max_layer_experts;
    ar->layer_ff.assign((size_t) impl_->n_layers, 0);
    ar->layer_bits.assign((size_t) impl_->n_layers, 0);
    ar->layer_frac.assign((size_t) impl_->n_layers, 0);
    for (int l = impl_->layer_lo; l < impl_->layer_hi; ++l) {
        const auto g0 = impl_->model->linear(impl_->expert_base(l, 0) + "gate_proj");
        const auto u0 = impl_->model->linear(impl_->expert_base(l, 0) + "up_proj");
        const auto d0 = impl_->model->linear(impl_->expert_base(l, 0) + "down_proj");
        if (g0.cb != 2 || u0.cb != 2 || d0.cb != 2 ||
            (g0.frac != 0 && g0.frac != 1) || g0.frac != u0.frac || g0.frac != d0.frac ||
            g0.bits != u0.bits || g0.bits != d0.bits ||
            g0.bits < 2 || g0.bits > (g0.frac ? (b8 ? 3 : 4) : 5))
            return false;
        ar->layer_ff[(size_t) l] = g0.out();
        ar->layer_bits[(size_t) l] = g0.bits;
        ar->layer_frac[(size_t) l] = g0.frac;
        ar->max_ff = std::max(ar->max_ff, g0.out());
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
            const auto it = c.at.find(e);
            if (it == c.at.end() || it->second < 0 || it->second >= impl_->active || impl_->owned_elsewhere(l, e)) {
                ar.valid = false;
                ar.last_active = -1;
                return false;
            }
            const int s = it->second;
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
    exl3_ar_launch_grouped(
        ar.device_table.p + (size_t) layer * 3 * (size_t) ar.table_stride,
        ar.layer_bits[(size_t) layer],
        ar.layer_frac[(size_t) layer],
        impl_->layout == Exl3TrellisLayout::Band8,
        ar.n_experts,   // the bounds check AND the table stride: an id >= n_experts is an absent expert
        xm, ids, n_tok, k,
        impl_->n_embd, ar.layer_ff[(size_t) layer],
        ar.x16.p, ar.gate.p, ar.up.p, ar.down.p,
        ar.gfirst.p, ar.grows.p, ar.in_rows.p, ar.dest.p,
        parts_out, stream, ar.workspace);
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
    // Empty-hit windows use the original host planner, including its optional arithmetic arm.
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
    // Sequence reuse is safe: each publish follows the previous layer's complete compute
    // on this stream. A stale event/flag is never interpreted as a new publication.
    const uint32_t ring = ++v.decode_ring;
    verify_graph_publish(layer, x, ids, 1, k, v.decode_x.device, v.decode_ids.device,
                         v.decode_seq.device + layer, ring, stream);
    if (cudaEventRecord(v.decode_ready, (cudaStream_t) stream) != cudaSuccess)
        throw std::runtime_error("exl3: decode publication event failed");
    verify_graph_hits(layer, x, ids, 1, k, out, ring, stream);
    const auto started = std::chrono::steady_clock::now();
    while (*(volatile uint32_t*) (v.decode_seq.host + layer) != ring) {
        // Query flushes driver submissions, including WDDM, without waiting for hit FFNs.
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
        // Multirow window. With NO hits this keeps the original accounting: the host
        // planner (run_multi below) observes frequency and admits exactly once by itself.
        // With hits (the set_window_graph_hits opt-in), the SAME begin_host contract as
        // T1 applies: observation and LRU ticks exactly once, hit slots pinned through
        // miss admission, and host_active drops the hit groups from the complement.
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
    // Failfast ONLY: this publishes the abort flag and nothing else. host_active belongs
    // to the service owner's thread between begin/complete; writing it here (from the
    // producer or the shutdown path) would race the worker's own read/write. The stale
    // bracket an aborted frame leaves behind is cleared by recover_host_service() from
    // the owner after unwind, or by the next refresh on a drained frame - never here.
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile uint32_t*) impl_->verify_graph->decode_abort.host = 1;
}

void Exl3ExpertStream::recover_host_service() {
    // The ABORT-PATH recovery for the host bookkeeping only. Call from the SERVICE owner
    // after an aborted frame's unwind, or with the frame quiescent (joined/drained):
    // clears a host-service bracket a frame that never reached complete_decode_handoff
    // left open, so no later host-IO call can drop groups against that stale record.
    // Never publishes, never touches device state; abort_decode_handoff stays the
    // concurrent-safe failfast. No mutex: not reachable while the owner is inside a call.
    if (impl_->verify_graph) impl_->verify_graph->host_active = false;
}

bool Exl3ExpertStream::run_single_impl(int layer, const float* x_f32, const int* ids, int k, float* out,
                                      void* stream, uint8_t* cpu_rows, bool device_io) {
    if (k == 0) return true;
    if (k < 0 || k > impl_->max_k || layer < impl_->layer_lo || layer >= impl_->layer_hi ||
        x_f32 == nullptr || ids == nullptr || out == nullptr) return false;
    // STRATA_EXL3_CPU_TIER (B1): without the env switch a caller's buffer changes nothing
    if (cpu_rows != nullptr && !impl_->cpu_tier) cpu_rows = nullptr;
    if (cpu_rows != nullptr) std::memset(cpu_rows, 0, (size_t) k);
    for (int i = 0; i < k; ++i) if (ids[i] < 0 || ids[i] >= 512) return false;
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < i; ++j)
            if (ids[i] == ids[j]) return device_io ? false : run_multi(layer, x_f32, ids, 1, k, out, stream, cpu_rows);
    const std::lock_guard<std::mutex> run_lock(impl_->run_mu);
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
    const bool timing = timing_env && !device_io;   // async work is timed on the caller's stream
    // run_multi already uses the small-wave policy. Opt in separately for the legacy
    // single-token host API, whose packed expert misses otherwise wake the entire pool.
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
        std::memset(base + 3 * bytes, 0, (size_t) rows * sizeof(int));   // one shared input token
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
    // ---- which slots this token's k experts live in.  A cache hit costs nothing; a miss reads the
    // expert out of the mmap and uploads it into the least recently used slot of this layer.
    // `active` (not `cache`): while a loan is open only the prefix is routable/evictable; k above
    // it takes the scratch, never a lent rank.
    const int active = (impl_->cache > 0 && layer >= 0 && layer < (int) impl_->layers.size())
        ? impl_->layer_active(layer) : impl_->active;
    std::vector<Exl3Mat> gm, um, dm;                 // the no-split path (no cache): one list of k
    std::vector<Exl3Mat> hg, hu, hd, mg, mu, md;     // the split path: resident rows and miss rows
    std::vector<int> hrow, mrow;
    Impl::Layer* cache = (impl_->cache > 0 && layer >= 0 && layer < (int) impl_->layers.size() &&
                          k <= active) ? &impl_->layers[(size_t) layer] : nullptr;
    impl_->cur_layer = layer;
    if (device_io) {
        // Reserve for BOTH passes before any hit kernels enqueue: miss growth must never free
        // scratch still being read by hits. No allocations occur against a pending peer wait.
        const int ff = impl_->model->linear(impl_->expert_base(layer, ids[0]) + "gate_proj").out();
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
            auto it = cache->at.find(e);
            int s = -1;
            const bool resident = it != cache->at.end();
            if (resident) {
                s = it->second;
                ++impl_->hits;
            } else if (impl_->admission_excluded(layer, e)) {
                // owned by another tier (peer): COMPUTE on the fallback path without admitting -
                // the bounded scratch, never a cache slot and never a lent rank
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
                // STRATA_EXL3_CPU_TIER: with the cache FULL, REFUSE instead of evicting (the GGUF
                // pool's overflow policy): no admission, no upload, the slot set stays as it is.
                // The caller computes this row on the CPU; `out` gets a zeroed row below.
                // STRATA_EXL3_CPU_MAX_PER_CALL bounds the per-call refusals (see the pre-pass).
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
                    s = cache->filled++;                 // still filling: the slots are handed out in order
                } else {
                    s = -1;
                    if (!verify_graph_host_active() && !impl_->frequency_policy) {
                        s = (int) (std::min_element(cache->tick.begin(), cache->tick.begin() + active) -
                                   cache->tick.begin());
                    }
                    for (int candidate = 0; (verify_graph_host_active() || impl_->frequency_policy) && candidate < active; ++candidate) {
                        bool pinned = false;
                        // Protect the current route set, including GPU snapshot hits omitted
                        // from this compact miss call. Admission cannot overwrite live weights.
                        for (int q = 0; q < k; ++q) {
                            const auto at = cache->at.find(ids[q]);
                            pinned |= at != cache->at.end() && at->second == candidate;
                        }
                        if (verify_graph_host_active()) {
                            const auto& rec = impl_->verify_graph->record.host[layer];
                            for (int q = 0; q < rec.routes; ++q) if (rec.hit[q]) {
                                const auto at = cache->at.find(rec.ids[q]);
                                pinned |= at != cache->at.end() && at->second == candidate;
                            }
                        }
                        // (the single-token path keeps its policy: frequency only under CACHE_POLICY/COLD_ADAPT)
                        if (!pinned && impl_->prefer_victim(*cache, score, candidate, s, impl_->frequency_policy)) s = candidate;
                    }
                    if (s < 0) throw std::runtime_error("exl3: no unpinned decode admission slot");
                    for (auto victim = cache->at.begin(); victim != cache->at.end(); ++victim)
                        if (victim->second == s) { cache->at.erase(victim); break; }
                }
                impl_->prepare_expert(*cache, s, e);
                cache->at[e] = s;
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
        // no cache: nothing is resident, so the whole FFN follows the staging (the split has nothing to run early)
        impl_->stage_parallel(run_stage || device_io);
        // the FFN reads the staged slots, so it waits the staging event HERE: the shared
        // `stage_done` wait below runs after these kernels are already queued, too late for them
        if (!impl_->jobs.empty() &&
            (cudaEventRecord(impl_->stage_done, impl_->work_stream) != cudaSuccess ||
             cudaStreamWaitEvent(st, impl_->stage_done, 0) != cudaSuccess))
            throw std::runtime_error("exl3: expert upload event failed");
        if (device_io) {
            std::vector<int> identity((size_t) k);
            for (int i = 0; i < k; ++i) identity[(size_t) i] = i;
            dispatch(0, gm, um, dm, identity, impl_->d_rows);
        } else {
            exl3_moe_rows(gm.data(), um.data(), dm.data(), ids, k, impl_->d_x, impl_->d_rows, stream, impl_->workspace.get());
        }
        // consumed: the shared tail below must not re-stage them (a duplicate copy would race
        // these kernels)
        impl_->jobs.clear();
    }
    // **THE RESIDENT HALF'S FFN RUNS WHILE THE MISSES ARE READ.**  Their weights are already in VRAM, so
    // nothing has to wait for the host: the kernel is enqueued before the workers start, and the miss FFN
    // follows the staging copies on the same stream.  Without the split the whole FFN waited for the last
    // miss, which is most of the doorbell.
    if (!hrow.empty())
        dispatch(0, hg, hu, hd, hrow, impl_->d_hit);
    impl_->stage_parallel(run_stage || device_io);
    const auto t_up1 = std::chrono::steady_clock::now();
    // the miss FFN (and the scatter) read what the staging wrote: order them after it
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
    // The staging-stream barrier only matters when THIS call staged something (a miss read): the
    // FFN's own reads are already ordered by the stage_done event wait above, and the barrier's
    // other job - holding the staging buffers until their DMAs drain before the next call reuses
    // them - is vacuous when jobs is empty, which is every call of a warm window.  Output-
    // identical either way; a sync of an idle non-blocking stream is pure latency.
    if (impl_->work_stream != nullptr && !impl_->jobs.empty())
        (void) cudaStreamSynchronize(impl_->work_stream);   // its copies feed this layer's FFN
    if (se != cudaSuccess) std::fprintf(stderr, "exl3 stream run(layer=%d): %s\n", layer, cudaGetErrorString(se));
    // The scatter above copied every k row from the device, refused ones included (garbage
    // there); the caller overwrites them, but zero them so a skipped overwrite can never leak
    // plausible-looking values from a previous token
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
        for (auto& layer_cache : impl_->layers) { layer_cache.at.clear(); layer_cache.filled = 0; }
        for (auto& layer_cache : impl_->ram_layers) { layer_cache.at.clear(); layer_cache.filled = 0; }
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
        impl_->batch_cold_tokens = 2;   // protect 3..8-row multi-slot windows (including 2-slot --batch-mtp)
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
            for (const auto& kv : lay.at)
                if (kv.second >= 0 && kv.second < act)
                    mn = std::min(mn, lay.frequency.count[(size_t) kv.first]);
            *min_res_freq = mn < 1e29f ? mn : 0.f;
        }
    }
}

void Exl3ExpertStream::classify(int layer, const int32_t* ids, int tokens, int k, uint8_t* flags) const
{
    // STRATA_EXL3_CPU_TIER's overlap helper: the refusal decision run()/run_multi would make
    // RIGHT NOW, without side effects.  flags[t*k+j] = 1 marks a route the call will refuse
    // (cache full, nothing admitted or evicted for it); the caller starts its CPU tier on
    // those rows, then calls run/run_multi with the SAME buffer, whose decision is recomputed
    // identically (the cache state cannot change between the two on one calling thread).
    // The per-path consumption order is mirrored exactly: the single-token loop walks routes
    // in order, the multi plan groups misses by ascending expert id - a divergence would
    // refuse a different expert than the CPU computed, and the row would be nobody's.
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
            const bool resident = cache->at.count(e) != 0 ||
                                  std::find(admitted.begin(), admitted.end(), e) != admitted.end();
            if (resident || impl_->admission_excluded(layer, e)) continue;
            if (fill_room > 0) { --fill_room; admitted.push_back(e); continue; }
            if (cpu_cap > 0 && refused + 1 > cpu_cap) continue;
            flags[i] = 1;
            ++refused;
        }
        return;
    }
    // multi: the plan's groups (post-resident-prioritization) keep the misses in ascending
    // expert order, and only misses consume fill room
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
        if (cache->at.count(e) != 0 || impl_->admission_excluded(layer, e)) continue;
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
    // The device complement rides the SAME pinned/packed dispatch slabs the T1 device arm
    // requires (run_decode_device's gate): without them the arm's plan uploads would be
    // pageable - the exact 2026-10-28 regression (five pageable pieces, ~0.5 ms/layer) -
    // so the caller keeps the host-IO complement instead. Pure host query.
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
    // STRATA_EXL3_CPU_TIER (B1): host-IO calls only (the prefill arm never passes a buffer),
    // and the env switch must be on
    if (cpu_rows != nullptr && (!impl_->cpu_tier || device_io)) cpu_rows = nullptr;
    if (cpu_rows != nullptr) std::memset(cpu_rows, 0, (size_t) tokens * (size_t) k);
    const std::lock_guard<std::mutex> lock(impl_->run_mu);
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
            // A fixed mask, not a second admission decision: the CPU job already
            // owns these destinations. Validate entire groups before any upload.
            std::vector<uint8_t> drop(plan.experts.size());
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
            // The GPU's mask is the pre-admission snapshot, not a map that miss service may
            // mutate. Drop whole expert groups while retaining original destinations/tokens.
            // window_device (STRATA_MIMO_WINDOW_DEVICE_MISSES): the device-input complement
            // serves the SAME host bracket as the host-IO complement, so it drops the
            // published hit groups the same way - the producer's inline kernels own those
            // rows on another stream, and this arm must never write them. The prefill device
            // arm (run_device) never runs under an open bracket and keeps the original
            // !device_io behavior.
            const auto& rec = impl_->verify_graph->record.host[layer];
            std::vector<uint8_t> drop(plan.experts.size(), 0);
            for (size_t g = 0; g < plan.experts.size(); ++g)
                for (int r = 0; r < rec.routes; ++r)
                    if (rec.ids[r] == plan.experts[g] && rec.hit[r]) { drop[g] = 1; break; }
            plan.drop_groups(drop);
            if (plan.experts.empty()) return true;
        }
        if (skip_owned && impl_->own_table != nullptr) {
            std::vector<uint8_t> drop(plan.experts.size());
            for (size_t g = 0; g < plan.experts.size(); ++g)
                drop[g] = impl_->owned_elsewhere(layer, plan.experts[g]);
            plan.drop_groups(drop);   // destinations retain the original token*k+j indices
            if (plan.experts.empty()) {
                if (p2p_async) {
                    signal_p2p_primary_done_kernel<<<1, 1, 0, st>>>(
                        p2p_prim_done, p2p_gen, p2p_empty_peer_done);
                    if (cudaGetLastError() != cudaSuccess) return false;
                    (void) cudaStreamQuery(st);
                }
                return true;   // all peer-owned: no input upload or GPU work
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
        // STRATA_EXL3_SMALL_M: this call's enablement.  HOST-IO arms only (device_io is the
        // prefill path), and ownership-elsewhere bypasses it unless this is the explicit peer
        // complement (owned groups have already been removed). NOTHING is allocated here:
        // the flag's device and host
        // budget is the setup-time envelope (see the constructor), and a call exceeding the
        // envelope - or one where anything would have to grow - simply stays on the indexed
        // GEMV, because a device allocation under the verify graph's flag-spin deadlocks and
        // the host callback must not allocate at all.
        const bool device_small = device_io && tokens <= 8 &&
            strata::core::exl3_flag("STRATA_EXL3_DEVICE_SMALL_M", nullptr, false);
        // window_device admits the HOST arm's small-M dispatch on the device complement:
        // same threshold, same entry points (the packed grouped plan), so the arm matches
        // the host complement's arithmetic at every shape instead of silently staying
        // indexed where the host arm grouped (or the reverse).
        const bool small_m_on = impl_->small_m && (!device_io || device_small || window_device) &&
                                (impl_->own_table == nullptr || skip_owned || (device_small && cpu_skip)) &&
                                std::min(tile, tokens * k) <= impl_->small_m_envelope;
        if (impl_->small_m_trace)
            std::fprintf(stderr, "smtrace call layer=%d tokens=%d k=%d groups=%zu small_m_on=%d\n",
                         layer, tokens, k, plan.experts.size(), (int) small_m_on);
        impl_->cur_layer = layer;
        auto* cache = impl_->cache > 0 ? &impl_->layers[(size_t) layer] : nullptr;
        // STRATA_EXL3_BATCH_COLD_SCRATCH: a wide window of an armed stream selects victims by
        // frequency and may serve a cold miss from scratch.  The count is a host array the GPU
        // never reads, so an armed stream updates it under the verify graph too (<= rows x k
        // increments in L1); without the flag the graph's window observes nothing, as before.
        const bool batch_cold = cache != nullptr && impl_->batch_cold_scratch;
        const bool batch_select = batch_cold && tokens > impl_->batch_cold_tokens;
        const bool frequency_selection = batch_select ||
            (impl_->frequency_policy && (!device_io || impl_->frequency_prefill || window_device));
        if (cache && batch_cold && !impl_->frequency_policy) {
            // an armed stream keeps this count itself, with the per-window aging above (the
            // caller's observe_decode_window is told not to add its own, see batch_cold_armed)
            if (!device_io && impl_->pre_observed_layer == layer) impl_->pre_observed_layer = -1;
            impl_->observe_batch(*cache, ids, tokens, k);
        } else if (cache && impl_->frequency_policy) {
            bool observed = false;
            if (!device_io && impl_->pre_observed_layer == layer) {
                impl_->pre_observed_layer = -1;
                observed = true;                      // the caller's observe_decode_window did it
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
        // A loan's lent tail is outside every scan below: waves, fills and evictions only ever see
        // the active prefix, so staging never targets a rank the borrower owns.
        const int active = cache ? impl_->layer_active(layer) : impl_->active;
        if (cache && !cache->at.empty()) {
            const auto prof_t1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            std::vector<uint8_t> resident(plan.experts.size());
            for (size_t g = 0; g < plan.experts.size(); ++g)
                resident[g] = cache->at.count(plan.experts[g]) != 0;
            plan.prioritize_resident(resident);
            if (prof) impl_->prof_plan_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - prof_t1).count();
        }
        // ---- STRATA_EXL3_CPU_TIER (B1): the full-cache refusal pre-pass.  A group the cache
        // would have to EVICT for is refused outright - nothing admitted, evicted or uploaded -
        // its routes flagged in cpu_rows for the caller to compute on the CPU, and the group
        // dropped from the plan so every arm below (waves, overlap split, batching, tiles)
        // sees GPU work only and never writes the refused rows.  `fill_room` mirrors the
        // admission loop's accounting exactly: only a miss with room consumes a fill slot, so
        // the split here and the admissions below agree on which experts this call uploads.
        // STRATA_EXL3_CPU_MAX_PER_CALL caps the refusal count per call (in ROUTES): beyond the
        // cap the miss keeps today's evict-and-upload, bounding the CPU tier's share of a
        // window when the tail is heavier than the CPU can hide (measured: 47% of routes on
        // the CPU cost PROSE 21% vs control; a bounded share keeps the win without the loss).
        if (cpu_rows != nullptr && cache != nullptr) {
            int fill_room = active - cache->filled;
            static const int cpu_cap = [] {
                const char* v = std::getenv("STRATA_EXL3_CPU_MAX_PER_CALL");
                return (v != nullptr && std::atoi(v) > 0) ? std::atoi(v) : 0;
            }();
            int refused_routes = 0;
            std::vector<uint8_t> drop(plan.experts.size(), 0);
            bool any = false;
            for (size_t g = 0; g < plan.experts.size(); ++g) {
                const int e = plan.experts[g];
                if (cache->at.count(e) != 0) continue;             // resident: a GPU hit
                if (impl_->admission_excluded(layer, e)) continue;    // peer/reserved incoming scratch path
                if (fill_room > 0) { --fill_room; continue; }      // the loop below admits this
                const int rows = plan.offsets[g + 1] - plan.offsets[g];
                if (cpu_cap > 0 && refused_routes + rows > cpu_cap) continue;   // over the cap: evict as today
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
        // The per-wave host sources (the route/matrix arrays the FFN entry points upload from
        // pageable memory) live in a two-bank ring: with STRATA_EXL3_PIPE a wave's FFN may still be
        // in flight while the next wave rebuilds its own bank, so bank (W-2)'s vectors are reused
        // only after wave W-2's wave_done event fires (see the wave loop).
        Impl::WaveHost default_host;   // preserve the baseline's call-local host arrays
        // window_device never pipelines or takes the wave arm: those belong to the prefill
        // device arm's pageable route tables and slot-release events. The device complement
        // keeps the host-IO arm's call shape (one whole-window tile, per-call barrier), so
        // its stream/lifetime contracts are the worker's existing ones.
        const bool pipeline = device_io && !window_device && impl_->pipe_stage && !device_small;
        auto reserve_host = [&](Impl::WaveHost& bank) {
            bank.input_rows.reserve((size_t) tile);
            bank.route_g.reserve((size_t) tile); bank.route_u.reserve((size_t) tile); bank.route_d.reserve((size_t) tile);
        };
        if (pipeline) for (Impl::WaveHost& bank : impl_->wave_host) reserve_host(bank);
        else reserve_host(default_host);
        // STRATA_EXL3_SMALL_M's dispatch test for ONE pass (the hit pass, the miss pass, or the
        // default arm's tile): the measured win set, kept as one transparent threshold rather
        // than a heuristic grid.  Every stay is counted, so the STRATA_EXL3_TIME summary shows
        // the real dispatch coverage, not intent.  Thresholds re-measured for the RDNA grouped
        // twin (strata-exl3-smallm, 2026-10-22): grouped wins EVERY M >= 2 shape down to reuse
        // 1.25 (mix-M2 -8%), and only a pass of pure 1-row groups loses (mix-M1 +8.5%) - so the
        // old tokens >= 3 / reuse >= 1.4 gates (written for the scalar prototype, which LOST
        // the mixed shapes by +21..50%) widen to tokens >= 2 / reuse >= 1.2.
        auto small_m_take = [&](long long routes_pass, int groups_pass, int widest) {
            if (!small_m_on) return false;
            if (!impl_->singleton_grouped && tokens < 2) { ++impl_->small_m_stays[0]; return false; }
            if (widest > (impl_->primary_multirow ? impl_->primary_multirow : 6)) { ++impl_->small_m_stays[1]; return false; }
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
        // wave_arm: the wave's route tables are uploaded once, so the device row/destination buffers
        // must hold a whole wave's routes (a tile holds at most `tile`); reserve the maximum up front
        // so no buffer grows - and frees - while earlier waves' work is still queued.  The FFN
        // scratch gets the same one-shot treatment, via the group-scratch seam so nothing but this
        // arm allocates the group buffers: the indexed GEMV only ever sees counts < 16, and the
        // group entry points reserve their BASE arrays at the full group count (a later, larger
        // tile of a wave must not grow them under earlier queued tiles).  Below 16 no group tile
        // can run at all, so neither group allocation is made.  These blocking allocations run
        // before any tile of this call is queued.
        // wave_arm: one barrier per wave (not per tile).  STRATA_EXL3_PIPE pipelines the waves on
        // top of that granularity - it needs the wave batching, so it implies wave_arm.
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
            const int ff = impl_->model->linear(impl_->expert_prefix + std::to_string(layer) +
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
                    else
                        (void) cudaGetLastError();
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
                // At most 24 descriptors appended per attempted starting group, including
                // rejected attempts. This upper bound prevents reallocation under queued copies.
                for (auto& b : impl_->wave_host) b.groups.reserve(24 * plan.experts.size());
                default_host.groups.reserve(24 * plan.experts.size());
            }
            if (impl_->recon_batch) {   // C2: the same bounded-append rule for its descriptors
                for (auto& b : impl_->wave_host) b.groups.reserve((size_t) impl_->recon_batch_max * plan.experts.size());
                if (!impl_->expert_batch)
                    default_host.groups.reserve((size_t) impl_->recon_batch_max * plan.experts.size());
            }
        }
        // On an exception the local staging vectors above are destroyed during unwinding, before the
        // catch body runs; this drains the compute stream while they are still alive.  A null
        // cudaStream_t is the legacy default stream, not "no stream", so the drain syncs it too.
        // Both runtimes also document pageable H2D copies as consumed before cudaMemcpyAsync returns
        // (CUDA stages pageable sources; ROCm 7.14's hipMemcpyAsync note: "If host or dst are not
        // pinned, the memory copy will be performed synchronously"), so this is defense in depth.
        // The normal path disarms it after the final barrier and adds no sync.
        struct StreamDrain {
            cudaStream_t stream;
            bool armed = true;
            ~StreamDrain() { if (armed) (void) cudaStreamSynchronize(stream); }
        } drain{st};
        // The device-FFN barrier, shared by both arms; the sync itself is unconditional, the wait
        // bookkeeping only runs under STRATA_EXL3_TIME so an uninstrumented build does no extra work.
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
            // Four timestamp events per wave, all created before anything is queued (no allocation
            // under enqueued work); measured after the call-end barrier.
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
            // STRATA_EXL3_PIPE: this wave's staging overwrites slots and host banks wave (W-2) last
            // used; its wave_done event (recorded after that wave's final enqueue) is the release.
            // Waves 0 and 1 have no predecessor in flight (every call enters drained - the previous
            // call's barrier, or this arm's own call-end one), and a never-recorded event waits as
            // already complete.
            if (pipeline && cudaEventSynchronize(impl_->wave_done[wave & 1]) != cudaSuccess)
                throw std::runtime_error("exl3: wave bank release failed");
            Impl::WaveHost& bank = pipeline ? impl_->wave_host[wave & 1] : default_host;
            auto& gates = bank.gates; auto& ups = bank.ups; auto& downs = bank.downs;
            auto& route_g = bank.route_g; auto& route_u = bank.route_u; auto& route_d = bank.route_d;
            auto& input_rows = bank.input_rows;
            gates.clear(); ups.clear(); downs.clear(); bank.groups.clear(); impl_->jobs.clear();
            // stage_parallel() joined the previous wave's workers before we get here: every RAM
            // hit has already been memcpy'd into a worker's pinned buffer and every RAM fill has
            // completed. DMA reads those buffers, not the RAM slots; Stage::done guards their reuse.
            // Thus RAM slots may be unpinned now even while the preceding GPU wave is still live.
            // Without pinned staging, the runtime consumes the pageable RAM/mmap source during
            // cudaMemcpyAsync (see the source-lifetime contract below); no RAM source escapes here.
            impl_->ram_pinned.assign((size_t) impl_->ram_slots, 0);
            // Slots referenced by this wave cannot be evicted until its final tile has completed.
            std::vector<uint8_t> pinned(cache ? (size_t) active : 0, 0);
            std::array<float, 512> score{};
            if (cache && frequency_selection) score = impl_->slot_scores(*cache);
            if (cache && verify_graph_host_active()) {
                // The graph runs these hits concurrently with miss upload/compute. Keep their
                // slots out of the replacement set until this callback has finished staging.
                const auto& rec = impl_->verify_graph->record.host[layer];
                for (int r = 0; r < rec.routes; ++r) if (rec.hit[r]) {
                    const auto it = cache->at.find(rec.ids[r]);
                    if (it == cache->at.end()) throw std::runtime_error("exl3: graph hit slot was evicted");
                    pinned[it->second] = 1;
                }
            }
            int scratch_slot = 0;   // owned-elsewhere groups compute into scratch, never the cache
            // The wave's per-group slot map: each group's slot is released (used event) right after
            // its last tile is queued, so later waves' staging may reuse it early.
            std::vector<int> wave_slots(pipeline ? end - first : 0);
            // STRATA_EXL3_RECON_BATCH: per-wave "already consumed by an earlier batch" marks (a
            // batch may take non-consecutive groups; the tile loop skips them at their boundary)
            std::vector<uint8_t> recon_done(wave_arm && impl_->recon_batch ? end - first : 0, 0);
            std::vector<uint8_t> wave_scratch;   // only with an ownership table (default: none)
            if (impl_->own_table != nullptr && pipeline) wave_scratch.assign(end - first, 0);
            // STRATA_EXL3_OVERLAP wants this host-IO wave's groups classified hit/miss.  The
            // classification only READS what the admission loop below already decides; the
            // default arm never allocates the flag vector.
            // Graph hits already run on a separate workspace/stream. Its host complement
            // contains misses only; a too-small/loaned cache's fallback uses the ordinary
            // single pass rather than nesting the older host hit/miss overlap scheduler.
            const bool want_split = impl_->overlap_stage && (!device_io || p2p_async) && cache != nullptr &&
                                    !verify_graph_host_active();
            std::vector<uint8_t> group_hit(want_split ? end - first : 0, 0);
            Impl::Blocks* wave_blocks = cache != nullptr ? static_cast<Impl::Blocks*>(cache) : &impl_->scratch;
            const size_t wg_count = end - first;
            if (wave_arm && !want_split && impl_->expert_batch && impl_->wmma_group &&
                !impl_->recon_batch && wg_count > 1) {
                // Pre-pin any resident hits in [first, end) before reordering so an earlier miss
                // in the sorted order can never evict an unvisited hit of the same wave.
                if (cache != nullptr) {
                    for (size_t g = first; g < end; ++g) {
                        if (impl_->admission_excluded(layer, plan.experts[g])) continue;
                        const auto hit = cache->at.find(plan.experts[g]);
                        if (hit != cache->at.end()) pinned[(size_t) hit->second] = 1;
                    }
                }
                std::vector<uint16_t> rate_key(wg_count, 0);
                for (size_t i = 0; i < wg_count; ++i) {
                    const auto& gl = impl_->model->linear(impl_->expert_base(layer, plan.experts[first + i]) + "gate_proj");
                    rate_key[i] = (uint16_t) ((gl.bits << 2) | (gl.frac & 3));
                }
                std::vector<size_t> perm(wg_count);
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
                    std::vector<int> ne(wg_count), noff(wg_count + 1), ndest((size_t) (rend - rbase));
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
            std::vector<size_t> group_job_end(wave_arm ? wg_count : 0, 0);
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
                    const auto hit = cache->at.find(expert);
                    if (hit != cache->at.end()) {
                        slot = hit->second; ++impl_->hits;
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
                            cache->at[expert] = slot;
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
                            // (a device-IO PREFILL window never bypasses: its ring may pipeline scratch
                            // slots; the window complement, host or P2P, is the host bracket's shape)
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
                                for (auto it = cache->at.begin(); it != cache->at.end(); ++it)
                                    if (it->second == slot) {
                                        if (timing) {
                                            if (cache->evicted.empty()) cache->evicted.assign(16, -1);
                                            cache->evicted[cache->evicted_at++ % cache->evicted.size()] = it->first;
                                            ++impl_->evictions;
                                        }
                                        cache->at.erase(it); break;
                                    }
                                impl_->prepare_expert(*cache, slot, expert, !skip_owned && !verify_graph_host_active());
                                cache->at[expert] = slot;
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
                        // bounded: grow_scratch sized the scratch for a wave (and the batch pool
                        // for a whole 8 x k window).  Refuse rather than index past the pool.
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
            // STRATA_EXL3_OVERLAP (host-IO waves only): classify this wave into a hit pass and a
            // miss pass.  A wave splits only when it fits one tile (always true for the engine's
            // decode windows) AND both halves are nonempty - an all-hit or all-miss wave, a wave
            // wider than one tile or a cache-less stream keeps the ORIGINAL single-pass order
            // below, byte for byte.  The permuted route table puts the hit routes first, so the
            // two passes partition the wave's existing buffers by offset ([0, nh) and [nh, total))
            // instead of needing their own: no extra device memory, no mid-call drain.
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
            // STRATA_EXL3_SMALL_M: per-pass group tables for the grouped entry, for the split wave
            // below.  The split is per GROUP (a group's rows all belong to one pass), so each
            // pass's routes are a run of whole groups - exactly the contiguous-slice contract the
            // grouped entry validates.  Tables are 0-based per pass; the two passes use two
            // SEPARATE host sets so the miss pass's tables never overwrite the hit pass's while
            // its pageable uploads are still being consumed.  Declared before both pass blocks.
            int sm_groups[2] = {0, 0}, sm_widest[2] = {0, 0};
            const bool sm_candidate = small_m_on && (tokens >= 2 || impl_->singleton_grouped);
            if (overlap_arm) {
                input_rows.clear(); route_g.clear(); route_u.clear(); route_d.clear(); bank.ov_dest.clear();
                for (int pass = 0; pass < 2; ++pass) {   // pass 0: the hit routes, pass 1: the misses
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
                        if (!valid || prefix != (p == 0 ? nh : total_routes - nh)) {   // defensive: tables must
                            gf.clear(); gr.clear(); gg.clear(); gu.clear(); gd.clear();   // cover the pass exactly
                        } else { sm_groups[p] = (int) gf.size(); sm_widest[p] = widest; }
                    }
                if (timing)   // the tile loop below would have counted each group once; count here
                    for (size_t wg = first; wg < end; ++wg) {
                        const int rows = plan.offsets[wg + 1] - plan.offsets[wg];
                        ++impl_->group_hist[rows < 16 ? 0 : rows < 24 ? 1 : rows < 64 ? 2 : rows < 256 ? 3 : 4];
                    }
                // Pre-reserve BOTH passes' workspace geometry before anything is queued: the entry
                // points' reserves are grow-only, and a grow FREES buffers the already-queued hit
                // kernels still read.  max(nh, total - nh) covers each pass; it never exceeds the
                // single-pass count the original order reserves, so no extra memory either.
                const int n_in = (int) gates[0].ki * 16, n_ff = (int) gates[0].nj * 16;
                impl_->workspace->reserve(std::max(nh, total_routes - nh), n_in, n_ff, n, true);
            }
            if (timing) {
                for (const auto& job : impl_->jobs) impl_->upload_bytes += job.bytes;
                (void) cudaEventRecord(impl_->profile[0], impl_->work_stream);
                if (pipeline) (void) cudaEventRecord(impl_->pipe_ev[wave * 4 + 0], impl_->work_stream);
            }
            if (overlap_arm) {
                // The hit pass is enqueued BEFORE the staging workers are joined: its GEMV runs on
                // the compute stream while the workers pread/H2D this wave's misses on the staging
                // stream.  It reads only already-resident slots (the admission loop pinned every
                // hit slot before any miss could evict it) and its own [0, nh) buffer partition.
                if (!pack_primary && cudaMemcpyAsync(batch.input_rows.p, input_rows.data(), (size_t) total_routes * sizeof(int),
                                    cudaMemcpyHostToDevice, st) != cudaSuccess)
                    throw std::runtime_error("exl3: overlap route upload failed");
                if (timing) {
                    (void) cudaEventRecord(impl_->profile[2], st);   // spans BOTH passes incl. the
                    if (impl_->ov_ev[0] != nullptr) (void) cudaEventRecord(impl_->ov_ev[0], st);   // staging wait
                }
                const bool sm_hit = small_m_take(nh, sm_groups[0], sm_widest[0]);
                if (impl_->small_m_trace)
                    std::fprintf(stderr, "smtrace overlap-hit nh=%d sm=%d groups=%d widest=%d\n",
                                 nh, (int) sm_hit, sm_groups[0], sm_widest[0]);
                if (sm_hit) {   // STRATA_EXL3_SMALL_M hit pass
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
            // wave_arm: build and upload the wave's whole route table once.  The host vectors and the
            // pageable uploads that read them (this one and the FFN entry points' own matrix-array
            // uploads) must stay unmodified until this wave is done with them: the wave-end sync in
            // the default arm, or the bank's wave_done event under STRATA_EXL3_PIPE (the per-tile
            // loop only takes pointers into them).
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
                    } else {
                        if (bank.pinned_routes == nullptr || bank.pinned_routes_cap < (size_t) total_routes) {
                            if (bank.pinned_routes != nullptr) (void) cudaFreeHost(bank.pinned_routes);
                            bank.pinned_routes = nullptr;
                            bank.pinned_routes_cap = 0;
                            const size_t cap = std::max<size_t>((size_t) total_routes, 81920);
                            if (cudaHostAlloc((void**) &bank.pinned_routes, 2 * cap * sizeof(int),
                                              cudaHostAllocDefault) != cudaSuccess) {
                                (void) cudaGetLastError();
                                bank.pinned_routes = nullptr;
                                throw std::runtime_error("exl3: pinned route staging failed");
                            }
                            bank.pinned_routes_cap = cap;
                        }
                        int* pinned_rows = bank.pinned_routes;
                        int* pinned_dest = bank.pinned_routes + bank.pinned_routes_cap;
                        std::memcpy(pinned_rows, input_rows.data(), (size_t) total_routes * sizeof(int));
                        std::memcpy(pinned_dest, plan.destinations.data() + route_base,
                                    (size_t) total_routes * sizeof(int));
                        if (cudaMemcpyAsync(batch.input_rows.p, pinned_rows, (size_t) total_routes * sizeof(int),
                                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaMemcpyAsync(batch.destinations.p, pinned_dest, (size_t) total_routes * sizeof(int),
                                            cudaMemcpyHostToDevice, st) != cudaSuccess)
                            throw std::runtime_error("exl3: route upload failed");
                    }
                }
            }
            if (overlap_arm) {
                // The miss pass: ordered after this wave's staging by the stage_done wait above and
                // after the hit kernels by stream order; it writes the [nh, total) partition while
                // the hit pass owns [0, nh) - the shared buffers never see both passes at once.
                const int nm = total_routes - nh;
                const bool sm_miss = small_m_take(nm, sm_groups[1], sm_widest[1]);
                if (impl_->small_m_trace)
                    std::fprintf(stderr, "smtrace overlap-miss nh=%d nm=%d sm=%d groups=%d widest=%d\n",
                                 nh, nm, (int) sm_miss, sm_groups[1], sm_widest[1]);
                if (sm_miss) {   // STRATA_EXL3_SMALL_M miss pass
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
                // Download compact FP16 rows (half the PCIe D2H bytes, zero GPU widen kernels),
                // non-sleeping spin-poll on `st` (matching Exl3Peer::finish), and widen via F16C/AVX2.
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
                if (timing) {   // after the barrier, like the original arm: the events are complete
                    float ms = 0;
                    if (cudaEventElapsedTime(&ms, impl_->profile[2], impl_->profile[3]) == cudaSuccess)
                        impl_->ffn_ms += ms;
                }
                for (int i = 0; i < total_routes; ++i)
                    cpu::f16_to_f32_exact(host_rows16 + (size_t) i * n,
                                          out + (size_t) bank.ov_dest[(size_t) i] * n, (size_t) n);
                }
                ++impl_->ov_splits;
                // Event-measured overlap evidence (STRATA_EXL3_TIME only; never inferred from the
                // env): the hit pass' span on the compute stream against this wave's staging span
                // on the work stream, both elapsed from profile[0], recorded just before the
                // staging workers were joined.  Cross-stream elapsed times share the device clock.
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
            // (the original single-pass tile loop; overlap_arm took the split path above)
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
                // a group an earlier recon batch of THIS wave already computed: skip to its end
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
                        // one K per launch: the WMMA batch's trellis stride and decode form are
                        // per-(bits, frac) - a K2/K2.5 mix (a MiMo layer routes both) ends the run
                        // here and the next K starts its own batch on the following iteration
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
                            impl_->ffn_launches += 10;   // known dispatched chain, not profiler API tracing
                            for (int g = 1; g < groups; ++g) {
                                const int rows = bank.groups[begin + g].rows;
                                ++impl_->group_hist[rows < 24 ? 1 : rows < 64 ? 2 : rows < 256 ? 3 : 4];
                            }
                        }
                        // Bounded subgroup releases all readers here, rather than delaying the entire wave.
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
                // STRATA_EXL3_RECON_BATCH: the same bounded-subgroup shape for the experts the
                // WMMA arm cannot take (frac/low-K - MiMo), riding the batched reconstruction.
                // Members are >=16-row groups of one shape ANYWHERE in the rest of the wave (the
                // expert-ID plan interleaves big and small groups freely, so a consecutive-only
                // rule strands about half the eligible groups as singletons), padded to the
                // batch's widest group within a factor of two, cap `recon_batch_max` experts and
                // 4096 padded rows (the reserved scratch envelope).  The batch's compacted
                // input-row/destination tables upload to C2's own scratch; consumed members are
                // marked in `recon_done` and skipped by the loop head below.  A refusal falls
                // through to the standalone per-group tiles below.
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
                        if (widest > 0 && (rows < (widest + 1) / 2 || rows > 2 * widest)) continue;  // padding <= 2x
                        if ((take + 1) * std::max(widest, rows) > 4096) break;  // the padded-row envelope
                        if (gates[g - first].ki != gates[group - first].ki ||
                            gates[g - first].nj != gates[group - first].nj ||
                            downs[g - first].nj != downs[group - first].nj) break;  // one shape per batch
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
                        // the compacted token-row and destination tables, one pageable upload each
                        // (consumed before the call returns, like every other host upload here)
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
                            // gather + 2 recon + 3 GEMM + round + silu + scatter; STRATA_EXL3_GEMM_FP16_OUT
                            // writes the gate/up GEMMs straight to F16, dropping the round kernel
                            impl_->ffn_launches += 9 - (exl3_gemm_fp16_out_enabled() ? 1 : 0);
                            // the members' group_hist entries come from the loop head when the
                            // tile walk later skips each one at its boundary - no double counting
                        }
                        // Bounded subgroup releases all readers here, rather than delaying the entire wave.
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
                    bank.groups.resize(begin);   // the refused descriptors are dead; drop them
                    if (timing) {
                        if (groups >= 2) ++impl_->recon_rejects;
                        else ++impl_->recon_singles;
                    }
                }
                // window_device keeps the HOST arm's whole-window tile boundary (all routes
                // in one indexed/small-M pass); only the prefill device arm extends a tile to
                // its group boundary for the tensor-core group arm below.
                int count = std::min(tile, ((device_io && !window_device) ? plan.offsets[group + 1] : route_end) - route);
                size_t indexed_end = group + 1;
                if (indexed_batch && count < 16 && route == plan.offsets[group]) {
                    // K3/K4 mul1 uses fixed K splits in the indexed kernel; coalescing
                    // rows into one grid preserves that kernel and its per-route math.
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
                // The group containing this tile's FIRST route.  The input_rows build below
                // ADVANCES `group` to the tile's last group, so capture the start here.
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
                    if (prof) impl_->prof_arm_routes[1] += count;   // group arm (wmma|gemm)
                    // STRATA_EXL3_WMMA=1: the gfx11 matrix-core group FFN (trellis decoded into the
                    // WMMA fragments, no FP16 weight materialized) against the reconstruct+hipBLAS path.
                    // Counts below 16 stay on the indexed GEMV (docs/EXL3-HIP-BENCH.md, A/B #4).
                    if (wave_arm && !impl_->workspace->group_tile_fits(count, tile_g[0].ki * 16, tile_g[0].nj * 16,
                                                                      n, impl_->wmma_group))
                        // Allocation invariant of this arm: the pre-wave reserves cover every buffer
                        // the group entry points touch, so none may grow - and free - under the tiles
                        // already queued.  A violation is a scheduling bug, never a workload condition.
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
                    // STRATA_EXL3_SMALL_M (host-IO decode windows only; the device arms above are
                    // untouched): the grouped arm needs the tile to be a run of WHOLE groups - it
                    // must start on a group boundary and end on one - so a tile that cuts a group
                    // in two keeps the indexed GEMV.  The host-IO arm syncs per tile, so rebuilding
                    // the bank's pass-0 tables here is never under queued work from an earlier tile.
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
                            sm_tile = small_m_take(count, (int) gf.size(), widest);
                        else {   // the tile ends inside a group: not a whole-group run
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
                // STRATA_EXL3_PIPE: the group's last reader is now queued - record the slot's `used`
                // event (the native prefill ring's release) so the next wave's staging may overwrite
                // it while the rest of this wave's tiles still run.  Later records of the same slot
                // supersede this one for later waits; a wait enqueued before this record captured
                // the previous one (the same snapshot rule the native ring relies on).
                if (pipeline && route >= plan.offsets[group + 1])
                    for (size_t g = group; g < indexed_end; ++g)
                        if (cudaEventRecord((!wave_scratch.empty() && wave_scratch[g - first] ? &impl_->scratch : wave_blocks)
                                                ->used[(size_t) wave_slots[g - first]], st) != cudaSuccess)
                            throw std::runtime_error("exl3: slot last-reader event failed");
            }
            }   // end of the original single-pass tile loop (the overlap_arm else)
            if (wg_count > 0) wait_stage_up_to(wg_count - 1);
            if (wave_arm) {
                if (timing) {
                    (void) cudaEventRecord(impl_->profile[3], st);
                    if (pipeline) (void) cudaEventRecord(impl_->pipe_ev[wave * 4 + 3], st);
                }
                if (pipeline) {
                    // STRATA_EXL3_PIPE: NO wave-end barrier - wave W+1's reads/uploads run on the
                    // staging stream behind this wave's FFN, into slots released above.  wave_done
                    // closes this wave's host bank (its pageable uploads) for reuse at W+2.
                    if (cudaEventRecord(impl_->wave_done[wave & 1], st) != cudaSuccess)
                        throw std::runtime_error("exl3: wave event failed");
                } else {
                    // One barrier per wave, the same granularity the slot pinning already assumes:
                    // the next wave's prepare/staging may overwrite expert slots and route tables
                    // this wave's queued kernels and pageable uploads are still using.
                    const cudaError_t se = sync_compute();
                    if (se != cudaSuccess) throw std::runtime_error("exl3: device FFN failed");
                }
                if (timing && !pipeline) {
                    // This interval spans the first tile's dispatch through the last tile's scatter,
                    // host enqueue gaps included - NOT comparable to the default arm's per-tile FFN
                    // kernel sums above.  The pipeline arm accumulates the same interval at the
                    // call-end barrier instead (mid-call the events are not yet complete).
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
            // The pipelined arm's one barrier per CALL (the default arm barriers per wave): after
            // it every upload of the call has been consumed by its tiles, so the host banks and the
            // slots are free for the next call (which enters drained, exactly as before).
            if (sync_compute() != cudaSuccess) throw std::runtime_error("exl3: device FFN failed");
            if (cudaStreamSynchronize(impl_->work_stream) != cudaSuccess)
                throw std::runtime_error("exl3: staging stream drain failed");
        }
        if (timing && pipeline && !plan.experts.empty()) {
            // Event-measured copy/compute overlap of this call, not inferred: per wave, the staging
            // interval [0,1] on the staging stream against the PREVIOUS wave's FFN interval [2,3] on
            // the compute stream (the pairing the pipeline creates).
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
            // Same interval semantics as the default arm's upload/FFN counters (staging span on the
            // staging stream; wave dispatch-through-last-scatter on the compute stream), so the two
            // arms' summary lines stay comparable.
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
        if (prof && layer + 1 == impl_->layer_hi) {   // the window's totals over its per-layer calls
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
        drain.armed = false;   // the last barrier (per wave, or the pipeline's per call) has drained the stream
        // CPU-tier rows were never scattered (their groups left the plan) and are NOT written
        // here: the caller owns them (it typically started its CPU tier on them BEFORE this
        // call - zeroing would race its writes)
        return true;
    } catch (const std::exception& e) {
        // A failed window is not reusable: uploads may have replaced only part of a cache slot.
        (void) cudaStreamSynchronize(st);
        (void) cudaStreamSynchronize(impl_->work_stream);
        for (auto& cache : impl_->layers) { cache.at.clear(); cache.filled = 0; }
        for (auto& cache : impl_->ram_layers) { cache.at.clear(); cache.filled = 0; }
        std::fprintf(stderr, "exl3 multi(layer=%d): %s\n", layer, e.what());
        return false;
    }
}

}  // namespace strata::kernels
