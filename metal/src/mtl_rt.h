#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mtl {

struct Buffer {
    void* handle = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;
    template <class T> T* as() const { return static_cast<T*>(ptr); }
};

struct Pipeline {
    void* handle = nullptr;
    int max_threads = 0;
    int simd_width = 0;
    int static_tg_mem = 0;
    std::string name;
};

struct Constants {
    struct V { int index; int type; uint32_t v; };
    std::vector<V> vals;
    Constants& i(int idx, int v) { vals.push_back({idx, 0, (uint32_t)v}); return *this; }
    Constants& b(int idx, bool v) { vals.push_back({idx, 1, (uint32_t)v}); return *this; }
    Constants& u(int idx, uint32_t v) { vals.push_back({idx, 2, v}); return *this; }
};

struct Arg {
    const Buffer* buf = nullptr;
    size_t off = 0;
    std::vector<uint8_t> bytes;
    static Arg B(const Buffer& b, size_t off = 0) { Arg a; a.buf = &b; a.off = off; return a; }
    template <class T> static Arg V(const T& v) {
        Arg a; a.bytes.resize(sizeof(T)); std::memcpy(a.bytes.data(), &v, sizeof(T)); return a;
    }
};

struct Dispatch {
    const Pipeline* p = nullptr;
    std::vector<Arg> args;
    uint32_t grid[3] = {1, 1, 1};
    uint32_t tg[3] = {32, 1, 1};
    uint32_t tg_mem = 0;
    const Buffer* indirect = nullptr;
    size_t ind_off = 0;
    bool barrier = true;
};

void require_fit(const Pipeline& p, uint32_t threads, const char* where);
inline void require_fit(const Dispatch& d, const char* where = "dispatch") {
    require_fit(*d.p, d.tg[0] * d.tg[1] * d.tg[2], where);
}

class Context {
public:
    Context();
    ~Context();
    std::string device_name() const;
    bool has_family_apple(int n) const;
    bool supports_metal4() const;
    uint64_t recommended_working_set() const;
    uint64_t max_buffer_length() const;
    uint64_t allocated() const { return allocated_; }

    int compile(const std::vector<std::string>& files, const std::string& prelude = "", bool fast_math = false);
    Pipeline pipeline(int lib, const std::string& fn, const Constants& c = {});

    Buffer alloc(size_t bytes);
    Buffer wrap(void* page_aligned, size_t bytes);
    void free(Buffer& b);

    double run(const std::vector<Dispatch>& ds, int reps = 1, bool concurrent = false, bool barrier_between = false);
    double run_graph(const std::vector<Dispatch>& ds);
    double run_graph_seg(const std::vector<Dispatch>& ds, const std::vector<int>& cuts, void (*at_cut)(void*, int),
                         void* user);
    double run_wall(const std::vector<Dispatch>& ds, int reps, double* gpu_seconds = nullptr);

    double run_icb(const std::vector<Dispatch>& ds, int reps, bool barrier_between);
    void warm(const std::vector<Dispatch>& ds, double seconds = 0.3);

    std::string ggml_common_path;
    std::string kernel_dir;

private:
    struct Impl;
    Impl* impl_;
    uint64_t allocated_ = 0;
};

double now_s();
std::string read_file(const std::string& path);

}
