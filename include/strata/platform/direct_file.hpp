#pragma once

#include <cstdint>
#include <string>

namespace strata::platform {

struct Completion {
    uint64_t tag = 0;
    uint32_t bytes = 0;
    bool ok = false;
};

class DirectFile {
public:
    DirectFile();
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();
    bool is_open() const;
    uint64_t size() const;
    static constexpr uint32_t alignment() { return 4096; }

    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);

    int wait(Completion* out, int max, int timeout_ms);

    static constexpr uint64_t WAKE_TAG = ~0ull;
    void wake();

    static void* alloc_aligned(size_t bytes);
    static void free_aligned(void* p);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

double now_us();

}
