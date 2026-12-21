#pragma once
#include <cstdint>
#include <memory>

namespace m5cpu {
struct Matrix {
    const uint32_t* data;
    const uint16_t *su, *sv;
    int ki, nj, words;
};
struct Job {
    Matrix up, down;
    const float* input;
    float* output;
    float clamp;
};
struct Pool {
    virtual ~Pool() = default;
    virtual void start(const Job*, int count) = 0;
    virtual void wait() = 0;
    virtual const char* isa() const = 0;
};
std::unique_ptr<Pool> create(int threads, int capacity);
}
