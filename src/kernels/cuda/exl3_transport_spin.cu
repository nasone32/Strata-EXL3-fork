#include <cuda_runtime.h>
#include <cstdint>

namespace {

__global__ void spin_poll_kernel(volatile uint32_t* flag, uint32_t want) {
    while (*flag < want) {
    }
}

}

void exl3_transport_spin_poll(void* device_flag, unsigned want, void* stream) {
    spin_poll_kernel<<<1, 1, 0, (cudaStream_t) stream>>>((volatile uint32_t*) device_flag, want);
}
