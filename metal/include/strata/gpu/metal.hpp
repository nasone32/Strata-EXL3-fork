#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "strata/gpu/runtime.hpp"

namespace MTL {
class Device;
class ComputePipelineState;
}

namespace strata::gpu::metal {

MTL::Device* device();

MTL::ComputePipelineState* pipeline(const char* source_name, const char* source, const char* function, std::string& err);

struct Grid {
    uint32_t x = 1, y = 1, z = 1;
};

Error dispatch(Stream s, MTL::ComputePipelineState* p, const void* args, size_t arg_bytes, Grid threadgroups, Grid threads,
               size_t threadgroup_bytes = 0);

struct Stats {
    uint64_t dispatches = 0, command_buffers = 0, blits = 0, host_syncs = 0;
};
Stats stats();

}
