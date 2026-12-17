#pragma once
#include "mtl_rt.h"

#include <cstdlib>

inline bool coop_k4(mtl::Context& cx) {
    if (const char* e = std::getenv("COOP_K4")) return std::atoi(e) != 0;
    const int lib = cx.compile({"mm_bench.metal"}, "#define NO_GGML_COMMON 1\n");
    for (const char* tile : {"coop_layout_16_64_32", "coop_layout_16_32_32"}) {
    mtl::Pipeline p = cx.pipeline(lib, tile);
    mtl::Buffer out = cx.alloc(4 * 3 * 32 * 128 * 4);
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(out)};
    d.tg[0] = 32;
    cx.run({d});
    const int* o = out.as<int>();
    for (int l = 0; l < 32; ++l) {
        const int* q = o + l * 128 * 4;
        const int cap = q[2];
        for (int i = 0; i + 3 < cap; i += 4)
            for (int j = 1; j < 4; ++j)
                if (q[(i + j) * 4] != q[i * 4] + j || q[(i + j) * 4 + 1] != q[i * 4 + 1]) return false;
        for (int i = 0; i < cap / 2; i += 4)
            if (q[(i + cap / 2) * 4] != q[i * 4] + 16 || q[(i + cap / 2) * 4 + 1] != q[i * 4 + 1] || (q[i * 4] & 31) >= 16)
                return false;
    }
    }
    return true;
}
