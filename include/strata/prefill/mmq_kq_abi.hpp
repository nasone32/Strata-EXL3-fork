#pragma once

#define STRATA_KQ_ABI_VERSION 1

#if defined(_WIN32)
#define STRATA_KQ_LIB_NAME "strata_kq.dll"
#else
#define STRATA_KQ_LIB_NAME "libstrata_kq.so"
#endif

extern "C" {
typedef int (*strata_kq_abi_fn)();
typedef int (*strata_kq_init_fn)(int device);
typedef int (*strata_kq_run_fn)(int device, int ggml_type, const void* mmq_args, void* stream);
}

namespace strata::prefill::mmq::kq {
bool wanted();
bool available();
int run(int ggml_type, const void* mmq_args, void* stream);
int abi_args_size();
}
