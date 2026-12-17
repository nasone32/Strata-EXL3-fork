#pragma once
#include <sycl/sycl.hpp>

namespace strata {
sycl::queue* make_copy_engine_queue(const char* what);
bool copy_engine_active();
bool is_copy_engine_queue(const sycl::queue* q);
}
