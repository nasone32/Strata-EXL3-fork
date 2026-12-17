//==--------------- shmem_utils.hpp ---------------*- C++ -*----------------==//
//
// Copyright (C) Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// See https://llvm.org/LICENSE.txt for license information.
//
//===----------------------------------------------------------------------===//

#ifndef __DPCT_SHMEM_UTILS_HPP__
#define __DPCT_SHMEM_UTILS_HPP__

namespace dpct::shmemx {

enum flags { RUNTIME_MPI = 1 << 1, RUNTIME_OPENSHMEM = 1 << 2 };

void init_attr(unsigned runtime_flags, ishmemx_attr_t *attr) {
  if (runtime_flags == 0) {
    ishmem_init();
  } else {
    unsigned ishmem_runtime_flags = 0;

    if (runtime_flags & RUNTIME_MPI)
      ishmem_runtime_flags |= ISHMEMX_RUNTIME_MPI;
    if (runtime_flags & RUNTIME_OPENSHMEM)
      ishmem_runtime_flags |= ISHMEMX_RUNTIME_OPENSHMEM;

    attr->runtime = static_cast<ishmemx_runtime_type_t>(ishmem_runtime_flags);
    ishmemx_init_attr(attr);
  }
}

void signal_op(uint64_t *sig_addr, uint64_t signal, int sig_op, int pe) {
  if (sig_op == ISHMEM_SIGNAL_SET) {
    ishmemx_signal_set(sig_addr, signal, pe);
  } else if (sig_op == ISHMEM_SIGNAL_ADD) {
    ishmemx_signal_add(sig_addr, signal, pe);
  } else {
    throw std::runtime_error("Unsupported signal operator!");
  }
}

}

#endif
