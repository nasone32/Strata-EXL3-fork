//==---- ze_utils.hpp ---------------------------------*- C++
//-*----------------==//
//
// Copyright (C) Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// See https://llvm.org/LICENSE.txt for license information.
//
//===----------------------------------------------------------------------===//

#ifndef __DPCT_ZE_UTILS_HPP__
#define __DPCT_ZE_UTILS_HPP__

#ifdef ONEAPI_BACKEND_LEVEL_ZERO_EXT
#if defined(__linux__)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>
namespace dpct {
namespace experimental {

struct ipc_mem_handle_ext_t {
  pid_t pid;
  ze_ipc_mem_handle_t handle;
};

namespace detail {

#ifndef _SYS_pidfd_open
#define _SYS_pidfd_open 434
#endif

#ifndef _SYS_pidfd_getfd
#define _SYS_pidfd_getfd 438
#endif

inline int get_fd_of_peer_process(ipc_mem_handle_ext_t ext_handle) {
  int pidfd = syscall(_SYS_pidfd_open, ext_handle.pid,
                      0);
  if (pidfd < 0)
    return -1;
  return syscall(_SYS_pidfd_getfd, pidfd, *(int *)ext_handle.handle.data,
                 0);
}

}

inline ze_result_t get_mem_ipc_handle(const void *ptr,
                                      ipc_mem_handle_ext_t *ext_handle_ptr) {
  ext_handle_ptr->pid = getpid();
  return zeMemGetIpcHandle(
      sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
          dpct::get_current_device().get_context()),
      ptr, &ext_handle_ptr->handle);
}

inline ze_result_t open_mem_ipc_handle(ipc_mem_handle_ext_t ext_handle,
                                       void **pptr) {
  int fd = detail::get_fd_of_peer_process(ext_handle);
  if (fd < 0)
    throw std::runtime_error("Cannot get file descriptor of peer process.");
  *((int *)ext_handle.handle.data) = fd;

  return zeMemOpenIpcHandle(
      sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
          dpct::get_current_device().get_context()),
      sycl::get_native<sycl::backend::ext_oneapi_level_zero>(
          (sycl::device)dpct::get_current_device()),
      ext_handle.handle, 0u, pptr);
}

}
}

#endif
#endif

#endif
