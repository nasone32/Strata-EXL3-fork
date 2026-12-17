//==---- kernel.hpp -------------------------------*- C++ -*----------------==//
//
// Copyright (C) Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// See https://llvm.org/LICENSE.txt for license information.
//
//===----------------------------------------------------------------------===//

#ifndef __DPCT_KERNEL_HPP__
#define __DPCT_KERNEL_HPP__

#include <cstdint>
#include <sycl/sycl.hpp>
#ifdef _WIN32
#include <unordered_set>
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(__has_include) && __has_include(<filesystem>)
#include <filesystem>
#elif defined(__has_include) && __has_include(<experimental/filesystem>)
#include <experimental/filesystem>
#else
#error "SYCLomatic runtime requires C++ filesystem support"
#endif

#include "image.hpp"
#include <fstream>
#include <mutex>
#include <random>

namespace dpct {

typedef void (*kernel_functor)(sycl::queue &, const sycl::nd_range<3> &,
                               unsigned int, void **, void **);

typedef void (*host_func)(void *);

struct kernel_function_info {
  int max_work_group_size = 0;
  int shared_size_bytes = 0;
  int local_size_bytes = 0;
  int const_size_bytes = 0;
  int num_regs = 0;
};

static inline void get_kernel_function_info(kernel_function_info *kernel_info,
                                            const void *function) {
  kernel_info->max_work_group_size =
      dpct::dev_mgr::instance()
          .current_device()
          .get_info<sycl::info::device::max_work_group_size>();
}
static inline kernel_function_info
get_kernel_function_info(const void *function) {
  kernel_function_info kernel_info;
  kernel_info.max_work_group_size =
      dpct::dev_mgr::instance()
          .current_device()
          .get_info<sycl::info::device::max_work_group_size>();
  return kernel_info;
}


namespace detail {

#if defined(__has_include) && __has_include(<filesystem>)
namespace fs = std::filesystem;
#else
namespace fs = std::experimental::filesystem;
#endif

static inline fs::path write_data_to_file(char const *const data, size_t size) {
  std::error_code ec;

  if (sizeof(size_t) >= sizeof(std::streamsize) &&
      size > (std::numeric_limits<std::streamsize>::max)())
    throw std::runtime_error("data file too large");

  std::random_device dev;
  std::mt19937 prng(dev());
  std::uniform_int_distribution<uint64_t> rand(0);

  auto tmp_dir = fs::temp_directory_path(ec);
  if (ec)
    throw std::runtime_error("could not find temporary directory");

  std::stringstream directory;
  fs::path directory_path;
  constexpr int max_attempts = 5;
  int i;

  for (i = 0; i < max_attempts; i++) {
    directory << std::hex << rand(prng);
    directory_path = tmp_dir / directory.str();
    if (fs::create_directory(directory_path)) {
      break;
    }
  }
  if (i == max_attempts)
    throw std::runtime_error("could not create directory");

  fs::permissions(directory_path, fs::perms::owner_all, ec);
  if (ec)
    throw std::runtime_error("could not set directory permissions");

  std::stringstream filename;
  filename << std::hex << rand(prng);
#ifdef _WIN32
  auto filepath = directory_path / (filename.str() + ".dll");
#else
  auto filepath = directory_path / filename.str();
#endif

  auto outfile = std::ofstream(filepath, std::ios::out | std::ios::binary);
  if (outfile) {
    fs::permissions(filepath, fs::perms::owner_write, ec);
    if (ec)
      throw std::runtime_error("could not set permissions");

    outfile.write(data, size);
    if (!outfile.good())
      throw std::runtime_error("could not write data");
    outfile.close();

    fs::permissions(filepath, fs::perms::owner_read | fs::perms::owner_exec,
                    ec);
    if (ec)
      throw std::runtime_error("could not set permissions");
  } else
    throw std::runtime_error("could not write data");

  auto infile = std::ifstream(filepath, std::ios::in | std::ios::binary);
  if (infile) {
    bool mismatch = false;
    size_t cnt = 0;

    while (1) {
      char c;
      infile.get(c);
      if (infile.eof())
        break;
      if (c != data[cnt++])
        mismatch = true;
    }
    if (cnt != size || mismatch)
      throw std::runtime_error("file contents not written correctly");
  } else
    throw std::runtime_error("could not validate file");

  if (!filepath.is_absolute())
    throw std::runtime_error("temporary filepath is not absolute");

  return filepath;
}

static inline uint16_t extract16(unsigned char const *const ptr) {
  uint16_t ret = 0;

  ret |= static_cast<uint16_t>(ptr[0]) << 0;
  ret |= static_cast<uint16_t>(ptr[1]) << 8;

  return (ret);
}

static inline uint32_t extract32(unsigned char const *const ptr) {
  uint32_t ret = 0;

  ret |= static_cast<uint32_t>(ptr[0]) << 0;
  ret |= static_cast<uint32_t>(ptr[1]) << 8;
  ret |= static_cast<uint32_t>(ptr[2]) << 16;
  ret |= static_cast<uint32_t>(ptr[3]) << 24;

  return (ret);
}

static inline uint64_t extract64(unsigned char const *const ptr) {
  uint64_t ret = 0;

  ret |= static_cast<uint64_t>(ptr[0]) << 0;
  ret |= static_cast<uint64_t>(ptr[1]) << 8;
  ret |= static_cast<uint64_t>(ptr[2]) << 16;
  ret |= static_cast<uint64_t>(ptr[3]) << 24;
  ret |= static_cast<uint64_t>(ptr[4]) << 32;
  ret |= static_cast<uint64_t>(ptr[5]) << 40;
  ret |= static_cast<uint64_t>(ptr[6]) << 48;
  ret |= static_cast<uint64_t>(ptr[7]) << 56;

  return (ret);
}

static inline uint64_t get_lib_size(char const *const blob) {
#ifdef _WIN32
  unsigned char const *const ublob =
      reinterpret_cast<unsigned char const *const>(blob);
  if (ublob[0] != 0x4d || ublob[1] != 0x5a) {
    throw std::runtime_error("Blob is not a Windows DLL.");
  }
  uint32_t pe_header_offset = extract32(ublob + 0x3c);

  unsigned char const *const pe_header = ublob + pe_header_offset;

  uint32_t pe_signature = extract32(pe_header + 0);
  if (pe_signature != 0x00004550) {
    throw std::runtime_error("PE-header signature is not 0x00004550");
  }

  uint16_t machine = extract16(pe_header + 4);
  if (machine != 0x8664) {
    throw std::runtime_error("Only DLLs for x64 supported");
  }

  uint16_t number_of_sections = extract16(pe_header + 6);

  uint16_t sizeof_optional_header = extract16(pe_header + 20);

  uint16_t magic = extract16(pe_header + 24);
  if (magic != 0x10b && magic != 0x20b) {
    throw std::runtime_error("MAGIC is not 0x010b or 0x020b");
  }

  constexpr int coff_header_size = 24;

  unsigned char const *const tail_of_optional_header =
      pe_header + coff_header_size + sizeof_optional_header;
  if (extract64(tail_of_optional_header - 8) != 0) {
    throw std::runtime_error("Optional header not zero-padded");
  }

  constexpr int section_header_size = 40;
  unsigned char const *const last_section_header =
      tail_of_optional_header + section_header_size * (number_of_sections - 1);

  uint32_t sizeof_raw_data = extract32(last_section_header + 16);
  uint32_t pointer_to_raw_data = extract32(last_section_header + 20);

  return sizeof_raw_data + pointer_to_raw_data;
#else
  if (blob[0] != 0x7F || blob[1] != 'E' || blob[2] != 'L' || blob[3] != 'F')
    throw std::runtime_error("Blob is not in ELF format");

  if (blob[4] != 0x02)
    throw std::runtime_error("Only 64-bit headers are supported");

  if (blob[5] != 0x01)
    throw std::runtime_error("Only little-endian headers are supported");

  unsigned char const *const ublob =
      reinterpret_cast<unsigned char const *const>(blob);
  uint64_t e_shoff = extract64(ublob + 0x28);
  uint16_t e_shentsize = extract16(ublob + 0x3A);
  uint16_t e_shnum = extract16(ublob + 0x3C);

  return e_shoff + (e_shentsize * e_shnum);
#endif
}

#ifdef _WIN32
class path_lib_record {
public:
  void operator=(const path_lib_record &) = delete;
  ~path_lib_record() {
    for (auto entry : lib_to_path) {
      FreeLibrary(static_cast<HMODULE>(entry.first));
      fs::permissions(entry.second, fs::perms::owner_all);
      fs::remove_all(entry.second.remove_filename());
    }
  }
  static void record_lib_path(fs::path path, void *library) {
    lib_to_path[library] = path;
  }
  static void remove_lib(void *library) {
    auto path = lib_to_path[library];
    std::error_code ec;

    FreeLibrary(static_cast<HMODULE>(library));
    fs::permissions(path, fs::perms::owner_all);
    if (fs::remove_all(path.remove_filename(), ec) != 2 || ec)
      throw std::runtime_error("Directory delete failed");

    lib_to_path.erase(library);
  }

private:
  static inline std::unordered_map<void *, fs::path> lib_to_path;
};
#endif

}

class kernel_library {
public:
  constexpr kernel_library() : ptr{nullptr} {}
  constexpr kernel_library(void *ptr) : ptr{ptr} {}
  kernel_library(uint64_t addr) : ptr(reinterpret_cast<void *>(addr)) {}

  operator void *() const { return ptr; }
  explicit operator uint64_t() const { return reinterpret_cast<uint64_t>(ptr); }

private:
  void *ptr;
#ifdef _WIN32
  static inline detail::path_lib_record single_instance_to_trigger_destructor;
#endif
};

namespace detail {

static inline kernel_library load_dl_from_data(char const *const data,
                                               size_t size) {
  fs::path filename = write_data_to_file(data, size);
#ifdef _WIN32
  void *so = LoadLibraryW(filename.wstring().c_str());
#else
  void *so = dlopen(filename.c_str(), RTLD_LAZY);
#endif
  if (so == nullptr)
    throw std::runtime_error("Failed to load kernel library");

#ifdef _WIN32
  detail::path_lib_record::record_lib_path(filename, so);
#else
  std::error_code ec;

  if (fs::remove_all(filename.remove_filename(), ec) != 2 || ec)
    throw std::runtime_error("Directory delete failed");
#endif

  return so;
}

}

static inline kernel_library load_kernel_library(const std::string &name) {
  std::ifstream ifs;
  ifs.open(name, std::ios::in | std::ios::binary);

  std::stringstream buffer;
  buffer << ifs.rdbuf();

  const std::string buffer_string = buffer.str();
  return detail::load_dl_from_data(buffer_string.c_str(), buffer_string.size());
}

static inline kernel_library load_kernel_library_mem(char const *const image) {
  const size_t size = detail::get_lib_size(image);

  return detail::load_dl_from_data(image, size);
}

static inline void unload_kernel_library(const kernel_library &library) {
#ifdef _WIN32
  detail::path_lib_record::remove_lib(library);
#else
  dlclose(library);
#endif
}

class kernel_function {
public:
  constexpr kernel_function() : ptr{nullptr} {}
  constexpr kernel_function(dpct::kernel_functor ptr) : ptr{ptr} {}
  kernel_function(uint64_t addr)
      : ptr(reinterpret_cast<dpct::kernel_functor>(addr)) {}

  operator void *() const { return ((void *)ptr); }

  void operator()(sycl::queue &q, const sycl::nd_range<3> &range,
                  unsigned int a, void **args, void **extra) const {
    ptr(q, range, a, args, extra);
  }

  explicit operator uint64_t() const { return reinterpret_cast<uint64_t>(ptr); }

private:
  dpct::kernel_functor ptr;
};

static inline dpct::kernel_function
get_kernel_function(const kernel_library &library, const std::string &name) {
#ifdef _WIN32
  dpct::kernel_functor fn = reinterpret_cast<dpct::kernel_functor>(
      GetProcAddress(static_cast<HMODULE>(static_cast<void *>(library)),
                     (name + std::string("_wrapper")).c_str()));
#else
  dpct::kernel_functor fn = reinterpret_cast<dpct::kernel_functor>(
      dlsym(library, (name + std::string("_wrapper")).c_str()));
#endif
  if (fn == nullptr)
    throw std::runtime_error("Failed to get function");
  return fn;
}

static inline void invoke_kernel_function(const dpct::kernel_function &function,
                                          sycl::queue &queue,
                                          sycl::range<3> groupRange,
                                          sycl::range<3> localRange,
                                          unsigned int localMemSize,
                                          void **kernelParams, void **extra) {
  function(queue, sycl::nd_range<3>(groupRange * localRange, localRange),
           localMemSize, kernelParams, extra);
}

class kernel_launcher {
  template <typename FuncT, typename ArgSelector, std::size_t... Index>
  static void launch_helper(FuncT &&func, ArgSelector &selector,
                            std::index_sequence<Index...>) {
    func(selector.template get<Index>()...);
  }
  static void set_execution_config(dim3 group_range, dim3 local_range,
                                   unsigned int local_mem_size, queue_ptr que) {
    if (que) {
      _que = que;
    } else {
      _que = &get_default_queue();
    }
    _nr = sycl::nd_range<3>(
        static_cast<sycl::range<3>>(group_range * local_range),
        static_cast<sycl::range<3>>(local_range));
    _local_mem_size = local_mem_size;
  };
  static inline std::mutex kernel_function_ptr_map_mutex;

public:
  static inline thread_local sycl::queue *_que = nullptr;
  static inline thread_local sycl::nd_range<3> _nr = sycl::nd_range<3>();
  static inline thread_local unsigned int _local_mem_size = 0;
  static inline std::map<
      const void *,
      std::function<void(dim3, dim3, void **, unsigned int, queue_ptr)>>
      kernel_function_ptr_map = {};

  static void register_kernel_ptr(
      const void *func,
      std::function<void(dim3, dim3, void **, unsigned int, queue_ptr)>
          launcher) {
    std::lock_guard<std::mutex> lock(kernel_function_ptr_map_mutex);
    kernel_function_ptr_map[func] = std::move(launcher);
  }
  template <typename FuncT, typename... ArgsT>
  static std::enable_if_t<std::is_invocable_v<FuncT *, ArgsT...>, void>
  launch(FuncT *func, dim3 group_range, dim3 local_range,
         unsigned int local_mem_size, queue_ptr que, ArgsT... args) {
    set_execution_config(group_range, local_range, local_mem_size, que);
    func(args...);
  }
  static void launch(const void *func, dim3 group_range, dim3 local_range,
                     void **args, unsigned int local_mem_size, queue_ptr que) {
    std::lock_guard<std::mutex> lock(kernel_function_ptr_map_mutex);
    auto Iter = kernel_function_ptr_map.find(func);
    if (Iter == kernel_function_ptr_map.end()) {
      throw std::runtime_error(
          "dpct::launch() : no registered kernel function wrapper found.");
    }
    (Iter->second)(group_range, local_range, args, local_mem_size, que);
  }
  template <typename FuncT>
  static std::enable_if_t<std::is_function_v<FuncT>, void>
  launch(FuncT *func, dim3 group_range, dim3 local_range, void **args,
         unsigned int local_mem_size, queue_ptr que) {
    constexpr size_t p_num = args_selector<0, 0, FuncT>::params_num;
    set_execution_config(group_range, local_range, local_mem_size, que);
    args_selector<p_num, p_num, FuncT> selector(args, nullptr);
    launch_helper(func, selector, std::make_index_sequence<p_num>{});
  }
};

template <typename F> class wrapper_register;
template <typename Ret, typename... Args>
class wrapper_register<Ret (*)(Args...)> {
public:
  typedef Ret (*FT)(Args...);
  FT func;
  wrapper_register(FT fp) : func(fp) {
    kernel_launcher::register_kernel_ptr((void *)func, *this);
  }
  void operator()(dim3 group_range, dim3 local_range, void **args,
                  unsigned int local_mem_size, queue_ptr que) {
    kernel_launcher::launch(func, group_range, local_range, args,
                            local_mem_size, que);
  }
  const FT &get() const noexcept { return func; }
  operator FT() const noexcept { return func; }
};
template <typename Ret, typename... Args>
wrapper_register(Ret (*)(Args...)) -> wrapper_register<Ret (*)(Args...)>;

static inline dpct::image_wrapper_base_p
get_image_wrapper(dpct::kernel_library &library, const std::string &name) {
#ifdef _WIN32
  dpct::image_wrapper_base_p fn =
      reinterpret_cast<dpct::image_wrapper_base_p>(GetProcAddress(
          static_cast<HMODULE>(static_cast<void *>(library)), name.c_str()));
#else
  dpct::image_wrapper_base_p fn = reinterpret_cast<dpct::image_wrapper_base_p>(
      dlsym(library, name.c_str()));
#endif
  if (fn == nullptr)
    throw std::runtime_error("Failed to get image");
  return fn;
}

}
#endif
