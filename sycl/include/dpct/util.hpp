//==---- util.hpp ---------------------------------*- C++ -*----------------==//
//
// Copyright (C) Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// See https://llvm.org/LICENSE.txt for license information.
//
//===----------------------------------------------------------------------===//

#ifndef __DPCT_UTIL_HPP__
#define __DPCT_UTIL_HPP__

#include <sycl/sycl.hpp>
#include <complex>
#include <type_traits>
#include <cassert>
#include <cstdint>

#if defined(__SYCL_DEVICE_ONLY__) && defined(__INTEL_LLVM_COMPILER)
template <typename T>
__SYCL_CONVERGENT__ extern SYCL_EXTERNAL __SYCL_EXPORT __attribute__((noduplicate))
T __spirv_GroupNonUniformShuffle(__spv::Scope::Flag, T, unsigned) noexcept;

template <typename T>
__SYCL_CONVERGENT__ extern SYCL_EXTERNAL __SYCL_EXPORT __attribute__((noduplicate))
T __spirv_GroupNonUniformShuffleDown(__spv::Scope::Flag, T, unsigned) noexcept;

template <typename T>
__SYCL_CONVERGENT__ extern SYCL_EXTERNAL __SYCL_EXPORT __attribute__((noduplicate))
T __spirv_GroupNonUniformShuffleUp(__spv::Scope::Flag, T, unsigned) noexcept;
#endif

namespace dpct {
class dim3 {
public:
  unsigned x, y, z;

  constexpr dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1)
      : x(x), y(y), z(z) {}

  dim3(const sycl::id<3> &r) : dim3(r[2], r[1], r[0]) {}

  operator sycl::range<3>() const { return sycl::range<3>(z, y, x); }
};

inline dim3 operator*(const dim3 &a, const dim3 &b) {
  return dim3{a.x * b.x, a.y * b.y, a.z * b.z};
}

namespace detail {

template <typename tag, typename T> class generic_error_type {
public:
  generic_error_type() = default;
  generic_error_type(T value) : value{value} {}
  operator T() const { return value; }

private:
  T value;
};

}

using err0 = detail::generic_error_type<struct err0_tag, int>;
using err1 = detail::generic_error_type<struct err1_tag, int>;

template <int... Ints> struct integer_sequence {};
template <int Size, int... Ints>
struct make_index_sequence
    : public make_index_sequence<Size - 1, Size - 1, Ints...> {};
template <int... Ints>
struct make_index_sequence<0, Ints...> : public integer_sequence<Ints...> {};

template <typename T> struct [[deprecated]] DataType { using T2 = T; };
template <typename T> struct DataType<sycl::vec<T, 2>> {
  using T2 = std::complex<T>;
};

[[deprecated("Please use dpct::blas::matrix_mem_copy() instead.")]] inline void
matrix_mem_copy(void *to_ptr, const void *from_ptr, int to_ld, int from_ld,
                int rows, int cols, int elem_size,
                memcpy_direction direction = automatic,
                sycl::queue &queue = dpct::get_default_queue(),
                bool async = false) {
  if (to_ptr == from_ptr && to_ld == from_ld) {
    return;
  }

  if (to_ld == from_ld) {
    size_t copy_size = elem_size * ((cols - 1) * (size_t)to_ld + rows);
    if (async)
      detail::dpct_memcpy(queue, (void *)to_ptr, (void *)from_ptr, copy_size,
                          direction);
    else
      detail::dpct_memcpy(queue, (void *)to_ptr, (void *)from_ptr, copy_size,
                          direction)
          .wait();
  } else {
    if (async)
      detail::dpct_memcpy(queue, to_ptr, from_ptr, elem_size * to_ld,
                          elem_size * from_ld, elem_size * rows, cols,
                          direction);
    else
      sycl::event::wait(detail::dpct_memcpy(
          queue, to_ptr, from_ptr, elem_size * to_ld, elem_size * from_ld,
          elem_size * rows, cols, direction));
  }
}

template <typename T>
[[deprecated("Please use dpct::blas::matrix_mem_copy() instead.")]] inline void
matrix_mem_copy(T *to_ptr, const T *from_ptr, int to_ld, int from_ld, int rows,
                int cols, memcpy_direction direction = automatic,
                sycl::queue &queue = dpct::get_default_queue(),
                bool async = false) {
  using Ty = typename DataType<T>::T2;
  matrix_mem_copy((void *)to_ptr, (void *)from_ptr, to_ld, from_ld, rows, cols,
                  sizeof(Ty), direction, queue, async);
}

inline int cast_double_to_int(double d, bool use_high32 = true) {
  sycl::vec<double, 1> v0{d};
  auto v1 = v0.as<sycl::int2>();
  if (use_high32)
    return v1[1];
  return v1[0];
}

inline double cast_ints_to_double(int high32, int low32) {
  sycl::int2 v0{low32, high32};
  auto v1 = v0.as<sycl::vec<double, 1>>();
  return v1;
}

template <typename T> inline T reverse_bits(T a) {
  static_assert(std::is_unsigned<T>::value && std::is_integral<T>::value,
                "unsigned integer required");
  if (!a)
    return 0;
  T mask = 0;
  size_t count = 4 * sizeof(T);
  mask = ~mask >> count;
  while (count) {
    a = ((a & mask) << count) | ((a & ~mask) >> count);
    count = count >> 1;
    mask = mask ^ (mask << count);
  }
  return a;
}

inline unsigned int byte_level_permute(unsigned int a, unsigned int b,
                                       unsigned int s) {
  unsigned int ret;
  ret =
      ((((std::uint64_t)b << 32 | a) >> (s & 0x7) * 8) & 0xff) |
      (((((std::uint64_t)b << 32 | a) >> ((s >> 4) & 0x7) * 8) & 0xff) << 8) |
      (((((std::uint64_t)b << 32 | a) >> ((s >> 8) & 0x7) * 8) & 0xff) << 16) |
      (((((std::uint64_t)b << 32 | a) >> ((s >> 12) & 0x7) * 8) & 0xff) << 24);
  return ret;
}

inline uint32_t byte_level_permute_custom(uint32_t low32, uint32_t high32,
                                          uint32_t sel, int mode = 0) {
  constexpr uint16_t lookup[6][4] = {
      {0x3210, 0x4321, 0x5432, 0x6543},
      {0x5670, 0x6701, 0x7012, 0x0123},
      {0x0000, 0x1111, 0x2222, 0x3333},
      {0x3210, 0x3211, 0x3222, 0x3333},
      {0x0000, 0x1110, 0x2210, 0x3210},
      {0x1010, 0x3232, 0x1010, 0x3232}
  };

  if (mode >= 1 && mode <= 6) {
    return byte_level_permute(low32, high32, lookup[mode - 1][sel & 0x3]);
  } else if (!mode) {
    return byte_level_permute(low32, high32, sel);
  }
  return 0;
}

template <typename T> inline int ffs(T a) {
  static_assert(std::is_integral<T>::value, "integer required");
  return (sycl::ctz(a) + 1) % (sizeof(T) * 8 + 1);
}

template <typename T>
T select_from_sub_group(sycl::sub_group g, T x, int remote_local_id,
                        int logical_sub_group_size = 32) {
  unsigned int start_index =
      g.get_local_linear_id() / logical_sub_group_size * logical_sub_group_size;
  return sycl::select_from_group(
      g, x, start_index + remote_local_id % logical_sub_group_size);
}

template <typename T>
T shift_sub_group_left(sycl::sub_group g, T x, unsigned int delta,
                       int logical_sub_group_size = 32) {
  unsigned int id = g.get_local_linear_id();
  unsigned int end_index =
      (id / logical_sub_group_size + 1) * logical_sub_group_size;
  T result = sycl::shift_group_left(g, x, delta);
  if ((id + delta) >= end_index) {
    result = x;
  }
  return result;
}

template <typename T>
T shift_sub_group_right(sycl::sub_group g, T x, unsigned int delta,
                        int logical_sub_group_size = 32) {
  unsigned int id = g.get_local_linear_id();
  unsigned int start_index =
      id / logical_sub_group_size * logical_sub_group_size;
  T result = sycl::shift_group_right(g, x, delta);
  if ((id - start_index) < delta) {
    result = x;
  }
  return result;
}

template <typename T>
T permute_sub_group_by_xor(sycl::sub_group g, T x, unsigned int mask,
                           int logical_sub_group_size = 32) {
  unsigned int id = g.get_local_linear_id();
  unsigned int start_index =
      id / logical_sub_group_size * logical_sub_group_size;
  unsigned int target_offset = (id % logical_sub_group_size) ^ mask;
  return sycl::select_from_group(g, x,
                                 target_offset < logical_sub_group_size
                                     ? start_index + target_offset
                                     : id);
}

template <typename T>
unsigned int match_any_over_sub_group(sycl::sub_group g, unsigned member_mask,
                                      T value) {
  static_assert(std::is_trivially_copyable_v<T>,
                "Value type must be trivially copyable type.");
  if (!member_mask) {
    return 0;
  }
  unsigned int id = g.get_local_linear_id();
  unsigned int flag = 0, result = 0, reduce_result = 0;
  unsigned int bit_index = 0x1 << id;
  bool is_participate = member_mask & bit_index;
  T broadcast_value = 0;
  bool matched = false;
  while (flag != member_mask) {
    broadcast_value =
        sycl::select_from_group(g, value, sycl::ctz((~flag & member_mask)));
    reduce_result = sycl::reduce_over_group(
        g, is_participate ? (broadcast_value == value ? bit_index : 0) : 0,
        sycl::plus<>());
    flag |= reduce_result;
    matched = reduce_result & bit_index;
    result = matched * reduce_result + (1 - matched) * result;
  }
  return result;
}

template <typename T>
unsigned int match_all_over_sub_group(sycl::sub_group g, unsigned member_mask,
                                      T value, int *pred) {
  static_assert(std::is_trivially_copyable_v<T>,
                "Value type must be trivially copyable type.");
  if (!member_mask) {
    return 0;
  }
  unsigned int id = g.get_local_linear_id();
  unsigned int bit_index = 0x1 << id;
  bool is_participate = member_mask & bit_index;
  T broadcast_value = sycl::select_from_group(g, value, sycl::ctz(member_mask));
  unsigned int reduce_result = sycl::reduce_over_group(
      g,
      (member_mask & bit_index) ? (broadcast_value == value ? bit_index : 0)
                                : 0,
      sycl::plus<>());
  bool all_equal = (reduce_result == member_mask);
  *pred = is_participate & all_equal;
  return all_equal * member_mask;
}

namespace experimental {
#if defined(__NVPTX__) && defined(__SYCL_DEVICE_ONLY__)
#define SHFL_SYNC(RES, MASK, VAL, SHFL_PARAM, C, SHUFFLE_INSTR)                \
  if constexpr (std::is_same_v<T, double>) {                                   \
    int x_a, x_b;                                                              \
    asm("mov.b64 {%0,%1},%2;" : "=r"(x_a), "=r"(x_b) : "d"(VAL));              \
    auto tmp_a = __nvvm_shfl_sync_##SHUFFLE_INSTR(MASK, x_a, SHFL_PARAM, C);   \
    auto tmp_b = __nvvm_shfl_sync_##SHUFFLE_INSTR(MASK, x_b, SHFL_PARAM, C);   \
    asm("mov.b64 %0,{%1,%2};" : "=d"(RES) : "r"(tmp_a), "r"(tmp_b));           \
  } else if constexpr (std::is_same_v<T, long> ||                              \
                       std::is_same_v<T, unsigned long>) {                     \
    int x_a, x_b;                                                              \
    asm("mov.b64 {%0,%1},%2;" : "=r"(x_a), "=r"(x_b) : "l"(VAL));              \
    auto tmp_a = __nvvm_shfl_sync_##SHUFFLE_INSTR(MASK, x_a, SHFL_PARAM, C);   \
    auto tmp_b = __nvvm_shfl_sync_##SHUFFLE_INSTR(MASK, x_b, SHFL_PARAM, C);   \
    asm("mov.b64 %0,{%1,%2};" : "=l"(RES) : "r"(tmp_a), "r"(tmp_b));           \
  } else if constexpr (std::is_same_v<T, sycl::half>) {                        \
    short tmp_b16;                                                             \
    asm("mov.b16 %0,%1;" : "=h"(tmp_b16) : "h"(VAL));                          \
    auto tmp_b32 = __nvvm_shfl_sync_##SHUFFLE_INSTR(                           \
        MASK, static_cast<int>(tmp_b16), SHFL_PARAM, C);                       \
    asm("mov.b16 %0,%1;" : "=h"(RES) : "h"(static_cast<short>(tmp_b32)));      \
  } else if constexpr (std::is_same_v<T, float>) {                             \
    auto tmp_b32 = __nvvm_shfl_sync_##SHUFFLE_INSTR(                           \
        MASK, __nvvm_bitcast_f2i(VAL), SHFL_PARAM, C);                         \
    RES = __nvvm_bitcast_i2f(tmp_b32);                                         \
  } else {                                                                     \
    RES = __nvvm_shfl_sync_##SHUFFLE_INSTR(MASK, VAL, SHFL_PARAM, C);          \
  }
#endif
template <typename T>
T select_from_sub_group(unsigned int member_mask,
                        sycl::sub_group g, T x, int remote_local_id,
                        int logical_sub_group_size = 32) {
#if defined(__SYCL_DEVICE_ONLY__)
#if defined(__SPIR__)
  unsigned int start_index =
      g.get_local_linear_id() / logical_sub_group_size * logical_sub_group_size;
  unsigned logical_remote_id =
      start_index + remote_local_id % logical_sub_group_size;
  return __spirv_GroupNonUniformShuffle(__spv::Scope::Subgroup, x, logical_remote_id);
#elif defined(__NVPTX__)
  T result;
  int cVal = ((32 - logical_sub_group_size) << 8) | 31;
  SHFL_SYNC(result, member_mask, x, remote_local_id, cVal, idx_i32)
  return result;
#endif
#else
  (void)g;
  (void)x;
  (void)remote_local_id;
  (void)logical_sub_group_size;
  (void)member_mask;
  throw sycl::exception(sycl::errc::runtime, "Masked version of select_from_sub_group not "
                        "supported on host device.");
#endif
}

template <typename T>
T shift_sub_group_left(unsigned int member_mask,
                       sycl::sub_group g, T x, unsigned int delta,
                       int logical_sub_group_size = 32) {
#if defined(__SYCL_DEVICE_ONLY__)
#if defined(__SPIR__)
  unsigned int id = g.get_local_linear_id();
  unsigned int end_index =
      (id / logical_sub_group_size + 1) * logical_sub_group_size;
  T result = __spirv_GroupNonUniformShuffleDown(__spv::Scope::Subgroup, x, delta);
  if ((id + delta) >= end_index) {
    result = x;
  }
  return result;
#elif defined(__NVPTX__)
  T result;
  int cVal = ((32 - logical_sub_group_size) << 8) | 31;
  SHFL_SYNC(result, member_mask, x, delta, cVal, down_i32)
  return result;
#endif
#else
  (void)g;
  (void)x;
  (void)delta;
  (void)logical_sub_group_size;
  (void)member_mask;
  throw sycl::exception(sycl::errc::runtime, "Masked version of shift_sub_group_left not "
                        "supported on host device.");
#endif
}

template <typename T>
T shift_sub_group_right(unsigned int member_mask,
                        sycl::sub_group g, T x, unsigned int delta,
                        int logical_sub_group_size = 32) {
#if defined(__SYCL_DEVICE_ONLY__)
#if defined(__SPIR__)
  unsigned int id = g.get_local_linear_id();
  unsigned int start_index =
      id / logical_sub_group_size * logical_sub_group_size;
  T result = __spirv_GroupNonUniformShuffleUp(__spv::Scope::Subgroup, x, delta);
  if ((id - start_index) < delta) {
    result = x;
  }
  return result;
#elif defined(__NVPTX__)
  T result;
  int cVal = ((32 - logical_sub_group_size) << 8);
  SHFL_SYNC(result, member_mask, x, delta, cVal, up_i32)
  return result;
#endif
#else
  (void)g;
  (void)x;
  (void)delta;
  (void)logical_sub_group_size;
  (void)member_mask;
  throw sycl::exception(sycl::errc::runtime, "Masked version of shift_sub_group_right not "
                        "supported on host device.");
#endif
}

template <size_t LogicSubGroupSize, typename T>
T shift_sub_group_left(sycl::sub_group sg, T input, int delta, int last_item,
                       unsigned member_mask) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  T result;
  constexpr int cVal = ((32 - LogicSubGroupSize) << 8);
  SHFL_SYNC(result, member_mask, input, delta, cVal | last_item, down_i32)
  return result;
#else
  if ((1U << sg.get_local_linear_id()) & member_mask) {
    auto inner = sycl::ext::oneapi::experimental::entangle(sg);
    sycl::group_barrier(inner);
  }
  auto partition =
      sycl::ext::oneapi::experimental::chunked_partition<LogicSubGroupSize>(
          sg);
  int id = partition.get_local_linear_id();
  T result = sycl::shift_group_left(partition, input, delta);
  if ((id + delta) > last_item)
    result = input;
  return result;
#endif
}

template <size_t LogicSubGroupSize, typename T>
T shift_sub_group_right(sycl::sub_group sg, T input, int delta, int first_item,
                        unsigned member_mask) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  T result;
  constexpr int cVal = ((32 - LogicSubGroupSize) << 8);
  SHFL_SYNC(result, member_mask, input, delta, cVal | first_item, up_i32)
  return result;
#else
  if ((1U << sg.get_local_linear_id()) & member_mask) {
    auto inner = sycl::ext::oneapi::experimental::entangle(sg);
    sycl::group_barrier(inner);
  }
  auto partition =
      sycl::ext::oneapi::experimental::chunked_partition<LogicSubGroupSize>(
          sg);
  int id = sg.get_local_linear_id();
  T result = sycl::shift_group_right(partition, input, delta);
  if ((id - first_item) < delta)
    result = input;
  return result;
#endif
}

template <typename T>
T permute_sub_group_by_xor(unsigned int member_mask,
                           sycl::sub_group g, T x, unsigned int mask,
                           int logical_sub_group_size = 32) {
#if defined(__SYCL_DEVICE_ONLY__)
#if defined(__SPIR__)
  unsigned int id = g.get_local_linear_id();
  unsigned int start_index =
      id / logical_sub_group_size * logical_sub_group_size;
  unsigned int target_offset = (id % logical_sub_group_size) ^ mask;
  unsigned logical_remote_id = (target_offset < logical_sub_group_size) ? start_index + target_offset : id;
  return __spirv_GroupNonUniformShuffle(__spv::Scope::Subgroup, x, logical_remote_id);
#elif defined(__NVPTX__)
  T result;
  int cVal = ((32 - logical_sub_group_size) << 8) | 31;
  SHFL_SYNC(result, member_mask, x, mask, cVal, bfly_i32)
  return result;
#endif
#else
  (void)g;
  (void)x;
  (void)mask;
  (void)logical_sub_group_size;
  (void)member_mask;
  throw sycl::exception(sycl::errc::runtime, "Masked version of permute_sub_group_by_xor not "
                        "supported on host device.");
#endif
}
#if defined(__NVPTX__)
#undef SHFL_SYNC
#endif
}

template <typename T>
sycl::vec<T, 2> cmul(sycl::vec<T, 2> x, sycl::vec<T, 2> y) {
  std::complex<T> t1(x[0], x[1]), t2(y[0], y[1]);
  t1 = t1 * t2;
  return sycl::vec<T, 2>(t1.real(), t1.imag());
}

template <typename T>
sycl::vec<T, 2> cdiv(sycl::vec<T, 2> x, sycl::vec<T, 2> y) {
  std::complex<T> t1(x[0], x[1]), t2(y[0], y[1]);
  t1 = t1 / t2;
  return sycl::vec<T, 2>(t1.real(), t1.imag());
}

template <typename T>
T cabs(sycl::vec<T, 2> x) {
  std::complex<T> t(x[0], x[1]);
  return std::abs(t);
}

template <typename T>
sycl::vec<T, 2> conj(sycl::vec<T, 2> x) {
  std::complex<T> t(x[0], x[1]);
  t = std::conj(t);
  return sycl::vec<T, 2>(t.real(), t.imag());
}

inline int get_sycl_language_version() {
#ifdef SYCL_LANGUAGE_VERSION
  return SYCL_LANGUAGE_VERSION;
#else
  return 202000;
#endif
}

inline int sycl_event_query(sycl::event *event_ptr) {
  if (event_ptr->get_info<sycl::info::event::command_execution_status>() ==
      sycl::info::event_command_status::complete) {
    return 0;
  } else {
    return 1;
  }
}

namespace experimental {
template <int dimensions = 3>
[[deprecated(
    "Please use "
    "sycl::group_barrier(sycl::ext::oneapi::experimental::root_group G) "
    "instead.")]] inline void
nd_range_barrier(
    const sycl::nd_item<dimensions> &item,
    sycl::atomic_ref<unsigned int,
#ifdef __AMDGPU__
                     sycl::memory_order::acq_rel,
#else
                     sycl::memory_order::seq_cst,
#endif
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space> &counter) {

  static_assert(dimensions == 3, "dimensions must be 3.");

  unsigned int num_groups = item.get_group_range(2) * item.get_group_range(1) *
                            item.get_group_range(0);

  item.barrier();

  if (item.get_local_linear_id() == 0) {
    unsigned int inc = 1;
    unsigned int old_arrive = 0;
    bool is_group0 =
        (item.get_group(2) + item.get_group(1) + item.get_group(0) == 0);
    if (is_group0) {
      inc = 0x80000000 - (num_groups - 1);
    }

    old_arrive = counter.fetch_add(inc);
    while (((old_arrive ^ counter.load()) & 0x80000000) == 0)
      ;
  }

  item.barrier();
}

template <>
[[deprecated(
    "Please use "
    "sycl::group_barrier(sycl::ext::oneapi::experimental::root_group G) "
    "instead.")]] inline void
nd_range_barrier(
    const sycl::nd_item<1> &item,
    sycl::atomic_ref<unsigned int,
#ifdef __AMDGPU__
                     sycl::memory_order::acq_rel,
#else
                     sycl::memory_order::seq_cst,
#endif
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space> &counter) {
  unsigned int num_groups = item.get_group_range(0);

  item.barrier();

  if (item.get_local_linear_id() == 0) {
    unsigned int inc = 1;
    unsigned int old_arrive = 0;
    bool is_group0 = (item.get_group(0) == 0);
    if (is_group0) {
      inc = 0x80000000 - (num_groups - 1);
    }

    old_arrive = counter.fetch_add(inc);
    while (((old_arrive ^ counter.load()) & 0x80000000) == 0)
      ;
  }

  item.barrier();
}

template <int dimensions = 3> class logical_group {
  sycl::nd_item<dimensions> _item;
  sycl::group<dimensions> _g;
  uint32_t _logical_group_size;
  uint32_t _group_linear_range_in_parent;

public:
  logical_group(sycl::nd_item<dimensions> item,
                sycl::group<dimensions> parent_group, uint32_t size)
      : _item(item), _g(parent_group), _logical_group_size(size) {
    _group_linear_range_in_parent =
        (_g.get_local_linear_range() - 1) / _logical_group_size + 1;
  }
  logical_group(sycl::nd_item<dimensions> item)
      : _item(item), _g(item.get_group()) {}
  uint32_t get_local_linear_id() const {
    return _item.get_local_linear_id() % _logical_group_size;
  }
  uint32_t get_group_linear_id() const {
    return _item.get_local_linear_id() / _logical_group_size;
  }
  uint32_t get_local_linear_range() const {
    if (_g.get_local_linear_range() % _logical_group_size == 0) {
      return _logical_group_size;
    }
    uint32_t last_item_group_id =
        _g.get_local_linear_range() / _logical_group_size;
    uint32_t first_of_last_group = last_item_group_id * _logical_group_size;
    if (_item.get_local_linear_id() >= first_of_last_group) {
      return _g.get_local_linear_range() - first_of_last_group;
    } else {
      return _logical_group_size;
    }
  }
  uint32_t get_group_linear_range() const {
    return _group_linear_range_in_parent;
  }
};

// The original source of the functions calculate_max_active_wg_per_xecore and
// calculate_max_potential_wg were under the license below:
//
// Copyright (C) Intel Corporation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
/// This function is used for occupancy calculation, it computes the max active
/// work-group number per Xe-Core. Ref to
/// https://github.com/oneapi-src/oneAPI-samples/tree/master/Tools/GPU-Occupancy-Calculator
/// \param [out] num_wg Active work-group number.
/// \param [in] wg_size Work-group size.
/// \param [in] slm_size Share local memory size.
/// \param [in] sg_size Sub-group size.
/// \param [in] used_barrier Whether barrier is used.
/// \param [in] used_large_grf Whether large General Register File is used.
/// \return If no error, returns 0.
/// If \p wg_size exceeds the max work-group size, the max work-group size will
/// be used instead of \p wg_size and returns -1.
inline int calculate_max_active_wg_per_xecore(int *num_wg, int wg_size,
                                              int slm_size = 0,
                                              int sg_size = 32,
                                              bool used_barrier = false,
                                              bool used_large_grf = false) {
  int ret = 0;
  const int slm_size_per_xe_core = 64 * 1024;
  const int max_barrier_registers = 32;
  dpct::device_ext &dev = dpct::get_current_device();

  size_t max_wg_size = dev.get_info<sycl::info::device::max_work_group_size>();
  if (wg_size > max_wg_size) {
    wg_size = max_wg_size;
    ret = -1;
  }

  int num_threads_ss = 56;
  int max_num_wg = 56;
  if (dev.has(sycl::aspect::ext_intel_gpu_eu_count_per_subslice) &&
      dev.has(sycl::aspect::ext_intel_gpu_hw_threads_per_eu)) {
    auto eu_count =
        dev.get_info<sycl::info::device::ext_intel_gpu_eu_count_per_subslice>();
    auto threads_count =
        dev.get_info<sycl::ext::intel::info::device::gpu_hw_threads_per_eu>();
    num_threads_ss = eu_count * threads_count;
    max_num_wg = eu_count * threads_count;
  }

  if (used_barrier) {
    max_num_wg = max_barrier_registers;
  }

  int num_wg_slm = 0;
  if (slm_size == 0) {
    num_wg_slm = max_num_wg;
  } else {
    num_wg_slm = std::floor((float)slm_size_per_xe_core / slm_size);
  }

  if (used_large_grf)
    num_threads_ss = num_threads_ss / 2;
  int num_threads = std::ceil((float)wg_size / sg_size);
  int num_wg_threads = std::floor((float)num_threads_ss / num_threads);

  *num_wg = (std::min)(num_wg_slm, num_wg_threads);
  *num_wg = (std::min)(*num_wg, max_num_wg);
  return ret;
}

inline int calculate_max_potential_wg(int *num_wg, int *wg_size,
                                      int max_ws_size_for_device_code,
                                      int slm_size = 0, int sg_size = 32,
                                      bool used_barrier = false,
                                      bool used_large_grf = false) {
  sycl::device &dev = dpct::get_current_device();
  size_t max_wg_size = dev.get_info<sycl::info::device::max_work_group_size>();
  if (max_ws_size_for_device_code == 0 ||
      max_ws_size_for_device_code >= max_wg_size)
    *wg_size = (int)max_wg_size;
  else
    *wg_size = max_ws_size_for_device_code;
  calculate_max_active_wg_per_xecore(num_wg, *wg_size, slm_size, sg_size,
                                     used_barrier, used_large_grf);
  std::uint32_t num_ss = 1;
  if (dev.has(sycl::aspect::ext_intel_gpu_slices) &&
      dev.has(sycl::aspect::ext_intel_gpu_subslices_per_slice)) {
    num_ss =
        dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
        dev.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
  }
  num_wg[0] = num_ss * num_wg[0];
  return 0;
}

enum class group_type { work_group, sub_group, logical_group, root_group };

template <int dimensions = 3> class group_base {
public:
  group_base(sycl::nd_item<dimensions> item)
      : nd_item(item), logical_group(item) {}
  ~group_base() {}
  size_t get_local_linear_range() {
    switch (type) {
    case group_type::work_group:
      return nd_item.get_group().get_local_linear_range();
    case group_type::sub_group:
      return nd_item.get_sub_group().get_local_linear_range();
    case group_type::logical_group:
      return logical_group.get_local_linear_range();
    default:
      return -1;
    }
  }
  size_t get_local_linear_id() {
    switch (type) {
    case group_type::work_group:
      return nd_item.get_group().get_local_linear_id();
    case group_type::sub_group:
      return nd_item.get_sub_group().get_local_linear_id();
    case group_type::logical_group:
      return logical_group.get_local_linear_id();
    default:
      return -1;
    }
  }
  void barrier() {
    switch (type) {
    case group_type::work_group:
      sycl::group_barrier(nd_item.get_group());
      break;
    case group_type::sub_group:
    case group_type::logical_group:
      sycl::group_barrier(nd_item.get_sub_group());
      break;
    default:
      break;
    }
  }

protected:
  logical_group<dimensions> logical_group;
  sycl::nd_item<dimensions> nd_item;
  group_type type;
};

template <typename T, int dimensions = 3>
class group : public group_base<dimensions> {
  using group_base<dimensions>::type;
  using group_base<dimensions>::logical_group;

public:
  group(T g, sycl::nd_item<dimensions> item) : group_base<dimensions>(item) {
    if constexpr (std::is_same_v<T, sycl::sub_group>) {
      type = group_type::sub_group;
    } else if constexpr (std::is_same_v<T, sycl::group<dimensions>>) {
      type = group_type::work_group;
    } else if constexpr (std::is_same_v<T, dpct::experimental::logical_group<
                                               dimensions>>) {
      logical_group = g;
      type = group_type::logical_group;
    }
  }
};
}

inline queue_ptr int_as_queue_ptr(uintptr_t x) {
  return x <= 2 ?
  &get_default_queue()
  : reinterpret_cast<queue_ptr>(x);
}

template <int n_nondefault_params, int n_default_params, typename T>
class args_selector;

template <int n_nondefault_params, int n_default_params,
   typename R, typename... Ts>
class args_selector<n_nondefault_params, n_default_params, R(Ts...)> {
private:
  void **kernel_params;
  char *args_buffer;

  template <int i>
  static constexpr int account_for_default_params() {
    constexpr int n_total_params = sizeof...(Ts);
    if constexpr (i >= n_nondefault_params) {
      return n_total_params - n_default_params + (i - n_nondefault_params);
    } else {
      return i;
    }
  }    

public:
  template <int i>
  using arg_type = std::tuple_element_t<account_for_default_params<i>(),
					  std::tuple<Ts...>>;
  static constexpr int params_num = sizeof...(Ts);

private:
  template <int i>
  static constexpr int get_offset() {
    if constexpr (i == 0) {
      return 0;
    } else {
      constexpr int prev_off = get_offset<i-1>();
      constexpr int prev_past_end = prev_off + sizeof(arg_type<i-1>);
      using T = arg_type<i>;
      if constexpr (prev_past_end % alignof(T) == 0) {
	return prev_past_end;
      }
      else {
	return prev_past_end + (alignof(T) - (prev_past_end % alignof(T)));
      }
    }
  }

  static char *get_args_buffer(void **extra) {
    if (!extra)
      return nullptr;
    for (; (std::size_t) *extra != 0; ++extra) {
      if ((std::size_t) *extra == 1) {
	return static_cast<char*>(*(extra+1));
      }
    }
    return nullptr;
  }

public:
  args_selector(void **kernel_params, void **extra)
    : kernel_params(kernel_params),
      args_buffer(get_args_buffer(extra))
  {}

  template <int i>    
  arg_type<i> &get() {
    if (kernel_params) {
      return *static_cast<arg_type<i>*>(kernel_params[i]);
    } else {
      return *reinterpret_cast<arg_type<i>*>(args_buffer + get_offset<i>());
    }
  }
};

template <typename Func, std::size_t N> struct nth_argument_type {
  template <typename R, typename... Args>
  static auto
      helper(R(Args...)) -> std::tuple_element_t<N, std::tuple<Args...>>;
  using type = decltype(helper(std::declval<Func>()));
};

inline uint32_t ternary_logic_op(uint32_t a, uint32_t b, uint32_t c,
                                 uint8_t lut) {
  uint32_t result = 0;

  switch (lut) {
  case 0x0:
    result = 0;
    break;
  case 0x1:
    result = ~a & ~b & ~c;
    break;
  case 0x2:
    result = ~a & ~b & c;
  case 0x4:
    result = ~a & b & ~c;
    break;
  case 0x8:
    result = ~a & b & c;
    break;
  case 0x10:
    result = a & ~b & ~c;
    break;
  case 0x20:
    result = a & ~b & c;
    break;
  case 0x40:
    result = a & b & ~c;
    break;
  case 0x80:
    result = a & b & c;
    break;
  case 0x1a:
    result = (a & b | c) ^ a;
    break;
  case 0x1e:
    result = a ^ (b | c);
    break;
  case 0x2d:
    result = ~a ^ (~b & c);
    break;
  case 0x78:
    result = a ^ (b & c);
    break;
  case 0x96:
    result = a ^ b ^ c;
    break;
  case 0xb4:
    result = a ^ (b & ~c);
    break;
  case 0xb8:
    result = a ^ (b & (c ^ a));
    break;
  case 0xd2:
    result = a ^ (~b & c);
    break;
  case 0xe8:
    result = a & (b | c) | (b & c);
    break;
  case 0xea:
    result = a & b | c;
    break;
  case 0xfe:
    result = a | b | c;
    break;
  case 0xff:
    result = -1;
    break;
  default: {
    if (lut & 0x01)
      result |= ~a & ~b & ~c;
    if (lut & 0x02)
      result |= ~a & ~b & c;
    if (lut & 0x04)
      result |= ~a & b & ~c;
    if (lut & 0x08)
      result |= ~a & b & c;
    if (lut & 0x10)
      result |= a & ~b & ~c;
    if (lut & 0x20)
      result |= a & ~b & c;
    if (lut & 0x40)
      result |= a & b & ~c;
    if (lut & 0x80)
      result |= a & b & c;
    break;
  }
  }

  return result;
}

#ifdef _WIN32
#define DPCT_EXPORT __declspec(dllexport)
#else
#define DPCT_EXPORT
#endif

}

#endif
