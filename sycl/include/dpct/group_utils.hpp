//==---- group_utils.hpp ------------------*- C++ -*--------------------==//
//
// Copyright (C) Intel Corporation
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// See https://llvm.org/LICENSE.txt for license information.
//
//===------------------------------------------------------------------===//

#ifndef __DPCT_GROUP_UTILS_HPP__
#define __DPCT_GROUP_UTILS_HPP__

#include <iterator>
#include <stdexcept>
#include <sycl/sycl.hpp>

#include "dpct.hpp"
#include "dpl_extras/functional.h"

#include "detail/group_utils_detail.hpp"
namespace dpct {
namespace group {

template <typename T, size_t ElementsPerWorkItem> class exchange {
public:
  static size_t get_local_memory_size(size_t group_threads) {
    size_t padding_values =
        (INSERT_PADDING)
            ? ((group_threads * ElementsPerWorkItem) >> LOG_LOCAL_MEMORY_BANKS)
            : 0;
    return (group_threads * ElementsPerWorkItem + padding_values) * sizeof(T);
  }

  exchange(uint8_t *local_memory) : _local_memory(local_memory) {}

  static size_t adjust_by_padding(size_t offset) {

    if constexpr (INSERT_PADDING) {
      offset = detail::shr_add(offset, LOG_LOCAL_MEMORY_BANKS, offset);
    }
    return offset;
  }

  struct blocked_offset {
    template <typename Item> size_t operator()(Item item, size_t i) {
      size_t offset = item.get_local_linear_id() * ElementsPerWorkItem + i;
      return adjust_by_padding(offset);
    }
  };

  struct striped_offset {
    template <typename Item> size_t operator()(Item item, size_t i) {
      size_t offset = i * item.get_group().get_local_linear_range() +
                      item.get_local_linear_id();
      return adjust_by_padding(offset);
    }
  };

  struct sub_group_striped_offset {
    template <typename Item> size_t operator()(Item item, size_t i) {
      auto sg = item.get_sub_group();
      size_t wg_size = item.get_group().get_local_linear_range();
      size_t sub_group_sliced_items =
          std::min<size_t>(sg.get_local_linear_range(), wg_size);
      size_t offset = (sg.get_group_linear_id() * sub_group_sliced_items *
                       ElementsPerWorkItem) +
                      (i * sub_group_sliced_items) + sg.get_local_linear_id();
      return adjust_by_padding(offset);
    }
  };

  template <typename Iterator> struct scatter_offset {
    Iterator begin;
    scatter_offset(const int (&ranks)[ElementsPerWorkItem]) {
      begin = std::begin(ranks);
    }
    template <typename Item> size_t operator()(Item item, size_t i) const {
      return adjust_by_padding(begin[i]);
    }
  };

  template <typename Item, typename offsetFunctorTypeFW,
            typename offsetFunctorTypeRV>
  [[deprecated("Please use blocked_to_striped, "
               "striped_to_blocked, scatter_to_blocked, scatter_to_striped "
               "instead")]] __dpct_inline__ void
  helper_exchange(Item item, T (&keys)[ElementsPerWorkItem],
                  offsetFunctorTypeFW &offset_functor_fw,
                  offsetFunctorTypeRV &offset_functor_rv) {
    helper_exchange(item, keys, keys, offset_functor_fw, offset_functor_rv);
  }

  template <typename Item>
  __dpct_inline__ void blocked_to_striped(Item item,
                                          T (&input)[ElementsPerWorkItem]) {
    striped_offset get_striped_offset;
    blocked_offset get_blocked_offset;
    helper_exchange(item, input, input, get_blocked_offset, get_striped_offset);
  }

  template <typename Item>
  __dpct_inline__ void striped_to_blocked(Item item,
                                          T (&input)[ElementsPerWorkItem]) {
    blocked_offset get_blocked_offset;
    striped_offset get_striped_offset;
    helper_exchange(item, input, input, get_striped_offset, get_blocked_offset);
  }

  template <typename Item>
  __dpct_inline__ void blocked_to_striped(Item item,
                                          T (&input)[ElementsPerWorkItem],
                                          T (&output)[ElementsPerWorkItem]) {
    striped_offset get_striped_offset;
    blocked_offset get_blocked_offset;
    helper_exchange(item, input, output, get_blocked_offset,
                    get_striped_offset);
  }

  template <typename Item>
  __dpct_inline__ void striped_to_blocked(Item item,
                                          T (&input)[ElementsPerWorkItem],
                                          T (&output)[ElementsPerWorkItem]) {
    blocked_offset get_blocked_offset;
    striped_offset get_striped_offset;
    helper_exchange(item, input, output, get_striped_offset,
                    get_blocked_offset);
  }

  template <typename Item>
  __dpct_inline__ void scatter_to_blocked(Item item,
                                          T (&input)[ElementsPerWorkItem],
                                          int (&ranks)[ElementsPerWorkItem]) {
    scatter_offset<const int *> get_scatter_offset(ranks);
    blocked_offset get_blocked_offset;
    helper_exchange(item, input, input, get_scatter_offset, get_blocked_offset);
  }

  template <typename Item>
  __dpct_inline__ void scatter_to_striped(Item item,
                                          T (&input)[ElementsPerWorkItem],
                                          int (&ranks)[ElementsPerWorkItem]) {
    scatter_offset<const int *> get_scatter_offset(ranks);
    striped_offset get_striped_offset;
    helper_exchange(item, input, input, get_scatter_offset, get_striped_offset);
  }

  template <typename Item>
  __dpct_inline__ void
  blocked_to_sub_group_striped(Item item, T (&input)[ElementsPerWorkItem],
                               T (&output)[ElementsPerWorkItem]) {
    blocked_offset get_blocked_offset;
    sub_group_striped_offset get_sub_group_striped_offset;
    helper_exchange(item, input, output, get_blocked_offset,
                    get_sub_group_striped_offset);
  }

  template <typename Item>
  __dpct_inline__ void
  sub_group_striped_to_blocked(Item item, T (&input)[ElementsPerWorkItem],
                               T (&output)[ElementsPerWorkItem]) {
    blocked_offset get_blocked_offset;
    sub_group_striped_offset get_sub_group_striped_offset;
    helper_exchange(item, input, output, get_sub_group_striped_offset,
                    get_blocked_offset);
  }

private:
  template <typename Item, typename offsetFunctorTypeFW,
            typename offsetFunctorTypeRV>
  __dpct_inline__ void helper_exchange(Item item,
                                       T (&input)[ElementsPerWorkItem],
                                       T (&output)[ElementsPerWorkItem],
                                       offsetFunctorTypeFW &offset_functor_fw,
                                       offsetFunctorTypeRV &offset_functor_rv) {
    T *buffer = reinterpret_cast<T *>(_local_memory);
#pragma unroll
    for (size_t i = 0; i < ElementsPerWorkItem; i++) {
      size_t offset = offset_functor_fw(item, i);
      buffer[offset] = input[i];
    }
    sycl::group_barrier(item.get_group());
#pragma unroll
    for (size_t i = 0; i < ElementsPerWorkItem; i++) {
      size_t offset = offset_functor_rv(item, i);
      output[i] = buffer[offset];
    }
  }

  static constexpr int LOG_LOCAL_MEMORY_BANKS = 4;
  static constexpr bool INSERT_PADDING =
      (ElementsPerWorkItem > 4) &&
      (detail::power_of_two<ElementsPerWorkItem>::VALUE);

  uint8_t *_local_memory;
};

template <typename T, int ElementsPerWorkItem, int RADIX_BITS = 4>
class group_radix_sort {
  uint8_t *_local_memory;

public:
  group_radix_sort(uint8_t *local_memory) : _local_memory(local_memory) {}

  static size_t get_local_memory_size(size_t group_threads) {
    size_t ranks_size =
        detail::radix_rank<RADIX_BITS>::get_local_memory_size(group_threads);
    size_t exchange_size =
        exchange<T, ElementsPerWorkItem>::get_local_memory_size(group_threads);
    return sycl::max(ranks_size, exchange_size);
  }

private:
  template <typename Item, bool DESCENDING>
  __dpct_inline__ void
  helper_sort(const Item &item, T (&keys)[ElementsPerWorkItem],
              int begin_bit = 0, int end_bit = 8 * sizeof(T),
              bool is_striped = false) {
    using UnsignedT =
        typename std::conditional<std::is_same<T, sycl::half>::value, uint16_t,
                                  uint32_t>::type;
    UnsignedT(&unsigned_keys)[ElementsPerWorkItem] =
        reinterpret_cast<UnsignedT(&)[ElementsPerWorkItem]>(keys);

#pragma unroll
    for (int i = 0; i < ElementsPerWorkItem; ++i) {
      unsigned_keys[i] = detail::traits<T>::twiddle_in(unsigned_keys[i]);
    }

    for (int i = begin_bit; i < end_bit; i += RADIX_BITS) {
      int pass_bits = sycl::min(RADIX_BITS, end_bit - begin_bit);

      int ranks[ElementsPerWorkItem];
      detail::radix_rank<RADIX_BITS, DESCENDING>(_local_memory)
          .template rank_keys<Item, UnsignedT, ElementsPerWorkItem>(
              item, unsigned_keys, ranks, i, pass_bits);

      sycl::group_barrier(item.get_group());

      bool last_iter = i + RADIX_BITS >= end_bit;
      if (last_iter && is_striped) {
        exchange<T, ElementsPerWorkItem>(_local_memory)
            .scatter_to_striped(item, keys, ranks);

      } else {
        exchange<T, ElementsPerWorkItem>(_local_memory)
            .scatter_to_blocked(item, keys, ranks);
      }

      sycl::group_barrier(item.get_group());
    }

#pragma unroll
    for (int i = 0; i < ElementsPerWorkItem; ++i) {
      unsigned_keys[i] = detail::traits<T>::twiddle_out(unsigned_keys[i]);
    }
  }

public:
  template <typename Item>
  __dpct_inline__ void sort(const Item &item, T (&input)[ElementsPerWorkItem],
                            int begin_bit = 0, int end_bit = 8 * sizeof(T)) {
    helper_sort<Item, false>(item, input, begin_bit, end_bit);
  }

  template <typename Item>
  __dpct_inline__ void
  sort_descending(const Item &item, T (&input)[ElementsPerWorkItem],
                  int begin_bit = 0, int end_bit = 8 * sizeof(T)) {
    helper_sort<Item, true>(item, input, begin_bit, end_bit);
  }

  template <typename Item>
  __dpct_inline__ void
  sort_blocked_to_striped(const Item &item, T (&input)[ElementsPerWorkItem],
                          int begin_bit = 0, int end_bit = 8 * sizeof(T)) {
    helper_sort<Item, false>(item, input, begin_bit, end_bit,
                                            true);
  }

  template <typename Item>
  __dpct_inline__ void sort_descending_blocked_to_striped(
      const Item &item, T (&input)[ElementsPerWorkItem], int begin_bit = 0,
      int end_bit = 8 * sizeof(T)) {
    helper_sort<Item, true>(item, input, begin_bit, end_bit,
                                           true);
  }
};

template <typename T, int ElementsPerWorkItem, bool DESCENDING = false>
class [[deprecated("Please use group_radix_sort instead")]] radix_sort {
  using SorterT = group_radix_sort<T, ElementsPerWorkItem>;
  SorterT _sorter;

public:
  static size_t get_local_memory_size(size_t group_threads) {
    return SorterT::get_local_memory_size(group_threads);
  }

  radix_sort(uint8_t * local_memory) : _sorter(local_memory) {}

  template <typename Item>
  __dpct_inline__ void helper_sort(
      const Item &item, T(&keys)[ElementsPerWorkItem], int begin_bit = 0,
      int end_bit = 8 * sizeof(T), bool is_striped = false) {
    if constexpr (DESCENDING) {
      if (is_striped)
        _sorter.sort_descending_blocked_to_striped(item, keys, begin_bit,
                                                   end_bit);
      else
        _sorter.sort_descending(item, keys, begin_bit, end_bit);
    } else {
      if (is_striped)
        _sorter.sort_blocked_to_striped(item, keys, begin_bit, end_bit);
      else
        _sorter.sort(item, keys, begin_bit, end_bit);
    }
  }

  template <typename Item>
  __dpct_inline__ void sort_blocked(
      const Item &item, T(&keys)[ElementsPerWorkItem], int begin_bit = 0,
      int end_bit = 8 * sizeof(T)) {
    helper_sort(item, keys, begin_bit, end_bit, false);
  }

  template <typename Item>
  __dpct_inline__ void sort_blocked_to_striped(
      const Item &item, T(&keys)[ElementsPerWorkItem], int begin_bit = 0,
      int end_bit = 8 * sizeof(T)) {
    helper_sort(item, keys, begin_bit, end_bit, true);
  }
};

enum load_algorithm {
  BLOCK_LOAD_DIRECT,
  BLOCK_LOAD_STRIPED,
};

template <size_t ITEMS_PER_WORK_ITEM, typename InputT, typename InputIteratorT,
          typename Item>
[[deprecated("Please use load_direct_blocked instead")]]
__dpct_inline__ void load_blocked(const Item &item, InputIteratorT block_itr,
                                  InputT (&items)[ITEMS_PER_WORK_ITEM]) {

  size_t linear_tid = item.get_local_linear_id();
  uint32_t workgroup_offset = linear_tid * ITEMS_PER_WORK_ITEM;
#pragma unroll
  for (size_t idx = 0; idx < ITEMS_PER_WORK_ITEM; idx++) {
    items[idx] = block_itr[workgroup_offset + idx];
  }
}

template <size_t ITEMS_PER_WORK_ITEM, typename InputT, typename InputIteratorT,
          typename Item>
[[deprecated("Please use load_direct_striped instead")]]
__dpct_inline__ void load_striped(const Item &item, InputIteratorT block_itr,
                                  InputT (&items)[ITEMS_PER_WORK_ITEM]) {

  size_t linear_tid = item.get_local_linear_id();
  size_t group_work_items = item.get_local_range().size();
#pragma unroll
  for (size_t idx = 0; idx < ITEMS_PER_WORK_ITEM; idx++) {
    items[idx] = block_itr[linear_tid + (idx * group_work_items)];
  }
}

template <typename T, size_t ElementsPerWorkItem, typename InputIteratorT,
          typename ItemT>
__dpct_inline__ void load_direct_blocked(const ItemT &item,
                                         InputIteratorT input_iter,
                                         T (&data)[ElementsPerWorkItem]) {
  size_t work_item_id = item.get_local_linear_id();
#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++)
    data[i] = input_iter[(work_item_id * ElementsPerWorkItem) + i];
}

template <typename T, int ElementsPerWorkItem, typename InputIteratorT,
          typename ItemT>
__dpct_inline__ void load_direct_striped(const ItemT &item,
                                         InputIteratorT input_iter,
                                         T (&data)[ElementsPerWorkItem]) {
  size_t work_group_size = item.get_group().get_local_linear_range();
  size_t work_item_id = item.get_local_linear_id();
#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++)
    data[i] = input_iter[work_item_id + i * work_group_size];
}

template <typename T, int ElementsPerWorkItem, typename InputIteratorT,
          typename ItemT>
__dpct_inline__ void
load_direct_sub_group_striped(const ItemT &item, InputIteratorT input_iter,
                              T (&data)[ElementsPerWorkItem]) {
  auto sg = item.get_sub_group();
  size_t wg_size = item.get_group().get_local_linear_range();
  size_t sub_group_sliced_items =
      std::min<size_t>(sg.get_local_linear_range(), wg_size);

#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++) {
    size_t offset = (sg.get_group_linear_id() * sub_group_sliced_items *
                     ElementsPerWorkItem) +
                    (i * sub_group_sliced_items) + sg.get_local_linear_id();
    data[i] = input_iter[offset];
  }
}

template <typename T, size_t ElementsPerWorkItem, typename InputIteratorT,
          typename ItemT>
__dpct_inline__ void
load_direct_blocked(const ItemT &item, InputIteratorT input_iter,
                    T (&data)[ElementsPerWorkItem], int valid_items) {
  size_t work_item_id = item.get_local_linear_id();
#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++)
    if ((work_item_id * ElementsPerWorkItem) + i < valid_items)
      data[i] = input_iter[(work_item_id * ElementsPerWorkItem) + i];
}

template <typename T, int ElementsPerWorkItem, typename InputIteratorT,
          typename ItemT>
__dpct_inline__ void
load_direct_striped(const ItemT &item, InputIteratorT input_iter,
                    T (&data)[ElementsPerWorkItem], int valid_items) {
  size_t work_group_size = item.get_group().get_local_linear_range();
  size_t work_item_id = item.get_local_linear_id();
#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++)
    if (work_item_id + (i * work_group_size) < valid_items)
      data[i] = input_iter[work_item_id + i * work_group_size];
}

template <typename T, int ElementsPerWorkItem, typename InputIteratorT,
          typename ItemT>
__dpct_inline__ void
load_direct_sub_group_striped(const ItemT &item, InputIteratorT input_iter,
                              T (&data)[ElementsPerWorkItem], int valid_items) {
  auto sg = item.get_sub_group();
  size_t wg_size = item.get_group().get_local_linear_range();
  size_t sub_group_sliced_items =
      std::min<size_t>(sg.get_local_linear_range(), wg_size);

#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++) {
    size_t offset = (sg.get_group_linear_id() * sub_group_sliced_items *
                     ElementsPerWorkItem) +
                    (i * sub_group_sliced_items) + sg.get_local_linear_id();
    if (offset < valid_items) {
      data[i] = input_iter[offset];
    }
  }
}

template <typename T, typename DefaultT, size_t ElementsPerWorkItem,
          typename InputIteratorT, typename ItemT>
__dpct_inline__ void
load_direct_blocked(const ItemT &item, InputIteratorT input_iter,
                    T (&data)[ElementsPerWorkItem], int valid_items,
                    DefaultT default_value) {
#pragma unroll
  for (int i = 0; i < ElementsPerWorkItem; i++) {
    data[i] = default_value;
  }
  load_direct_blocked(item, input_iter, data, valid_items);
}

template <typename T, typename DefaultT, int ElementsPerWorkItem,
          typename InputIteratorT, typename ItemT>
__dpct_inline__ void
load_direct_striped(const ItemT &item, InputIteratorT input_iter,
                    T (&data)[ElementsPerWorkItem], int valid_items,
                    DefaultT default_value) {
#pragma unroll
  for (int i = 0; i < ElementsPerWorkItem; i++) {
    data[i] = default_value;
  }
  load_direct_striped(item, input_iter, data, valid_items);
}

template <typename T, typename DefaultT, int ElementsPerWorkItem,
          typename InputIteratorT, typename ItemT>
__dpct_inline__ void
load_direct_sub_group_striped(const ItemT &item, InputIteratorT input_iter,
                              T (&data)[ElementsPerWorkItem], int valid_items,
                              DefaultT default_value) {
#pragma unroll
  for (int i = 0; i < ElementsPerWorkItem; i++) {
    data[i] = default_value;
  }
  load_direct_sub_group_striped(item, input_iter, data, valid_items);
}

template <typename T, size_t ElementsPerWorkItem, typename OutputIteratorT,
          typename ItemT>
__dpct_inline__ void store_direct_blocked(const ItemT &item,
                                          OutputIteratorT output_iter,
                                          T (&data)[ElementsPerWorkItem]) {
  size_t work_item_id = item.get_local_linear_id();
  OutputIteratorT work_item_iter =
      output_iter + (work_item_id * ElementsPerWorkItem);
#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++)
    work_item_iter[i] = data[i];
}

template <typename T, size_t ElementsPerWorkItem, typename OutputIteratorT,
          typename ItemT>
__dpct_inline__ void store_direct_striped(const ItemT &item,
                                          OutputIteratorT output_iter,
                                          T (&data)[ElementsPerWorkItem]) {
  size_t work_group_size = item.get_group().get_local_linear_range();
  size_t work_item_id = item.get_local_linear_id();
  OutputIteratorT work_item_iter = output_iter + work_item_id;
#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++)
    work_item_iter[i * work_group_size] = data[i];
}

template <typename T, size_t ElementsPerWorkItem, typename OutputIteratorT,
          typename ItemT>
__dpct_inline__ void
store_direct_sub_group_striped(const ItemT &item, OutputIteratorT output_iter,
                               T (&data)[ElementsPerWorkItem]) {
  auto sg = item.get_sub_group();
  size_t wg_size = item.get_group().get_local_linear_range();
  size_t sub_group_sliced_items =
      std::min<size_t>(sg.get_local_linear_range(), wg_size);

  OutputIteratorT work_item_iter =
      output_iter +
      sg.get_group_linear_id() * sub_group_sliced_items * ElementsPerWorkItem +
      sg.get_local_linear_id();

#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++) {
    work_item_iter[i * sub_group_sliced_items] = data[i];
  }
}

template <typename T, size_t ElementsPerWorkItem, typename OutputIteratorT,
          typename ItemT>
__dpct_inline__ void
store_direct_blocked(const ItemT &item, OutputIteratorT output_iter,
                     T (&data)[ElementsPerWorkItem], size_t valid_items) {
  size_t work_item_id = item.get_local_linear_id();
  OutputIteratorT work_item_iter =
      output_iter + (work_item_id * ElementsPerWorkItem);
#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++)
    if (i + (work_item_id * ElementsPerWorkItem) < valid_items)
      work_item_iter[i] = data[i];
}

template <typename T, size_t ElementsPerWorkItem, typename OutputIteratorT,
          typename ItemT>
__dpct_inline__ void
store_direct_striped(const ItemT &item, OutputIteratorT output_iter,
                     T (&data)[ElementsPerWorkItem], size_t valid_items) {
  size_t work_group_size = item.get_group().get_local_linear_range();
  size_t work_item_id = item.get_local_linear_id();
  OutputIteratorT work_item_iter = output_iter + work_item_id;
#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++)
    if ((i * work_group_size) + work_item_id < valid_items)
      work_item_iter[i * work_group_size] = data[i];
}

template <typename T, size_t ElementsPerWorkItem, typename OutputIteratorT,
          typename ItemT>
__dpct_inline__ void
store_direct_sub_group_striped(const ItemT &item, OutputIteratorT output_iter,
                               T (&data)[ElementsPerWorkItem],
                               size_t valid_items) {
  auto sg = item.get_sub_group();
  size_t wg_size = item.get_group().get_local_linear_range();
  size_t sub_group_sliced_items =
      std::min<size_t>(sg.get_local_linear_range(), wg_size);
  size_t sub_group_offset =
      sg.get_group_linear_id() * sub_group_sliced_items * ElementsPerWorkItem;
  OutputIteratorT work_item_iter =
      output_iter + sub_group_offset + sg.get_local_linear_id();

#pragma unroll
  for (size_t i = 0; i < ElementsPerWorkItem; i++) {
    if (sub_group_offset + sg.get_local_linear_id() +
            i * sub_group_sliced_items <
        valid_items) {
      work_item_iter[i * sub_group_sliced_items] = data[i];
    }
  }
}

template <size_t ITEMS_PER_WORK_ITEM, typename InputT, typename InputIteratorT,
          typename Item>
__dpct_inline__ void
uninitialized_load_subgroup_striped(const Item &item, InputIteratorT block_itr,
                                    InputT (&items)[ITEMS_PER_WORK_ITEM]) {

  uint32_t subgroup_offset = item.get_sub_group().get_local_linear_id();
  uint32_t subgroup_size = item.get_sub_group().get_local_linear_range();
  uint32_t subgroup_idx = item.get_sub_group().get_group_linear_id();
  uint32_t initial_offset =
      (subgroup_idx * ITEMS_PER_WORK_ITEM * subgroup_size) + subgroup_offset;
#pragma unroll
  for (size_t idx = 0; idx < ITEMS_PER_WORK_ITEM; idx++) {
    new (&items[idx]) InputT(block_itr[initial_offset + (idx * subgroup_size)]);
  }
}
template <size_t ITEMS_PER_WORK_ITEM, load_algorithm ALGORITHM, typename InputT,
          typename InputIteratorT, typename Item>
class [[deprecated(
    "Please use dpct::group::group_load instead")]] workgroup_load {
public:
  static size_t get_local_memory_size(size_t group_work_items) { return 0; }
  workgroup_load(uint8_t *local_memory) : _local_memory(local_memory) {}

  __dpct_inline__ void load(const Item &item, InputIteratorT block_itr,
                            InputT (&items)[ITEMS_PER_WORK_ITEM]) {

    if constexpr (ALGORITHM == BLOCK_LOAD_DIRECT) {
      load_blocked<ITEMS_PER_WORK_ITEM>(item, block_itr, items);
    } else if constexpr (ALGORITHM == BLOCK_LOAD_STRIPED) {
      load_striped<ITEMS_PER_WORK_ITEM>(item, block_itr, items);
    }
  }

private:
  uint8_t *_local_memory;
};

enum class group_load_algorithm {
  blocked,

  striped,

  transpose,

  sub_group_transpose,
};

template <typename T, size_t ElementsPerWorkItem,
          group_load_algorithm LoadAlgorithm = group_load_algorithm::blocked>
class group_load {
public:
  static size_t get_local_memory_size(size_t work_group_size) {
    if constexpr ((LoadAlgorithm == group_load_algorithm::transpose) ||
                  (LoadAlgorithm ==
                   group_load_algorithm::sub_group_transpose)) {
      return dpct::group::exchange<
          T, ElementsPerWorkItem>::get_local_memory_size(work_group_size);
    }
    return 0;
  }
  group_load(uint8_t *local_memory) : _local_memory(local_memory) {}

  template <typename ItemT, typename InputIteratorT>
  __dpct_inline__ void load(const ItemT &item, InputIteratorT input_iter,
                            T (&data)[ElementsPerWorkItem]) {
    if constexpr (LoadAlgorithm == group_load_algorithm::blocked) {
      load_direct_blocked<T, ElementsPerWorkItem, InputIteratorT, ItemT>(
          item, input_iter, data);
    } else if constexpr (LoadAlgorithm == group_load_algorithm::striped) {
      load_direct_striped<T, ElementsPerWorkItem, InputIteratorT, ItemT>(
          item, input_iter, data);
    } else if constexpr (LoadAlgorithm == group_load_algorithm::transpose) {
      load_direct_striped<T, ElementsPerWorkItem, InputIteratorT, ItemT>(
          item, input_iter, data);
      dpct::group::exchange<T, ElementsPerWorkItem>(_local_memory)
          .striped_to_blocked(item, data, data);
    } else if constexpr (LoadAlgorithm ==
                         group_load_algorithm::sub_group_transpose) {
      load_direct_sub_group_striped<T, ElementsPerWorkItem, InputIteratorT,
                                    ItemT>(item, input_iter, data);
      dpct::group::exchange<T, ElementsPerWorkItem>(_local_memory)
          .sub_group_striped_to_blocked(item, data, data);
    }
  }

  template <typename ItemT, typename InputIteratorT>
  __dpct_inline__ void load(const ItemT &item, InputIteratorT input_iter,
                            T (&data)[ElementsPerWorkItem], int valid_items) {
    if constexpr (LoadAlgorithm == group_load_algorithm::blocked) {
      load_direct_blocked<T, ElementsPerWorkItem, InputIteratorT, ItemT>(
          item, input_iter, data, valid_items);
    } else if constexpr (LoadAlgorithm == group_load_algorithm::striped) {
      load_direct_striped<T, ElementsPerWorkItem, InputIteratorT, ItemT>(
          item, input_iter, data, valid_items);
    } else if constexpr (LoadAlgorithm == group_load_algorithm::transpose) {
      load_direct_striped<T, ElementsPerWorkItem, InputIteratorT, ItemT>(
          item, input_iter, data, valid_items);
      dpct::group::exchange<T, ElementsPerWorkItem>(_local_memory)
          .striped_to_blocked(item, data, data);
    } else if constexpr (LoadAlgorithm ==
                         group_load_algorithm::sub_group_transpose) {
      load_direct_sub_group_striped<T, ElementsPerWorkItem, InputIteratorT,
                                    ItemT>(item, input_iter, data, valid_items);
      dpct::group::exchange<T, ElementsPerWorkItem>(_local_memory)
          .sub_group_striped_to_blocked(item, data, data);
    }
  }

  template <typename ItemT, typename InputIteratorT, typename DefaultT>
  __dpct_inline__ void load(const ItemT &item, InputIteratorT input_iter,
                            T (&data)[ElementsPerWorkItem], int valid_items,
                            DefaultT default_value) {
    if constexpr (LoadAlgorithm == group_load_algorithm::blocked) {
      load_direct_blocked<T, DefaultT, ElementsPerWorkItem, InputIteratorT,
                          ItemT>(item, input_iter, data, valid_items,
                                 default_value);
    } else if constexpr (LoadAlgorithm == group_load_algorithm::striped) {
      load_direct_striped<T, DefaultT, ElementsPerWorkItem, InputIteratorT,
                          ItemT>(item, input_iter, data, valid_items,
                                 default_value);
    } else if constexpr (LoadAlgorithm == group_load_algorithm::transpose) {
      load_direct_striped<T, DefaultT, ElementsPerWorkItem, InputIteratorT,
                          ItemT>(item, input_iter, data, valid_items,
                                 default_value);
      dpct::group::exchange<T, ElementsPerWorkItem>(_local_memory)
          .striped_to_blocked(item, data, data);
    } else if constexpr (LoadAlgorithm ==
                         group_load_algorithm::sub_group_transpose) {
      load_direct_sub_group_striped<T, DefaultT, ElementsPerWorkItem,
                                    InputIteratorT, ItemT>(
          item, input_iter, data, valid_items, default_value);
      dpct::group::exchange<T, ElementsPerWorkItem>(_local_memory)
          .sub_group_striped_to_blocked(item, data, data);
    }
  }

private:
  uint8_t *_local_memory;
};

enum class group_store_algorithm {
  blocked,

  striped,

  transpose,

  sub_group_transpose,
};

template <typename T, size_t ElementsPerWorkItem,
          group_store_algorithm StoreAlgorithm = group_store_algorithm::blocked>
class group_store {
public:
  static size_t get_local_memory_size(size_t work_group_size) {
    if constexpr ((StoreAlgorithm == group_store_algorithm::transpose) ||
                  (StoreAlgorithm ==
                   group_store_algorithm::sub_group_transpose)) {
      return dpct::group::exchange<
          T, ElementsPerWorkItem>::get_local_memory_size(work_group_size);
    }
    return 0;
  }
  group_store(uint8_t *local_memory) : _local_memory(local_memory) {}

  template <typename ItemT, typename OutputIteratorT>
  __dpct_inline__ void store(const ItemT &item, OutputIteratorT output_iter,
                             T (&data)[ElementsPerWorkItem]) {
    if constexpr (StoreAlgorithm == group_store_algorithm::blocked) {
      store_direct_blocked<T, ElementsPerWorkItem, OutputIteratorT, ItemT>(
          item, output_iter, data);
    } else if constexpr (StoreAlgorithm == group_store_algorithm::striped) {
      store_direct_striped<T, ElementsPerWorkItem, OutputIteratorT, ItemT>(
          item, output_iter, data);
    } else if constexpr (StoreAlgorithm == group_store_algorithm::transpose) {
      dpct::group::exchange<T, ElementsPerWorkItem>(_local_memory)
          .blocked_to_striped(item, data, data);
      store_direct_striped<T, ElementsPerWorkItem, OutputIteratorT, ItemT>(
          item, output_iter, data);
    } else if constexpr (StoreAlgorithm ==
                         group_store_algorithm::sub_group_transpose) {
      dpct::group::exchange<T, ElementsPerWorkItem>(_local_memory)
          .blocked_to_sub_group_striped(item, data, data);
      store_direct_sub_group_striped<T, ElementsPerWorkItem, OutputIteratorT,
                                     ItemT>(item, output_iter, data);
    }
  }

  template <typename ItemT, typename OutputIteratorT>
  __dpct_inline__ void store(const ItemT &item, OutputIteratorT output_iter,
                             T (&data)[ElementsPerWorkItem],
                             size_t valid_items) {
    if constexpr (StoreAlgorithm == group_store_algorithm::blocked) {
      store_direct_blocked<T, ElementsPerWorkItem, OutputIteratorT, ItemT>(
          item, output_iter, data, valid_items);
    } else if constexpr (StoreAlgorithm == group_store_algorithm::striped) {
      store_direct_striped<T, ElementsPerWorkItem, OutputIteratorT, ItemT>(
          item, output_iter, data, valid_items);
    } else if constexpr (StoreAlgorithm == group_store_algorithm::transpose) {
      dpct::group::exchange<T, ElementsPerWorkItem>(_local_memory)
          .blocked_to_striped(item, data, data);
      store_direct_striped<T, ElementsPerWorkItem, OutputIteratorT, ItemT>(
          item, output_iter, data, valid_items);
    } else if constexpr (StoreAlgorithm ==
                         group_store_algorithm::sub_group_transpose) {
      dpct::group::exchange<T, ElementsPerWorkItem>(_local_memory)
          .blocked_to_sub_group_striped(item, data, data);
      store_direct_sub_group_striped<T, ElementsPerWorkItem, OutputIteratorT,
                                     ItemT>(item, output_iter, data,
                                            valid_items);
    }
  }

private:
  uint8_t *_local_memory;
};

template <typename T, int group_dim_0, int group_dim_1 = 1, int group_dim_2 = 1>
class group_shuffle {
  T *_local_memory = nullptr;
  static constexpr size_t group_work_items =
      group_dim_0 * group_dim_1 * group_dim_2;

public:
  static constexpr size_t get_local_memory_size(size_t work_group_size) {
    return sizeof(T) * work_group_size;
  }
  group_shuffle(uint8_t *local_memory) : _local_memory((T *)local_memory) {}

  template <typename ItemT>
  __dpct_inline__ void select(const ItemT &item, T input, T &output,
                              int distance = 1) {
    auto g = item.get_group();
    size_t id = g.get_local_linear_id();
    _local_memory[id] = input;

    sycl::group_barrier(g, sycl::memory_scope::work_group);

    const int target_id = static_cast<int>(id) + distance;
    if ((target_id >= 0) && (target_id < group_work_items)) {
      output = _local_memory[static_cast<size_t>(target_id)];
    }
  }
  template <typename ItemT>
  __dpct_inline__ void select2(const ItemT &item, T input, T &output,
                               unsigned int distance = 1) {
    auto g = item.get_group();
    size_t id = g.get_local_linear_id();
    _local_memory[id] = input;

    sycl::group_barrier(g, sycl::memory_scope::work_group);

    unsigned int offset = id + distance;
    if (offset >= group_work_items)
      offset -= group_work_items;

    output = _local_memory[offset];
  }
  template <int ElementsPerWorkItem, typename ItemT>
  __dpct_inline__ void shuffle_right(const ItemT &item,
                                     T (&input)[ElementsPerWorkItem],
                                     T (&output)[ElementsPerWorkItem]) {
    auto g = item.get_group();
    size_t id = g.get_local_linear_id();
    _local_memory[id] = input[ElementsPerWorkItem - 1];

    sycl::group_barrier(g, sycl::memory_scope::work_group);

#pragma unroll
    for (int index = ElementsPerWorkItem - 1; index > 0; --index)
      output[index] = input[index - 1];

    if (id > 0)
      output[0] = _local_memory[id - 1];
  }
  template <int ElementsPerWorkItem, typename ItemT>
  __dpct_inline__ void
  shuffle_right(const ItemT &item, T (&input)[ElementsPerWorkItem],
                T (&output)[ElementsPerWorkItem], T &group_suffix) {
    shuffle_right(item, input, output);
    group_suffix = _local_memory[group_work_items - 1];
  }
  template <int ElementsPerWorkItem, typename ItemT>
  __dpct_inline__ void shuffle_left(const ItemT &item,
                                    T (&input)[ElementsPerWorkItem],
                                    T (&output)[ElementsPerWorkItem]) {
    auto g = item.get_group();
    size_t id = g.get_local_linear_id();
    _local_memory[id] = input[0];

    sycl::group_barrier(g, sycl::memory_scope::work_group);

#pragma unroll
    for (int index = 0; index < ElementsPerWorkItem - 1; index++)
      output[index] = input[index + 1];

    if (id < group_work_items - 1)
      output[ElementsPerWorkItem - 1] = _local_memory[id + 1];
  }
  template <int ElementsPerWorkItem, typename ItemT>
  __dpct_inline__ void
  shuffle_left(const ItemT &item, T (&input)[ElementsPerWorkItem],
               T (&output)[ElementsPerWorkItem], T &group_prefix) {
    shuffle_left(item, input, output);
    group_prefix = _local_memory[0];
  }
};
}
}

#endif
