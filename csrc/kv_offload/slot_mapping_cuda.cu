// CUDA walk of slot_mapping. Same integer intent as slot_mapping.cpp.
// Graph-safe: no host sync after launch. OOB columns write -1 on device
// (do not EngineDead mid-capture). Pad from query_start_loc[-1], not
// positions.numel(), so CUDA-graph leftover positions cannot keep stale
// slots. idx_mapping selects table rows (identity if null).

#include "slot_mapping_math.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <c10/util/Optional.h>
#include <torch/library.h>

#include <cstdint>

namespace {

__global__ void compute_slot_mapping_kernel(
    const int32_t* __restrict__ qsl, const int64_t* __restrict__ pos,
    const int32_t* __restrict__ bt, int64_t* __restrict__ slots,
    const int32_t* __restrict__ idx32, const int64_t* __restrict__ idx64,
    int64_t num_reqs, int64_t num_tokens, int64_t max_tokens, int64_t cols,
    int64_t stride, int64_t table_rows, int64_t kernel_page, int64_t kv_page,
    int64_t bpk, int64_t cp_world, int64_t cp_rank, int64_t cp_interleave) {
  const int64_t req = static_cast<int64_t>(blockIdx.x);
  if (req == num_reqs) {
    const int64_t actual =
        num_reqs > 0 ? static_cast<int64_t>(qsl[num_reqs]) : 0;
    const int64_t pad_from = actual < 0 ? 0 : actual;
    for (int64_t t = pad_from + static_cast<int64_t>(threadIdx.x);
         t < max_tokens; t += static_cast<int64_t>(blockDim.x)) {
      slots[t] = slotmap::kPadSlotId;
    }
    return;
  }
  const int32_t start = qsl[req];
  const int32_t end = qsl[req + 1];
  const int64_t row_i =
      slotmap::table_row_index(req, idx32, idx64, table_rows);
  if (row_i == slotmap::kPadSlotId) {
    for (int64_t t = static_cast<int64_t>(start) + threadIdx.x;
         t < static_cast<int64_t>(end);
         t += static_cast<int64_t>(blockDim.x)) {
      if (t >= 0 && t < max_tokens) {
        slots[t] = slotmap::kPadSlotId;
      }
    }
    return;
  }
  const int32_t* row = bt + row_i * stride;
  for (int64_t t = static_cast<int64_t>(start) + threadIdx.x;
       t < static_cast<int64_t>(end);
       t += static_cast<int64_t>(blockDim.x)) {
    if (t < 0 || t >= max_tokens) {
      continue;
    }
    if (t >= num_tokens) {
      slots[t] = slotmap::kPadSlotId;
      continue;
    }
    slots[t] = slotmap::slot_for_position(
        pos[t], row, cols, kernel_page, kv_page, bpk, cp_world, cp_rank,
        cp_interleave);
  }
}

bool idx_present(const c10::optional<at::Tensor>& idx) {
  return idx.has_value() && idx->defined() && idx->numel() > 0;
}

void check_cuda(const at::Tensor& qsl, const at::Tensor& pos,
                const at::Tensor& bt, const at::Tensor& slots,
                int64_t kernel_page, int64_t kv_page, int64_t bpk,
                int64_t cp_world, int64_t cp_rank, int64_t cp_interleave,
                const c10::optional<at::Tensor>& idx) {
  TORCH_CHECK(qsl.is_cuda() && pos.is_cuda() && bt.is_cuda() && slots.is_cuda(),
              "CUDA impl requires CUDA tensors");
  TORCH_CHECK(qsl.scalar_type() == at::kInt, "query_start_loc must be int32");
  TORCH_CHECK(pos.scalar_type() == at::kLong, "positions must be int64");
  TORCH_CHECK(bt.scalar_type() == at::kInt, "block_table must be int32");
  TORCH_CHECK(slots.scalar_type() == at::kLong, "slot_mapping must be int64");
  TORCH_CHECK(qsl.dim() == 1 && pos.dim() == 1 && slots.dim() == 1);
  TORCH_CHECK(bt.dim() == 2, "block_table must be 2D");
  TORCH_CHECK(kernel_page > 0 && kv_page > 0 && bpk > 0);
  TORCH_CHECK(kv_page == kernel_page * bpk,
              "kv_cache_block_size must equal block_size * blocks_per_kv_block");
  TORCH_CHECK(cp_world >= 1 && cp_rank >= 0 && cp_rank < cp_world &&
              cp_interleave > 0);
  TORCH_CHECK(qsl.is_contiguous() && pos.is_contiguous() &&
                  bt.is_contiguous() && slots.is_contiguous(),
              "slot_mapping tensors must be contiguous");
  const auto dev = slots.get_device();
  TORCH_CHECK(qsl.get_device() == dev && pos.get_device() == dev &&
                  bt.get_device() == dev,
              "slot_mapping tensors must share a device");
  const int64_t num_reqs = qsl.size(0) - 1;
  TORCH_CHECK(num_reqs >= 0);
  if (!idx_present(idx)) {
    TORCH_CHECK(bt.size(0) >= num_reqs);
  }
  TORCH_CHECK(slots.size(0) >= pos.size(0));
  if (idx_present(idx)) {
    const at::Tensor& t = *idx;
    TORCH_CHECK(t.is_cuda() && t.get_device() == dev);
    TORCH_CHECK(t.dim() == 1);
    TORCH_CHECK(t.numel() == num_reqs);
    TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong);
    TORCH_CHECK(t.is_contiguous(), "idx_mapping must be contiguous");
  }
}

}  // namespace

at::Tensor compute_slot_mapping_cuda(
    const at::Tensor& query_start_loc, const at::Tensor& positions,
    const at::Tensor& block_table, at::Tensor slot_mapping, int64_t block_size,
    int64_t kv_cache_block_size, int64_t blocks_per_kv_block,
    int64_t cp_world_size, int64_t cp_rank, int64_t cp_interleave,
    const c10::optional<at::Tensor>& idx_mapping) {
  check_cuda(query_start_loc, positions, block_table, slot_mapping, block_size,
             kv_cache_block_size, blocks_per_kv_block, cp_world_size, cp_rank,
             cp_interleave, idx_mapping);

  const c10::cuda::CUDAGuard guard(slot_mapping.device());
  const int64_t num_reqs = query_start_loc.size(0) - 1;
  const int64_t num_tokens = positions.size(0);
  const int64_t max_tokens = slot_mapping.size(0);
  const int64_t cols = block_table.size(1);
  const int64_t stride = block_table.stride(0);
  const int64_t table_rows = block_table.size(0);

  const int32_t* idx32 = nullptr;
  const int64_t* idx64 = nullptr;
  if (idx_present(idx_mapping)) {
    const at::Tensor& t = *idx_mapping;
    if (t.scalar_type() == at::kInt) {
      idx32 = t.const_data_ptr<int32_t>();
    } else {
      idx64 = t.const_data_ptr<int64_t>();
    }
  }

  const dim3 grid(static_cast<unsigned int>(num_reqs + 1));
  const dim3 block(128);
  auto stream = at::cuda::getCurrentCUDAStream();
  compute_slot_mapping_kernel<<<grid, block, 0, stream>>>(
      query_start_loc.const_data_ptr<int32_t>(),
      positions.const_data_ptr<int64_t>(), block_table.const_data_ptr<int32_t>(),
      slot_mapping.data_ptr<int64_t>(), idx32, idx64, num_reqs, num_tokens,
      max_tokens, cols, stride, table_rows, block_size, kv_cache_block_size,
      blocks_per_kv_block, cp_world_size, cp_rank, cp_interleave);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return slot_mapping;
}

TORCH_LIBRARY_IMPL(vllm_slot_mapping, CUDA, m) {
  m.impl("compute_slot_mapping", TORCH_FN(compute_slot_mapping_cuda));
}
