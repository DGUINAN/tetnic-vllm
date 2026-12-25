// slot_mapping from block_table + positions.
//
// Intent: slot = physical_block * kernel_page + offset.
// Graph pad, non-local DCP tokens, and OOB columns are -1.
// Never index past the table and silently write physical 0 (Triton
// `other=0` / in-tree CPU kernel do that).
//
// idx_mapping (optional): batch row → table row. Identity if omitted.
// Graph pad starts at query_start_loc[-1] (actual tokens), not
// positions.numel() — CUDA-graph leftover positions must not keep
// stale slots.
//
// Gift to vLLM. Sidecar namespace vllm_slot_mapping so we do not
// collide with Sep 6 TORCH_LIBRARY(_C_cache_ops) or the incomplete
// torch.ops._C.compute_slot_mapping_kernel_impl (no pad, no DCP,
// no hybrid, no OOB).

#include "slot_mapping_math.h"

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <c10/util/Optional.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cstdint>

namespace {

bool idx_present(const c10::optional<at::Tensor>& idx) {
  return idx.has_value() && idx->defined() && idx->numel() > 0;
}

void check_idx(const c10::optional<at::Tensor>& idx, int64_t num_reqs,
               const at::Tensor& slots) {
  if (!idx_present(idx)) {
    return;
  }
  const at::Tensor& t = *idx;
  TORCH_CHECK(t.dim() == 1, "idx_mapping must be 1D");
  TORCH_CHECK(t.numel() == num_reqs,
              "idx_mapping length ", t.numel(), " != num_reqs ", num_reqs);
  TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kLong,
              "idx_mapping must be int32 or int64");
  TORCH_CHECK(t.device() == slots.device(),
              "idx_mapping must share slot_mapping's device");
  TORCH_CHECK(t.is_contiguous(), "idx_mapping must be contiguous");
}

void check_common(const at::Tensor& qsl, const at::Tensor& pos,
                  const at::Tensor& bt, const at::Tensor& slots,
                  int64_t kernel_page, int64_t kv_page, int64_t bpk,
                  int64_t cp_world, int64_t cp_rank, int64_t cp_interleave,
                  const c10::optional<at::Tensor>& idx) {
  TORCH_CHECK(qsl.defined() && pos.defined() && bt.defined() && slots.defined(),
              "slot_mapping tensors must be defined");
  TORCH_CHECK(qsl.scalar_type() == at::kInt, "query_start_loc must be int32");
  TORCH_CHECK(pos.scalar_type() == at::kLong, "positions must be int64");
  TORCH_CHECK(bt.scalar_type() == at::kInt, "block_table must be int32");
  TORCH_CHECK(slots.scalar_type() == at::kLong, "slot_mapping must be int64");
  TORCH_CHECK(qsl.dim() == 1, "query_start_loc must be 1D");
  TORCH_CHECK(pos.dim() == 1, "positions must be 1D");
  TORCH_CHECK(slots.dim() == 1, "slot_mapping must be 1D");
  TORCH_CHECK(bt.dim() == 2, "block_table must be 2D [reqs, cols]");
  TORCH_CHECK(qsl.numel() >= 1, "query_start_loc must be non-empty");
  TORCH_CHECK(kernel_page > 0, "kernel page (block_size) must be > 0");
  TORCH_CHECK(kv_page > 0, "kv_cache_block_size must be > 0");
  TORCH_CHECK(bpk > 0, "blocks_per_kv_block must be > 0");
  TORCH_CHECK(kv_page == kernel_page * bpk,
              "kv_cache_block_size must equal block_size * blocks_per_kv_block, "
              "got kv=",
              kv_page, " kernel=", kernel_page, " bpk=", bpk);
  TORCH_CHECK(cp_world >= 1, "cp_world_size must be >= 1");
  TORCH_CHECK(cp_rank >= 0 && cp_rank < cp_world, "cp_rank out of range");
  TORCH_CHECK(cp_interleave > 0, "cp_interleave must be > 0");
  TORCH_CHECK(qsl.is_contiguous() && pos.is_contiguous() &&
                  bt.is_contiguous() && slots.is_contiguous(),
              "slot_mapping tensors must be contiguous");
  const int64_t num_reqs = qsl.size(0) - 1;
  TORCH_CHECK(num_reqs >= 0, "query_start_loc length must be num_reqs+1");
  if (!idx_present(idx)) {
    TORCH_CHECK(bt.size(0) >= num_reqs,
                "block_table rows (", bt.size(0), ") < num_reqs (", num_reqs,
                ")");
  }
  check_idx(idx, num_reqs, slots);
  const int64_t num_tokens = pos.size(0);
  TORCH_CHECK(slots.size(0) >= num_tokens,
              "slot_mapping length ", slots.size(0), " < num_tokens ",
              num_tokens);
}

}  // namespace

at::Tensor compute_slot_mapping_cpu(
    const at::Tensor& query_start_loc, const at::Tensor& positions,
    const at::Tensor& block_table, at::Tensor slot_mapping, int64_t block_size,
    int64_t kv_cache_block_size, int64_t blocks_per_kv_block,
    int64_t cp_world_size, int64_t cp_rank, int64_t cp_interleave,
    const c10::optional<at::Tensor>& idx_mapping) {
  TORCH_CHECK(query_start_loc.device().is_cpu() && positions.device().is_cpu() &&
                  block_table.device().is_cpu() && slot_mapping.device().is_cpu(),
              "CPU impl requires CPU tensors");
  check_common(query_start_loc, positions, block_table, slot_mapping, block_size,
               kv_cache_block_size, blocks_per_kv_block, cp_world_size, cp_rank,
               cp_interleave, idx_mapping);

  const auto qsl = query_start_loc.contiguous();
  const auto pos = positions.contiguous();
  const auto bt = block_table.contiguous();
  auto slots = slot_mapping.contiguous();

  const int32_t* qsl_p = qsl.const_data_ptr<int32_t>();
  const int64_t* pos_p = pos.const_data_ptr<int64_t>();
  const int32_t* bt_p = bt.const_data_ptr<int32_t>();
  int64_t* slot_p = slots.data_ptr<int64_t>();

  at::Tensor idx_keep;
  const int32_t* idx32 = nullptr;
  const int64_t* idx64 = nullptr;
  if (idx_present(idx_mapping)) {
    idx_keep = idx_mapping->contiguous();
    if (idx_keep.scalar_type() == at::kInt) {
      idx32 = idx_keep.const_data_ptr<int32_t>();
    } else {
      idx64 = idx_keep.const_data_ptr<int64_t>();
    }
  }

  const int64_t num_reqs = qsl.size(0) - 1;
  const int64_t num_tokens = pos.size(0);
  const int64_t max_tokens = slots.size(0);
  const int64_t cols = bt.size(1);
  const int64_t stride = bt.stride(0);
  const int64_t table_rows = bt.size(0);

  TORCH_CHECK(qsl_p[0] == 0, "query_start_loc[0] must be 0");
  for (int64_t r = 0; r < num_reqs; ++r) {
    TORCH_CHECK(qsl_p[r + 1] >= qsl_p[r], "query_start_loc must be non-decreasing");
    TORCH_CHECK(qsl_p[r] >= 0 && qsl_p[r + 1] <= num_tokens,
                "query_start_loc out of positions range");
  }
  const int64_t actual =
      num_reqs > 0 ? static_cast<int64_t>(qsl_p[num_reqs]) : 0;
  TORCH_CHECK(actual >= 0 && actual <= num_tokens,
              "query_start_loc[-1] must be in [0, num_tokens]");
  TORCH_CHECK(actual <= max_tokens,
              "query_start_loc[-1] exceeds slot_mapping length");

  for (int64_t r = 0; r < num_reqs; ++r) {
    const int32_t start = qsl_p[r];
    const int32_t end = qsl_p[r + 1];
    const int64_t row_i =
        slotmap::table_row_index(r, idx32, idx64, table_rows);
    if (row_i == slotmap::kPadSlotId) {
      for (int32_t t = start; t < end; ++t) {
        slot_p[t] = slotmap::kPadSlotId;
      }
      continue;
    }
    const int32_t* row = bt_p + row_i * stride;
    for (int32_t t = start; t < end; ++t) {
      const int64_t p = pos_p[t];
      TORCH_CHECK(p >= 0, "position[", t, "] is negative: ", p);
      slot_p[t] = slotmap::slot_for_position(
          p, row, cols, block_size, kv_cache_block_size, blocks_per_kv_block,
          cp_world_size, cp_rank, cp_interleave);
    }
  }
  // Pad from actual tokens (qsl[-1]), not positions.numel(): graph leftover
  // positions between actual and pos.size() must not keep stale slots.
  for (int64_t t = actual; t < max_tokens; ++t) {
    slot_p[t] = slotmap::kPadSlotId;
  }
  return slot_mapping;
}

TORCH_LIBRARY(vllm_slot_mapping, m) {
  m.def(
      "compute_slot_mapping(Tensor query_start_loc, Tensor positions, "
      "Tensor block_table, Tensor(a!) slot_mapping, int block_size, "
      "int kv_cache_block_size, int blocks_per_kv_block, int cp_world_size, "
      "int cp_rank, int cp_interleave, Tensor? idx_mapping=None) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(vllm_slot_mapping, CPU, m) {
  m.impl("compute_slot_mapping", TORCH_FN(compute_slot_mapping_cpu));
}

// CppExtension / CUDAExtension needs PyInit_* even for TORCH_LIBRARY.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
