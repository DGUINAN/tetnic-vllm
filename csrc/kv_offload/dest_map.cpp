// CPU→GPU dest placement for SimpleCPUOffload loads.
// From: vllm/v1/simple_kv_offload/dest_map.py  map_external_hits_to_dest
//
// Intent: first-fresh per group is computed // group_page.
// Prefix dest[0:first_fresh) is local GPU — never DMA into it.
// Null (mamba / SWA pad) is skipped. Dest past the GPU table is a bug,
// not a wrap.
//
// Host-only. Gift to vLLM: belongs next to swap_blocks in _C_cache_ops
// once the 2.10 stable library can be rebuilt. Sidecar namespace is
// vllm_kv_offload so we do not collide with the Sep 6 _C_stable_libtorch
// TORCH_LIBRARY(_C_cache_ops).

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

namespace {

void check_cpu_i64(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.defined(), name, " must be defined");
  TORCH_CHECK(t.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(t.scalar_type() == at::kLong, name, " must be int64");
  TORCH_CHECK(t.dim() == 1, name, " must be 1D");
}

void check_offsets(const at::Tensor& off, int64_t n_flat, const char* name) {
  const int64_t* p = off.const_data_ptr<int64_t>();
  const int64_t m = off.size(0);
  TORCH_CHECK(m >= 1, name, " must have at least one entry");
  TORCH_CHECK(p[0] == 0, name, "[0] must be 0");
  TORCH_CHECK(p[m - 1] == n_flat, name, " last offset must equal flat length");
  for (int64_t i = 1; i < m; ++i) {
    TORCH_CHECK(p[i] >= p[i - 1], name, " must be non-decreasing");
  }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> map_external_hits_to_dest(
    int64_t num_computed_tokens, const at::Tensor& group_pages,
    const at::Tensor& gpu_offsets, const at::Tensor& gpu_table,
    const at::Tensor& cpu_offsets, const at::Tensor& cpu_ids,
    const at::Tensor& cpu_null) {
  TORCH_CHECK(num_computed_tokens >= 0, "computed_tokens must be >= 0");
  check_cpu_i64(group_pages, "group_pages");
  check_cpu_i64(gpu_offsets, "gpu_offsets");
  check_cpu_i64(gpu_table, "gpu_table");
  check_cpu_i64(cpu_offsets, "cpu_offsets");
  check_cpu_i64(cpu_ids, "cpu_ids");
  TORCH_CHECK(cpu_null.defined(), "cpu_null must be defined");
  TORCH_CHECK(cpu_null.device().is_cpu(), "cpu_null must be on CPU");
  TORCH_CHECK(cpu_null.dim() == 1, "cpu_null must be 1D");
  TORCH_CHECK(cpu_null.scalar_type() == at::kByte,
              "cpu_null must be uint8 (1=null)");
  TORCH_CHECK(cpu_null.size(0) == cpu_ids.size(0),
              "cpu_null length must match cpu_ids");

  const auto pages = group_pages.contiguous();
  const auto gpu_off = gpu_offsets.contiguous();
  const auto gpu = gpu_table.contiguous();
  const auto cpu_off = cpu_offsets.contiguous();
  const auto cpu = cpu_ids.contiguous();
  const auto nulls = cpu_null.contiguous();

  const int64_t n_groups = pages.size(0);
  TORCH_CHECK(gpu_off.size(0) == n_groups + 1,
              "gpu_offsets length must be n_groups+1");
  TORCH_CHECK(cpu_off.size(0) == n_groups + 1,
              "cpu_offsets length must be n_groups+1");
  check_offsets(gpu_off, gpu.size(0), "gpu_offsets");
  check_offsets(cpu_off, cpu.size(0), "cpu_offsets");

  const int64_t* page_p = pages.const_data_ptr<int64_t>();
  const int64_t* gpu_off_p = gpu_off.const_data_ptr<int64_t>();
  const int64_t* gpu_p = gpu.const_data_ptr<int64_t>();
  const int64_t* cpu_off_p = cpu_off.const_data_ptr<int64_t>();
  const int64_t* cpu_p = cpu.const_data_ptr<int64_t>();
  const uint8_t* null_p = nulls.const_data_ptr<uint8_t>();

  std::vector<int64_t> out_gpu;
  std::vector<int64_t> out_cpu;
  out_gpu.reserve(static_cast<size_t>(cpu.size(0)));
  out_cpu.reserve(static_cast<size_t>(cpu.size(0)));

  for (int64_t g = 0; g < n_groups; ++g) {
    const int64_t page = page_p[g];
    TORCH_CHECK(page > 0, "group ", g, " page length must be > 0, got ", page);
    const int64_t cpu_lo = cpu_off_p[g];
    const int64_t cpu_hi = cpu_off_p[g + 1];
    if (cpu_lo == cpu_hi) {
      continue;
    }
    const int64_t gpu_lo = gpu_off_p[g];
    const int64_t gpu_hi = gpu_off_p[g + 1];
    const int64_t n_gpu = gpu_hi - gpu_lo;
    const int64_t first_fresh = num_computed_tokens / page;
    for (int64_t i = 0; i < cpu_hi - cpu_lo; ++i) {
      const int64_t cpu_idx = cpu_lo + i;
      if (null_p[cpu_idx] != 0) {
        continue;
      }
      TORCH_CHECK(i <= std::numeric_limits<int64_t>::max() - first_fresh,
                  "dest index overflow");
      const int64_t dest = first_fresh + i;
      if (dest >= n_gpu) {
        TORCH_CHECK(false,
                    "CPU load dest past GPU table: group=", g, " dest=", dest,
                    " table_len=", n_gpu, " first_fresh=", first_fresh,
                    " page=", page, " computed=", num_computed_tokens);
      }
      out_gpu.push_back(gpu_p[gpu_lo + dest]);
      out_cpu.push_back(cpu_p[cpu_idx]);
    }
  }

  auto opts = at::TensorOptions().dtype(at::kLong).device(at::kCPU);
  at::Tensor gpu_out =
      at::empty({static_cast<int64_t>(out_gpu.size())}, opts);
  at::Tensor cpu_out =
      at::empty({static_cast<int64_t>(out_cpu.size())}, opts);
  if (!out_gpu.empty()) {
    std::memcpy(gpu_out.data_ptr<int64_t>(), out_gpu.data(),
                out_gpu.size() * sizeof(int64_t));
    std::memcpy(cpu_out.data_ptr<int64_t>(), out_cpu.data(),
                out_cpu.size() * sizeof(int64_t));
  }
  return {gpu_out, cpu_out};
}

TORCH_LIBRARY(vllm_kv_offload, m) {
  m.def(
      "map_external_hits_to_dest(int computed, Tensor group_pages, "
      "Tensor gpu_offsets, Tensor gpu_table, Tensor cpu_offsets, "
      "Tensor cpu_ids, Tensor cpu_null) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(vllm_kv_offload, CPU, m) {
  m.impl("map_external_hits_to_dest",
         TORCH_FN(map_external_hits_to_dest));
}

// CppExtension requires PyInit_*; TORCH_LIBRARY registers on load.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
