// SPDX-License-Identifier: BSD-3-Clause
// tetnic-owned registration fragment for the vendored FA sm_70 Split-D dense
// prefill kernel (csrc/sm70_prod/fa2_splitd/, origin zhinianqin/
// flash-attention-v100 c2eda5e6115b98c3ba4bfd181570668742eece22 + 1Cat
// patches; see TETNIC.md).
//
// Registers into torch.ops._vllm_fa2_C — the namespace the tree's
// vllm/v1/attention/backends/flash_attn_v100.py:1773-1786 already reads
// (dense + paged hard-required, splitkv3 optional via getattr). This tree
// does not otherwise build a _vllm_fa2_C for the V100 configuration (the
// FA2 CMake path in setup.py is off), so the namespace is free; if that
// ever changes, this fragment must NOT be loaded alongside another
// _vllm_fa2_C definer — duplicate op-name registration aborts worker
// startup (the sm70_grouped_long double-registration precedent,
// progress-reports/BUILD-C.md:75-80).
//
// Schemas are copied VERBATIM from the fork's patched
// csrc/flash_attn/flash_api_torch_lib.cpp (1Cat patch set), minus the
// sm70_d256_gqa_architecture_* ops: the gqa_arch patch is deliberately NOT
// vendored (decision 5, Claude 2026-12-14; the tree routes long prefill
// through csrc/sm70_79t/ instead). dense_state_fwd IS kept: it is produced
// by the k_pingpong-era splitd TU anyway (StoreState path) and the tree's
// legacy_tail_adapter.cu consumes the dense-state route.
//
// The impl functions live in src/flash_fwd_d256_splitd_sm70.cu (patched
// source, verbatim). They are declared in FLASH_NAMESPACE (default `flash`,
// via src/namespace_config.h).

#include "common/registration.h"
#include "common/pytorch_shim.h"
#include "src/namespace_config.h"

#include <torch/nn/functional.h>

namespace FLASH_NAMESPACE {

// From src/flash_fwd_d256_splitd_sm70.cu (patched fork, verbatim):
at::Tensor sm70_d256_splitd_dense_fwd(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    at::Tensor &out, double softmax_scale, bool causal);

at::Tensor sm70_d256_splitd_dense_state_fwd(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    at::Tensor &state_max, at::Tensor &state_sum, at::Tensor &out,
    double softmax_scale, bool causal);

at::Tensor sm70_d256_splitd_dense_splitkv3_fwd(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    at::Tensor &partial_out, at::Tensor &partial_max, at::Tensor &partial_sum,
    at::Tensor &out, double softmax_scale, bool causal);

at::Tensor sm70_d256_splitd_paged_fwd(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &block_table, at::Tensor &out, int64_t kv_len,
    double softmax_scale, bool causal);

}  // namespace FLASH_NAMESPACE

TORCH_LIBRARY_FRAGMENT(_vllm_fa2_C, ops) {
  // Verbatim from the fork's patched flash_api_torch_lib.cpp:
  ops.def("sm70_d256_splitd_n32_dense_fwd(Tensor q, Tensor k, Tensor v, "
          "Tensor(a!) out, float softmax_scale, bool causal) -> Tensor(a!)");
  ops.impl("sm70_d256_splitd_n32_dense_fwd", torch::kCUDA,
           make_pytorch_shim(&FLASH_NAMESPACE::sm70_d256_splitd_dense_fwd));

  ops.def("sm70_d256_splitd_n32_dense_state_fwd(Tensor q, Tensor k, Tensor v, "
          "Tensor(a!) state_max, Tensor(b!) state_sum, Tensor(a!) out, "
          "float softmax_scale, bool causal) -> Tensor(a!)");
  ops.impl("sm70_d256_splitd_n32_dense_state_fwd", torch::kCUDA,
           make_pytorch_shim(&FLASH_NAMESPACE::sm70_d256_splitd_dense_state_fwd));

  ops.def("sm70_d256_splitd_n32_dense_splitkv3_fwd(Tensor q, Tensor k, "
          "Tensor v, Tensor(a!) partial_out, Tensor(b!) partial_max, "
          "Tensor(c!) partial_sum, Tensor(d!) out, float softmax_scale, "
          "bool causal) -> Tensor(d!)");
  ops.impl("sm70_d256_splitd_n32_dense_splitkv3_fwd", torch::kCUDA,
           make_pytorch_shim(
               &FLASH_NAMESPACE::sm70_d256_splitd_dense_splitkv3_fwd));

  ops.def("sm70_d256_splitd_n32_paged_fwd(Tensor q, Tensor k, Tensor v, "
          "Tensor block_table, Tensor(a!) out, int kv_len, float "
          "softmax_scale, bool causal) -> Tensor(a!)");
  ops.impl("sm70_d256_splitd_n32_paged_fwd", torch::kCUDA,
           make_pytorch_shim(&FLASH_NAMESPACE::sm70_d256_splitd_paged_fwd));
}