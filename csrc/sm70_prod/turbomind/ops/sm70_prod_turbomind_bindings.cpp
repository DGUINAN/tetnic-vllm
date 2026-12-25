// SPDX-License-Identifier: Apache-2.0
// tetnic-owned registration fragment for the vendored 1Cat TurboMind SM70
// kernels (csrc/sm70_prod/turbomind/, origin 1Cat-vLLM 949728e891, Apache-2.0;
// see TETNIC.md).
//
// Registers the production op closure into torch.ops._C under
// TORCH_LIBRARY_FRAGMENT — the same namespace the tree's Python already uses
// (vllm/model_executor/layers/quantization/sm70_fp8_tm.py,
// vllm/model_executor/layers/sm70_dflash2_topk.py). Schemas are copied
// VERBATIM from 1Cat csrc/torch_bindings.cpp:168-475
// (#ifdef ENABLE_SM70_TURBOMIND block); do not reword them — the Python
// side (and the 282-op reference table in progress-reports/
// data-2026-09-28-1cat-ops.txt) matches on these exact signatures.
//
// NOT registered (dead in this tree, see the vendor plan §1.3/§2.2):
//   awq_*, uint4_sm70_prepare, silu_and_mul_interleaved, *_auto/_meta/
//   _prescaled GEMM variants, the whole fp8_qpn8_* + sm70_f16_indexed_rerank
//   family (TP4 + env-gated; sm70_dflash2_topk.py guards with hasattr),
//   sm70_gemm_export/import_cache, glm53/h3/top20/sampler ops.
//
// The impl functions live in awq_sm70_gemm.cu (verbatim from 1Cat, minus the
// vestigial custom_all_reduce.cuh include). Namespaces: the fp8/f16 entry
// points are exported from 1Cat's anonymous-namespace-free outer wrappers at
// 1Cat's awq_sm70_gemm.cu tail (the `void fp8_sm70_prepare(...)` etc. that
// call vllm::awq_sm70::...). Declare them here as extern.

// torch 2.14 moved the C++ frontend into torch/extension.h (which pulls
// torch/all.h -> torch::Tensor). torch/library.h alone no longer declares
// torch::Tensor in a non-stable build; the vendored impl TU
// (awq_sm70_gemm.cu) includes torch/all.h for exactly this. Extension
// builds (TORCH_API_INCLUDE_EXTENSION_H) get the pybind surface too, which
// is what TORCH_LIBRARY_FRAGMENT's impl() needs.
#include <torch/extension.h>

// From awq_sm70_gemm.cu (1Cat 949728e891), outer-wrapper section:
//   fp8_sm70_prepare           (~line 6168 @949)
//   fp8_gemm_sm70_out          (~line 6237)
//   fp8_gemm_sm70_prefill_dispatch_out (~line 6266)
//   fp8_sm70_dequantize_out    (~line 6176)
//   sm70_f16_prepare           (~line 6199)
//   sm70_f16_gemm / sm70_f16_gemm_out  (decls at 1Cat csrc/ops.h:137-330)
std::vector<torch::Tensor> fp8_sm70_prepare(torch::Tensor _kernel,
                                            torch::Tensor _scaling_factors,
                                            int64_t group_size,
                                            bool interleave_gated_silu);
void fp8_gemm_sm70_out(torch::Tensor out, torch::Tensor _in_feats,
                       torch::Tensor _kernel, torch::Tensor _scaling_factors,
                       int64_t group_size, int64_t k_ld, int64_t q_ld,
                       bool gated_silu);
void fp8_gemm_sm70_prefill_dispatch_out(
    torch::Tensor out, int64_t dense_weight_ptr, torch::Tensor _in_feats,
    torch::Tensor _kernel, torch::Tensor _scaling_factors, int64_t group_size,
    int64_t k_ld, int64_t q_ld, bool gated_silu, int64_t min_prefill_m);
void fp8_sm70_dequantize_out(torch::Tensor out, torch::Tensor _kernel,
                             torch::Tensor _scaling_factors,
                             int64_t group_size);
std::vector<torch::Tensor> sm70_f16_prepare(torch::Tensor _kernel);
torch::Tensor sm70_f16_gemm(torch::Tensor _in_feats, torch::Tensor _kernel);
void sm70_f16_gemm_out(torch::Tensor out, torch::Tensor _in_feats,
                       torch::Tensor _kernel, int64_t k_ld, bool gated_silu);

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  // --- 1Cat schema: fp8_sm70_prepare(Tensor _kernel, Tensor
  //     _scaling_factors, int group_size, bool interleave_gated_silu) -> Tensor[] ---
  ops.def(
      "fp8_sm70_prepare(Tensor _kernel, Tensor _scaling_factors, "
      "int group_size, bool interleave_gated_silu) -> Tensor[]");
  ops.impl("fp8_sm70_prepare", torch::kCUDA, &fp8_sm70_prepare);

  // --- fp8_gemm_sm70_out(Tensor(a!) out, Tensor _in_feats, Tensor _kernel,
  //     Tensor _scaling_factors, int group_size, int k_ld, int q_ld,
  //     bool gated_silu) -> () ---
  ops.def(
      "fp8_gemm_sm70_out(Tensor(a!) out, Tensor _in_feats, Tensor _kernel, "
      "Tensor _scaling_factors, int group_size, int k_ld, int q_ld, "
      "bool gated_silu) -> ()");
  ops.impl("fp8_gemm_sm70_out", torch::kCUDA, &fp8_gemm_sm70_out);

  // --- fp8_gemm_sm70_prefill_dispatch_out: schema copied from 1Cat
  //     torch_bindings.cpp (dequant into workspace + CUTLASS dense / cuBLAS
  //     fallback dispatch; the trailing int is tetnic's VLLM_SM70_FP8_DENSE_
  //     PREFILL_MIN_M gate passed through, see sm70_fp8_tm.py:138). ---
  ops.def(
      "fp8_gemm_sm70_prefill_dispatch_out(Tensor(a!) out, int dense_weight_ptr, "
      "Tensor _in_feats, Tensor _kernel, Tensor _scaling_factors, "
      "int group_size, int k_ld, int q_ld, bool gated_silu, int min_prefill_m) -> ()");
  ops.impl("fp8_gemm_sm70_prefill_dispatch_out", torch::kCUDA,
           &fp8_gemm_sm70_prefill_dispatch_out);

  // --- fp8_sm70_dequantize_out(Tensor(a!) out, Tensor _kernel, Tensor
  //     _scaling_factors, int group_size) -> () ---
  //     Kept registered even though no tree Python calls it directly: the
  //     2026-09-28 trace attributes the 2.8s dequant kernel to it, and the
  //     bitwise parity tests compare it against the 1Cat _C directly.
  ops.def(
      "fp8_sm70_dequantize_out(Tensor(a!) out, Tensor _kernel, "
      "Tensor _scaling_factors, int group_size) -> ()");
  ops.impl("fp8_sm70_dequantize_out", torch::kCUDA, &fp8_sm70_dequantize_out);

  // --- sm70_f16_prepare(Tensor _kernel) -> Tensor[] ---
  //     (FP16 draft-head knob VLLM_SM70_DFLASH2_LM_HEAD_FP8=0; decision 3,
  //      2026-12-14: include the F16 ops.)
  ops.def("sm70_f16_prepare(Tensor _kernel) -> Tensor[]");
  ops.impl("sm70_f16_prepare", torch::kCUDA, &sm70_f16_prepare);

  // --- sm70_f16_gemm(Tensor _in_feats, Tensor _kernel) -> Tensor ---
  ops.def("sm70_f16_gemm(Tensor _in_feats, Tensor _kernel) -> Tensor");
  ops.impl("sm70_f16_gemm", torch::kCUDA, &sm70_f16_gemm);

  // --- sm70_f16_gemm_out(Tensor(a!) out, Tensor _in_feats, Tensor _kernel,
  //     int k_ld, bool gated_silu) -> () ---
  ops.def(
      "sm70_f16_gemm_out(Tensor(a!) out, Tensor _in_feats, Tensor _kernel, "
      "int k_ld, bool gated_silu) -> ()");
  ops.impl("sm70_f16_gemm_out", torch::kCUDA, &sm70_f16_gemm_out);
}

// Module init: a TORCH_LIBRARY_FRAGMENT registers ops into the global
// registry at static-init time, but the Python extension module still needs
// its PyInit__sm70_prod_C entry point (this is the vllm._sm70_prod_C module
// object). Every sibling extension in this tree carries one
// (csrc/gdn_chunk_sm70/chunk_h.cu:611, csrc/attention_sm70/prefill_attn.cu:456);
// the vendored set did not, so the built .so had no module export and
// `import vllm._sm70_prod_C` failed with "dynamic module does not define
// module export function". Empty body: registration rides the fragment;
// the module exists so the import works and the static initializers run.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  (void)m;  // ops registered via TORCH_LIBRARY_FRAGMENT above
}
