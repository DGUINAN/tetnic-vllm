# turbomind/ — TurboMind SM70 GEMM core (vendored)

**Origin:** 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), commit
`949728e891aaeb43285e6730aa8b7abc8b986acc`, directory `csrc/sm70_turbomind/`.
1Cat's integration layer (`ops/`) is adapted from LMDeploy TurboMind —
files carry "Copyright (c) OpenMMLab. All rights reserved." headers
(`awq_sm70_gemm.cu:1-4` self-documents "Adapted from LMDeploy TurboMind
(Apache-2.0)").

**License:** Apache-2.0 (1Cat-vLLM root LICENSE; lmdeploy/OpenMMLab upstream
is also Apache-2.0). Upstream copyright headers are kept intact.

**What was taken (production closure only, inventory 1CAT-INVENTORY.md
lines 26-36 + runtime trace 2026-09-28):**

- `lmdeploy/` — the COMPLETE lmdeploy tree from 1Cat
  (`src/turbomind/core`, `utils`, `kernels/{core,gemm,attention}`; 137
  files) — taken whole, not pruned: the gemm headers are template-heavy and
  cross-include heavily (pruning risks touching `registry.h` declarations);
  the extra files (sm80/sm90 headers, GGUF helpers) are never instantiated
  for sm_70 and never registered. The "src/turbomind/..." include prefix is
  preserved so `awq_sm70_gemm.cu`'s includes resolve unchanged against
  `include_dirs=[lmdeploy]`.
- `ops/awq_sm70_gemm.cu` — verbatim except ONE edit: the vestigial
  `#include "custom_all_reduce.cuh"` (line 40) was dropped. Measured: the
  file calls no all-reduce symbol; the include is dead. Dropping it keeps
  the GEMM TU independent of the AR TU.
- `ops/qwen38_prefill_cutlass.{cu,cuh}` — verbatim (the CUTLASS 128x256
  dense-prefill path called from the dispatch; the 8000-8192 M gate inside
  is left as-is — our 6,592-token chunks never trip it, recorded in the
  inventory line 29).
- `ops/tm_registry_sm70.cu` — verbatim at 949728e891: registers
  `sm70_884_4/8/16` only (post-949 it grows; we take the pinned commit's).

**Not taken** (dead in this tree; measured 0 Python references):
`fp8_qpn8_sm70.cu` + the qpn8/rerank family (TP4+env gated), `awq_qpn_m1`,
`mxfp4_*`, `nvfp4_*`, `glm53_*`, `h3_*`, `exact_row_reduce.cu`,
`compact_half_topk_sm70.cu`, `flashnext_prefill_sm70.cu`, `diffusion_epilogue.h`
(only `h3_w8a16.cu` includes it), sm90/sm80 kernel `.cu` files,
`LICENSE.v100-skinny` (belongs to the excluded qpn8 family), GGUF files.

**Changes from upstream (complete list):**

1. `ops/awq_sm70_gemm.cu`: dropped dead `#include "custom_all_reduce.cuh"`
   **AND** guarded the dead TP2 tile-runtime fused entry
   (`awq_gemm_sm70_out_tile_reduce`, inner + outer wrapper, `#if 0` with a
   recorded note) — ai-2 build finding 2026-12-14: the entry is the sole
   consumer of `vllm::CustomAllreduce` in this TU, was never registered
   (not in the 7-op closure), and with the include dropped it could not
   compile. The `#if 0` keeps the bytes verbatim for a future re-enable.
2. Added `ops/sm70_prod_turbomind_bindings.cpp` (tetnic-authored):
   `TORCH_LIBRARY_FRAGMENT(_C, ...)` registering the 7 production ops with
   schemas copied verbatim from 1Cat `torch_bindings.cpp:168-475`
   (`#ifdef ENABLE_SM70_TURBOMIND` block; the trailing `int min_prefill_m`
   param name on `fp8_gemm_sm70_prefill_dispatch_out` matches 1Cat exactly).
3. Everything else byte-identical to `949728e891` (verified by extraction
   via `git show`, no working-tree edits).

**Registered ops** (into `torch.ops._C`; callers:
`vllm/model_executor/layers/quantization/sm70_fp8_tm.py`,
`vllm/model_executor/layers/sm70_dflash2_topk.py`):

`fp8_sm70_prepare`, `fp8_gemm_sm70_out`,
`fp8_gemm_sm70_prefill_dispatch_out`, `fp8_sm70_dequantize_out` (kept for
the trace + bitwise tests), `sm70_f16_prepare`, `sm70_f16_gemm`,
`sm70_f16_gemm_out` (FP16 draft-head knob — decision 3, include).