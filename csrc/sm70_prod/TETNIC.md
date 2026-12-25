# csrc/sm70_prod — vendored 1Cat/FA-V100 SM70 production kernels

umbrella provenance for the three vendored components; see each subdirectory's
TETNIC.md for the component detail. Vendored 2026-12-14 per
[progress-reports/1CAT-VENDOR-PLAN-1214-bistromath.md](../../progress-reports/1CAT-VENDOR-PLAN-1214-bistromath.md)
(release item 2, DECISIONS G1). Decision log: Claude, 2026-12-14 (6 answers,
quoted in the plan's §8 follow-ups).

## What is here

| Dir | Component | Origin | License |
|---|---|---|---|
| `turbomind/` | TurboMind SM70 FP8/FP16 GEMM core | 1Cat-vLLM `949728e891aaeb43285e6730aa8b7abc8b986acc`, `csrc/sm70_turbomind/` + its lmdeploy tree | Apache-2.0 (1Cat; lmdeploy files © OpenMMLab) |
| `allreduce/` | 1Cat tile-runtime custom all-reduce | same commit, 1Cat `csrc/custom_all_reduce.{cu,cuh}`, `sm70_tile_runtime_signal.cuh`, `custom_quickreduce.cu`, `cub_helpers.h`, `quickreduce/` | Apache-2.0 (1Cat) |
| `fa2_splitd/` | FA2 sm_70 Split-D dense prefill | zhinianqin/flash-attention-v100 `c2eda5e6115b98c3ba4bfd181570668742eece22` + 1Cat patches (pipeline, splitkv3, k_pingpong) | BSD-3-Clause (D. Skryabin); patches © 1Cat (Apache-2.0) |

`turbomind/ops/sm70_prod_turbomind_bindings.cpp` and
`fa2_splitd/splitd_registration.cpp` are tetnic-authored registration
fragments (Apache-2.0 / BSD-3 respectively, matching their hosts).

## Out of scope (deliberately NOT vendored)

- `fp8_qpn8_*`, `sm70_f16_indexed_rerank_*`: TP4 + `VLLM_SM70_DFLASH2_QPN8_RERANK`
  gated; dead on our TP=2 production (tree Python guards with `hasattr`).
- `sm70_grouped_long`, 79T/v37 GQA architecture ops: dead here (the tree
  routes long prefill through `csrc/sm70_79t/` + the `flash_attn_v100`
  package). The 1Cat `sm70_flash_attn_d256_gqa_arch.patch` is therefore
  **reviewed and left out** (decision 5, Claude 2026-12-14); upstream path
  recorded in `fa2_splitd/TETNIC.md`.
- AWQ/INT4, MoE, NVFP4/MXFP4, GGML, glm53/h3/top20/sampler families: 0
  references in this tree (measured 2026-12-14).
- The tree's `NOT` list from the inventory: `sm70_scalar_attention_fwd`,
  `sm70_v37_e4m3_bridge`, `sm70_d256_splitd_n32_dense_state_fwd` as a
  separate kernel (the state path rides inside the splitd TU and IS kept
  registered for the tree's `legacy_tail_adapter.cu` consumer).

## Build

One extension, `vllm._sm70_prod_C`, built by `setup_sm70_prod.py` (pattern:
`csrc/gdn_chunk_sm70/setup_gdn_chunk_sm70.py`). Pinned toolchain (CUDA 13 has
no sm_70; nvcc 12.x rejects GCC 15):

- CUDA 12.8 (or 12.9, the ai-2 box's `~/opt/cuda-12.9` both work — CUDA ≥12.8
  keeps sm_70), host g++ ≤ 14, `-gencode=arch=compute_70,code=sm_70`,
  `TORCH_CUDA_ARCH_LIST=7.0`.
- Torch 2.14.0+cu129sm70 headers (commit 2336fadced: V100 extensions build
  with C++20 on these headers); cxx `-std=c++20`, nvcc `-std=c++20`
  (superseded 2026-12-14 build finding: the vendored fa2 TU includes
  `ATen/cuda/CUDAContext.h` and torch 2.14 headers `#error` under C++17 --
  the "keep nvcc at C++17" note in this file's predecessor was wrong for
  this extension; see "Build-discovered edits" below).
- CUTLASS: header-only, NOT vendored (multi-GB). `SM70_PROD_CUTLASS_DIR`
  must point at a cutlass checkout (`include/cutlass/...`). Both v3.9 (the
  FA fork's submodule pin, `62750a2`) and v4.4.2 (1Cat's pin,
  `CMakeLists.txt:328`) provide the headers we use; ai-2's build used the
  fork tree's.
- The allreduce dir is NOT part of this extension: its files become the impls
  of the tree's own `_C_custom_ar` target (decision 4; see
  `allreduce/TETNIC.md`).

Reference build box (Claude, 2026-12-14): xeon-ai-2, `~/lab/onecat_t214_build.sh`
pattern; NO GPU there — kernel parity runs in a stopped-engine V100 window
(ai-1 or ai-3), arranged by Claude.

## Build-discovered edits (xeon-ai-2, 2026-12-14, torch 2.14.0+cu129sm70 / CUDA 12.9)

Recorded per Claude's review of the three build errors (lead 2026-12-14):

- `sm70_tile_runtime_signal.cuh` lives at `csrc/sm70_prod/`, NOT inside
  `allreduce/`: `turbomind/lmdeploy/.../kernels/gemm/epilogue.h` includes it
  via `../../../../../../sm70_tile_runtime_signal.cuh`, which resolves to
  `csrc/sm70_prod/` from the gemm dir -- the location 1Cat's own tree has it
  at. `allreduce/custom_all_reduce.cuh` includes `../sm70_tile_runtime_signal.cuh`.
  setup adds `csrc/sm70_prod/` to include_dirs as a belt-and-braces basename
  fallback. Zero epilogue.h edits.
- nvcc `-std=c++17` -> `-std=c++20` (cxx already was): `fa2_splitd`'s
  `flash_fwd_d256_splitd_sm70.cu` includes `ATen/cuda/CUDAContext.h`; torch
  2.14 headers `#error` under C++17. Precedent: commit 2336fadced.
- `-U__CUDA_NO_BFLOAT16_CONVERSIONS__` added to the nvcc flags: torch's
  cpp_extension prepends `-D__CUDA_NO_BFLOAT16_CONVERSIONS__`
  (COMMON_NVCC_FLAGS), which removes the float->`__nv_bfloat16` conversion
  constructor 1Cat's `cast.cu:236` `(T1)src[...]` cast uses; the setup
  already `-U`-undefines the three HALF macros. Flag fix only -- no vendored
  kernel source edited (the approved edit list stays: awq dead-include drop;
  here the header LOCATION changed, contents did not).

## Fail-loudly guard (decision 6)

`vllm/model_executor/layers/quantization/sm70_fp8_tm.py:require_ops_or_fail()`
reads the env (TurboMind on / DFlash2 FP8 LM head on), checks
`torch.ops._C`, and **raises at startup** (from
`Platform.check_and_update_config`, `vllm/platforms/cuda.py`) when the
vendored extension is missing on an SM70 box that requests the path. The
Split-D half raises from the same hook when `FLASH_ATTN_V100` is the
selected backend. Non-SM70 boxes are unaffected (capability-gated no-ops).

## Parity tests

`tests/kernels/test_sm70_prod_parity.py` — self-consistency (always) +
bitwise-vs-1Cat-`_C` (subprocess per library, `SM70_PARITY_1CAT_C`);
`tests/kernels/test_sm70_fa2_splitd_parity.py` — Split-D dense/paged
bitwise vs the 1Cat-built `_vllm_fa2_C`.