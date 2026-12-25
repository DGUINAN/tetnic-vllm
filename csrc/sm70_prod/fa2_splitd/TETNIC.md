# fa2_splitd/ — FA2 sm_70 Split-D dense prefill (vendored)

**Origin:** pinned fork https://github.com/zhinianqin/flash-attention-v100
at commit `c2eda5e6115b98c3ba4bfd181570668742eece22` (which is the fork's
HEAD and the pin in 1Cat's
`cmake/external_projects/vllm_flash_attn.cmake:39`), patched with 1Cat's
patches, applied in 1Cat's order (`vllm_flash_attn.cmake:57-74`):

| # | Patch (1Cat `cmake/patches/`) | sha256 |
|---|---|---|
| 1 | `sm70_flash_attn_d256_pipeline.patch` | `bbf682c776e8acd3205e7f9b9b79da1ca2e79e7bdb4e034d5d08e17d2ee59529` |
| 2 | `sm70_flash_attn_d256_splitkv3.patch` | `85d16e42fd7ba1e348bb0d7642a01e427833f61307b458dc483774aa2e62b9f8` |
| 3 | `sm70_flash_attn_d256_k_pingpong.patch` | `ec00f0ebbedc258ea44431c0cd01b8f9316b0dc9f8224034b6416df8d1758b3e` |
| — | `sm70_flash_attn_d256_gqa_arch.patch` | **NOT APPLIED — deliberately left out** (below) |

(patch 5 in 1Cat's tree, `sm70_flash_attn_d256_splitkv_n.patch`, is
post-949728e891 and out of scope.)

**License:** BSD-3-Clause, Copyright (c) 2024 Tri Dao / 2025 D. Skryabin
(fork LICENSE; the tree's NOTICE already credits this fork the same way for
`flash-attention-v100/` and `sm70_grouped_long/`). The patches are
1Cat-authored diff hunks on BSD-3 source (1Cat tree is Apache-2.0); both
attributions apply to the patched translation unit.

**Why vendored:** `sm70_d256_splitd_n32_dense_fwd` is the traced
single-hotspot prefill kernel (runtime trace 2026-09-28: 35 s = 51% of the
82k prefill; inventory line 32), required hard by
`vllm/v1/attention/backends/flash_attn_v100.py`.

**What was taken:** the patched Split-D TU and its private include closure
only — NOT the fork's build system, NOT `varlen_fwd`/`fwd_kvcache`, NOT the
fork's `flash_api*.cpp` (replaced by our registration fragment):

- `src/flash_fwd_d256_splitd_sm70.cu` — patched by all three applied
  patches; byte-exact result of `patch -p1 -l` on the pinned base (one
  fuzz-2 hunk on k_pingpong, same as 1Cat's build produces).
- `src/{namespace_config,kernel_traits,utils,softmax,mask,block_info,
  dropout,rotary,hardware_info,static_switch}.h`, `src/philox.cuh`,
  `src/philox_unpack.cuh` — the TU's include closure (kernel_traits.h
  carries patch 1's 6-line smem-copy tuning).
- `common/{registration,pytorch_shim}.h` — verbatim from the fork's
  `csrc/common/` (fork-internal headers the fork's own API file uses).
- `splitd_registration.cpp` — tetnic-authored: `TORCH_LIBRARY_FRAGMENT
  (_vllm_fa2_C, ...)` with schemas copied verbatim from the fork's patched
  `flash_api_torch_lib.cpp`, minus the gqa_arch ops.

**gqa_arch patch — reviewed, left out (decision 5, Claude 2026-12-14):**
the tree routes long prefill through `csrc/sm70_79t/` (identical
`prefill.cu` verified against the 1Cat/marvin copies) and the
`flash_attn_v100` package; the gqa_arch family has 0 production uses
(`PREFILL_79T` off, cannot fire on 1,648-token pages). Upstream path for
provenance: 1Cat-vLLM `949728e891:cmake/patches/sm70_flash_attn_d256_gqa_arch.patch`
(sha256 above), which adds `flash_fwd_d256_gqa_arch_sm70.cu`
(`sm70_d256_gqa_architecture_fwd`, incl. q4096/q8192 row variants) and a
2-line `#if !defined(PREFIX_QK_SKIP_APPLY)` guard around the SoftmaxApply
launch in the fork's cutlass v3.9
`csrc/cutlass/examples/35_gemm_softmax/gemm_with_softmax.h`. The splitd TU
does NOT include `gemm_with_softmax.h`, so leaving that patch out does not
touch the vendored kernel (verified by include-graph walk).

**dense_state_fwd is kept registered** although the inventory does not list
it as traced: the k_pingpong-era splitd TU produces it in the same TU
(StoreState path, patch-1 lineage), the tree's
`csrc/sm70_79t/legacy_tail_adapter.cu` consumes the dense-state route, and
`flash_attn_v100.py` reads the op family by getattr-guard. Dropping it from
the registration would require keeping it compiled but unexported — no
benefit. Registered ops (in `torch.ops._vllm_fa2_C`, a namespace this tree
does not otherwise build for V100):

`sm70_d256_splitd_n32_dense_fwd`, `sm70_d256_splitd_n32_dense_state_fwd`,
`sm70_d256_splitd_n32_dense_splitkv3_fwd`,
`sm70_d256_splitd_n32_paged_fwd`.

**Dup-registration warning:** if any other `_vllm_fa2_C` definer is ever
loaded in the same process, startup aborts (duplicate op-name registration;
the `sm70_grouped_long` precedent, progress-reports/BUILD-C.md:75-80). The
fail-loudly startup guard in `vllm/platforms/cuda.py` checks the backend
selection and raises when this extension is missing while FLASH_ATTN_V100
is selected (decision 6).

**Build:** compiled into `vllm._sm70_prod_C` by
`../setup_sm70_prod.py` with cutlass (v3.9 or v4.4.2, via
`SM70_PROD_CUTLASS_DIR`) on the include path; flags from the tree's own
`flash-attention-v100/setup.py` + `tools/tetnic/build_sm70_79t.py`
(`-std=c++17`, `--use_fast_math`, `--expt-relaxed-constexpr`,
`--expt-extended-lambda`, the `-U__CUDA_NO_HALF*` trio).