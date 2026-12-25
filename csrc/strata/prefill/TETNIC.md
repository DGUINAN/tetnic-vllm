# prefill (vendored from Strata, MIT)
Origin: Strata (MIT, see ../LICENSE), commit fb58e0d (2026-10-08). Taken 2026-10-11 for Flash-Next parity on the RTX 3060 (sm86).
What: Chunked prefill, rings, MMQ expert kernels (llama.cpp MMQ), GEMMs.
Verdict (progress-reports/FLASHNEXT-COMPONENTS.md): USE for parity; RECREATE the schedule
Changes vs upstream: none yet beyond the file move and the new CMake (this directory builds as `strata_prefill`); any edit goes in its own commit and is listed here.
Build (2026-10-12): own CMakeLists.txt builds `strata_mmq` (Strata's fused int8 IQ/Q2_0 MoE kernels + llama.cpp's ggml-cuda MMQ instances for the pack's types, taken from the -DSTRATA_GGML_DIR checkout). prefill_fused_moe_test and prefill_fused_iq_test PASS on sm86 with the card free (fused vs MMQ rel RMS 2.7e-4; both 1.46e-2 vs FP32 reference). They fail with out-of-memory beside the live server. The chunked-prefill driver (prefill.cpp, gemm.cu, kernels.cu) is engine-level and is not in the library yet; it comes with the orchestration.
Rules (same as 1Cat vendoring): keep upstream headers and licence; modify freely but record changes here; replace rows only after the parity gate holds; an ungated change that alters another GPU's path is a bug.

## Model shapes (tetnic 2026-12-09)

The chunk kernels (`src/kernels.cu`) keep their sizes as compile-time constants (loop bounds, launch bounds,
register arrays), so the file is compiled once per model shape:

- `include/strata/prefill/shapes.def`: one row per shape: namespace, n_embd, hc_lr, GDN value heads, query
  heads, expert width, experts per token. CMake reads the rows and builds `strata_pf_<ns>` from `kernels.cu` with
  `STRATA_PF_*` defines, each copy in `strata::prefill::<ns>`.
- `include/strata/prefill/kernels_decl.inc`: the API, included by `kernels.hpp` once for `strata::prefill` and
  once per shape namespace.
- `src/kernels_dispatch.cpp`: generated forwarders, `strata::prefill::f` -> the selected shape's `f`;
  `select_shape()` (torch op `pf_select_shape`, called by the Python prefill at start) picks the row.
- Fixed across shapes: hc 4, GDN state 128 with 16 key heads, head dim 256 with 2 KV heads.

Flash-Next is row `sh_fn` with the original constants, so its kernels are the same code. To tune or add a model:
add a row, add its namespace block at the end of `kernels.hpp`, add its `case` to the forwarders, rebuild.
Gate: `~/lab/qwen4-1204/prefill_parity.py` (window path vs chunked prefill: greedy continuation, logits cosine).
