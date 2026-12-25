# quant_kernels (vendored from Strata, MIT)
Origin: Strata (MIT, see ../LICENSE), commit fb58e0d (2026-10-08). Taken 2026-10-11 for Flash-Next parity on the RTX 3060 (sm86).
What: Quantized GEMV and fused MoE kernels for IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS, IQ4_NL, IQ1_M, Q2_0, K-quants and bf16 (decode, multi-token, grouped experts, gate/up/SwiGLU/down), derived from ggml CUDA vecdotq (MIT).
Verdict (progress-reports/FLASHNEXT-COMPONENTS.md): USE for parity; replace with our fused-dequant, tile-once kernels in the improvement phase
Changes vs upstream: none yet beyond the file move and the new CMake (this directory builds as `strata_quant_kernels`); any edit goes in its own commit and is listed here.
Parity tests: tests/ (built by the top-level CMake; run `ctest` in the build dir). iq_parity needs fixtures (tools/iq_fixture.py); mmvq_il_parity needs more free VRAM than a loaded Strata leaves.
Rules (same as 1Cat vendoring): keep upstream headers and licence; modify freely but record changes here; replace rows only after the parity gate holds; an ungated change that alters another GPU's path is a bug.
