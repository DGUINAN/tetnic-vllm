# cpu_experts (vendored from Strata, MIT)
Origin: Strata (MIT, see ../LICENSE), commit fb58e0d (2026-10-08). Taken 2026-10-11 for Flash-Next parity on the RTX 3060 (sm86).
What: AVX2/AVX-512 CPU expert kernels and worker pool, plus ggml-cpu dot products for the i-quants.
Verdict (progress-reports/FLASHNEXT-COMPONENTS.md): USE; replaced by our CPU+GPU co-execution later
Changes vs upstream: none yet beyond the file move and the new CMake (this directory builds as `strata_cpu_experts`); any edit goes in its own commit and is listed here.
Build: -DSTRATA_GGML_DIR=<llama.cpp checkout at the commit in ../formats/ggml/VERSION.txt>; without it this segment is skipped. ggml-cpu is built native (GGML_NATIVE) as a static lib.
Parity tests (2026-10-12, xeon-ai-2, free card): router_dot, iq_avx2 (+iq3s_mt1), q8k_quant (+avx), q2_bitplane, pool_test/stress/tasks/affinity pass; expert_multi_test skips (needs AVX-512; this CPU has none).
The ggml-linked tests pass: native_expert_parity synthetic q2_0/q2_0, iq2_xs/q2_0, iq2_s/q2_0 (GPU dequant vs ggml: 0 bits differ), --q5_1-min, --bf16-embd; dequant_bf16_test on the real IQ2_XS shard; iq_parity 10/10 types.
Not applicable to this model: q5_projection_parity, ple_q5_parity (need Q5 PLE/shexp models). expert_parity --selftest needs a pack expert blob (built, not registered).
Changes vs upstream: CMake only (own CMakeLists.txt adapted from Strata's strata_kernels_cpu block; sources untouched). Strata's isa_guard_check test is not carried over yet.
Rules (same as 1Cat vendoring): keep upstream headers and licence; modify freely but record changes here; replace rows only after the parity gate holds; an ungated change that alters another GPU's path is a bug.
