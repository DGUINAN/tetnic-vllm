# expert_store (vendored from Strata, MIT)
Origin: Strata (MIT, see ../LICENSE), commit fb58e0d (2026-10-08). Taken 2026-10-11 for Flash-Next parity on the RTX 3060 (sm86).
What: Pinned-RAM expert arena, GPU slot cache, adaptive tier, remote/peer experts, VMM.
Verdict (progress-reports/FLASHNEXT-COMPONENTS.md): USE for parity, ADAPT the policy (living table with admission filter)
Changes vs upstream: none yet beyond the file move and the new CMake (this directory builds as `strata_expert_store`); any edit goes in its own commit and is listed here.
Parity tests: tests/ (built by the top-level CMake; run `ctest` in the build dir). NOT BUILT YET. tests/ holds Strata's original test tree (expert layout, cache, file source).
Rules (same as 1Cat vendoring): keep upstream headers and licence; modify freely but record changes here; replace rows only after the parity gate holds; an ungated change that alters another GPU's path is a bug.
Build (2026-10-12): own CMakeLists.txt builds `strata_expert_store` (expert_source, expert_cache, vmm, peer/remote experts) on top of strata_kernels + runtime + cpu_experts. Passing: expert_layout_test (with tests/data/native_experts), file_expert_source_test, gguf_split_test, vmm_test, expert_cache segmented/per-layer, profile save/version, exchange_storage, dequant_q5_1. Left out: native_dense_ple_key_test (needs reference/native_dense.cpp). The placement policy in expert_cache.cpp is the first thing we replace (STRATA-PLAN Phase 0/0b).
