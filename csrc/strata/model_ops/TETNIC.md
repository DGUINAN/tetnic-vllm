# model_ops (vendored from Strata, MIT)
Origin: Strata (MIT, see ../LICENSE), commit fb58e0d (2026-10-08). Taken 2026-10-11 for Flash-Next parity on the RTX 3060 (sm86).
What: Model math: router top-10, DeltaNet (GDN), QSA attention + indexer, hyper-connection (gr), PLE postops and n-gram reader, rope, KV int8/q4/k8v4/streaming, verify kernels, sampler (sampler is IGNORE: vLLM samples).
Verdict (progress-reports/FLASHNEXT-COMPONENTS.md): USE for parity; compare with the upstream vLLM qwen4_exp ops row by row
Changes vs upstream: none yet beyond the file move and the new CMake (this directory builds as `strata_model_ops`); any edit goes in its own commit and is listed here.
Parity tests: tests/ (built by the top-level CMake; run `ctest` in the build dir). kv_hybrid_parity and qsa_prompt_attn_parity: retest with the card free (launch failure seen beside a loaded Strata).
Rules (same as 1Cat vendoring): keep upstream headers and licence; modify freely but record changes here; replace rows only after the parity gate holds; an ungated change that alters another GPU's path is a bug.
