# flash_qla (vendored)

FlashQLA (Copyright (c) 2026 The Qwen team, Alibaba Group, MIT License, see
LICENSE), as carried by 1Cat-vLLM (`flash_qla/` in the 1Cat tree, commit
96ffb2033, 2026-08-27), vendored into tetnic on 2026-09-27.

Why: its SM70 TileLang GDN chunked prefill
(`ops/gated_delta_rule/chunk/__init__.py`,
`chunk_gated_delta_rule_fwd_sm70_tilelang`) runs on Volta tensor cores
(TileLang emits Volta MMA; Triton 3.x does not) and fuses state passing and
output. Measured per GPU at TP=2 (24 heads): 16,384 tokens 6.7 ms vs 16.8 ms
for tetnic's WMMA chunk_h + chunk_o and 109 ms for FLA Triton
(`tests_lab/bench_gdn_prefill_sm70.py`).

Changes from upstream: absolute `flash_qla.` imports rewritten to
`vllm.third_party.flash_qla.`. Nothing else. Creed bucket: allow as-is (a
kernel library); tetnic's adapter lives in
`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`
(`VLLM_SM70_GDN_PREFILL=tilelang`), with the FLA path as fallback and oracle.
Needs `tilelang==0.1.11`, `apache-tvm-ffi==0.1.11`, and nvcc with host
GCC <= 14 for its JIT.
