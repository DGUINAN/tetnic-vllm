# SM70 75T/79T / v37 on this clipboard

1Cat compiles these into `_vllm_fa2_C` (FA2 + CUTLASS). The Q8000 dispatcher
is gated on `q.shape == (1, Q, 6, 256)` / Hkv=1 — that is TP=4 on Qwen3.8-27B,
not a reason to skip the kernels. This box is TP=2 today; TP=4 is a future
production path. Sources live here so we can compile them as a sidecar against
graft `.deps/vllm-flash-attn-src` (CUTLASS + `namespace_config.h`).

Grouped-long (`sm70_grouped_long/`) *does* compile into `flash_attn_v100`
(no FA2): it already has e5m2 and e4m3 loaders. Import
`flash_attn_v100.sm70_grouped_long` to register `torch.ops._vllm_fa2_C.sm70_grouped_long_fwd`.
