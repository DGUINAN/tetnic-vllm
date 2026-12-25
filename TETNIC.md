# Prostetnic (tetnic)

**tetnic** is vLLM `main` with first-class **NVIDIA V100 (SM70)** support and
a KV-cache core rewritten in C++. It serves a 27B hybrid model (Qwen3.8-27B,
FP8 weights, 48 Gated DeltaNet + 16 full-attention layers) with DFlash2
speculative decoding, a 262,144-token context and 8 concurrent requests on
two 32 GB V100s.

The name comes from the Hitchhiker's Guide (Prostetnic Vogon Jeltz).

> Status: one reference configuration, running on the
> maintainer's machine since 2026-09-21. Other GPUs keep vLLM `main`'s behaviour:
> every V100 change is gated on SM70 / the FA-V100 backend / an explicit flag.

## What tetnic adds to vLLM

| Area | What it does | Why |
|---|---|---|
| **V100 kernels** | FlashAttention for SM70 (FA-V100), SM70 FP8 W8A16 GEMMs (TurboMind), Gated DeltaNet and DFlash2 paths for SM70, SM70 CUDA graphs | vLLM `main` has no working path for this model on Volta |
| **Page-class KV pools** | Groups whose pages have the same byte size share one pool (FA + GDN); the draft model gets its own | the per-group slabs held only one max-length request; 8 requests now fit |
| **GDN recover-state** (`--gdn-recover-state`) | Speculative decode for GDN layers without a state slot per draft token: accepted tokens are replayed into one state | frees 21 of 27 GDN blocks per request (540 MiB/request/GPU); GPU KV 383k → 431k tokens |
| **C++ KV core** (`csrc/kv_core/`) | Free list, refcounts, prefix index, hit walks, per-request block tables and page math in C++ (nanobind), with the Python implementation kept as a parity oracle | correctness and one implementation of the paging rules; decode-step KV bookkeeping 1.29 → 0.35 ms at 8 requests |
| **Anti-thrash admission** | A waiting request is admitted only if the pool keeps N decode steps of growth for everyone running | preemption test: 196 preemptions / 560 s → 0–1 / 44–83 s |
| **Host RAM tier** | Prefix-cache pages are stored in pinned host RAM (default 68% of available RAM) and reloaded over PCIe, including the draft model's window | a repeated ~48k-token prefix: 59.7 s cold → 0.7 s |
| **Hybrid prefix caching fixes** | Last page kept on DFlash prefix hits; GDN states retained every page (`--prefix-cache-retention-interval 1648`) | second turn of an agent loop after a 3,000-token answer: 6.6 s → 1.3 s |
| **Multi-request CUDA graphs** | Graph widths up to 64 tokens (8 requests × 8 tokens) | total decode at 8 requests: 146 → 270–280 tok/s |

## Measured on the reference box

2× V100 32 GB (TP=2), dual Xeon E5 v3, 256 GB RAM. Model Qwen3.8-27B-FP8,
DFlash2 with 7 draft tokens, fp8_e5m2 KV cache.

| Metric | Value |
|---|---|
| HumanEval + debug set (52 items) | 49–52 / 52 |
| Single-request decode (HumanEval median) | ~212-215 tok/s |
| Total decode, 8 concurrent requests | ~285-315 tok/s |
| GPU KV cache | 415,324 tokens (pools of 263 + 56 pages) |
| Host KV cache | 160 GiB (auto: 68% of available RAM) |
| Cold prefill, 27.5k-token prompt | 18.6 s (1,480 tok/s) |
| Needle retrieval, 62k-token prompt | 47.5 s, 2/2 |
| Peak VRAM | ~29.0 of 32 GiB per GPU |

HumanEval here is a sanity check that the serving path is correct, not a
model benchmark.

## Running it

It starts like vLLM: `vllm serve <model>`.
Every runtime choice is a **startup knob** with a default equal to the
tested configuration; an invalid value fails the boot, and each process logs
what it resolved. Set the launch name in the environment to change or roll
back a feature:

| Launch name | Default | Rollback / off |
|---|---|---|
| `KV_BYTES` | `8053063680` (7.5 GiB/GPU) | — |
| `MAX_NUM_SEQS` | `8` | — |
| `BATCHED` | `8192` | — |
| `CUDAGRAPH_SIZES` | `1,2,4,8,9,16,24,32,40,48,56,64` | `1,2,4,8,9` |
| `KV_CORE` | `1` (C++ block pool) | `0` (Python pool) |
| `KV_CORE_TABLES` | `1` (C++ per-request tables) | `0` |
| `ADMISSION_HEADROOM_STEPS` | `256` | `0` |
| `GDN_RECOVER_STATE` | `1` | `0` |
| `SPEC_BLOCK_DROP` | `auto` (follows the drafter) | `1` |
| `PREFIX_RETENTION` | `1648` | `0` |
| `KV_OFFLOAD_GB` | auto (68% of available RAM, keep 16 GiB) | `0` = no host tier |
| `KV_HOST_CORE` | `1` (C++ host-tier transfer table) | `0` |
| `GDN_FUSED_COMMIT` | `1` (one commit launch per KV group) | `0` |
| `GDN_CHUNK_H` | `1` (GDN chunked prefill on tensor cores) | `0` (Triton) |
| `GDN_CHUNK_O` | `1` (GDN prefill output step on tensor cores) | `0` (Triton) |
| `DRAFT_LM_HEAD_FP8` | `1` (draft candidate head in block FP8) | `0` (FP16 copy) |
| `LM_HEAD_FP8` | `1` (target verify logits share the FP8 head; FP16 head freed) | `0` (FP16) |
| `FP8_DENSE_PREFILL_MIN_M` | `1024` (FP8 GEMMs with M >= 1024 via dequant + dense CUTLASS) | `0` (TurboMind for all sizes) |
| `BM32_PREFILL` | `0` (prefill attention on 1Cat's exact Split-D kernel, ~44 TFLOPS) | `1` (BM32 paged kernel, 10-23 TFLOPS) |
| `LONG_PREFILL` | `8192` (prefill chunks; 6,592 tokens after 1,648-token page alignment) | `2048` |
| `SWA_SHARED_CHUNK` | `1` (draft sliding-window pool: every seat's window + shared batch steps, DECISIONS B7) | `0` (window + a full chunk per seat) |
| `PREFILL_79T` | `0` (1Cat Q8000/Q8192 attention; cannot fire on 1,648-token pages) | - |
| `DRAFT_FP8` | `1` (block-FP8 draft, made by `tools/tetnic/quantize_dflash2_fp8.py`) | `0` (BF16 draft) |
| `NCCL_PROTO` | unset (NCCL chooses) | `LL` / `LL128` / `Simple` to force; re-measure per hardware |
| `CUSTOM_ALL_REDUCE` | `1` (vLLM one-shot all-reduce, graph-copy mode) | `0` (NCCL only); re-measure per hardware |

## How the code is organised

- **Python stays** for registry, flags, capability checks and logging.
- **C++ owns** paging, the block pool, the prefix index, page math and
  (in progress) host-tier transfers: `csrc/kv_core/` (nanobind module
  `vllm._kv_core_C`) and the older packed sidecars (`csrc/kv_offload/`).
- **Every C++ path keeps its Python oracle**: a kill switch (`VLLM_KV_CORE*=0`),
  a shadow checker (`VLLM_KV_CORE_TABLES_CHECK=1` and friends) that runs both
  and raises on the first divergence, and a randomized parity test in
  `tests_lab/`.
- Recipes for each Python → C++ move: [`cpp_recipes/`](cpp_recipes/) (`HOW.md`, `INDEX.md`).

## Credits

**Authors of this first codebase:** Daniel Guinan (founder), with Grok
(xAI) and Claude Opus 5.5 (Anthropic) as co-authors.

- **[1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM)**: tetnic's V100
  support grew out of 1Cat's port: FlashAttention-V100 integration, DFlash2
  on SM70, SM70 GDN kernels, TurboMind FP8/W8A16 GEMMs, FlashQLA SM70
  TileLang prefill and many V100 fixes. Parts are vendored (with a
  `TETNIC.md` per directory) or rewritten from intent.
- **[vLLM](https://github.com/vllm-project/vllm)** is the git ancestor.
- **FlashQLA** (Qwen team, Alibaba Group, MIT) via 1Cat; **lmdeploy /
  TurboMind** (Apache-2.0) via 1Cat; **FlashAttention-V100** (D. Skryabin,
  BSD-3).

See [`NOTICE`](NOTICE) for license details.
