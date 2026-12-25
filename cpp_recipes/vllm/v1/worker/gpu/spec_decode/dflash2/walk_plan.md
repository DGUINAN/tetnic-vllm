# Recipe: `vllm/v1/worker/gpu/spec_decode/dflash2/walk_plan.py`

| | |
|---|---|
| **Status** | **packed** (walk 6+tail + query 1+n sample_start=1). Triton walk/tail stay in Python. |
| **Gift** | vLLM |
| **Python** | `walk_plan.py` (oracle). 1Cat: `dflash2/speculator.py` `_requires_sm70_tail` / `_sample_path`. |
| **C++** | `csrc/kv_offload/kv_cache_pages.cpp` `vllm_kv_cache.dflash2_selector_walk_plan` |
| **Oracle** | `dflash2_selector_walk_plan_python` |
| **Kill switch** | `VLLM_KV_CACHE_PAGES_CPP=0`. Dual-check `VLLM_KV_CACHE_PAGES_CHECK=1`. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_kv_cache_pages.sh` |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_dflash2_walk_plan.py` |

## Intent

DFlash2 n=7 selector walk is a dependent tree. On SM70, Triton can drop the seventh store of a fully unrolled walk during CUDA-graph replay. Split: walk `n-1`, then a one-slot tail. Rejection scores must be the same temperature-scaled values the draw used (`APPLY_TEMPERATURE=False` after divide).

Draft `head_dim` 128 vs target 256 is the **model**. FA-V100 already has D=128 prefill/decode. Do not pad 128 into the 256 grouped-verify kernel.

**n:** stay **7**. n=8 is legal and was measured (Cycle 60: code 192 vs 190, tea down, positions 7–8 accept ~6%). Not the path to 200. Tail toward n=9 is dead. Numbers:
[`progress-reports/LATER-dflash2-n.md`](../../../../../../../progress-reports/LATER-dflash2-n.md).

## When main updates this Python

- **Extend C++** if the SM70 split rule changes (n>1 only, tail=1).
- **Stay Python** for the Triton walk/tail kernels, ngram assist, sparse rejection.
- Do not blob-port 1Cat `sparse_rejection.py` / lookup / ngram without asking.

## Invariants

- `num_steps >= 1`.
- SM70 and `num_steps > 1`: `(n-1, 1)`. Else `(n, 0)`.
- `walk + tail == num_steps`.
- `dflash2_query_plan`: `num_query = 1 + num_spec`, `sample_start = 1` (not 0).
- `dflash_sm70_scales`: gate_up=32, wide_out=256, both `> 1`.

## Do not

- Pad draft D=128 to target D=256.
- Adapt SM80 fused GDN CUDA (`cp.async` + BF16) onto V100.
- Unroll all 7 stores into one SM70 CUDA-graph kernel.
- Bump n to chase 200 tok/s. See [`progress-reports/LATER-dflash2-n.md`](../../../../../../../progress-reports/LATER-dflash2-n.md).
