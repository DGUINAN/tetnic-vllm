# Recipe: `vllm/v1/simple_kv_offload/store_admit.py`

| | |
|---|---|
| **Status** | **packed** (2026-09-18). |
| **Gift** | **vLLM** |
| **Python** | `store_admit.py` (oracle). Callers: `manager.py` `_classify_store_candidate`, lazy STORE walk. |
| **C++** | `csrc/kv_offload/store_admit.cpp` → `vllm._store_admit_C` → `torch.ops.vllm_store_admit.admit_store` |
| **Oracle** | `admit_store_python` |
| **Kill switch** | `VLLM_STORE_ADMIT_CPP=0`. `VLLM_STORE_ADMIT_CHECK=1` dual-runs. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_store_admit.sh` |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_store_admit.py` (CPU). |

## Intent

A GPU page may be copied to CPU only if it is a real hashed prefix-cache page, not the sealed null, not already in flight, and not already on CPU. Lazy Python never tracked in-flight, so a second pass could DMA the same page again. Store of id 0 or an unhashed U page is dest[0] class.

## When main updates this Python

- **Extend C++** if admission reasons or lazy cover-cap change.
- **Stay Python** for event metadata, Request extras, pin/touch.
- Do not drop in-flight tracking on the lazy path.

## Invariants

- Reason order: null/id 0 → unhashed → in-flight → already-on-CPU → READY.
- `target_cover`: lazy visits this many free-queue nodes (skips still count). `0` = visit all.
- `max_take`: CPU free pages.
- Taken ids never equal `null_id`.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | lazy walk skipped in-flight | packed admit; lazy records in-flight |

## Do not

- Translate the lazy `if hashed and not null` without in-flight.
- Unique-fill.
