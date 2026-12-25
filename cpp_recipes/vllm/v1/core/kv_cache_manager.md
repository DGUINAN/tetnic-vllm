# Recipe: `vllm/v1/core/kv_cache_manager.py`

| | |
|---|---|
| **Status** | **packed** (prefix clip / page counts). Rest of the manager is Python. |
| **Gift** | vLLM |
| **Python** | `kv_cache_manager.py` `truncate_computed_blocks`, `get_block_ids_for_computed_tokens`, retained-hit clip, zeroing range |
| **C++** | packed with [kv_cache_pages.md](kv_cache_pages.md) |
| **Oracle** | `kv_cache_pages.py` |

## Intent

See kv_cache_pages.md. This file is the caller.

## When main updates this Python

- Token→page clip / `len * block_size` / `T % page == 0`: **extend kv_cache_pages C++**, then this caller.
- Hash lookup, watermark flags, events: stay Python.
- FA `get_num_blocks_to_allocate` / `allocate_new_blocks` page counts: **extend kv_cache_pages** (`pages_to_allocate`, `need_pages`). Mamba align physical-cap is packed (`mamba_align_pages_to_allocate`).
- Zeroing `[start, end)` end index is **cover** (`need_pages(end_token)`).
- `find_longest_cache_hit` lives in `kv_cache_coordinator.py`. FA trim after reconcile is **cover** (`clip_cover_hit_counts`); this file's `truncate_computed_blocks` is **prefix**.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | truncate asserts alignment | packed per-group full_pages |
| 2026-09-25 | T16 | `full_pages` clip had dropped vLLM's `T % page == 0` truncate assert | restored as Python `ValueError` before the clip; move into `kv_cache_pages` C++ with the next sidecar rebuild |
| 2026-09-19 | `f730a93` | zeroing `end_idx = cdiv(end_token, page)` | cover `need_pages` |

## Do not

- Reintroduce `assert num_computed_tokens % manager.block_size == 0` for every group.
