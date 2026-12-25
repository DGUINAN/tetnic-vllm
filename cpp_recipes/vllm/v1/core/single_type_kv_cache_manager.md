# Recipe: `vllm/v1/core/single_type_kv_cache_manager.py`

| | |
|---|---|
| **Status** | **packed** (cover `need_pages` + R-SWA gap). FA admission already `pages_to_allocate`. Rest of the manager is Python. |
| **Gift** | vLLM |
| **Python** | `single_type_kv_cache_manager.py` R-SWA `remove_skipped_blocks`, SWA `_contiguous_blocks_for_hit`, HiSparse allocate/host pads |
| **C++** | packed with [kv_cache_pages.md](kv_cache_pages.md) (`need_pages`, `full_pages`, `rswa_gap_blocks`) |
| **Oracle** | `kv_cache_pages.py` |
| **Kill switch** | `VLLM_KV_CACHE_PAGES_CPP=0` |
| **Tests** | `tests_lab/test_kv_cache_pages.py`; existing `tests/v1/core/test_single_type_kv_cache_manager.py` `test_rswa_remove_skipped_blocks_gap_range` |

## Intent

Remaining anonymous `cdiv` on this file was cover (or a cover/prefix mix), not a third integer.

- SWA window pages: `need_pages(window-1, page)` (+1 if eagle). Same integer prefix_cache already uses.
- HiSparse host pads / allocate: `need_pages(T)`. Leftover T=20 page=16 occupies **2** null resident pages, not 1.
- HiSparse aligned import: `full_pages(T)` after `T % page == 0`.
- R-SWA gap: `rswa_gap_blocks` — first is cover of the prompt, last exclusive is prefix of the decode-window start.

## When main updates this Python

- Token→page on allocate / skip / gap: **extend kv_cache_pages**.
- Hash lookup, `KVCacheBlock` lists, coordinator hooks: stay Python.
- Do not fold HiSparse host held into FA `pages_to_allocate` skip (`full_pages`).

## Invariants

- Cover leftover occupies a dest/null pad. Prefix leftover does not.
- `rswa_window >= 1`. `sliding_window >= 1`.
- Partial prompt page is not in the R-SWA gap.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-19 | `f730a93` | SWA/HiSparse/R-SWA still used `cdiv` | named cover vs prefix; packed R-SWA mix |
| 2026-09-24 | graft (vLLM code) | `MambaManager.get_num_skipped_tokens` = -1 at step 0 (T6); CoW holds bypassed the packed refcount (T8) | clamp skip at 0; holds via `block_pool.retain` |

## Do not

- Use `cdiv` for both R-SWA gap ends.
- Treat HiSparse host history as prefix skip.
