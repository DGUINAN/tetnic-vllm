# Recipe: `vllm/v1/core/kv_cache_coordinator.py`

| | |
|---|---|
| **Status** | **packed** (FA trim after reconcile + eagle fallback). Hash lookup / fixed-point stay Python. |
| **Gift** | vLLM |
| **Python** | `HybridKVCacheCoordinator.find_longest_cache_hit` FA trim |
| **C++** | packed with [kv_cache_pages.md](kv_cache_pages.md) `clip_cover_hit_counts` + `eagle_group_ids_fallback` |
| **Oracle** | `clip_cover_hit_counts_python` |

## Intent

After groups agree on a token endpoint `T`, full-attention **covers** `T` (`need_pages`), not prefix (`full_pages`). A fine-grained hit of 20 tokens with page 16 still occupies the partial last page. Silent `cdiv` + `del blks[n:]` on a short FA list claimed T with fewer pages.

Mamba is **not** trimmed here (null pads + one checkpoint). `retains_longer_hit` groups skip.

## When main updates this Python

- FA trim `cdiv` / `T // page` / one page for all groups: **extend cover clip**, then this caller.
- Fixed-point min-reduce across a handful of spec groups can stay a thin Python caller. **Hash lookup and the per-type prefix walk are C++** (cache management). See [prefix_cache_map.md](prefix_cache_map.md).
- Do not search mamba with `need_pages(max_length)` — a prefix-cache hit must land on an alignment boundary; leftover tokens are not a mamba hit. Covering is the LOAD/allocate integer.
- Eagle-group fallback is packed (`eagle_group_ids_fallback`). Never put Mamba in the unannotated fallback. `drop_eagle_checkpoint_block` stays Python: only drop mamba checkpoints when a **full-attention** group is the eagle group (not a draft-only SWA group).

## Invariants

- FA keep count = `need_pages(T, fa_page)`.
- FA must have those pages; id 0 is not a hit.
- Hybrid T=32, FA=16: keep 2. T=20, FA=16: keep 2 (prefix clip would keep 1).

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | FA trim `cdiv(hit_length, page)` | cover clip + FA-short / null CHECK |
| 2026-09-24 | graft | `can_allocate_on_pools` applied the GPU reserve unscaled to every pool (T9) | skip pools with need 0; scale reserve and watermark by `pool_n / cfg_n` |

## Do not

- Replace cover with `full_pages` (drops the fine-grained partial tail).
- Pack the hash-lookup fixed-point into this sidecar.
- Unique-fill.
- Apply a GPU-sized `reserved_blocks` to a small pool (draft slab, HiSparse host) or to a pool the request does not draw from (T9, 2026-09-24).
