# Recipe: `vllm/v1/core/prefix_cache_map.py`

| | |
|---|---|
| **Status** | **packed** (2026-09-18). Hash→id map + FA + mamba (page and hash-unit) + SWA walks. |
| **Gift** | **vLLM** |
| **Python** | `prefix_cache_map.py` (oracle). Callers: `BlockHashToBlockMap`, FA / Mamba / SlidingWindow `find_longest_cache_hit`. |
| **C++** | `csrc/kv_offload/prefix_cache.cpp` → `vllm._prefix_cache_C.PrefixHashMap` |
| **Oracle** | `PrefixHashMapPython` / `longest_fa_python` / `longest_mamba_python` |
| **Kill switch** | `VLLM_PREFIX_CACHE_CPP=0`. `VLLM_PREFIX_CACHE_CHECK=1` dual-runs. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_prefix_cache.sh` (g++-14, no nvcc, lab `sys.prefix`). |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_prefix_cache_map.py` (CPU). |

## Intent

A prefix-cache key is `(hash bytes, group)` → physical **ids** (append-only; first id wins). The sealed null id is never a hit. FA is a **chained** left-to-right walk: a miss means every later hash misses. Mamba is the **rightmost** checkpoint at page or hash-unit stride; leftover tokens are not a hit; earlier pages are null pads. SWA is the **rightmost contiguous window** (`need = cdiv(window-1, page)`, plus one if eagle). Unaligned hit cannot start a run. No full window → opening hit prefix from page 0. Then align; eagle pops one page.

Python SWA stopped walking once the window was found, so cached pages left of the run stayed null without a lookup. We fill `[0, run)` from the map (miss → pad). This is cache management — not a Python dict because `KVCacheBlock` still exists.

## When main updates this Python

- **Extend C++** if hash packing, chained-miss, mamba stride, SWA window/align/eagle, or null policy changes.
- **Stay Python** for events, `ref_cnt`, Request extra keys, `KVCacheBlock` objects, `reachable_block_mask`.
- Do not go back to `{hash: KVCacheBlock}` as the source of truth.

## Invariants

- Key = hash bytes + 4-byte big-endian group (same as `make_block_hash_with_group_id`).
- `null_id >= 0` cannot be inserted or returned as a hit.
- FA: `full_pages(max, page)` complete pages; miss stops. Fine-grained (`page % alignment == 0` and `alignment < page`) probes the partial last page high-to-low. Eagle drop then cover-trim (`need_pages`).
- Mamba search window = `full_pages(max, hash_stride)`. Stride is page, or hash-unit when fine-grained. T=32 / page=1568 → 0. T=3136 hit at page 1 → `[null, checkpoint]`. Fine: `block_idx = i * stride / page`.
- SWA `need = cdiv(window-1, page)` (+1 eagle). Leftover tokens are not a page. Left of the window is filled from the map.
- Joint groups: any group miss is a miss for that hash index.

## Complexities / traps

- Not `_C_cache_ops`. Stateful pybind class (multiple pools: GPU + CPU).
- TORCH_LIBRARY-only `.so` still needs `PYBIND11_MODULE`; this sidecar **is** the module.
- `BlockHashToBlockMap()` without a pool (unit tests) uses `null_id=-1` so id 0 can be a fake test block. Live `BlockPool` seals 0 after `take_null()` then constructs the map.
- Empty hashes tensor is `[0, 0]` uint8.
- Production 1.5.0 never imports this. CPU tests, no bounce.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | Python `{hash: KVCacheBlock}` + per-hash `get_cached_block` | packed ids + FA/mamba/SWA walks; SWA left-of-window fill |
| 2026-09-24 | graft | SWA walk diverged from vLLM intent (ledger T5a/T5b) | left of the window stays **null** (drop the 09-18 fill); eagle: keep the found run, pop, then align (align-before-pop only in the no-run fallback). See `progress-reports/2026-09-24-bug-ledger.md` |

## Do not

- Park the lookup in a dict because objects still exist.
- Search mamba with `need_pages(max)` (leftover is not a checkpoint).
- Unique-fill.
- Fill SWA pages left of the window from the map: they are never attended and pinning them drains the seat-sized draft pool (T5a, 2026-09-24).
- Align an SWA window run before the eagle pop: 5 → 4 → 3 → 0 lost every eagle-SWA hit at a hybrid boundary (T5b).
- Edit `BlockHashToBlockMap._cache` directly (tests included): lookups read the packed `_ids`. Use `insert` / `pop` / `clear()`.
