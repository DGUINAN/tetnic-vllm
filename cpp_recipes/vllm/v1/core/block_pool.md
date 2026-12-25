# Recipe: `vllm/v1/core/block_pool.py`

| | |
|---|---|
| **Status** | **packed** (2026-09-18). Integer free-list + null seal + **ref_cnt pin/release** + free-queue `ids_after` cursor. Hash/events/`KVCacheBlock` objects stay Python. |
| **Gift** | **vLLM** |
| **Python** | `vllm/v1/core/block_pool.py` + oracle `vllm/v1/core/block_pool_ids.py` |
| **C++** | `csrc/kv_offload/block_pool.cpp` → `vllm._block_pool_C` → `torch.ops.vllm_block_pool` |
| **Oracle** | `BlockIdPoolPython` |
| **Kill switch** | `VLLM_BLOCK_POOL_CPP=0`. `VLLM_BLOCK_POOL_CHECK=1` dual-runs C++ vs oracle `get_all`. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_block_pool.sh` (g++-14, **no nvcc**, lab `sys.prefix` only). |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_block_pool_ids.py` (CPU, no bounce). |

Live `BlockPool` still uses `FreeKVCacheBlockQueue` for `KVCacheBlock` prev/next (prefix tests walk those links; `simple_kv_offload` uses `iter_blocks_after`). C++ runs **first** on an independent id list so “never hand out / reinsert id 0” cannot be skipped, then the Python queue; id lists must match.

## Intent

After `take_null()`, **block id 0 is sealed**. Dummy-run mamba writes go through the null block / table column 0. Allocating or re-inserting 0 as a real page corrupts the next owner. Double-insert and remove-of-not-in-list are bugs, not silent no-ops.

## When main updates this Python

- **Extend C++** if free-list order, null id, or membership CHECKs change.
- **Stay Python** for events, metrics, `unpin` watchers, `Request` extra keys, `KVCacheBlock` objects, `FreeKVCacheBlockQueue` object links (C++ `ids_after` is the lazy cursor walk).
- **Extend C++** if pin/release/`ref_cnt` rules change. Skipping pin during async LOAD is dest[0] class.
- **Prefix-cache hash map is C++** (ids). See [prefix_cache_map.md](prefix_cache_map.md). Not a `python-stays` family.
- Do **not** unique-fill. Do **not** port 1Cat `scheduler.py`.

## Invariants

- Initial order is `0..n-1`. `take_null()` pops **0** and seals it.
- After seal: pop / append / prepend / remove / `get_all` of id 0 is `TORCH_CHECK`.
- `n > 0`. Ids in `[0, n)`. Fake head=`n`, tail=`n+1` never returned.
- Insert of an id already in the list / remove of an id not in the list → `TORCH_CHECK`.
- The same id twice in one insert call → `TORCH_CHECK` with the list unchanged (2026-09-25, review B3: it passed the membership check and linked to itself).
- `num_free` matches the walked list.
- After rest: non-null `ref==0` iff on the free list. `pin` of null / `release` of ref 0 is `TORCH_CHECK`.
- `pin` of a free id unlinks it then `ref++`. `pin` after `popleft` (ref 0, already unlinked) is first ownership (`get_new_blocks`).
- `release` returns ids that hit `ref==0`; Python prepends unhashed (LIFO) and appends hashed (FIFO). C++ does not guess hash.
- Lazy STORE cursor is a free-list id. Stale (`ref>0` or not in list) restarts at head. `ids_after(cursor, limit)` does not yield the cursor.

## Complexities / traps

- **Not `_C_cache_ops`.** Sidecar `vllm_block_pool`. Host-only.
- A TORCH op with **no tensor arguments** does not dispatch (no CPU kernel). Initial 0..n-1 chain is built in Python; C++ only mutates.
- `CppExtension` needs empty `PYBIND11_MODULE`.
- Lab vs production: gate builds on `sys.prefix`.
- `.so` gitignored. Production 1.5.0 never imports this module.
- CPU tests, no `:8000` bounce.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | Python `FreeKVCacheBlockQueue` + `BlockPool` null pop | packed integer list + null seal; object links stay Python |
| 2026-09-18 | `f730a93` | `touch` / `free_blocks` / lazy cursor still Python objects | packed `pin`/`release`/`ids_after`; hash-vs-LIFO insert stays Python |
| 2026-09-19 | Cycle 5 `e342ba0` | lazy STORE on 27B EngineCore | `ids_after` walked the GPU free queue; dest-map LOAD 1568; dual-check quiet |
| 2026-09-24 | graft (vLLM CoW code) | CoW holds bumped `ref_cnt` directly, bypassing the packed id-pool refcount (T8) | `BlockPool.retain()` pins in the id pool too; `BlockHashToBlockMap.clear()` clears `_cache` and `_ids` |

## Do not

- Hand out id 0 as a real page.
- Assume `deque` is enough (no O(1) middle remove, no null seal).
- Rebuild production `_C` to house this.
- Touch `KVCacheBlock.ref_cnt` outside `BlockPool`: use `touch` (hit), `retain` (extra hold), `free_blocks`. A bypass lets C++ reach ref 0 while Python still holds the block (T8, 2026-09-24).
