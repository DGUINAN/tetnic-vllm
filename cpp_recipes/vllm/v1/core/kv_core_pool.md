# Recipe: `vllm/v1/core/kv_core_pool.py` (C++ KV core S1)

| | |
|---|---|
| **Status** | `packed` (deployed `df2136df41`, 2026-09-26) |
| **Gift** | vLLM |
| **Python** | `vllm/v1/core/block_pool.py` `BlockPool` (oracle), face `vllm/v1/core/kv_core_pool.py` `CoreBlockPool` |
| **C++** | `csrc/kv_core/block_pool_core.h` `BlockPoolCore`, `prefix_index.h` `PrefixIndex` (`tsl::robin_map`), `hit_walk.h` (FA / Mamba / SWA hit walks); nanobind module `vllm._kv_core_C` (`bindings.cpp`) |
| **Oracle** | `BlockPool` + `vllm/v1/core/prefix_cache_map.py` walks |
| **Kill switch** | `VLLM_KV_CORE=1` (launch `KV_CORE`, default 1; `0` = Python pool) |
| **Shadow** | `VLLM_KV_CORE_CHECK=1` (`VLLM_KV_CORE_CHECK_EVERY=N`): Python pool runs alongside, raises `KvCoreDesync` |
| **Build** | `python csrc/kv_core/setup_kv_core.py build_ext --inplace --force` (gcc-14; `--force`: header edits are not tracked) |
| **Tests** | `tests_lab/test_kv_core_pool.py`, `tests_lab/test_kv_core_walks.py`, `tests/v1/core` with `VLLM_KV_CORE=1`; bench `tests_lab/bench_kv_core_pool.py` |

## Intent

One pool per backing owns refcounts, the eviction list and the prefix index;
Python blocks are views (`_CoreBlock.ref_cnt` reads the core, writes raise).

## Invariants

Header `block_pool_core.h` invariants (null block sealed; each block held xor
free; free-list order = eviction order, tail-first chain free), `prefix_index.h`
(a key maps to one or more blocks, first cached wins; evicting a block drops
every key on it). Ledger T14/T15 are encoded here.

## When main updates this Python

- `BlockPool` / `FreeKVCacheBlockQueue` behaviour change: diff it against the
  oracle first, then carry the intent into the core; parity test must pass.
- New cache-event or metrics hooks: stay in the Python face.

## Complexities / traps

- The older packed id mirror (`_id_pool`, torch ops, ~64 µs/call) is retired by S1b.
- Pools with a KV metrics collector are fine here, but the host-tier C++
  transfer table refuses them (`transfer_table.core_table_unsupported`).

## Do not

- Do not write `ref_cnt` on a core block from Python; go through the pool.
