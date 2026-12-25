# Recipe: `vllm/v1/core/kv_core_tables.py` (C++ KV core S2 / S5b)

| | |
|---|---|
| **Status** | `packed` (S2.0 `8f42731fd6`, S2.1 deployed `f48849dc05`, S5b.1 deployed `b99c30cda2`) |
| **Gift** | vLLM |
| **Python** | `vllm/v1/core/single_type_kv_cache_manager.py` (FA, SWA, Mamba align managers), `kv_cache_coordinator.py` (`pop_blocks_for_free`, `find_longest_cache_hit`), page math in `kv_cache_pages.py` / `sched/mamba_prefill.py` |
| **C++** | `csrc/kv_core/req_tables.h` `RequestTables`, `page_calls.h` (page math via nanobind, ~0.2 µs vs ~20 µs torch op), `hybrid_lookup.h` (hybrid hit fixed point, GPU and host tiers) |
| **Oracle** | the Python managers and coordinator (kept permanently, DECISIONS A5) |
| **Kill switch** | `VLLM_KV_CORE_TABLES=1` (launch `KV_CORE_TABLES`, default 1; needs `VLLM_KV_CORE=1`) |
| **Shadow** | `VLLM_KV_CORE_TABLES_CHECK=1` (`_EVERY=N`), `VLLM_KV_CORE_LOOKUP_CHECK=1` |
| **Build** | as `kv_core_pool.md` |
| **Tests** | `tests_lab/test_kv_core_tables.py` (dual-run vs Python managers, 13 configs incl. retention 0/None/64), `tests_lab/test_kv_core_page_calls.py`; bench `tests_lab/bench_kv_core_hybrid.py` |

## Intent

Per-request block tables and the page math live next to the pool they draw
from, so allocation, free chains and hit lookups are one implementation.

## Invariants

Header `req_tables.h` (table layout, `num_cached = -1` = not running in the
group), `hybrid_lookup.h` (lengths only shrink → fixed point; Eagle groups
drop one unit per candidate; Mamba never drops). Ledger T6/T7 (page math in
one place), T19 (connector-loaded state page counted).

## When main updates this Python

- Manager semantics change (allocation, retention interval, CoW): update the
  oracle path first, extend the parity configs, then the core.
- A new attention type: the tables refuse it (scope check) until carried in.

## Complexities / traps

- Scope check includes `prefix_cache_retention_interval`; it was missed once
  and the tables silently stayed off in a lab boot.
- Shadow must translate `id(pool)`-keyed arguments (`pool_reserve`).
- Measured: scheduler KV work is <1% of a 40–250 ms prod step; this is
  correctness / one-implementation work, not tok/s.
