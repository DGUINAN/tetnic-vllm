# Recipe: `vllm/v1/simple_kv_offload/transfer_table.py` (C++ KV core S5c)

| | |
|---|---|
| **Status** | `packed` (table `417bd54d51`/`ffeae983a2`; wired into the manager 2026-09-27; off in prod until a lab window) |
| **Gift** | vLLM |
| **Python** | `PyTransferTable` (oracle; the manager's former inline bookkeeping) |
| **C++** | `csrc/kv_core/transfers.h` `TransferTable` (pins through the `BlockPoolCore`s) |
| **Oracle** | `PyTransferTable` |
| **Kill switch** | `VLLM_KV_HOST_CORE=1` selects C++ when both tiers are `CoreBlockPool`s without a metrics collector (else warns and uses Python) |
| **Build** | as `../core/kv_core_pool.md` |
| **Tests** | `tests_lab/test_transfer_table.py` (dual-run parity, random op streams incl. sync snapshots, pool refs + free-list order compared after every op, 2 planted snapshot mutations); `tests/v1/simple_kv_offload` with `VLLM_KV_CORE=1 VLLM_KV_HOST_CORE=1` (fixtures follow `VLLM_KV_CORE`) |

## Intent

Header X1–X5: a transfer pins both ends until done; a store event completes
after `world_size` reports summed over steps and is handed back once;
`reset` abandons in-flight stores; a finished request with blocks still being
stored is held and handed back once (T15); a GPU block is in at most one
store in flight. X6 (S5d, 2026-10-03): a sync preemption snapshot is a
store event whose GPU side is not pinned (copied before the block can be
reused); only the host side is held and released.

## Manager contract

Block *selection* and key registration stay in `manager.py`; every pin,
event and hold goes through the table. Ids are global (`tier_pools`), so
scheduler pool ids are converted before `finish` (T21).

## Complexities / traps

- nanobind wants a sequence: pass `list(dict.items())`, not the view.
- A completed store reported again in the same batch must be ignored
  (fixed `ffeae983a2`).
- Snapshot events share the store event counter; the worker reports them
  from a separate event list (its store-list high-water mark assumes FIFO
  completion, which a GPU-ordered snapshot copy does not keep). The manager
  registers them from keys captured at staging, never from the GPU block.

## Do not

- Do not keep per-request store-event maps in the manager; the hold works per block.
