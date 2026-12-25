# Recipe: `vllm/v1/simple_kv_offload/manager.py`

| | |
|---|---|
| **Status** | **packed** dest walk + LOAD take / STORE ready + STORE admission + **pin/release** + lazy `ids_after` cursor. Event payloads / Request extras still Python. |
| **Gift** | vLLM |
| **Python** | `vllm/v1/simple_kv_offload/manager.py` (`SimpleCPUOffloadScheduler`) |
| **C++** | dest walk → [dest_map.md](dest_map.md). LOAD take / STORE ready → [kv_cache_pages.md](../core/kv_cache_pages.md). STORE admit → [store_admit.md](store_admit.md). pin/cursor → [block_pool.md](../core/block_pool.md). |
| **Oracle** | dest_map Python + `clip_cover_hit_counts_python` / `full_pages` |

## Intent

`update_state_after_alloc` places CPU hits onto GPU dest pages at
first-fresh, then pins for async load. The **placement** and the
**per-group take/store counts** are integer state that EngineDeads if
skipped. The **pin/event/connector** shell is not.

LOAD take **covers** `num_external_tokens` (`need_pages`). STORE ready
is **prefix** (`full_pages` after store alignment): a partial last page
is not hash-complete. Python used anonymous `cdiv` for take and `//`
for ready — same hole as coordinator FA trim.

## When main updates this Python

Open this recipe **and** `dest_map.md`.

- If `update_state_after_alloc` changes how `gpu_ext_start` /
  `num_computed_tokens` / dest placement / null skip work: that is a
  **dest_map** change. Per-group **how many** CPU pages to take is
  **cover clip**. STORE `aligned_tokens // page` is **full_pages**.
- Lazy/eager **which pages may copy**: [store_admit.md](store_admit.md). Do not leave in-flight untracked on lazy.
- If main adds a new offload mode (disk, events): stay Python until the
  new integer walk is identified.
- Do not copy 1Cat `offloading/scheduler.py` (dump-then-live, unique-fill,
  `tokens_local` clamp) onto main’s manager.

## Invariants

- External loads start on a **scheduler-block** boundary
  (`computed % scheduler_block_size == 0`). Per-group first-fresh is
  still `computed // group_page` (LCM vs group page can differ).
- `num_external_tokens % hash_block_size == 0`.
- Pending CPU hit must exist; else skip load and warn. Extra pending
  with `num_external_tokens==0`: release pin, do not load.
- LOAD take: FA must cover `need_pages`; mamba may be short. Hybrid
  T=32 / mamba 1568 → take **2 and 1**, not 2 and 0.
- STORE ready: `full_pages(aligned_tokens, group_page)`. Do not store
  a partial last page.
- A finished request whose stored-group blocks are still in a STORE is
  **held** (`request_finished_all_groups` returns True) and handed back
  through `finished_sending` after its last store event, so the scheduler
  frees it once, tail-first. Never free around store pins: releasing a pin
  re-queues at the MRU end and evicts the prompt head first (T15).
- Hunt photos stay on **production 1Cat**, not this file.

## Complexities / traps

- Lab-main paging is **this** connector (`SimpleCPUOffloadConnector`),
  not 1Cat `distributed/.../offloading/scheduler.py`.
- Two offload stacks exist in the graft: `v1/simple_kv_offload/`
  (what lab-main probe used) and `v1/kv_offload/cpu/` (older native).
  Pack **simple_kv_offload** unless a pull moves the live connector.
- `group_block_sizes` is FA vs mamba vs SWA. Do not assume page==16.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | live lab-main path | dest walk extracted and packed |
| 2026-09-18 | `f730a93` | LOAD `cdiv` / STORE `//` | cover take + prefix ready; FA-short CHECK |
| 2026-09-18 | `f730a93` | lazy STORE skipped in-flight | packed admit; lazy records in-flight |
| 2026-09-19 | Cycle 5 `e342ba0` | lazy `ids_after` on 27B | `mode=lazy`; unique burst then dest-map LOAD 1568 |
| 2026-09-21 | vLLM `#56810` | skip non-prefix-cacheable groups | **rewrite.** STORE/LOAD/lazy watermark only `prefix_cacheable_group_ids`. Scratch has no hash. Mamba stays cacheable. |
| 2026-09-24 | graft | Offload assumed one GPU id space: flat pairs copied across every region; `_derive_cpu_config` sized from `tensors[0]` (45,245 vs worker 550). Page-class pools make >1 pool (T2). | **Guard**: SimpleCPUOffload raises on >1 backing. Per-pool host tier (transfer lists keyed by backing, CPU pool per backing, scheduler==worker CPU block assert) is phase 3 of `progress-reports/2026-09-24-kv-seat-proposal.md`. |
| 2026-09-24 | graft | Phase 3 (`b1ef7c9f45`): multi-pool refusal replaced | The host tier mirrors one transfer pool (FA+GDN). Draft `enable_kv_transfer=False`, rebuilt by re-prefilling a `cover(window-1)+1`-page tail after a host hit. `restrict_hit_lookup` keeps non-transfer groups from vetoing. CPU blocks are sized from the transfer pool. The worker registers transfer-pool regions only. |

## Do not

- Graft 1Cat scheduler onto main.
- Unique-fill.
- Copy a flat block id across regions of more than one GPU pool, or size the CPU tier from `kv_cache_tensors[0]` (T2, 2026-09-24).
