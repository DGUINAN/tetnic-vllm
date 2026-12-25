# Recipe: `vllm/v1/core/kv_cache_pages.py`

| | |
|---|---|
| **Status** | **packed**. Cover clip + full_pages vec + **pages_to_allocate** + **rswa_gap_blocks** + **spec_step_pages** + **hybrid_group_pattern** + **hybrid_unify_max_page** + **eagle_group_flags** + **eagle_group_ids_fallback** + **eagle_drop_mamba_checkpoint** + **dflash2_gdn_chain_parent_ids** + **grouped_verify_tile_plan** + **gdn_spec_state** + **dflash2_selector_walk_plan** + **dflash2_query_plan** + **dflash_sm70_scales**. |
| **Gift** | **vLLM** |
| **Python** | `vllm/v1/core/kv_cache_pages.py` (oracle). Callers: `truncate_computed_blocks` (prefix), coordinator FA trim + LOAD take (cover), STORE ready (`full_pages`), FA `pages_to_allocate`, scheduler `mamba_prefill_clip`, R-SWA gap, SWA/HiSparse cover `need_pages`, zeroing end, `spec_step_pages`, warmup/mamba running-state cover. |
| **C++** | `csrc/kv_offload/kv_cache_pages.cpp` + `page_math.h` → `vllm._kv_cache_pages_C` → `torch.ops.vllm_kv_cache` |
| **Oracle** | `full_pages` / `need_pages` / `clip_*_python` / `pages_to_allocate_python` / `mamba_prefill_clip_python` / `rswa_gap_blocks_python` / `spec_step_pages_python` |
| **Kill switch** | `VLLM_KV_CACHE_PAGES_CPP=0`. `VLLM_KV_CACHE_PAGES_CHECK=1` dual-runs. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_kv_cache_pages.sh` (g++-14, no nvcc, lab `sys.prefix`). |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_kv_cache_pages.py` (CPU). |

## Intent

A token count T is **not** `len(blocks) * one_block_size`, and **not** one `cdiv`. Each KV-cache group has its own page.

- Prefix / first-fresh / STORE ready: `full_pages = T // page`. Leftover tokens are not a hit (`full_pages(20, 16) = 1`).
- Cover (allocate, coordinator FA trim, LOAD take): `need_pages = ceil(T / page)`. A partial last page still occupies a dest slot (`need_pages(20, 16) = 2`).
- **Admission** (`pages_to_allocate`): how many free-list pages this request will consume this step. Cover T, minus held/skipped, plus prefix hits still free (touch takes them), plus one CoW if the local hit ends mid-page. Under-count is mid-prefill OOM / #39734; over-count refuses work that fits. Mamba **align** physical-cap is a different integer — not this op.
- **Watermark** (`can_allocate_pages`): waiting/preempted join a non-empty batch only if `free - reserved >= need + watermark`. Running passes watermark=0. Skipping watermark is the other half of #39734.
- **R-SWA gap** (`rswa_gap_blocks`): `[first, last)` mix. `first = need_pages(prompt)` (first block fully after the prompt). `last = full_pages(max(prompt, processed-window))` (exclusive window start). Prefix for first frees a partial prompt page; cover for last frees a page still in the window.

Python `truncate_computed_blocks` required `T % page == 0` for every group, so hybrid FA=16 / mamba=1568 with T=32 **asserted**. Coordinator FA trim and LOAD take used anonymous `cdiv` (cover) with a silent short slice. We name the integer and CHECK FA coverage. Mamba may be short (external hit can supply the tail). FA null id 0 is not a hit. Mamba/SWA null pads are structure (keep them; dest_map skips DMA).

Same prefix integer as dest_map first-fresh (`T // page`).

## When main updates this Python

- **Extend C++** if full vs need, null-id policy, or allow_short (mamba pads) changes.
- **Stay Python** for hash lookup, Request, coordinator fixed-point loop, events.
- Do not go back to `len(blocks) * block_size` or one `cdiv` for both integers.
- **Extend C++** if FA admission (held / skip / evictable / CoW) changes.
- **Extend C++** if hybrid grouping (`hybrid_group_pattern`) changes: draft
  buckets must not set `group_size`. From
  `vllm/v1/core/kv_cache_utils.py` `_get_kv_cache_groups_uniform_page_size`.
- **`hybrid_unify_max_page` is wired** from `unify_kv_cache_spec_page_size`
  (B27). Draft must not raise target page bytes. Independent LBNHC slabs.
  `N_g = C * needed_g`. Never zip-same-N, never pad SWA to FA N, never
  BLHNC env. Block ids / dummy / warmup / dest-map / zeroer are **per slab**.
  Decision: `vllm/v1/core/INDEPENDENT_KV_SLABS.md`.
  Essence: `progress-reports/2026-09-21-lessons.md`.
- **Extend C++** if eagle annotate (`eagle_group_flags`) or coordinator
  fallback (`eagle_group_ids_fallback`) changes: mamba is never eagle.
- **Extend C++** if GDN spec classification (`gdn_common_spec_plan`) changes:
  one mask+counts object, 48 layers borrow it. State ids stay per-group.
  Hot path is `gdn_common_spec_plan_from_tensors` (CPU int32 in, byte mask +
  i64 counts out). Do not round-trip `.tolist()` / `torch.tensor(list(...))`
  every decode step. List API is tests/oracle only.
- **Extend C++** if sequential DFlash2 GDN parent ids change: one chain
  row, copied across requests (`dflash2_gdn_chain_parent_ids_tensor`).
  Do not nested-loop N identical Python lists.

## Invariants

- `page > 0`, `tokens >= 0`.
- `full_pages = tokens / page`. `need_pages = tokens/page + (tokens%page != 0)` (no `tokens+page-1` overflow).
- FA (`allow_short=0`): `have >= n` or `IndexError` / `TORCH_CHECK`. Kept ids must not be `null_id` (default 0).
- Mamba (`allow_short=1`): `n = min(n, have)`. Null pads are kept (structure).
- Hybrid prefix T=1568 → **98 and 1**. T=32 → **2 and 0**. Cover T=32 → **2 and 1**. T=20 page=16 → prefix **1**, cover **2**.

## Complexities / traps

- Not `_C_cache_ops`. Sidecar `vllm_kv_cache`.
- Coordinator FA trim and LOAD take use **cover** (`clip_cover_hit_counts`). `truncate_computed_blocks` and STORE ready use **prefix** (`full_pages`). Hash lookup stays Python.
- Do not assume T is a multiple of every group page.
- Lab-main currently forces attention page == mamba page (1568). The walk still uses **per-group** page so a later 16-vs-1568 split is not a silent dest[0].
- Empty `ids` tensor: `torch.tensor([], dtype=int64)` not default float.
- Production 1.5.0 never imports this. CPU tests, no bounce.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | `truncate_computed_blocks` asserts T%page==0 per group | packed intent; drop the all-groups alignment assert |
| 2026-09-18 | `f730a93` | coordinator FA trim + LOAD `cdiv`; STORE `//` | named cover vs prefix; FA-short CHECK; mamba null pads kept |
| 2026-09-18 | `f730a93` | FA `get_num_blocks_to_allocate` still `cdiv` + object walk | packed `pages_to_allocate`; skip is `full_pages`; CoW + evictable named |
| 2026-09-18 | `f730a93` | allocate_slots watermark + reserved | packed `can_allocate_pages`; running watermark=0 |
| 2026-09-19 | `f730a93` | remaining SWA/HiSparse/zeroing `cdiv` | cover → `need_pages`; aligned HiSparse import → `full_pages`; packed `rswa_gap_blocks` |
| 2026-09-19 | `f730a93` | `_spec_decode_step_blocks` still `cdiv(1+spec+lookahead)` | packed `spec_step_pages`; +1 is sampled token; 0 spec → 0 without looking at page |
| 2026-09-20 | graft | `_annotate_eagle_groups` / coordinator fallback still Python | packed `eagle_group_flags` + `eagle_group_ids_fallback`; mamba never eagle |
| 2026-09-24 | graft | KV seat: `N_g = C*needed_g` pinned every slab to one request | packed `plan_page_class_pools` (oracle `plan_page_class_pools_python`): per page class, bounded = `max(needed, seats*seat)`, growing classes split the rest, overshoot returned. Overflow-checked. `mamba_align_pages_to_allocate` clamps new pages at 0 (T7). See `progress-reports/2026-09-24-bug-ledger.md` |

## Do not

- Translate `assert T % page == 0` or one `cdiv` for both integers.
- Treat mamba null pads as FA illegal hits.
- Treat identity tables as proof; hybrid 16 vs 1568, leftover T=20, and id 0 are the proof.
- Unique-fill.
- Fold mamba-align's 1+CoW+checkpoint physical cap into `pages_to_allocate`.
- Use one `cdiv` for both R-SWA gap ends, or reuse FA `pages_to_allocate` skip (`full_pages`) as HiSparse host held (host pads are **cover**).
- Return a negative page need from any allocate count: `can_allocate_pages` CHECKs `>= 0` and EngineCore dies (T6/T7, 2026-09-24). Clamp at the source.
- Size pools as C copies of one max-len request, or hide an overshoot of the KV budget (T1).
