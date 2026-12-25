# Recipe: `vllm/v1/core/kv_cache_utils.py`

| | |
|---|---|
| **Status** | **packed** (`hybrid_group_pattern`, `eagle_group_flags`). Warning / group objects stay Python. Prefix walks already packed. |
| **Gift** | vLLM |
| **Python** | `get_kv_cache_groups` `_annotate_eagle_groups` `_warn_if_unannotated_eagle_mamba` `_get_kv_cache_groups_uniform_page_size` `_get_packed_kv_cache_groups` |
| **C++** | `hybrid_group_pattern` + `eagle_group_flags` in [kv_cache_pages.md](kv_cache_pages.md) `vllm_kv_cache`. Coordinator fallback: `eagle_group_ids_fallback`. Hash lookup: [prefix_cache_map.md](prefix_cache_map.md). |
| **Oracle** | `eagle_group_flags_python` / `hybrid_group_pattern_python` |
| **Kill switch** | `VLLM_KV_CACHE_PAGES_CPP=0`. `VLLM_KV_CACHE_PAGES_CHECK=1` dual-runs. |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_kv_cache_pages.py` and `-m pytest tests/v1/core/test_kv_cache_utils.py -k eagle -q` (CPU) |

## Intent

Flag the KV group that holds **drafter** attention so prefix consumers do not fall back to treating every group (including Mamba) as Eagle. Mamba flagged as Eagle widens align-mode checkpoint lookup to two chunks the backend never produces, **zeroing every prefix hit**.

Marker: `non_causal_multi_token_decode` on `FullAttentionSpec` / `SlidingWindowSpec` (not only MLA). DFlash2 on this pack is five SWA layers, head_dim 128. DSpark is MLA. Same getattr in `_annotate_eagle_groups`.

## When main updates this Python

- **Pack** group construction, draft-excluded `group_size`, `is_eagle_group`.
  Cycle 8 LCM 3296 is a grouping integer, not a kernel.
- If the marker moves off the spec, keep a spec-driven tag — do not key off a model version for DFlash. Do not park this as python-stays.
- Do not pack this into prefix C++. The C++ walk already takes `drop_eagle_block` from Python.
- Warning (`_warn_if_unannotated_eagle_mamba`) stays Python.

## B24 host offload covers max_model_len

`_check_enough_kv_cache_memory` assumed every `max_model_len` page stays on GPU. 1Cat 262k is GPU working set + 128 GiB native host. Cycle 52 died (need 6.04 GiB, had 4.24). Cycle 55 util 0.90 got 6.46 then CUDA OOM 2 GiB during graphs. Cycle 56 still raised because `get_kv_cache_configs` calls the check without `host_offload_bytes` — pass `_host_offload_bytes` at **both** call sites. Kill `VLLM_KV_OFFLOAD_COVER_MAX_LEN=0`. Tests: `tests/v1/engine/test_init_error_messaging.py`.

## Invariants

- Mamba groups are never `is_eagle_group`. Marker+mamba is `TORCH_CHECK`.
- Unannotated eagle + mamba present → warning (Cycle 7b). Annotate does **not** apply the coordinator fallback; that is a later op.
- DFlash SWA with the marker → that group flagged, mamba not, no warning.
- Draft-marked buckets do **not** set hybrid `group_size` / packed repeats. Cycle 8: 5 SWA → group_size 5 → LCM 3296. Target pattern stays the FA/mamba n:1; draft is one extra group.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-19 | graft | Cycle 7b 0% accept + prefix 0; marker was MLA-only | extend marker to FA/SWA; DFlash sets it via `is_dflash_draft_attn` |
| 2026-09-20 | graft | annotate still Python | packed `eagle_group_flags`; mamba+marker CHECK |
| 2026-09-24 | graft | B27 slabs: one backing per group; capacity math needed a resolved layout; per-layer page sizes misclassed one-group models | page-class pools (`_page_class_keys`, `_plan_page_class_pools` → packed op); independent = more than one class across groups; `_layout_if_resolved` for capacity math; layerless PP groups join a class. See `progress-reports/2026-09-24-bug-ledger.md` and `vllm/v1/core/INDEPENDENT_KV_SLABS.md` |

## Do not

- Flag Mamba as eagle "to be safe".
- Unique-fill.
- Give same-page groups separate backings: FA and GDN share bytes per block and must share one pool, or a second request never gets a GDN block (KV seat, 2026-09-24).
- Call `get_resolved_kv_cache_layout()` in capacity math; use `_layout_if_resolved()` (T3).
