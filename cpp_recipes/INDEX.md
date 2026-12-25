# C++ recipes — parallel to the Python we pack

**Start:** `HOW.md`. **Template:** `_TEMPLATE.md`.
Direction: `../1cat_lab_cpp_core.md`. Review ledger: `../1cat_lab_c_review.md`.
Graft copy (git): `/opt/tetnic-vllm/cpp_recipes/`.

Maintaining this fork includes maintaining these files **with** the code.
A packed-Python or C++ change without a recipe/`INDEX.md` update is unfinished.

Filename = Python path under `vllm/` (or C++ path under `csrc/` /
`flash-attention-v100/`) with `.md` instead of `.py`/`.cpp`/`.cu`.

| Recipe | Python | C++ | Status | Gift |
|---|---|---|---|---|
| [dest_map](vllm/v1/simple_kv_offload/dest_map.md) | `vllm/v1/simple_kv_offload/dest_map.py` | `csrc/kv_offload/dest_map.cpp` `vllm_kv_offload.map_external_hits_to_dest` | **packed** | vLLM |
| [manager](vllm/v1/simple_kv_offload/manager.md) | `…/manager.py` `update_state_after_alloc` | dest_map + cover take / prefix STORE + admit | **packed** (walk + take/ready + admit) | vLLM |
| [store_admit](vllm/v1/simple_kv_offload/store_admit.md) | `store_admit.py` + lazy/eager STORE | `csrc/kv_offload/store_admit.cpp` `admit_store` | **packed** (null/U/in-flight/already) | vLLM |
| [flash_attn_v100](vllm/v1/attention/backends/flash_attn_v100.md) | `flash_attn_v100.py` + `flash_attn_interface.py` | `flash_v100_forward` | **packed** (scalar paged) | 1Cat |
| [flash_v100_forward](flash-attention-v100/kernel/flash_v100_forward.md) | same clipboard | `kernel/flash_v100_forward.cpp` | **packed** | 1Cat |
| [cache_kernels](csrc/libtorch_stable/cache_kernels.md) | `vllm/_custom_ops.py` | `_C_cache_ops` | **already-C++** (host checks patched; Sep 6 `.so` not rebuilt) | vLLM |
| [block_table](vllm/v1/worker/block_table.md) | `vllm/v1/worker/block_table.py` `compute_slot_mapping` | `csrc/kv_offload/slot_mapping_*.{cpp,cu}` `vllm_slot_mapping.compute_slot_mapping` | **packed** | vLLM |
| [gpu/block_table](vllm/v1/worker/gpu/block_table.md) | `vllm/v1/worker/gpu/block_table.py` grouped caller | same op, per group + `idx_mapping` | **packed** (wired) | vLLM |
| [copy_backend](vllm/v1/simple_kv_offload/copy_backend.md) | `copy_backend.py` + `cuda_mem_ops.copy_blocks` | `csrc/kv_offload/copy_blocks.cpp` `vllm_kv_copy.copy_blocks` | **packed** | vLLM |
| [cuda_mem_ops](vllm/v1/simple_kv_offload/cuda_mem_ops.md) | `cuda_mem_ops.py` | same op | **packed** (with copy_backend) | vLLM |
| [block_pool](vllm/v1/core/block_pool.md) | `vllm/v1/core/block_pool.py` + `block_pool_ids.py` | `csrc/kv_offload/block_pool.cpp` `vllm_block_pool` | **packed** (free-list + null seal + pin/release + `ids_after`) | vLLM |
| [kv_cache_pages](vllm/v1/core/kv_cache_pages.md) | `kv_cache_pages.py` + FA allocate + watermark + R-SWA gap + spec step + eagle flags | `csrc/kv_offload/kv_cache_pages.cpp` `vllm_kv_cache` | **packed** (prefix/cover + admit + watermark + rswa gap + spec_step_pages + eagle flags + page-class pool plan 2026-09-24) | vLLM |
| [kv_cache_manager](vllm/v1/core/kv_cache_manager.md) | `kv_cache_manager.py` | calls prefix clip + zeroing cover | **packed** (clip + zeroing end) | vLLM |
| [single_type_kv_cache_manager](vllm/v1/core/single_type_kv_cache_manager.md) | `single_type_kv_cache_manager.py` SWA/HiSparse/R-SWA | `need_pages` / `rswa_gap_blocks` | **packed** (remaining cover cdiv) | vLLM |
| [kv_cache_coordinator](vllm/v1/core/kv_cache_coordinator.md) | `kv_cache_coordinator.py` FA trim + eagle fallback | cover clip + `eagle_group_ids_fallback` | **packed** (FA trim + eagle fallback) | vLLM |
| [kv_cache_utils](vllm/v1/core/kv_cache_utils.md) | `get_kv_cache_groups` / eagle annotate / draft group_size | `eagle_group_flags` + `hybrid_group_pattern` | **packed** (eagle flags + draft group_size) | vLLM |
| [mamba_prefill](vllm/v1/core/sched/mamba_prefill.md) | `vllm/v1/core/sched/mamba_prefill.py` | `mamba_prefill_clip` + `mamba_align_pages_to_allocate` | **packed** (chunk-end + physical cap) | vLLM |
| [token_clip](vllm/v1/core/sched/token_clip.md) | `vllm/v1/core/sched/token_clip.py` | `clip_prefill_lookahead` + `clip_scheduled_tokens` + `draft_pad` | **packed** (MTP leftover + step budget + draft pad -1) | vLLM |
| [gdn_spec_state](vllm/v1/attention/backends/gdn_spec_state.md) | `gdn_spec_state.py` (1Cat `gdn_attn.py` gather/select/contract) | `vllm_kv_cache.gdn_*` | **packed** (selector + current-page gather) | vLLM |
| [walk_plan](vllm/v1/worker/gpu/spec_decode/dflash2/walk_plan.md) | `dflash2/walk_plan.py` (1Cat SM70 selector tail) | `vllm_kv_cache.dflash2_selector_walk_plan` + `dflash2_query_plan` + `dflash_sm70_scales` | **packed** (walk 6+tail, query 1+n, scales 32/256) | vLLM |
| [kv_core_pool](vllm/v1/core/kv_core_pool.md) | `block_pool.py` `BlockPool` + prefix walks | `csrc/kv_core/block_pool_core.h` + `prefix_index.h` + `hit_walk.h` (`vllm._kv_core_C`) | **packed** (S1; prod `VLLM_KV_CORE=1`) | vLLM |
| [kv_core_tables](vllm/v1/core/kv_core_tables.md) | single-type managers + coordinator free chain / hit lookup + page math | `csrc/kv_core/req_tables.h` + `page_calls.h` + `hybrid_lookup.h` | **packed** (S2/S5b; prod `VLLM_KV_CORE_TABLES=1`) | vLLM |
| [transfer_table](vllm/v1/simple_kv_offload/transfer_table.md) | host-tier transfer bookkeeping (`PyTransferTable`) | `csrc/kv_core/transfers.h` `TransferTable` | **packed** (S5c; `VLLM_KV_HOST_CORE=1`, not yet in prod) | vLLM |
| [prefix_cache_map](vllm/v1/core/prefix_cache_map.md) | `prefix_cache_map.py` + `BlockHashToBlockMap` | `csrc/kv_offload/prefix_cache.cpp` `PrefixHashMap` | **packed** (hash→id + FA/mamba/SWA walks) | vLLM |

| [flash-qla-sm70/gdn_decode](flash-qla-sm70/gdn_decode.md) | thin `fused_fwd.py` + `qwen_gdn_linear_attn.py` SM70 decode | `flash-qla-sm70/csrc/gdn_forward.cu` | **packed** (SM70 GDN decode sidecar) | 1Cat |
| [fp8 TurboMind](vllm/model_executor/layers/quantization/fp8.md) | `sm70_fp8_tm.py` + `Fp8LinearMethod` | copied 1Cat `_C` `fp8_sm70_*` | **packed** (dense W8A16, not QPN8) | 1Cat |

Statuses: **packed** (C++ is the walk) · **already-C++** (main/1Cat already compiled; we review/patch) · **planned** · **python-stays**.

When you pack a new file: add a row here, write the recipe, copy this tree into the graft, commit with the C++.
