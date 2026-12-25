# Recipe: `vllm/v1/worker/gpu/block_table.py`

| | |
|---|---|
| **Status** | **packed** (wired 2026-09-18). Same C++ op as [block_table.md](../block_table.md). |
| **Gift** | vLLM |
| **Python** | `vllm/v1/worker/gpu/block_table.py` `BlockTables.compute_slot_mappings` |
| **C++** | `torch.ops.vllm_slot_mapping.compute_slot_mapping` per group. `idx_mapping` selects table rows. |
| **Oracle** | `compute_slot_mapping_python` / `table_row_index` |
| **Kill switch** | `VLLM_SLOT_MAPPING_CPP=0` (grouped Triton). `VLLM_SLOT_MAPPING_CHECK=1` dual-runs vs Python. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_slot_mapping.sh` |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_slot_mapping.py` (CPU + leftover GPU0; includes BlockTables DCP / disabled group / idx permute / OOB). |

Lab-main `gpu_model_runner` still uses `v1/worker/block_table.py`. This file is the gpu-worker `BlockTables` path (`gpu/model_runner.py`, speculators, PCP). Pointer-table gather stays Python.

## Intent

Same walk: `slot = phys * kernel_page + off`. Per KV-cache group, with optional `idx_mapping` (batch row → table row). Disabled groups (`slot_mapping_enabled=False`) write `-1` and do not call the op. Graph pad starts at `query_start_loc[-1]`, not `positions.numel()`. OOB column / OOB idx = `-1`, never physical 0.

Table already expands kernel-block ids on append (`bpk > 1`). Call C++ with `block_size=kernel`, `kv_cache_block_size=kv`, `blocks_per_kv_block=bpk`.

## When main updates this Python

- Slot formula / DCP / pad / OOB: extend the **existing** C++ (one op), then this caller follows.
- Pointer-table gather (`_gather_block_tables_kernel`): stay Python until that gather is the hot path we pack.
- Do not grow a second slot formula in Triton.

## Invariants

- One formula. No Triton `other=0`.
- `idx_mapping` int32 or int64; empty/None = identity. Out-of-range idx → `-1`.
- Pad from actual tokens (`qsl[-1]`) to the full slot row (CUDA-graph leftover positions must not keep stale slots).
- Disabled group: fill `-1`. Mamba/GDN state still uses the block table, not slots.

## Complexities / traps

- Per-group launch (hybrid is 2 groups). Not a grouped pointer-table C++ kernel.
- Pass the **full** slot row (`slot_mappings[g]`), not `[:num_tokens_padded]`, so pad covers the persistent tensor.
- Slice `query_start_loc` to `num_reqs+1` (`idx_mapping.shape[0]`). Some callers pass the full buffer.
- `idx_mapping` must be contiguous (1D slices are).
- Do not `index_select` table rows every step (CUDA-graph alloc). The op takes `idx_mapping`.
- Production 1.5.0 never imports this module.
- GPU leftover-VRAM tests do not need a `:8000` bounce.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | grouped Triton | packed; wired existing sidecar per group + `idx_mapping` |
| 2026-09-21 | vLLM `#56734` | dummy draft stale block-table rows | **rewrite.** C++ already PAD on `idx<0`. Triton kill-switch now PAD too. Dummy `idx_mapping.fill(-1)` on AR/MTP and DFlash dummy_run. |

## Do not

- Port Triton’s `other=0`.
- Allocate a gathered table for slot mapping.
- Invent slots for disabled groups.
- Assume page==16.
