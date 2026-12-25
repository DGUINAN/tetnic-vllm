# Recipe: `vllm/v1/simple_kv_offload/dest_map.py`

| | |
|---|---|
| **Status** | **packed** (2026-09-18). Graft `45dc323` + Python oracle `8c8ef35`. |
| **Gift** | **vLLM** (paging policy). Not a 1Cat `offloading/scheduler.py` port. |
| **Python** | `/opt/tetnic-vllm/vllm/v1/simple_kv_offload/dest_map.py` |
| **C++** | `csrc/kv_offload/dest_map.cpp` → `vllm._kv_offload_dest_C` → `torch.ops.vllm_kv_offload.map_external_hits_to_dest` |
| **Oracle** | `map_external_hits_to_dest_python` |
| **Kill switch** | `VLLM_KV_OFFLOAD_CPP_DEST_MAP=0` (Python walk). `VLLM_KV_OFFLOAD_DEST_MAP_CHECK=1` dual-runs and asserts. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_kv_offload_dest.sh` (g++-14, **no nvcc**, lab `sys.prefix` only). |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_offload_dest_map.py` (CPU, no bounce). |

Caller: `manager.py` `update_state_after_alloc`. Touch/`BlockPool.pin` stays Python.

## Intent

First-fresh per group is `computed_tokens // group_page`. Prefix
`dest[0:first_fresh)` is already local GPU. **Never DMA into it.**
Null (mamba / SWA pad) is skipped. Dest past the GPU table is a bug,
not a wrap.

This is the walk 1Cat dest[0] U skipped. Hybrid groups may have
different page lengths (FA=16 vs mamba=1568). Lab-main currently
forces attention page == mamba page (1568); the walk still uses the
**per-group** page so a later 16-vs-1568 split is not a silent dest[0]
hit. Example: computed=1568, FA page=16, mamba page=1568 → first-fresh
**98 and 1**.

## When main updates this Python

- **Extend C++** if the dest walk changes (alignment, null meaning,
  per-group page, CSR packing). Keep the oracle test bit-exact.
- **Stay Python** for pin/touch, event ids, logging, connector wiring
  (`manager.py` around the call).
- Do **not** graft 1Cat `scheduler.py` unique-fill / dump-then-live
  onto this op.

## Invariants

- `group_page > 0`. `computed >= 0`. Integer division toward 0 (same
  as Python `//` for non-negative).
- `dest = first_fresh + i` where `i` is the CPU-hit index **including
  nulls**. Nulls consume dest slots; they are not packed away.
- Empty groups do not shift later groups (CSR offsets).
- OOB: `TORCH_CHECK` with `group`, `dest`, `table_len`, `first_fresh`,
  `page`, `computed`. Python wrapper maps that message to `IndexError`.

## Complexities / traps

- **Not `_C_cache_ops`.** Sep 6 `_C_stable_libtorch` already owns
  `TORCH_LIBRARY(_C_cache_ops)`. A second `.so` registering that
  library can break DMA. Torch 2.10 cannot rebuild stable
  (`Tensor.layout()`). Sidecar namespace `vllm_kv_offload` until that
  wall moves; then this walk belongs **next to `swap_blocks`**.
- Host-only. Scheduler-side CPU tensors. Do not pass CUDA ids.
- `CppExtension` needs `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}`
  even when ops are `TORCH_LIBRARY` (or there is no `PyInit_*`).
- Lab and production venvs share the same uv **interpreter** binary.
  Gate builds on `sys.prefix`, not `readlink` of `python`.
- `.so` is gitignored (`*.so`). Rebuild after a clean clone.
- Production 1.5.0 never imports this module (different tree, no
  `dest_map.py`).

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | graft `f730a93` + our extract | new file (walk taken out of `manager.py`) | packed |

## Do not

- Rebuild production `_C_stable_libtorch` to house this.
- Treat identity tables as proof (this op has no KV bytes; proof is
  dest id lists vs oracle, including hybrid pages and OOB).
- Unique-fill.
