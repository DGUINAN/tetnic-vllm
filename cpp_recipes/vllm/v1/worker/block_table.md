# Recipe: `vllm/v1/worker/block_table.py`

| | |
|---|---|
| **Status** | **packed** (2026-09-18). Graft C++ sidecar + Python oracle. |
| **Gift** | **vLLM** (integer slot state). |
| **Python** | `vllm/v1/worker/block_table.py` `compute_slot_mapping` (Triton kill-switch). Oracle: `vllm/v1/worker/slot_mapping.py` |
| **C++** | `csrc/kv_offload/slot_mapping_{cpu.cpp,cuda.cu,math.h}` → `vllm._slot_mapping_C` → `torch.ops.vllm_slot_mapping.compute_slot_mapping` |
| **Oracle** | `compute_slot_mapping_python` / `slot_for_position` |
| **Kill switch** | `VLLM_SLOT_MAPPING_CPP=0` (Triton). `VLLM_SLOT_MAPPING_CHECK=1` dual-runs vs Python on CPU. GPU D2H every step is `VLLM_SLOT_MAPPING_CHECK_GPU=1` (Cycle 49: ~19 tok/s). Leftover tests still dual-run. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_slot_mapping.sh` (g++-14, nvcc SM70, lab `sys.prefix` only). |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_slot_mapping.py` (CPU + leftover GPU0). |

Caller: `BlockTable.compute_slot_mapping` (lab-main `gpu_model_runner` / `InputBatch`). Mamba/GDN `SlotMappingMode.NONE` never calls the op. Row swap / `append_row` / `map_to_kernel_blocks` stay Python.

Sibling Python `vllm/v1/worker/gpu/block_table.py` is **wired** to this op (per group + `idx_mapping`). See [gpu/block_table.md](gpu/block_table.md).

## Intent

`slot = physical_block * kernel_page + offset`. Graph pad, non-local DCP tokens, and **OOB table columns** are `-1` so reshape does not write. Never treat an OOB column as physical 0.

This is the walk Triton (`other=0`) and in-tree `torch.ops._C.compute_slot_mapping_kernel_impl` skipped: no pad, no DCP, no hybrid `bpk`, no OOB bound. We did **not** wrap that `_C` op.

Hybrid Qwen3.5: attention page may be 1568 (KV page), not WMMA 16. Slot math uses the **KV/kernel page**, not `LOW_SMEM_PAGE_SIZE`. `kv_cache_block_size == kernel_page * blocks_per_kv_block` is `TORCH_CHECK`ed.

## When main updates this Python

- **Extend C++** if the token→slot formula, DCP interleave, hybrid `bpk`, pad `-1`, or OOB policy changes. Keep the oracle bit-exact. In-range C++ vs Triton must still match; OOB must still be `-1` (Triton will disagree — that is the point).
- **Stay Python** for row swap, `append_row` / `map_to_kernel_blocks`, request bookkeeping, `SlotMappingMode`, JIT warmup of the Triton fallback.
- If main grows a C++/Triton kernel: **read it** (`1cat_lab_c_review.md`) before replacing ours. Do not copy `other=0`.
- Do **not** use `_C.compute_slot_mapping_kernel_impl` as the GPU walk.

## Invariants

- `kernel_page > 0`. `kv_page == kernel_page * bpk`.
- `query_start_loc[0] == 0`. `qsl[-1]` is actual tokens and may be `< positions.numel()` (CUDA-graph leftover positions). CPU `TORCH_CHECK`s `qsl[-1] <= num_tokens`; CUDA trusts sizes.
- Pad `slot_mapping[actual:]` to `-1` from `qsl[-1]`, not from `positions.numel()`.
- Optional `idx_mapping` (int32 or int64): batch row → table row. None/empty = identity. OOB idx → `-1`.
- DCP: virtual block = `kv_page * world`; only local rank gets a real slot; local offset is the shard of that virtual block.
- OOB `col >= table_cols` → `-1`, not `table[0]` / phys 0.
- `slot < 0` → reshape must not write (already true in `reshape_and_cache_flash`).

## Complexities / traps

- **Not `_C_cache_ops` and not `_C.compute_slot_mapping_kernel_impl`.** Sidecar namespace `vllm_slot_mapping` until stable can rebuild. `.cpp` and `.cu` **must have different stems** (`slot_mapping_cpu.cpp` / `slot_mapping_cuda.cu`) or ninja emits two rules for `slot_mapping.o`.
- CUDA path is graph-safe: no host sync after launch. OOB is device `-1`, not `TORCH_CHECK` mid-capture.
- `VLLM_SLOT_MAPPING_CHECK=1` must not `.cpu()` the GPU result every decode step (hybrid launches per group). Cycle 49 CHECK-off recovered 173→**192** tok/s. GPU dual-run is leftover tests or `VLLM_SLOT_MAPPING_CHECK_GPU=1`.
- Lab and production venvs share the uv interpreter; gate builds on `sys.prefix`.
- `CppExtension`/`CUDAExtension` needs empty `PYBIND11_MODULE`.
- `.so` gitignored. Rebuild after a clean clone.
- `num_blocks_per_row` is still CPU numpy; unused columns inside the stride stay 0 and map to phys 0. Bound is **table width**, not allocated row length. Next increment: pass row lens.
- Production 1.5.0 never imports this module.
- GPU leftover-VRAM tests do not need a `:8000` bounce.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | Triton kernel + incomplete CPU `_C` impl | packed intent in sidecar; Triton is kill-switch; do not wrap `_C` |

## Do not

- Port Triton’s `other=0` or the CPU kernel’s missing pad/DCP/OOB.
- Assume page==16.
- Invent slots for `SlotMappingMode.NONE`.
- Rebuild production `_C` to house this.
