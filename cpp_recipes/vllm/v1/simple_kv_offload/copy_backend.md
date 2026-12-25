# Recipe: `vllm/v1/simple_kv_offload/copy_backend.py`

| | |
|---|---|
| **Status** | **packed** (2026-09-18). Pointer assembly + sidecar DMA. |
| **Gift** | **vLLM** |
| **Python** | `copy_backend.py` (thread/queue, ANY vs STREAM pick) + `cuda_mem_ops.py` (`copy_blocks`, `build_params`) + `disk_backend.py` (same `copy_blocks`) |
| **C++** | `csrc/kv_offload/copy_blocks.cpp` → `vllm._kv_offload_copy_C` → `torch.ops.vllm_kv_copy.{assemble_copy_ops,copy_blocks}` |
| **Oracle** | `assemble_copy_ops_python` |
| **Kill switch** | `VLLM_KV_OFFLOAD_CPP_COPY=0` (ctypes `cuMemcpyBatchAsync`). `VLLM_KV_OFFLOAD_COPY_CHECK=1` dual-runs assemble. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_kv_offload_copy.sh` (g++-14, lab `sys.prefix` only, `-lcuda`). |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_offload_copy.py` (CPU assemble + leftover GPU0). |

Thread/queue / events stay Python. `pin_tensor` stays Python. Older `v1/kv_offload/cpu/gpu_worker.py` still uses `_C_cache_ops.swap_blocks_batch` (already-C++); do not mix pointer math.

## Intent

`ptr = base + block_id * page_bytes` per layer, then memcpy that many bytes on the **current** CUDA stream. Loads: ANY (stable pinned host). Stores: STREAM (live KV, wait on compute). Empty is a no-op.

Dest-map already omitted the local prefix; this op copies the id lists it is given.

## When main updates this Python

- Pointer/stream assembly, page-byte math, id range: **extend C++**. Keep assemble oracle bit-exact.
- Thread/queue, event polling, `pin_tensor`, disk pwritev: stay Python.
- If main grows a C++ assembler: **read it** before replacing ours. Take stream-0 skip + fallback; do not take EngineDead-on-batch.
- ctypes `cuMemcpyBatchAsync` in this file is the kill-switch, not the walk.

## Invariants

- `page_bytes > 0`. `len(src_ids) == len(dst_ids)`.
- `0 <= id < num_blocks` per layer. Negative/huge ids must not wrap into pointers (Python uint64 did).
- Layer-major descriptors: `idx = layer * n + i` (same as numpy `bases[:,None] + ids * bpb`).
- Hybrid layers may have different `bpb` (FA vs mamba).
- Never batch on CUDA default stream handle 0 / `cudaStreamLegacy`. If batch fails, `cudaMemcpyAsync` loop. Reset `attrs_idx`/`fail_idx` per chunk.
- C++ DMAs on **current** stream (`swap_blocks_batch` contract). Callers must `with torch.cuda.stream(named)`.

## Complexities / traps

- **Not `_C_cache_ops`.** Sep 6 owns that library; 2.10 cannot rebuild it. Sidecar `vllm_kv_copy` until that wall moves; then this walk belongs next to `swap_blocks_batch`.
- Live simple_kv_offload was ctypes batch **without** stream-0 skip, id range, or fallback. Do not re-port that.
- `BatchMemcpyParams.src_nblocks` empty → ctypes path (HIP unit tests monkeypatch the ctypes fn). `build_params` always fills nblocks.
- Production named transfer stream already works; do not bounce `:8000`. Leftover-VRAM tests.
- `VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS` chunks. HIP path still dies on batch fail — not this box.
- `.so` gitignored. Gate builds on `sys.prefix`. Empty `PYBIND11_MODULE`.
- Disk backend also calls `copy_blocks`; it needs the same stream context.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | ctypes `copy_blocks` | packed assembly+DMA in sidecar; ctypes kill-switch |

## Do not

- Die on batch failure.
- Mix `simple_kv_offload` with `v1/kv_offload/cpu` group/chunk pointer math.
- Treat identity page 0→0 as proof; scramble ids and hybrid `bpb`.
