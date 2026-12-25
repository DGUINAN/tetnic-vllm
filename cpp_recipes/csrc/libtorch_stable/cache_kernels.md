# Recipe: `csrc/libtorch_stable/cache_kernels.cu`

| | |
|---|---|
| **Status** | **already-C++**. Host checks patched in **source**. Lab still loads Sep 6 `_C_stable_libtorch.abi3.so` until a 2.10-legal rebuild exists. |
| **Gift** | vLLM (and 1Cat: do not EngineDead on stream 0) |
| **Python** | `vllm/_custom_ops.py` (`reshape_and_cache_flash`, `swap_blocks`, `swap_blocks_batch`) |
| **C++** | graft + 1Cat `csrc/libtorch_stable/cache_kernels.cu` ops `torch.ops._C_cache_ops` |
| **Tests** | `tests_lab/test_cache_dma.py` leftover GPU0. Named stream batch PASS. Default stream 0 must **not** TORCH_CHECK-die. |

## Intent

Page DMA and slot writes are byte movement. Page length, mapping shape,
and NHD vs HND must be unskippable on the host. `cuMemcpyBatchAsync`
rejects CUDA default stream handle 0; fall through to `cudaMemcpyAsync`.

## When main updates this C++ / `_custom_ops.py`

- Take main’s DMA (batch + fallback). **Do not** take a TORCH_CHECK that
  kills the engine on stream 0 (1Cat 1.5.0 did; we undid it).
- New dtypes / MLA / nvfp4: read the device kernel before wrapping.
  Unread: `reshape_and_cache_flash` device FP8/HND, `copy_blocks*`,
  `concat_and_cache_mla*`, `convert_fp8`, gather.
- Python wrapper changes that only rename ops: stay Python.
- **Do not** add new ops to `_C_cache_ops` from a **second** `.so`
  while Sep 6 owns `TORCH_LIBRARY(_C_cache_ops)`. Dest-map used a
  sidecar namespace for that reason.

## Invariants

- `swap_blocks`: page length > 0, mapping `[n,2]`, src/dst byte size a
  multiple of page length, page indexes in range. Negative indexes must
  not wrap pointers.
- `reshape_and_cache_flash` NHD: `slot = block_idx * block_size + offset`.
  `block_size = size(1)` is page length **only for NHD**. HND would
  divide slots by head count — refuse. `slot < 0` is padding, no write.
  `slot_mapping.size(0) <= key.size(0)`.
- Batch: skip stream handle 0; if batch fails, loop `cudaMemcpyAsync`.
  Production `gpu_worker` uses a named transfer stream (ANY CPU→GPU,
  STREAM GPU→CPU).

## Complexities / traps

- Ops are `torch.ops._C_cache_ops`, not `torch.ops._C`. `dir()` on a
  lazy namespace can be empty while `hasattr` is True.
- Stable target is Torch **2.13–2.14** on stock main (`Tensor.layout()`).
  Lab stays 2.10 + copied 1Cat `.so`. Source patches ≠ running bytes
  until rebuild.
- Do not bounce production solely to pick up host-check patches.
- HIP `hipMemcpyBatchAsync` still TORCH_CHECKs (not this box). Chunk
  at 8192 descriptors on ROCm.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` + our host checks | stream 0 / page bounds / NHD | keep fallback; do not EngineDead |

## Do not

- Port die-on-batch.
- Treat named-stream PASS as proof the Sep 6 `.so` contains the new host
  checks (it does not, until rebuild).
