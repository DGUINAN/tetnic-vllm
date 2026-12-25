# Recipe: `vllm/v1/simple_kv_offload/cuda_mem_ops.py`

| | |
|---|---|
| **Status** | **packed** with [copy_backend.md](copy_backend.md). |
| **Gift** | vLLM |
| **Python** | `cuda_mem_ops.py` (`build_params`, `copy_blocks`, `pin_tensor`) |
| **C++** | `torch.ops.vllm_kv_copy` |

`copy_blocks` / `build_params` are the walk. `pin_tensor` (`cudaHostRegister`) stays Python. ctypes batch is the kill-switch.

On a main pull that only retouches `copy_backend.py` thread plumbing: stay Python. On a pull that changes descriptor layout / `bpb` / access order: open [copy_backend.md](copy_backend.md) and extend C++.
