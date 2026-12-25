# Recipe: SM70 TurboMind FP8 W8A16 dense

| | |
|---|---|
| **Status** | **packed** (thin Python over copied 1Cat `_C`). Not QPN8. |
| **Gift** | **1Cat** kernels already in lab `_C`; graft dispatch is new. |
| **Python** | `vllm/model_executor/layers/quantization/sm70_fp8_tm.py` + `Fp8LinearMethod` |
| **C++** | 1Cat `csrc/sm70_turbomind/ops/awq_sm70_gemm.cu` already in copied `_C` |
| **Kill switch** | `VLLM_SM70_FP8_TURBOMIND=0` (default on if ops exist and block 128×128) |
| **Tests** | `tests_lab/test_sm70_fp8_tm.py` leftover-VRAM |

## Intent

Every linear is a billion-element GEMM. 1Cat uses TurboMind W8A16 (`fp8_sm70_prepare` then `fp8_gemm_sm70_out`). Graft used generic FP8. Lab `_C` already has the ops. Wire dense decode only.

## Do not

- Blob 1Cat `fp8.py` / QPN8 TP=4 / MoE.
- Copy `awq_sm70_gemm.cu` again (already in `_C`).
- `--enforce-eager`.

## Later (not today)

Daniel 2026-09-21: GEMM is packed; `fp8.py` is still the **plugin**
(`Fp8LinearMethod` chooses Marlin / TurboMind / generic at load). We
will want that dispatch in C++ someday. Do not blob 1Cat `fp8.py`.
Do not start it on this peel.
