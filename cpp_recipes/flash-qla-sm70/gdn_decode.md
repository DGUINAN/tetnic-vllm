# Recipe: FlashQLA SM70 GDN decode sidecar

| | |
|---|---|
| **Status** | **packed** (CUDA sidecar + thin decode wrappers). Not a port of 1Cat `qwen_gdn_linear_attn.py`. |
| **Gift** | **1Cat** (kernel) + vLLM (call sites) |
| **Python** | `vllm/third_party/flash_qla_sm70/fused_fwd.py`. Callers: `qwen_gdn_linear_attn.py` non-spec packed decode + spec chain. |
| **C++** | `flash-qla-sm70/csrc/gdn_forward.cu` `gdn_decode_mixed_qkv_global_state` / `gdn_decode_mixed_qkv_ddtree_state`. Chain parents: `vllm_kv_cache.dflash2_gdn_chain_parent_ids`. |
| **Kill switch** | `VLLM_SM70_FLASHQLA_GDN=0` (code default **off**, B17). Opt in with `=1`. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_flash_qla_sm70.sh` (gcc-14, CUDA 12.8, lab `sys.prefix`). |
| **Tests** | `tests_lab/test_flash_qla_sm70_decode.py` leftover-VRAM vs Triton. Cycle 45: `max_abs_out=1.5e-5` / state `9.8e-4` PASS. EngineCore HTTP tea **54.7 tok/s** vs Cycle 44 Triton **56.7**. |

## Intent

Graft Triton GDN decode is the 15 vs 160–200 tok/s tax. 1Cat's speed on this box is SM70 FlashQLA GDN (K=V=128), which matches Qwen3.8-27B `linear_*_head_dim=128`. Copy the **CUDA** sidecar. Do **not** blob 7619-line 1Cat `qwen_gdn_linear_attn.py`.

Sequential DFlash2 spec is a **chain** (token t reads parent t-1), not a branch tree. Packed `dflash2_gdn_chain_parent_ids`.

## When main updates the Python

- Stay Python for registry / `supports_*` / prefill chunk path.
- Extend this C++ if mixed-QKV layout or state `[slots,Hv,V,K]` changes.
- Do not adapt SM80 `fused_gdn_decode_post_conv_mtp` (`cp.async` + BF16) onto V100.

## Invariants

- K=V=128. SM70 only (not SM80+).
- State inner layout contiguous `[Hv,V,K]`.
- a/b are `[T,Hv]`. A_log float32.
- Chain parent `[0,0,1,2,...,width-2]`.
- Mamba checkpoints are a different integer (`eagle_drop_mamba_checkpoint`).

## Do not

- Blob-port 1Cat `qwen_gdn_linear_attn.py` / `gdn_attn.py`.
- Install the lab `.so` into `~/1cat-1.5.0/venv`.
- Copy 1Cat's prebuilt `.so` (torch  mismatch).
- Pad draft D=128 into FA 256.
