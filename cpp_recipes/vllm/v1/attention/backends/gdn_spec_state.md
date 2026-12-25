# Recipe: `vllm/v1/attention/backends/gdn_spec_state.py`

| | |
|---|---|
| **Status** | **packed** (CPU integers). Not a port of 1Cat `gdn_attn.py`. |
| **Gift** | vLLM |
| **Python** | `vllm/v1/attention/backends/gdn_spec_state.py` (oracle). 1Cat source of intent: `gdn_attn.py` `gather_gdn_state_block_ids` / `select_gdn_state_block_ids` / `build_gdn_spec_decode_state_contract`. |
| **C++** | `csrc/kv_offload/kv_cache_pages.cpp` `vllm_kv_cache.gdn_*` |
| **Oracle** | `gdn_*_python` in the same file |
| **Kill switch** | `VLLM_KV_CACHE_PAGES_CPP=0`. Dual-check `VLLM_KV_CACHE_PAGES_CHECK=1` (CPU only). |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_kv_cache_pages.sh` |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_gdn_spec_state.py` (CPU). |

## Intent

Spec GDN keeps `width = num_spec + 1` state slots per request. The committed slot is `spec_state_slot_selectors[i]` in `[1, width]` (column `selector - 1`). Default is `num_accepted_tokens` (linear DFlash2). DDTree may pick a different slot; those are two integers, not one name.

`mamba_cache_mode == "all"`: slots start at the current page `(seq_len - 1) // page`, not column 0. Non-spec rows use column `accepted - 1`, not always column 0.

Selected block id must be live: not PAD `-1`, not sealed null `0`. 1Cat only asserted this behind `VLLM_SM70_GDN_STATE_CONTRACT_ASSERT`. SSM Triton skips `state_idx <= 0` with no error.

## When main updates this Python

- **Extend C++** if selector range, gather start, or live-id rule changes.
- **Stay Python** for GDN kernel launch, DDTree Triton metadata, `DFlash2GDNGroupDescriptor`, FlashQLA SM70.
- Do not blob-port 1Cat `gdn_attn.py` (~2508 lines) or `qwen_gdn_linear_attn.py`.

## Invariants

- `block_size > 0`, `width >= 1`, `num_spec >= 0`.
- CPU gather: `current + width <= table_cols`. No last-column clamp.
- `accepted` and `selectors` in `[1, num_spec+1]`.
- Selected `spec_ids[row, selector-1] > 0`.
- GPU live uses the Python ATen walk (no D2H). Value CHECKs are CPU.

## Complexities / traps

- CUDA-graph capture forbids `.cpu()` on the capture stream. Do not D2H to CHECK.
- 1Cat clamped a short table; that duplicates the last GDN page. We raise on CPU.
- SSM fused/Triton already uses `num_accepted_tokens - 1` as the initial column. Selectors default to accepted on linear DFlash2; they exist so a later DDTree/SM70 kernel peel can differ.
- Do not treat this as a substitute for the SM70 GDN kernel (Cycle 10 Triton fallback wants SM80+/BF16).

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-19 | graft thin `gdn_attn.py` | no selectors; `[:, :num_spec+1]`; non-spec col 0 | packed integers; builder wired |

## Do not

- Port `DFlash2GDNGroupDescriptor`, DDTree fast buffers, or the 2508-line builder.
- `.cpu()` during CUDA-graph capture.
- Clamp a short table to the last column.
- Bounce `:8001` until this peel is encoded (this recipe is the peel).
