# Recipe: `vllm/v1/attention/backends/flash_attn_v100.py`

| | |
|---|---|
| **Status** | **packed** for scalar paged decode/prefill + FP8 expand clipboard. **DFlash2 grouped verify tile plan packed** (`grouped_verify_tile_plan`). Tiled launcher is FA-V100 `grouped_verify_tiled_fwd`. XQA / WMMA pick / packed varlen still open. |
| **Gift** | **1Cat** (FA-V100 clipboard). Kernels already 1Cat. |
| **Python** | graft `vllm/v1/attention/backends/flash_attn_v100.py` (~8.5k) + 1Cat `flash_attn_v100/flash_attn_interface.py` (plan) |
| **C++** | `flash-attention-v100/kernel/flash_v100_forward.cpp` (see [flash_v100_forward.md](../../../../flash-attention-v100/kernel/flash_v100_forward.md)) |
| **Oracle** | `_flash_attn_decode_paged_python` / `_flash_attn_prefill_paged_python` — **not** the public wrappers (those may already call C++) |
| **Kill switch** | `VLLM_FLASH_V100_CPP_CLIPBOARD=0`. Production 1.5.0 wheel has **no** `forward()`, so wrappers stay Python there. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_s5_fa_v100.sh` (gcc-14, CUDA 12.8, lab venv). Import from `/tmp`. |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python test_flash_v100_forward.py` leftover GPU0. Includes page=16 and **1568**. |

Tree-local detail: `flash-attention-v100/CLIPBOARD.md`.

## Intent

vLLM main talks to one attention op. FA-V100 is a kernel **menu**.
Plan, CUDA-graph-safe workspaces, decode vs prefill vs FP8 expand must
not rerun on graph replay. Pack that clipboard so the plan is
unskippable.

## When main updates this Python

- **Stay Python:** `register_backend` / `supports_*` / flags only.
- **Pack DFlash2 grouped verify clipboard:** kernel
  `flash_attention_grouped_verify_paged` is one GQA group. Tile plan
  `grouped_verify_tile_plan` (GQA 6:1, T in 1..16, n_tiles = B*H_kv).
  Launcher `grouped_verify_tiled_fwd` loops requests × KV heads.
  Tiled inner paged is B=1 per request; size `partial_out` from
  per-request `max_q` (`query_start_loc`), not packed `q` rows
  (seqs>1 capture otherwise picks q16 workspace for Q=8).
  C++ tiled re-views the 640-row workspace per `lens[i]` (q8 vs q16)
  so mixed query lengths in one call still match the paged CHECK.
  `min_model_len=32768` and the 1648/1728/3296/3456 whitelist are not
  kernel limits — do not re-gate on them.
  `_v100_main_compat.uses_dflash_selector_engine` is `selector_top_k > 0`.
- **Stay Python for now (ask before parking):** XQA / WMMA pick /
  packed varlen / anchored SWA routing — not DFlash2.
- **Fused/grouped smallq metadata** (`VLLM_SM70_DFLASH2_FUSED_SMALLQ_METADATA`,
  `VLLM_SM70_DFLASH2_GROUPED_SMALLQ_METADATA`): Triton writes persistent
  per-token block tables. Default off in graft; 1Cat default-on. Python
  `repeat_interleave` is graph-hostile. Cycle 37 enables both.
- **Extend `flash_v100_forward`:** decode plan (`max_seq_len_hint` vs
  padded table capacity), workspace keys, FP8 expand packing, q layout
  (decode `[B,H,D]`, prefill token-major `[B,M,H,D]`), NHD vs packed 3D
  `H_kv*D`, page length (16 **and** 1568).
- **Do not** copy main FA3 / TMA / `flash_attn.py` onto V100.
- Hybrid Qwen3.5 sets attention page == mamba page (**1568**). Prefill
  WMMA groups **16** tokens (`LOW_SMEM_PAGE_SIZE`); `1568 % 16 == 0`.
  Decode uses runtime page length. Do not assume page==16.

## Invariants

- Decode partitions from **seq hint**, not `block_table` capacity (~262k
  → partition 1024). Short seqs stay 256 / few splits.
- FP8 e5m2: expand into **per-seq packed** fp16 pages, then attend with
  an **identity** `block_table`. Physical ids after expand are wrong.
  Identity tables hid this; scrambled phys `[7,2,5]` is the proof.
- Packed 3D `(N, page, 512)` with D=256 is **H_kv=2**, not D=512 (TP shard).
- Page length > 0. Head dim even (fp8 pair / half2).
- Device: clamp logical/physical page ids; `phys=-1` skips KV load.
- Prefill: cap seq at table×page.

## Complexities / traps

- Public wrappers routing to C++ means tests **must** use `_python`
  oracles or they are C++ vs C++.
- Do not leave a top-level `site-packages/flash_attn_v100_cuda*.so`
  (old 12-arg `forward()`). Package `.so` only.
- Production `.so` is Sep 6 **15 MiB** without `forward()`. Lab ~31 MiB.
  Never install FA-V100 into `~/1cat-1.5.0/venv`.
- CLIPBOARD originally said “no `.cu` edits”; device clamps later
  **did** edit `.cu`. Recipe + `1cat_lab_c_review.md` win over that line.
- FA2 “CC≥8” ERROR on V100 is a log, not a start wall, when backend is
  FLASH_ATTN_V100.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-17 | `f730a93` | register FA-V100 on main | sidecar + S5 clipboard |
| 2026-09-18 | probes 13–17 | 3D packed KV, page 1568 | view NHD in Python **and** C++; numeric at 1568 |
| 2026-09-21 | 1Cat `b711d53` | 75T / grouped-long / B32 / E4M3 decode | V100 kernels **are for this card**. TP=4 is only the 75T shape gate (`q=[1,Q,6,256]` Hkv=1) — keep the gate, still land the sources (future TP=4 production). Three-way merge of `flash_decode_paged.cu` / fp8 bridge / interface keeping `phys=-1`, tiled verify, `flash_v100_forward`. Grouped-long compiles as `flash_attn_v100.sm70_grouped_long` (e5m2+e4m3). 75T/v37 sources vendored under `flash-attention-v100/sm70_79t` (FA2+CUTLASS compile later). Served-window capture still required so e5m2 XQA stays on. |
| 2026-09-21 | 1Cat `85f7087e` | BM32 after 784 expand | **rewrite.** Page=1648 CHECK-fails; expand then BM32. `VLLM_FLASH_V100_BM32_PREFILL=0`. Not on capture. |
| 2026-09-21 | 1Cat grouped-long | `sm70_grouped_long_fwd` | **rewrite.** `q=[Q,6,256]` Q∈[2,8] Hkv=1 page 1648/3296. TP=2 Hq=12 will not fire. `VLLM_SM70_GROUPED_LONG=0`. No B32 capture sizes. |

## Do not

- Compile FA3 for V100 as the next step.
- Port unread XQA / TurboQuant device bodies because decode is bit-exact
  on identity tables.
