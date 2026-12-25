# FA-V100 C++ clipboard (`flash_v100_forward`)

This is the **accounting** that used to live in Python
(`flash_attn_interface.py` plan + workspaces, plus the kernel pick in
`flash_attn_v100.py`). The GPU kernels themselves (`decode_paged_fwd`,
`prefill_paged_fwd`, `fp8_e5m2_paged_kv_to_fp16`, …) stay the menu.
**2026-09-21:** three-way merge of 1Cat-main FA-V100 kernels **keeping**
`phys=-1`, tiled verify, and `flash_v100_forward`. Grouped-long is a
sidecar `.so`. 75T/v37 sources live in `sm70_79t/` / `sm70_v37/` (FA2
compile later; shape gate is TP=4). Capture still uses served window +
e5m2 XQA (Cycle 72 516 MiB).

## Why this exists

vLLM main talks to one attention op. FA-V100 is a **kernel menu**. The
Python clipboard (plan, CUDA-graph-safe workspaces, decode vs prefill vs
FP8 expand) is hot-path host code that CUDA-graph replay must not rerun.
Putting that in the `.so` makes the plan unskippable, drops the 8k-line
host clipboard for the common path, and is the gift back to
[1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM).

1Cat is behind main: we take main’s fixes, then curate/correct/optimize
into compiled C/C++. Same when grafting 1Cat onto main. Motive is
performance, memory, and the thinking-pass that kills bugs — not
language fandom. Full rule: `~/.grok/memory/1cat_lab_cpp_core.md`.
Pull-main recipe (when `flash_attn_v100.py` / this clipboard moves):
`~/.grok/memory/cpp_recipes/vllm/v1/attention/backends/flash_attn_v100.md`.

**Do not port the bugs.** Rewrite intent, do not translate Python
line-for-line. Watch page lengths, workspace/buffer bounds, partition
size vs padded `block_table`, seq_lens vs capacity. If the host skipped
an invariant, the `.so` must not. Make it better at every step.

This is **not** the paging/offload hunt (`offloading/scheduler.py`,
dest[0] U / C1 / unique-overflow). Those families are a separate
Python-vs-`.so` question. See `~/.grok/memory/1cat_lab_cpp_core.md`.

## What the op does

`flash_v100_forward` in `kernel/flash_v100_forward.cpp`:

1. **Plan** decode partitions the same way Python `_get_decode_plan`
   does (`max_seq_len_hint`, workspace hint, partition hint, env
   `VLLM_FLASH_V100_DECODE_PARTITION_SIZE`). Without the seq hint, a
   production padded `block_table` (capacity ~262k) would always pick
   partition 1024 and hundreds of splits; short seqs must stay on 256/1.
2. **Workspaces** for decode split-KV (`tmp_out` / `max_logits` /
   `exp_sums`) and for FP8 expand, cached per device+stream so CUDA-graph
   capture can record `fill_` + kernel on stable tensors. During capture
   the stream key is `0`, matching Python.
3. **FP8 e5m2:** expand paged K/V into a **per-seq packed** fp16
   workspace, then attend with an **identity** `block_table`. The kernel
   writes sequential pages, not physical ids. Identity tables in the
   first numeric hid this. `k_scale`/`v_scale` applied in the expand.
4. **Kernel pick:** `max_query_len == 1` → paged decode;
   `max_query_len > 1` → paged prefill. Prefill `q` is vLLM token-major
   `[B, M, H, D]`; the kernel wants `[B, H, M, D]`.

Shapes: decode `q` `[B, H, D]`; prefill `q` `[B, M, H, D]`; K/V NHD
`[num_blocks, block_size, H_kv, D]`.

## What this skeleton does **not** do

- Packed varlen (`query_start_loc`) — ignored; later slice.
- Anchored SWA / prefix-anchor — Python fallback.
- XQA / WMMA / DFlash2 grouped verify / BFLA / split-KV specials —
  still their own ops. AttentionImpl keeps those routes.
- Thin `AttentionImpl.forward` — not yet. Wrappers
  `flash_attn_decode_paged` / `flash_attn_prefill_paged` call this op
  when the case is in-skeleton, so the 8.5k backend gets C++ on the
  common scalar paged path without rewriting it.

Kill switch: `VLLM_FLASH_V100_CPP_CLIPBOARD=0`. Production 1.5.0 wheel
has **no** `forward()` symbol, so the wrappers stay on Python there
even if someone copies this `.py`.

## Build / test (lab venv **only**)

Do **not** install into production `~/1cat-1.5.0/venv`.

```
# rebuild (gcc-14 / CUDA 12.8, CUDA_VISIBLE_DEVICES=-1)
bash ~/.grok/long-running-background-tasks/build_s5_fa_v100.sh

# leftover GPU0 VRAM; production :8000 stays up
~/venvs/vllm-main-1cat/bin/python test_flash_v100_forward.py
```

2026-09-17: **ALL PASS**, max_abs **0** (fp16 + fp8 e5m2, GQA 24/4 D=256),
including hinted decode (seq=128 on a 512-token padded table) and
`flash_attn_*_paged` wrapper routing. Production `:8000` stayed 200.

Hybrid Qwen3.5 sets attention page == mamba page (**1568**). Prefill WMMA
groups **16** tokens (`LOW_SMEM_PAGE_SIZE`); `1568 % 16 == 0` so that
still divides. Decode uses the runtime page length (and has a 1568
specialization). Do not assume page==16. The numeric suite covers
page=16 **and** page=1568 (decode, prefill, packed 3D `H_kv*D`, e5m2).

Do not leave a top-level `site-packages/flash_attn_v100_cuda*.so` in the
lab venv — that is the old 12-arg `forward()` and will be imported if
Python’s path prefers it over `flash_attn_v100/flash_attn_v100_cuda*.so`.
