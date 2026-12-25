# Recipe: `flash-attention-v100/kernel/flash_v100_forward.cpp`

C++-side twin of
[flash_attn_v100.md](../../../vllm/v1/attention/backends/flash_attn_v100.md).
Open **both** when main or 1Cat touches the clipboard.

| | |
|---|---|
| **Status** | **packed** (S5). Lab `.so` has `forward()`. Production wheel does not. |
| **Gift** | 1Cat |
| **Python packed** | `flash_attn_interface.py` `_get_decode_plan` + wrappers; kernel pick in `flash_attn_v100.py` |
| **C++** | `flash-attention-v100/kernel/flash_v100_forward.cpp` + `kernel/flash_decode_paged.cu` `grouped_verify_tiled_fwd` |
| **Git** | Vendored in tetnic-vllm (`flash-attention-v100/`). Lab build still installs the `.so` into the lab venv. |

## Intent

One `forward(q, kv_cache, block_table, seq_lens, query_start_loc, …)`
that plans, allocates graph-safe workspaces, expands e5m2, and launches
existing paged kernels. Not a copy of main `flash_attn.py`.

## When 1Cat or main updates kernels / clipboard

- Kernel `.cu` changes: read the C (`1cat_lab_c_review.md`) **before**
  wrapping. Clamps we added (decode/prefill/FP8 page ids, WMMA
  `phys=-1`, reduce-by-seq_len) must not be reverted by a 1Cat pull.
- Python plan changes (`max_seq_len_hint`, partition env, workspace
  cache key): extend **this** `.cpp`, keep the Python function as oracle.
- New q/KV layout (packed 3D, page=1568): host view + tests, then
  confirm device still uses runtime page length / 16-token WMMA slots.
- **2026-09-21:** three-way merge 1Cat-main kernels; **keep** `phys=-1`,
  tiled verify, this clipboard. Grouped-long sidecar. 75T sources
  vendored (FA2 compile later). Served-window + e5m2 XQA on capture.

## Complexities / traps

- CUDA host compiler **gcc-14** (`CUDAHOSTCXX=g++-14`). No
  `--allow-unsupported-compiler`.
- Stay torch **2.10**. 2.10 FA-V100 `.so` will not load on 2.13
  (`materialize_cow_storage`).
- Import the installed package from `/tmp` so the source tree (no `.so`)
  is not bound.

## Main pulls

See the Python twin. 1Cat-src commits live on `xeon/fa-v100-forward`
(`c523e3b` hybrid 1568 numeric, `7f5c00f` packed 3D, …).

## Do not

- `pip install` into production venv.
- ELF-edit 1Cat `.so` files.
