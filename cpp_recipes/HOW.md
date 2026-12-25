# How to pack vLLM Python into C/C++

**Come back here** before rewriting a vLLM-main Python update **or** a 1Cat-main
V100 kernel/clipboard update into the `.so`. Parent checkouts:
`/opt/src/vllm-main` (vLLM ancestor) and `/opt/src/1cat-main`
(1Cat alignment clone, not a git parent). After
`tools/fetch-parents.sh`, diff every Python/C++ path in `INDEX.md` (and
`flash-attention-v100/`, `csrc/attention/`) before editing C++.

**Prostetnic creed (every parent delta, vLLM and 1Cat):**

Read the **commit notes** and any **linked tickets / PRs**. Gauge **intent**.
Then decide — every change, all three are legal:

| Decision | When |
|---|---|
| **Allow as-is** | Orthogonal to tetnic’s C/C++ (usual default for vLLM main: other GPUs, other models). Track so tetnic incorporates their work rather than rebuilding it. Other models (including **DeepSeek**) are wanted later — not a skip list. |
| **Rewrite from intent** into our faster core/libraries | Overlaps or collides with the fork **and** we judge it critical path. May accept or reject *their* approach. Never copy. Never line-translate. |
| **Ignore** | Not this peel. Not “never serve that model.” |

Tetnic’s reconstruction must keep working against **other vLLM code paths** — not only this box, not only V100. Gift the packed walk; leave their orthogonal paths intact. See `progress-reports/LATER-other-models.md`.

Do not skip a V100 delta because a dispatch gate is TP=4 — the gate stays;
the *reason* still applies. Map:
`progress-reports/2026-09-21-parent-commit-reasons.md`.

**Order (2026-09-21):** adapt remaining parent deltas **before** finishing
the graft (seqs-4 EngineCore, 200 tok/s). Do not blind-rebase. Do not
merge 1Cat.

**Between other work:** production likely needs a **wider decode CUDA
graph** than `[1,2,4,8,9]`. After seqs 4 sits (or as the idle peel),
raise capture width one rung and fill
`progress-reports/LATER-b32-capture-sizes.md`. Not BM32 prefill.

**Parent watch:** after `tools/fetch-parents.sh`, tell Daniel major
new vLLM / 1Cat commits that touch KV, offload, attention, V100,
scheduler, spec-decode, **or Strix Halo / gfx1151 / gfx1150**. Classify
allow-as-is / rewrite / ignore. If gfx1151 activity is more than a
drive-by, log it in [`strix-halo.md`](../strix-halo.md). Do not rebase.
Do not merge 1Cat. Do not peel Strix Halo until V100 production sits.
Per-file recipes live next to this file, paths **parallel to the Python**
they pack. Map: `INDEX.md`. Direction: `../1cat_lab_cpp_core.md`.
C we have actually read: `../1cat_lab_c_review.md`.

Graft checkout (git history of these recipes):
`/opt/tetnic-vllm/cpp_recipes/`. Edit **both** copies in the
same change. Hub `~/.grok/memory/cpp_recipes/` is what agents open;
the graft copy is what gets committed with the C++.

**Standing duty:** maintaining this fork includes maintaining these
memory files **with** the code. Do not land C++ or packed-Python
without updating the matching recipe, `INDEX.md`, and any
scorecard/c-review/boot notes the change touches.

---

## Why this exists

vLLM **main** keeps moving. We pull those updates. For hot path, CUDA-graph
replay, byte movement, and integer block state that EngineDeads if the host
skips a check, we **rewrite intent into C/C++** — not leave it in Python,
not translate line-for-line, not copy bugs. Python stays for registry /
flags / `supports_*` / `register_backend`.

A recipe is the memory of **how we composed that C++ from that Python**,
so the next agent can:

1. Find the C++ when main touches the Python.
2. Decide whether the delta stays Python, patches the existing `.so`, or
   is a new family.
3. Repeat the same invariants, tests, and traps.

---

## Parallel filenames

Python `vllm/v1/simple_kv_offload/dest_map.py`
→ recipe `cpp_recipes/vllm/v1/simple_kv_offload/dest_map.md`

C++ that has no single Python file (already-C++ kernels) uses the C++ path:
`csrc/libtorch_stable/cache_kernels.md`.

If one C++ op packs several Python files, **one recipe per Python file**
plus a “packed with” pointer, or one recipe named for the Python that
will change on a main pull (preferred). Do not invent a third name.

Copy `_TEMPLATE.md` when adding a file.

---

## Decide (every parent delta)

First the creed: **allow as-is** (orthogonal, usual for vLLM) /
**rewrite from intent** (overlap + critical path) / **ignore**.
Then, if we are packing our core, ask in order. Do not default to
“copy their patch” and do not rebuild orthogonal other-arch work in C++.

| Keep in Python | Pack / extend C++ |
|---|---|
| `register_backend`, `supports_*`, flags, env kill switches | Hot path on every token / every page |
| Optional imports, SM70 capability | CUDA-graph plan / workspace that replay must not rerun |
| Probe/boot walls (`1cat_lab_main_boot.md`) | Byte movement (DMA, reshape, slot write) |
| Tests, logging, metrics, Request extra keys | **Paging and cache management** (hash map, prefix hit, block pool, dest, slot, page counts, **hybrid grouping / LCM**) |
| | Integer block state: page length, first-fresh, dest ids, padding `-1` |
| | Invariant that EngineDeads if skipped (dest[0] U class) |
| | **DFlash2 critical path** (grouped verify clipboard, draft KV groups, selector/GDN spec-state, token expand). Not “still Python.” |

Do **not** leave paging / prefix-cache / block-pool / DFlash2 memory walks in Python because the objects still live there. C++ owns the ids and the walk; Python may still hold `KVCacheBlock` for `ref_cnt` / events. `python-stays` is **not** valid for paging, KV cache, block pool, or DFlash2 critical sections. **When in doubt, ask Daniel** — do not invent a python-stays carve-out.

### Data structures (standing)

Hot path is **algorithms + containers**, not only kernels. C/C++ already has the optimized ones (`unordered_map` / `flat_hash`, `vector`, `span`, packed id tables). **Snap those in.** Do not:

- Keep a Python `list` / `dict[str, …]` because it is simpler.
- Linear-scan a list (`x in vec`) on a lookup path.
- Roll a hand-grown map/set when STL or an existing packed sidecar (`PrefixHashMap`, `vllm_kv_cache`) already does it.
- Rebuild 48 copies of the same batch descriptor (GDN metadata) instead of one shared table indexed by integer layer/group id.
- Pack C++ then round-trip `.tolist()` / `torch.tensor(list(...))` every token. That is still a Python list walk. Stay in CPU tensors (`gdn_common_spec_plan_from_tensors`).

Python oracles may use `list`/`dict` in `*_python` functions. The **walk** is C++. A/B 2026-09-20: graft `target_forward` Python ~370 ms vs 1Cat ~2 ms was walking layer-name dicts, not a slower GEMM.

If the Python change is a **new feature** on a family we already packed
(clipboard, dest map, cache DMA): extend the C++ and the oracle test.
If it is a **bugfix of intent we already encoded**, check whether C++
already has it (then just update the recipe). If C++ still has the old
bug, fix C++ — do not re-port the buggy Python.

If the Python is a family we have **not** packed: write a recipe
(`Status: planned`) and pack. `python-stays` only for registry / flags /
`supports_*` / logging / tests. Not for DFlash2.

---

## Rewrite rules

- **Intent, not translation.** Read the Python until the invariant is
  one sentence. Write that sentence into C++ as `TORCH_CHECK` / early
  skip. Then delete the 8k clipboard from the hot path.
- **Cite the Python.** Every packed `.cpp` / `.h` / `.cu` file header
  (and each non-obvious function) names the path that existed before
  the rewrite, so the next agent can open both:

  `// From: vllm/v1/core/kv_cache_utils.py  _get_kv_cache_groups_uniform_page_size`

  Keep the Python on disk as the oracle / comment target even after the
  hot path calls C++. Do not leave a packed family with no `From:` line.
- Watch: **page lengths**, **buffer/workspace bounds**, **partition vs
  padded `block_table`**, **`seq_lens` vs capacity**, **first-fresh vs
  U-in-prefix**, **per-group idx**, **HND vs NHD**, **padding `-1`**.
- If Python skipped an invariant, C++ must not.
- Do not port unread `.cu` / host launchers. Ledger: `1cat_lab_c_review.md`.
- Bit-exact on an identity `block_table` is not proof. Scramble pages,
  pad the table, walk past capacity, then read the C.
- Oracle is the **Python we rewrote**, kept as a function the public
  wrapper may no longer use (see FA-V100 `_flash_attn_*_paged_python`).
- Kill switch so production 1.5.0 / missing `.so` still runs Python.
- Gift: V100 clipboard → **1Cat**. Paging / offload / scheduler integer
  state → **vLLM** (and 1Cat if they lag). Record gift on the recipe.
- Lab venv only. Never `pip install` / rebuild into `~/1cat-1.5.0/venv`.
- Host-only integer walks do **not** need a `:8001` bounce. 27B soak does.
- Do not rebuild `_C_stable_libtorch` on torch 2.10 (`Tensor.layout()`).
  New cache-adjacent ops: sidecar namespace until that wall moves.
  Do not `TORCH_LIBRARY(_C_cache_ops)` from a second `.so` while Sep 6
  owns that library.

---

## After a main fetch (`/opt/src/vllm-main` is fetch-only)

1. `git -C /opt/src/vllm-main log --oneline <old>..<new>` and
   `git diff <old>..<new> -- <each Python path in INDEX.md>`.
2. Open the matching recipe **before** editing C++.
3. Classify the delta (table above). Write the decision on the recipe
   under **Main pulls** (append, do not rewrite history).
4. If packing: C++ first (intent), then oracle test, then leftover-VRAM
   or CPU test. Production `:8000` stays up unless the test needs 27B.
5. Update `Status`, tests, traps. Copy this directory into the graft
   `cpp_recipes/` and commit with the C++.

Do not silently merge main Python over a packed path and assume the
`.so` still matches.

---

## What does **not** go here

- Start walls / sidecars / SM70 FP8 inductor: `1cat_lab_main_boot.md`.
- Hunt dumps / dest[0] U photos on **1.5.0**: `paging_bug_scorecard.md`.
  (The dest-map **recipe** is the packed walk; hunt photos stay production.)
- Unique-fill. Stays off.
