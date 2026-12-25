# Decision: independent KV slabs (this tree)

**Recorded 2026-09-21 for this graft (vLLM main + 1Cat FA-V100, Qwen3.8 27B, DFlash2, TP=2).**

This file is the determination point for **how hybrid KV is laid out** when target FA is fp8_e5m2 and the DFlash draft is fp16. Future readers will know more than we did. You may reverse this. If you do, do it **on new evidence**, not because vLLM main still overlays, not because an env is easier, and not because this file sounded like law.

If you are here because `unify_kv_cache_spec_page_size` wants to double FA tokens, `allocate_kv_cache` asserts one `size`, `validate_kv_cache_layout` demands BLHNC, or a rebase restores overlay — read this before you choose.

**How this was written.** The overlay-vs-slabs call is ambiguous: main’s invariant is coherent for their default models; it is the wrong lie for this pack. We did not env-flip BLHNC or C++ unify to “just pick something.” We named the invariant, listed A/B/C/D, measured prefix at 1648, and recorded a **prior with falsifiers**. Future agents will know more and may reverse it. That is expected. A fast brittle call would have been easier and worse. If you hit a similar fork (powerful trunk, local pack, both “more correct”), do this again: discuss, photograph, write the prior here — do not silently take main or silently fork.

---

## What we decided (2026-09-21)

Hybrid **target FA + DFlash draft** uses **independent rectangular LBNHC slabs**: one backing per KV group, native token page, native page bytes, block ids local to that slab.

We did **not** take vLLM main’s overlay unify. We did **not** take main’s BLHNC mixed-page pack. We did **not** encode either of those in C++.

**Sit that made us keep it:** Cycle 71 — 262k seqs 2, prefix LCM **1648**, `prefix_cache_hits_total=1648` on a 3652-token second ping, code ~191, tea ~72. Unique-fill off.

---

## What we were optimizing for

Not “be unlike main.” These constraints:

- A live request holds **FA and draft together** (DFlash), not “this slot is FA *or* SWA.”
- Draft KV is fp16, target is e5m2 → draft page **bytes** ~2× FA.
- Prefix should start at a **real token page**, not a doubled FA page.
- FA-V100 and Triton SWA stay **LBNHC/NHD**. No silent stride change.
- Accept on this pack stays ~54–94%, not Cycle 29’s ~0%.
- V100, TP=2, 1Cat-class decode, 262k at seqs 2.

If your pack or kernels differ, our choice may be wrong for you.

---

## The invariant (why we disagreed with main)

vLLM main’s hybrid KV assumes:

1. Every group’s **page bytes** are equal (unify by raising `block_size` until they are).
2. All groups **overlay one allocation** (`assert len(sizes) == 1`).
3. A **block id is one slot**, used by **one group at a time**.

That is coherent when groups share a dtype and take turns in a slot.

This pack breaks (3) immediately. Main then does (1): FA `block_size` 1648 → 3296 so bytes match. Prefix LCM becomes 3296. Hits do not start until T ≥ 3296. Cycle 22 skip-unify on one LBNHC buffer: EngineDead (`[1687552, 3375104]`).

We treated **token page** as the thing that must stay honest, and **byte overlay** as the thing we would not fake. Main treats **equal slot bytes** as the thing that must stay honest. Both are “more correct” under different goals.

---

## Alternatives (and how to reopen them)

| | What it is | Why we rejected it (then) | What would make us take it |
|---|---|---|---|
| **A. Overlay unify (vLLM main)** | Double FA tokens until page bytes match. One backing, one `num_blocks`. | Prefix waits on 3296. FA pages store 2× tokens they should not need. | Prefix at 3296 is acceptable on this pack **and** a rebase of overlay is cheaper than carrying slabs. Measure hits vs 1648 on the same 3652-token ping. |
| **B. BLHNC pack (main mixed-page path)** | Mixed bytes; block outermost; `_get_packed_kv_cache_groups` / `VLLM_KV_CACHE_LAYOUT=BLHNC`. | Correct **if** kernels consume those strides. FA-V100 and Triton SWA still index NHD. Env-only is a silent wrong gather. | A measured EngineCore photo: FA-V100 + Triton SWA + BLHNC, accept ~54%+, prefix hits at 1648, no gather OOB. Then B is simpler than slabs. |
| **C. Draft e5m2** | Equal page bytes at 1648 tokens; stay on overlay. | Cycle 29: LCM 1648, accept **2/2471**. D=128 SWA e5m2 is wrong for the selector. | Accept ≠ ~0% on e5m2 draft (same HE/code mix as Cycle 22b ~54%). Then overlay + 1648 is the smaller design. |
| **D. Independent LBNHC slabs (chosen)** | Native pages, one slab per group, `N_g = C × needed_g`. | Prefix quantum is the real page. Kernels unchanged. Cost: every overlay call site (dummy, warmup, dest-map, zeroer, compile dummy) leaked global `num_blocks`. | Reverse only if A, B, or C is measured better on **this** pack, or slabs cannot sit seqs 2 / prefix 1648 after a rebase. |

C++ of A or B, without new photos, is a faster encoding of an invariant we rejected. The C++ we already want is the CHECK **against** token-doubling: `hybrid_unify_max_page` (draft must not raise the target page). That CHECK stays true if you later pick A with a *different* unify, or D.

---

## What the 2026-09-21 code does

- `unify_kv_cache_spec_page_size`: draft (`non_causal_multi_token_decode`) larger than target **stays native**. Target layers still unify among themselves.
- Mixed page bytes on layer-compact layout → `_groups_use_independent_slabs` → `backing_id` per group, `num_blocks` per tensor.
- `N_g = C × needed_g`: FA = `max_model_len` pages; SWA/draft = window. Zip-same-N (`mem/sum`) billed everyone for FA (Cycle 64: 11.3k tok). Padding SWA to FA’s 202 pages OOM’d 5.08 GiB (Cycle 66).
- Dummy wrap, warmup alloc, dest-map, KV zeroer: **per slab**. `arange % max(N)` into GDN N=6 was Xid 43.
- Layout stays LBNHC unless you have taken row B with a photo.

---

## How to maintain this without turning it into dogma

**Inbound rebase (newer vLLM main):** Default, given *this* evidence, is keep slabs and replay them over overlay restores (`len(sizes)==1`, unify-doubling). That default is a **prior**, not a vow. If main later has mixed live dtypes and two `nbytes()`, taking their version may be the smaller tree.

**Do not confuse “main still overlays” with “main was right for us.”** Overlay is their default for their models. It was measured worse for prefix on this pack in Sep 2026.

**Call sites that assume one `num_blocks`:** under *this* decision they are defects (dummy, warmup, dest-map, compile dummy `(1,2048)`). If you reverse to overlay, those call sites become correct again — delete the per-slab branches rather than leaving both half-true.

**Eagle drops the last prefix page.** A hit photo needs **≥2 ×** the token page. 1852 is one 1648-page → 0 hits. If you revert to 3296, the same math applies at 3296.

**Seqs 4/8 graph OOM is not this decision.** Capture still uses `max_seq_len=max_model_len`. Reverting slabs will not buy seqs 8.

**Gift vs fork:** CHECKs that stay true on overlay *and* slabs (`hybrid_unify_max_page`, `full_pages` / `need_pages`) are the parts worth upstreaming without waiting. The whole slab allocator is worth upstreaming only when main has the same live mixed-dtype problem.

**If you change this decision:** update this file in the same change. Record what you measured that we did not. Do not leave overlay and slabs both “kind of true” in `get_kv_cache_config_from_groups`.

---

## Refinement 2026-09-24: page-class pools (Claude, approved by Daniel)

**New evidence.** Production `:8000` served **one request at a time**. Pools were
`[9, 9, 9, 160, 13]`: 3 GDN groups, then FA, then the draft. `N_g = C × needed_g`
with 4.31 GiB free (one max request costs 4.91 GiB) clamped every slab to
exactly one request, and the 0.6 GiB overshoot was silent. A running request's
GDN state is 9 blocks per group (1 live + 7 DFlash spec scratch +
checkpoint). Each GDN pool *was* 9, so a second chat could never allocate at
any length. 1Cat's overlay (one shared id pool, GDN padded 2×) fit about 5
short chats. Full math: `progress-reports/2026-09-24-kv-seat-proposal.md`.

**What changed.** D is kept, but **one slab per page class, not per group**.
FA and GDN have identical bytes per block on this pack (16 × 1,687,552 =
25.75 MiB), so they overlay one backing and one BlockPool, and block ids are
one slot per group at a time, which is sound for equal bytes. The fp16 draft
(2× page) keeps its own slab. Everything this file protects still holds:
native 1648 token page, no token doubling, no FA+draft overlay, no zip-same-N
(each class is sized on its own), LBNHC, kernels unchanged.

**Sizing.** Bounded classes (draft SWA) get `max(needed, max_num_seqs × seat)`,
where seat = the SWA admission blocks for a `long_prefill_token_threshold`
chunk. Growing classes (FA+GDN) split the rest. An overshoot is logged. Integers
are packed in `vllm_kv_cache.plan_page_class_pools` (oracle in
`kv_cache_pages.py`). At 7.5 GiB/GPU: 285 shared + 20 draft blocks, so about 10
short chats, or one 262k context plus 3 short chats.

**Classification.** Independent iff there is more than one page class across
**groups** (a single group whose layers differ packs densely, like vLLM).
Capacity math uses `_layout_if_resolved` and does not require a resolved layout.

**Known consequence.** SimpleCPUOffload assumes one GPU id space. It now
refuses a multi-pool config until the per-pool host tier lands (phase 3).

**Falsifier.** If a probe shows FA+GDN overlay misbehaving (GDN state
corruption on reused FA ids, zeroer or dest-map pages written to the wrong
group), go back to per-group slabs with seat-sized GDN pools and record the
photo here.

---

## Pointers

| | |
|---|---|
| Unify / grouping / slab N | `kv_cache_utils.py` |
| Tensor fields | `../kv_cache_interface.py` (`backing_id`, `num_blocks_of`) |
| Allocate | `../worker/utils.py` `allocate_kv_cache` |
| C++ CHECK | `hybrid_unify_max_page` in `kv_cache_pages` |
| Peel diary | `progress-reports/2026-09-21-lessons.md` |
