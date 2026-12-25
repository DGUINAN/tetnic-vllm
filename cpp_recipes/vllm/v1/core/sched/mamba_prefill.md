# Recipe: `vllm/v1/core/sched/mamba_prefill.py`

| | |
|---|---|
| **Status** | **packed** (2026-09-18). Chunk-end clip + **align physical cap**. |
| **Gift** | **vLLM** |
| **Python** | `vllm/v1/core/sched/mamba_prefill.py` (oracle). Callers: `scheduler.py` `_mamba_block_aligned_split`; warmup `_reserved_block_count` via `mamba_align_warmup_pages`. |
| **C++** | packed with [kv_cache_pages](../kv_cache_pages.md) `vllm_kv_cache.mamba_prefill_clip` |
| **Oracle** | `mamba_prefill_clip_python` |
| **Kill switch** | `VLLM_MAMBA_PREFILL_CPP=0`. `VLLM_MAMBA_PREFILL_CHECK=1` dual-runs. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_kv_cache_pages.sh` |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_mamba_prefill.py` (CPU). |

## Intent

A Mamba-align prefill chunk must end where SSM state is cacheable (a
block boundary), except the prompt's last partial page. Mandatory early
stops strictly inside the chunk: next block boundary if starting
mid-block, last cacheable position (Eagle drop backs off one block),
partial-tail hash boundary, shared-prefix junction (block-floored
unless fine-grained). Wrong end writes state off-slot; decode reads
garbage.

Checkpoint *validity* (backend alignment) stays Python. This clip takes
that as a bool.

**Physical cap** (`mamba_align_pages_to_allocate`): mamba-align does not
occupy `cover(T)` GPU pages. Admission is min(cover-style overestimate,
1 live state + CoW + checkpoint + spec scratch) plus prefix hits still
free. Folding this into FA `pages_to_allocate` would over-admit FA or
under-admit mamba.

**Warmup** (`mamba_align_warmup_pages`): CUDA-graph capture hand-builds
`SchedulerOutput`s and must hold what `allocate_slots` holds. Original
warmup used `cover(T)+spec`. That over-reserves once T exceeds one page
(27B page 1568, 8k → 6 vs 1). Cold warmup: no prefix CoW, no checkpoint.

## When main updates this Python

- **Extend C++** if stop set, Eagle back-off, or last-page exemption changes.
- **Stay Python** for `is_mamba_prefill_checkpoint_valid` (backend
  alignment) and Request field gathering.
- **Extend C++** if the 1+CoW+checkpoint+spec physical cap changes.

## Invariants

- `block_size > 0`, `hash_block_size > 0`, indices `>= 0`.
- `start >= prefill_end` → return `num_new` (decode / past prefill).
- Floor-div for `(junction - start) // page` is Python floor (negative
  `a` in C++ `/` truncates toward zero — `floor_div` in `page_math.h`).
- Last partial page (`end >= prefill_end` and start aligned to last
  cacheable page) is not alignment-floored.
- Sub-block junction is not a stop.

## Complexities / traps

- Same sidecar as page counts (`vllm._kv_cache_pages_C`), new op name.
- A TORCH op with **no tensor arguments** does not dispatch a CPU kernel.
  Register `CompositeExplicitAutograd` (same trap as BlockPool init).
- 27B lab forces attention page == mamba page (1568). Clip still uses
  the mamba page so a later 16-vs-1568 split cannot skip the boundary.
- `max_prefill_tokens` is already min'd with long-prefill threshold by
  the caller.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | `_mamba_block_aligned_split` Python | packed clip; checkpoint validity stays Python |
| 2026-09-18 | `f730a93` | mamba-align `get_num_blocks_to_allocate` physical cap | packed `mamba_align_pages_to_allocate`; not FA `pages_to_allocate` |
| 2026-09-19 | `f730a93` | warmup `_reserved_block_count` still `cover(T)+spec` for align | `mamba_align_warmup_pages` = cold physical cap. Graphs capture this. Original cover over-reserves once T exceeds one page. |
| 2026-09-21 | 1Cat `777b7dfa` | mamba split must make progress | **rewrite.** Snap to aligned_end only if it advances past start. `max_prefill_tokens` kept on the op (ABI); unused for the snap. |

## Do not

- Line-translate Request accessors into C++.
- Use C++ `/` for possibly-negative `(junction - start)`.
- Unique-fill.
