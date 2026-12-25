# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-group page counts for prefix hits, covering take, and allocate.

Intent (not ``len(blocks) * one_block_size``, not one ``cdiv``):

- ``full_pages(T, page) = T // page`` — prefix-cache hit / first-fresh /
  STORE ready. Leftover tokens in the last page are not a hit.
- ``need_pages(T, page) = ceil(T / page)`` — cover T (allocate,
  coordinator FA trim, LOAD take, SWA window, HiSparse host pads,
  zeroing end). A partial last page still occupies a dest slot.
- ``rswa_gap_blocks`` — R-SWA free range: first is cover of the prompt,
  last exclusive is prefix of the decode-window start.
- ``spec_step_pages`` — extra KV pages after an async load for one spec
  decode step: 0 if no spec, else cover of ``1 + spec + lookahead``.
  The +1 is the sampled token.
- Hybrid groups have **different** pages (FA=16 vs mamba=1568). T=32 →
  prefix 2 and 0, cover 2 and 1.
- FA: null block 0 is never a prefix-cache hit. Mamba/scratch null pads
  are structure (keep them; dest_map skips DMA).
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

_CPP = None
_CPP_TRIED = False
NULL_BLOCK_ID = 0


def _ops():
    global _CPP, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP
    _CPP_TRIED = True
    if os.environ.get("VLLM_KV_CACHE_PAGES_CPP", "1") == "0":
        _CPP = None
        return None
    try:
        import vllm._kv_cache_pages_C  # noqa: F401

        _CPP = torch.ops.vllm_kv_cache
    except Exception:
        _CPP = None
    return _CPP


def cpp_kv_cache_pages_available() -> bool:
    return _ops() is not None


_CORE = None
_CORE_TRIED = False
_CHECK_FLAGS: dict[str, bool] = {}


def _core():
    """The scheduler's per-step page calls through the nanobind KV core
    (``vllm._kv_core_C``, ``csrc/kv_core/page_calls.h``): the same
    ``page_math.h`` integers as the torch ops, without the dispatcher and the
    per-call uint8 tensor (~0.2 µs vs ~20 µs). ``None`` falls back to the
    torch ops, then Python. ``VLLM_KV_CACHE_PAGES_CPP=0`` disables both."""
    global _CORE, _CORE_TRIED
    if _CORE_TRIED:
        return _CORE
    _CORE_TRIED = True
    if os.environ.get("VLLM_KV_CACHE_PAGES_CPP", "1") == "0":
        return None
    try:
        import vllm._kv_core_C as core

        _CORE = core if hasattr(core, "pages_to_allocate") else None
    except Exception:
        _CORE = None
    return _CORE


def check_enabled(env: str = "VLLM_KV_CACHE_PAGES_CHECK") -> bool:
    """Whether to compare against the Python oracle. Read once per process
    on first use (hot path); lab scripts set it before their first call."""
    flag = _CHECK_FLAGS.get(env)
    if flag is None:
        flag = _CHECK_FLAGS[env] = os.environ.get(env, "0") == "1"
    return flag


def full_pages(tokens: int, page: int) -> int:
    if page <= 0:
        raise ValueError(f"page length must be > 0, got {page}")
    if tokens < 0:
        raise ValueError(f"tokens must be >= 0, got {tokens}")
    return tokens // page


def need_pages(tokens: int, page: int) -> int:
    if page <= 0:
        raise ValueError(f"page length must be > 0, got {page}")
    if tokens < 0:
        raise ValueError(f"tokens must be >= 0, got {tokens}")
    return tokens // page + (tokens % page != 0)


def _clip_hit_counts_python(
    tokens: int,
    pages: Sequence[int],
    ids_by_group: Sequence[Sequence[int]],
    allow_short: Sequence[bool],
    covering: bool,
    null_id: int = NULL_BLOCK_ID,
) -> list[int]:
    if tokens < 0:
        raise ValueError(f"tokens must be >= 0, got {tokens}")
    if not (len(pages) == len(ids_by_group) == len(allow_short)):
        raise ValueError("pages, ids_by_group, allow_short length mismatch")
    counts: list[int] = []
    for g, page in enumerate(pages):
        n = need_pages(tokens, int(page)) if covering else full_pages(tokens, int(page))
        ids = ids_by_group[g]
        have = len(ids)
        if allow_short[g]:
            n = min(n, have)
        elif have < n:
            kind = "cover" if covering else "prefix"
            need_name = "need_cover_pages" if covering else "need_full_pages"
            raise IndexError(
                f"{kind} shorter than tokens: "
                f"group={g} have={have} {need_name}={n} "
                f"tokens={tokens} page={page}"
            )
        else:
            for i in range(n):
                if int(ids[i]) == null_id:
                    raise RuntimeError(
                        f"null block {null_id} is not a prefix-cache hit: "
                        f"group={g} col={i} tokens={tokens} page={page}"
                    )
        counts.append(n)
    return counts


def clip_prefix_hit_counts_python(
    tokens: int,
    pages: Sequence[int],
    ids_by_group: Sequence[Sequence[int]],
    allow_short: Sequence[bool],
    null_id: int = NULL_BLOCK_ID,
) -> list[int]:
    return _clip_hit_counts_python(
        tokens, pages, ids_by_group, allow_short, covering=False, null_id=null_id
    )


def clip_cover_hit_counts_python(
    tokens: int,
    pages: Sequence[int],
    ids_by_group: Sequence[Sequence[int]],
    allow_short: Sequence[bool],
    null_id: int = NULL_BLOCK_ID,
) -> list[int]:
    return _clip_hit_counts_python(
        tokens, pages, ids_by_group, allow_short, covering=True, null_id=null_id
    )


def _pack_clip_args(
    pages: Sequence[int],
    ids_by_group: Sequence[Sequence[int]],
    allow_short: Sequence[bool],
):
    off = [0]
    flat: list[int] = []
    for ids in ids_by_group:
        flat.extend(int(x) for x in ids)
        off.append(len(flat))
    return (
        torch.tensor([int(p) for p in pages], dtype=torch.int64),
        torch.tensor(off, dtype=torch.int64),
        torch.tensor(flat, dtype=torch.int64),
        torch.tensor([1 if x else 0 for x in allow_short], dtype=torch.uint8),
    )


def _clip_hit_counts(
    tokens: int,
    pages: Sequence[int],
    ids_by_group: Sequence[Sequence[int]],
    allow_short: Sequence[bool],
    covering: bool,
    null_id: int = NULL_BLOCK_ID,
) -> list[int]:
    """C++ sidecar when present; Python oracle otherwise."""
    py_fn = lambda: _clip_hit_counts_python(
        tokens, pages, ids_by_group, allow_short, covering, null_id=null_id
    )
    ops = _ops()
    if ops is None:
        return py_fn()
    t_pages, t_off, t_ids, t_short = _pack_clip_args(pages, ids_by_group, allow_short)
    try:
        op = ops.clip_cover_hit_counts if covering else ops.clip_prefix_hit_counts
        cpp = op(int(tokens), t_pages, t_off, t_ids, t_short, int(null_id)).tolist()
    except AttributeError:
        return py_fn()
    except RuntimeError as e:
        msg = str(e)
        if "shorter than tokens" in msg:
            raise IndexError(msg) from e
        raise
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            name = "clip_cover_hit_counts" if covering else "clip_prefix_hit_counts"
            raise RuntimeError(f"{name} cpp={cpp} py={py}")
    return cpp


def clip_prefix_hit_counts(
    tokens: int,
    pages: Sequence[int],
    ids_by_group: Sequence[Sequence[int]],
    allow_short: Sequence[bool],
    null_id: int = NULL_BLOCK_ID,
) -> list[int]:
    """Prefix clip: full_pages. Leftover tokens are not a hit."""
    return _clip_hit_counts(
        tokens, pages, ids_by_group, allow_short, covering=False, null_id=null_id
    )


def clip_cover_hit_counts(
    tokens: int,
    pages: Sequence[int],
    ids_by_group: Sequence[Sequence[int]],
    allow_short: Sequence[bool],
    null_id: int = NULL_BLOCK_ID,
) -> list[int]:
    """Cover clip: need_pages. Partial last page still occupies a dest slot.

    Coordinator FA trim and LOAD take use this. Silent ``[:cdiv]`` on a
    short FA list was dest[0] class (claim T, keep fewer pages).
    """
    return _clip_hit_counts(
        tokens, pages, ids_by_group, allow_short, covering=True, null_id=null_id
    )


def _pages_by_group(tokens: int, pages: Sequence[int], covering: bool) -> list[int]:
    py_fn = lambda: [
        need_pages(tokens, int(p)) if covering else full_pages(tokens, int(p))
        for p in pages
    ]
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        op = ops.need_pages if covering else ops.full_pages
        cpp = op(
            int(tokens), torch.tensor([int(p) for p in pages], dtype=torch.int64)
        ).tolist()
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            name = "need_pages" if covering else "full_pages"
            raise RuntimeError(f"{name} cpp={cpp} py={py}")
    return cpp


def need_pages_by_group(tokens: int, pages: Sequence[int]) -> list[int]:
    return _pages_by_group(tokens, pages, covering=True)


def full_pages_by_group(tokens: int, pages: Sequence[int]) -> list[int]:
    return _pages_by_group(tokens, pages, covering=False)


def pages_to_allocate_python(
    tokens: int,
    page: int,
    have: int,
    skip_tokens: int,
    evictable: Sequence[int],
    partial_hit: bool,
    running: bool,
    admission_cap: int = 0,
    recyclable: int = 0,
) -> int:
    """How many free-list pages this request will consume this step.

    Cover T, minus pages already held or skipped by the attention window,
    plus prefix-hit pages still on the free list (touch takes them), plus
    one CoW if the local hit ends mid-page. Running requests have no new
    prefix hits.

    `admission_cap` (0 = none) binds only the *additional* free-pool
    demand, after held/hit/skip/evictable pages are accounted for:
    capping `need` first would erase the reservation after a long prefix
    hit (upstream #69841). `recyclable` counts trailing blocks held
    exclusively by this request (ref_cnt == 1); a sliding step frees them
    and refills the free pool, so the effective cap drops by them (shared
    blocks do not count).
    """
    if page <= 0:
        raise ValueError(f"page length must be > 0, got {page}")
    if tokens < 0 or have < 0 or skip_tokens < 0:
        raise ValueError("tokens/have/skip_tokens must be >= 0")
    if admission_cap < 0:
        raise ValueError("admission_cap must be >= 0")
    if recyclable < 0:
        raise ValueError("recyclable must be >= 0")
    flags = [int(x) for x in evictable]
    for f in flags:
        if f not in (0, 1):
            raise ValueError(f"evictable flags must be 0 or 1, got {f}")
    if running and (flags or partial_hit):
        raise ValueError("running request cannot have prefix-hit blocks")
    if running:
        additional = max(need_pages(tokens, page) - have, 0)
        if admission_cap <= 0:
            return additional
        return min(additional, max(admission_cap - recyclable, 0))
    need = need_pages(tokens, page)
    skip_blocks = full_pages(skip_tokens, page)
    n_computed = len(flags)
    neu = max(need - max(skip_blocks, n_computed + have), 0)
    if partial_hit:
        neu += 1
    skipped_new = max(0, skip_blocks - have)
    additional = neu + sum(flags[skipped_new:])
    if admission_cap <= 0:
        return additional
    return min(additional, max(admission_cap - recyclable, 0))


def can_allocate_pages_python(
    free: int, need: int, watermark: int = 0, reserved: int = 0
) -> bool:
    """Waiting/preempted join a non-empty batch only with watermark headroom.

    Running skips watermark (caller passes 0). reserved is in-flight
    prefill holdback. Skipping watermark is #39734-class.
    """
    if min(free, need, watermark, reserved) < 0:
        raise ValueError("can_allocate_pages counts must be >= 0")
    return free - reserved >= need + watermark


def rswa_gap_blocks_python(
    prompt_tokens: int, processed: int, window: int, page: int
) -> tuple[int, int]:
    """R-SWA gap [first, last) as a cover/prefix mix.

    first = need_pages(prompt): first block fully after the prompt.
    last  = full_pages(max(prompt, processed - window)): exclusive
    upper bound at the decode window start. Prefix for first would
    free a partial prompt page; cover for last would free a page
    still in the window.
    """
    if page <= 0:
        raise ValueError(f"page length must be > 0, got {page}")
    if min(prompt_tokens, processed) < 0:
        raise ValueError("rswa_gap_blocks token counts must be >= 0")
    if window < 1:
        raise ValueError(f"rswa_window must be >= 1, got {window}")
    first = need_pages(prompt_tokens, page)
    window_start = max(prompt_tokens, processed - window)
    last = full_pages(window_start, page)
    return first, last


def rswa_gap_blocks(
    prompt_tokens: int, processed: int, window: int, page: int
) -> tuple[int, int]:
    py_fn = lambda: rswa_gap_blocks_python(
        prompt_tokens, processed, window, page
    )
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp_t = ops.rswa_gap_blocks(
            int(prompt_tokens), int(processed), int(window), int(page)
        )
        cpp = (int(cpp_t[0]), int(cpp_t[1]))
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"rswa_gap_blocks cpp={cpp} py={py}")
    return cpp


def spec_step_pages_python(
    spec_tokens: int, lookahead: int, page: int
) -> int:
    """Extra KV pages a spec decode step needs after an async load.

    Original: 0 if no spec, else cdiv(1 + spec + lookahead, page).
    The +1 is the sampled token. Skipping it means the request cannot
    run after the async load if we are out of kv blocks.
    """
    if spec_tokens < 0 or lookahead < 0:
        raise ValueError("spec_step_pages counts must be >= 0")
    if spec_tokens == 0:
        return 0
    return need_pages(1 + spec_tokens + lookahead, page)


def spec_step_pages(spec_tokens: int, lookahead: int, page: int) -> int:
    py_fn = lambda: spec_step_pages_python(spec_tokens, lookahead, page)
    core = _core()
    if core is not None:
        out = core.spec_step_pages(spec_tokens, lookahead, page)
        if check_enabled() and out != py_fn():
            raise RuntimeError(f"spec_step_pages core={out} py={py_fn()}")
        return out
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = int(
            ops.spec_step_pages(int(spec_tokens), int(lookahead), int(page))
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"spec_step_pages cpp={cpp} py={py}")
    return cpp


def can_allocate_pages(
    free: int, need: int, watermark: int = 0, reserved: int = 0
) -> bool:
    py_fn = lambda: can_allocate_pages_python(free, need, watermark, reserved)
    core = _core()
    if core is not None:
        out = core.can_allocate_pages(free, need, watermark, reserved)
        if check_enabled() and out != py_fn():
            raise RuntimeError(f"can_allocate_pages core={out} py={py_fn()}")
        return out
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = bool(
            int(
                ops.can_allocate_pages(
                    int(free), int(need), int(watermark), int(reserved)
                )
            )
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"can_allocate_pages cpp={cpp} py={py}")
    return cpp


def pages_to_allocate(
    tokens: int,
    page: int,
    have: int,
    skip_tokens: int,
    evictable: Sequence[int],
    partial_hit: bool,
    running: bool,
    admission_cap: int = 0,
    recyclable: int = 0,
) -> int:
    py_fn = lambda: pages_to_allocate_python(
        tokens,
        page,
        have,
        skip_tokens,
        evictable,
        partial_hit,
        running,
        admission_cap,
        recyclable,
    )
    core = _core()
    if core is not None:
        out = core.pages_to_allocate(
            tokens,
            page,
            have,
            skip_tokens,
            evictable,
            bool(partial_hit),
            bool(running),
            admission_cap,
            int(recyclable),
        )
        if check_enabled() and out != py_fn():
            raise RuntimeError(f"pages_to_allocate core={out} py={py_fn()}")
        return out
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = int(
            ops.pages_to_allocate(
                int(tokens),
                int(page),
                int(have),
                int(skip_tokens),
                torch.tensor([int(x) for x in evictable], dtype=torch.uint8),
                1 if partial_hit else 0,
                1 if running else 0,
                int(admission_cap),
                int(recyclable),
            )
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"pages_to_allocate cpp={cpp} py={py}")
    return cpp


def hybrid_group_pattern_python(
    counts: Sequence[int], is_draft: Sequence[bool]
) -> tuple[int, list[int]]:
    """Target n:1 group_size; each draft bucket stays one group.

    From: ``_get_kv_cache_groups_uniform_page_size``. Draft layers must not
    become ``min_num_layers`` (Cycle 8: 5 SWA → LCM 3296).
    """
    if not counts:
        raise ValueError("need at least one layer bucket")
    if len(counts) != len(is_draft):
        raise ValueError("is_draft length must match counts")
    if any(c <= 0 for c in counts):
        raise ValueError("layer counts must be > 0")
    target = [c for c, d in zip(counts, is_draft) if not d]
    pattern = target or list(counts)
    tmin = min(pattern)
    tmax = max(pattern)
    group_size = tmax if tmax * 2 < tmin * 3 else tmin
    out: list[int] = []
    for c, d in zip(counts, is_draft):
        size = c if d else group_size
        n_groups = (c + size - 1) // size
        if d and n_groups != 1:
            raise ValueError(f"draft bucket must stay one group, got {n_groups}")
        out.append(n_groups)
    return group_size, out


def hybrid_group_pattern(
    counts: Sequence[int], is_draft: Sequence[bool]
) -> tuple[int, list[int]]:
    py_fn = lambda: hybrid_group_pattern_python(counts, is_draft)
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        group_size, n_groups = ops.hybrid_group_pattern(
            torch.tensor([int(c) for c in counts], dtype=torch.int64),
            torch.tensor([1 if d else 0 for d in is_draft], dtype=torch.uint8),
        )
        cpp = int(group_size), [int(x) for x in n_groups.tolist()]
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"hybrid_group_pattern cpp={cpp} py={py}")
    return cpp


def hybrid_unify_max_page_python(
    pages: Sequence[int], is_draft: Sequence[bool]
) -> int:
    """Target max page. Draft must not raise it.

    From: ``unify_kv_cache_spec_page_size``. Cycle 8/10 LCM 3296 was
    ``2 * 1648`` after a draft page became the unify max.
    """
    if not pages:
        raise ValueError("need at least one page size")
    if len(pages) != len(is_draft):
        raise ValueError("is_draft length must match pages")
    if any(p <= 0 for p in pages):
        raise ValueError("page sizes must be > 0")
    target = [p for p, d in zip(pages, is_draft) if not d]
    return max(target or list(pages))


def hybrid_unify_max_page(
    pages: Sequence[int], is_draft: Sequence[bool]
) -> int:
    py_fn = lambda: hybrid_unify_max_page_python(pages, is_draft)
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = int(
            ops.hybrid_unify_max_page(
                torch.tensor([int(p) for p in pages], dtype=torch.int64),
                torch.tensor([1 if d else 0 for d in is_draft], dtype=torch.uint8),
            )
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"hybrid_unify_max_page cpp={cpp} py={py}")
    return cpp


def eagle_group_flags_python(
    has_marker: Sequence[bool],
    is_mamba: Sequence[bool],
    has_last_layer: Sequence[bool],
    enabled: bool,
    ds_v4_fallback: bool,
) -> list[int]:
    """Flag drafter KV groups. Mamba is never eagle.

    From: ``_annotate_eagle_groups``. Cycle 7b: unmarked DFlash made
    consumers treat every group (including Mamba) as eagle and zeroed
    align-mode prefix hits.
    """
    n = len(has_marker)
    if len(is_mamba) != n or len(has_last_layer) != n:
        raise ValueError("eagle flag vectors must be the same length")
    if ds_v4_fallback and not enabled:
        raise ValueError("ds_v4 fallback requires eagle_block_drop")
    out = [0] * n
    if not enabled:
        return out
    for i in range(n):
        if has_marker[i] and is_mamba[i]:
            raise ValueError(
                f"mamba group must not carry the draft marker, row {i}"
            )
        if has_marker[i]:
            out[i] = 1
    if ds_v4_fallback:
        for i in range(n):
            if has_last_layer[i]:
                if is_mamba[i]:
                    raise ValueError(
                        f"ds_v4 last layer must not be a mamba group, row {i}"
                    )
                out[i] = 1
                break
    return out


def eagle_group_flags(
    has_marker: Sequence[bool],
    is_mamba: Sequence[bool],
    has_last_layer: Sequence[bool],
    enabled: bool,
    ds_v4_fallback: bool,
) -> list[int]:
    py_fn = lambda: eagle_group_flags_python(
        has_marker, is_mamba, has_last_layer, enabled, ds_v4_fallback
    )
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        flags = ops.eagle_group_flags(
            torch.tensor([1 if x else 0 for x in has_marker], dtype=torch.uint8),
            torch.tensor([1 if x else 0 for x in is_mamba], dtype=torch.uint8),
            torch.tensor(
                [1 if x else 0 for x in has_last_layer], dtype=torch.uint8
            ),
            1 if enabled else 0,
            1 if ds_v4_fallback else 0,
        )
        cpp = [int(x) for x in flags.tolist()]
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"eagle_group_flags cpp={cpp} py={py}")
    return cpp


def eagle_group_ids_fallback_python(
    annotated: Sequence[bool],
    is_mamba: Sequence[bool],
    use_eagle: bool,
) -> list[int]:
    """If use_eagle and no group is flagged, flag non-mamba groups.

    From: ``KVCacheCoordinator.__init__``. Never include Mamba.
    """
    n = len(annotated)
    if len(is_mamba) != n:
        raise ValueError("is_mamba length must match annotated")
    out = [1 if a else 0 for a in annotated]
    for i in range(n):
        if annotated[i] and is_mamba[i]:
            raise ValueError(f"mamba group must never be eagle, row {i}")
    if not use_eagle or any(out):
        return out
    return [0 if m else 1 for m in is_mamba]


def eagle_group_ids_fallback(
    annotated: Sequence[bool],
    is_mamba: Sequence[bool],
    use_eagle: bool,
) -> list[int]:
    py_fn = lambda: eagle_group_ids_fallback_python(
        annotated, is_mamba, use_eagle
    )
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        flags = ops.eagle_group_ids_fallback(
            torch.tensor([1 if x else 0 for x in annotated], dtype=torch.uint8),
            torch.tensor([1 if x else 0 for x in is_mamba], dtype=torch.uint8),
            1 if use_eagle else 0,
        )
        cpp = [int(x) for x in flags.tolist()]
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"eagle_group_ids_fallback cpp={cpp} py={py}")
    return cpp


def eagle_drop_mamba_checkpoint_python(
    is_eagle: Sequence[bool], is_full_attn: Sequence[bool]
) -> bool:
    """Drop mamba checkpoints only if a full-attention group is eagle."""
    if len(is_eagle) != len(is_full_attn):
        raise ValueError("is_full_attn length must match is_eagle")
    return any(e and fa for e, fa in zip(is_eagle, is_full_attn))


def eagle_drop_mamba_checkpoint(
    is_eagle: Sequence[bool], is_full_attn: Sequence[bool]
) -> bool:
    py_fn = lambda: eagle_drop_mamba_checkpoint_python(is_eagle, is_full_attn)
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = bool(
            int(
                ops.eagle_drop_mamba_checkpoint(
                    torch.tensor(
                        [1 if x else 0 for x in is_eagle], dtype=torch.uint8
                    ),
                    torch.tensor(
                        [1 if x else 0 for x in is_full_attn], dtype=torch.uint8
                    ),
                )
            )
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"eagle_drop_mamba_checkpoint cpp={cpp} py={py}")
    return cpp


def dflash2_gdn_chain_parent_ids_python(num_reqs: int, width: int) -> list[list[int]]:
    """Sequential spec GDN: token t reads parent t-1. Not a branch tree."""
    if num_reqs < 0:
        raise ValueError(f"num_reqs must be >= 0, got {num_reqs}")
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    row = [0 if t == 0 else t - 1 for t in range(width)]
    return [list(row) for _ in range(num_reqs)]


def dflash2_gdn_chain_parent_ids_tensor(
    num_reqs: int, width: int
) -> torch.Tensor:
    """CPU int32 [num_reqs, width]. One chain row, copied. Not Python lists."""
    py_fn = lambda: torch.tensor(
        dflash2_gdn_chain_parent_ids_python(num_reqs, width), dtype=torch.int32
    )
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        ids = ops.dflash2_gdn_chain_parent_ids(int(num_reqs), int(width))
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = dflash2_gdn_chain_parent_ids_python(num_reqs, width)
        cpp = [[int(x) for x in row] for row in ids.tolist()]
        if cpp != py:
            raise RuntimeError(f"dflash2_gdn_chain_parent_ids cpp={cpp} py={py}")
    return ids


def dflash2_gdn_chain_parent_ids(num_reqs: int, width: int) -> list[list[int]]:
    ids = dflash2_gdn_chain_parent_ids_tensor(num_reqs, width)
    return [[int(x) for x in row] for row in ids.tolist()]


def gdn_common_spec_plan_python(
    draft_tokens: Sequence[int],
    query_lens: Sequence[int],
    reclassify_mixed: bool,
) -> tuple[list[int], list[int]]:
    """Classify spec vs non-spec once. 48 GDN layers borrow the result.

    From: 1Cat ``compute_common_gdn_attn_metadata``.
    Returns (spec_mask 0/1, counts
    [spec_decodes, spec_tokens, prefills, prefill_tokens, decodes, decode_tokens]).
    spec_decodes==0 means no spec path.
    """
    n = len(draft_tokens)
    if len(query_lens) != n:
        raise ValueError("query_lens length must match draft_tokens")
    mask = [0] * n
    spec_n = 0
    spec_draft_sum = 0
    total_tok = 0
    for i in range(n):
        if query_lens[i] < 0:
            raise ValueError(f"query_lens must be >= 0, row {i}")
        total_tok += int(query_lens[i])
        if draft_tokens[i] >= 0:
            mask[i] = 1
            spec_n += 1
            spec_draft_sum += int(draft_tokens[i])
    if spec_n == 0 or spec_draft_sum == 0:
        return mask, [0, 0, 0, 0, 0, 0]
    n_decode = 0
    n_prefill = 0
    non_spec_tok = 0
    for i in range(n):
        if mask[i]:
            continue
        non_spec_tok += int(query_lens[i])
        if query_lens[i] == 0:
            continue
        if query_lens[i] == 1:
            n_decode += 1
        else:
            n_prefill += 1
    decode_tok = n_decode
    prefill_tok = non_spec_tok - decode_tok
    if reclassify_mixed and n_decode > 0:
        n_prefill += n_decode
        prefill_tok += decode_tok
        n_decode = 0
        decode_tok = 0
    spec_tok = total_tok - prefill_tok - decode_tok
    if spec_tok < 0:
        raise ValueError(f"spec_decode_tokens must be >= 0, got {spec_tok}")
    return mask, [spec_n, spec_tok, n_prefill, prefill_tok, n_decode, decode_tok]


def _cpu_i32(t: torch.Tensor) -> torch.Tensor:
    if t.device.type != "cpu":
        t = t.cpu()
    if t.dtype != torch.int32:
        t = t.to(dtype=torch.int32)
    return t.contiguous()


def gdn_common_spec_plan_from_tensors(
    draft_tokens: torch.Tensor,
    query_lens: torch.Tensor,
    reclassify_mixed: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """C++ walk. Stay in CPU tensors. No Python int lists on the hot path."""
    draft = _cpu_i32(draft_tokens)
    q = _cpu_i32(query_lens)
    ops = _ops()
    if ops is None:
        mask_l, counts_l = gdn_common_spec_plan_python(
            draft.tolist(), q.tolist(), reclassify_mixed
        )
        return (
            torch.tensor(mask_l, dtype=torch.uint8),
            torch.tensor(counts_l, dtype=torch.int64),
        )
    try:
        mask_t, counts_t = ops.gdn_common_spec_plan(
            draft, q, 1 if reclassify_mixed else 0
        )
    except AttributeError:
        mask_l, counts_l = gdn_common_spec_plan_python(
            draft.tolist(), q.tolist(), reclassify_mixed
        )
        return (
            torch.tensor(mask_l, dtype=torch.uint8),
            torch.tensor(counts_l, dtype=torch.int64),
        )
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = gdn_common_spec_plan_python(
            draft.tolist(), q.tolist(), reclassify_mixed
        )
        cpp = (
            [int(x) for x in mask_t.tolist()],
            [int(x) for x in counts_t.tolist()],
        )
        if cpp != py:
            raise RuntimeError(f"gdn_common_spec_plan cpp={cpp} py={py}")
    return mask_t, counts_t


def gdn_common_spec_plan(
    draft_tokens: Sequence[int],
    query_lens: Sequence[int],
    reclassify_mixed: bool = True,
) -> tuple[list[int], list[int]]:
    mask_t, counts_t = gdn_common_spec_plan_from_tensors(
        torch.as_tensor(list(draft_tokens), dtype=torch.int32),
        torch.as_tensor(list(query_lens), dtype=torch.int32),
        reclassify_mixed,
    )
    return [int(x) for x in mask_t.tolist()], [int(x) for x in counts_t.tolist()]


def grouped_verify_tile_plan_python(
    query_lens: Sequence[int], q_heads: int, kv_heads: int
) -> int:
    """GQA 6:1 tiles for the DFlash2 grouped-verify kernel.

    From: ``flash_attn_v100.py`` ``_dflash2_grouped_verify_allowed``.
    Kernel is one group of 6 Q / 1 KV / T in 1..16. n_tiles = n_req * kv_heads.
    """
    if not query_lens:
        raise ValueError("grouped verify needs at least one request")
    if kv_heads < 1:
        raise ValueError(f"kv_heads must be >= 1, got {kv_heads}")
    if q_heads != 6 * kv_heads:
        raise ValueError(
            f"grouped verify GQA must be 6 Q per KV head, got q_heads={q_heads} "
            f"kv_heads={kv_heads}"
        )
    for i, t in enumerate(query_lens):
        if t < 1 or t > 16:
            raise ValueError(
                f"grouped verify query length per request must be in 1..16, "
                f"req {i} got {t}"
            )
    return len(query_lens) * kv_heads


def grouped_verify_tile_plan(
    query_lens: Sequence[int], q_heads: int, kv_heads: int
) -> int:
    py_fn = lambda: grouped_verify_tile_plan_python(query_lens, q_heads, kv_heads)
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = int(
            ops.grouped_verify_tile_plan(
                torch.tensor([int(t) for t in query_lens], dtype=torch.int64),
                int(q_heads),
                int(kv_heads),
            )
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"grouped_verify_tile_plan cpp={cpp} py={py}")
    return cpp


def plan_page_class_pools_python(
    class_key: Sequence[int],
    group_bytes: Sequence[int],
    needed: Sequence[int],
    seat: Sequence[int],
    seats: int,
    available: int,
) -> tuple[list[int], list[int], list[int], list[int], int]:
    """Split a KV byte budget into one block pool per page class.

    From: ``kv_cache_planning._plan_page_class_pools`` (2026-09-24 KV seat).
    Per group: ``class_key`` (same key = same native page, overlay one pool),
    ``group_bytes`` per block (0 = no layers on this PP rank), ``needed``
    pages for one max-len request,
    ``seat`` pages one running request holds (-1 = grows with context).

    Bounded classes get ``max(needed, seats * seat)``. Growing classes split
    the rest by one max-len request's bytes; leftover whole blocks go to the
    fattest. Every pool keeps at least one max-len request; the excess over
    ``available`` is returned as overshoot, never hidden (the old
    ``N_g = C * needed_g`` placed 4.91 GiB on a 4.31 GiB budget).

    Returns (backing per group, blocks per pool, bytes per block per pool,
    needed per pool, overshoot bytes).
    """
    n_groups = len(class_key)
    if n_groups == 0:
        raise ValueError("need at least one group")
    if not (len(group_bytes) == len(needed) == len(seat) == n_groups):
        raise ValueError("group vectors must be the same length")
    if seats < 1:
        raise ValueError(f"seats must be >= 1, got {seats}")
    ids: dict[int, int] = {}
    backings = [ids.setdefault(int(k), len(ids)) for k in class_key]
    n = len(ids)
    bytes_b = [0] * n
    needed_b = [0] * n
    seat_b = [0] * n
    for b, gb, nd, st in zip(backings, group_bytes, needed, seat):
        if gb < 0 or nd < 0 or st < -1:
            raise ValueError("group bytes >= 0, needed >= 0, seat >= -1")
        bytes_b[b] = max(bytes_b[b], int(gb))
        needed_b[b] += int(nd)
        seat_b[b] = -1 if st < 0 or seat_b[b] < 0 else seat_b[b] + int(st)

    def fattest(cands: list[int]) -> int:
        best = cands[0]
        for b in cands[1:]:
            if needed_b[b] * bytes_b[b] > needed_b[best] * bytes_b[best]:
                best = b
        return best

    num_b = [0] * n
    growing = []
    for b in range(n):
        if seat_b[b] < 0:
            growing.append(b)
        else:
            num_b[b] = max(needed_b[b], seats * seat_b[b])
    if not growing:
        growing = [fattest(list(range(n)))]
    rest = int(available) - sum(
        num_b[b] * bytes_b[b] for b in range(n) if b not in growing
    )
    cost = sum(needed_b[b] * bytes_b[b] for b in growing)
    for b in growing:
        num_b[b] = max(0, rest) * needed_b[b] // cost if cost > 0 else 0
    leftover = rest - sum(num_b[b] * bytes_b[b] for b in growing)
    fat = fattest(growing)
    if leftover > 0 and bytes_b[fat] > 0:
        num_b[fat] += leftover // bytes_b[fat]
    for b in range(n):
        num_b[b] = max(num_b[b], needed_b[b], 1)
    total = sum(num_b[b] * bytes_b[b] for b in range(n))
    return backings, num_b, bytes_b, needed_b, max(0, total - int(available))


def plan_page_class_pools(
    class_key: Sequence[int],
    group_bytes: Sequence[int],
    needed: Sequence[int],
    seat: Sequence[int],
    seats: int,
    available: int,
) -> tuple[list[int], list[int], list[int], list[int], int]:
    py_fn = lambda: plan_page_class_pools_python(
        class_key, group_bytes, needed, seat, seats, available
    )
    ops = _ops()
    if ops is None:
        return py_fn()

    def i64(xs: Sequence[int]) -> torch.Tensor:
        return torch.tensor([int(x) for x in xs], dtype=torch.int64)

    try:
        out = ops.plan_page_class_pools(
            i64(class_key),
            i64(group_bytes),
            i64(needed),
            i64(seat),
            int(seats),
            int(available),
        )
    except AttributeError:
        return py_fn()
    cpp = (
        out[0].tolist(),
        out[1].tolist(),
        out[2].tolist(),
        out[3].tolist(),
        int(out[4]),
    )
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"plan_page_class_pools cpp={cpp} py={py}")
    return cpp
