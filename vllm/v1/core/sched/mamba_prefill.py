# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill chunk-end clip for Mamba align mode.

Intent (not a translation of Request fields):

A prefill chunk must end where Mamba state is cacheable — a block
boundary — except the prompt's last chunk, whose slot decode advances
to the boundary. Mandatory early stops strictly inside the chunk:

- next block boundary if the chunk starts mid-block
- last cacheable block position (Eagle drop backs off one block)
- prompt partial-tail hash boundary (fine-grained hits)
- shared-prefix junction (block-floored unless fine-grained)

A block wider than the prefill token budget advances sub-block and
re-aligns at the next boundary. Checkpoint *validity* (backend
alignment) stays with the caller; this clip takes that as a bool.

Wrong end writes SSM state off-slot; the next decode reads garbage.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

_CPP = None
_CPP_TRIED = False


def _ops():
    global _CPP, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP
    _CPP_TRIED = True
    if os.environ.get("VLLM_MAMBA_PREFILL_CPP", "1") == "0":
        _CPP = None
        return None
    try:
        import vllm._kv_cache_pages_C  # noqa: F401

        _CPP = torch.ops.vllm_kv_cache
    except Exception:
        _CPP = None
    return _CPP


def cpp_mamba_prefill_available() -> bool:
    ops = _ops()
    return ops is not None and hasattr(ops, "mamba_prefill_clip")


def mamba_checkpoint_position_python(
    num_tokens: int, hash_block_size: int, eagle_drop: bool, lookahead: int = 0
) -> int:
    if hash_block_size <= 0:
        raise ValueError(f"hash_block_size must be > 0, got {hash_block_size}")
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
    # vLLM get_mamba_prefill_checkpoint_position (#60533, #61589): without
    # EAGLE leave the tokens recomputed on resend - one, or the lookahead hash
    # window when lookahead block hashes are on; EAGLE's block drop already does.
    limit = num_tokens if eagle_drop else num_tokens - max(1, lookahead)
    pos = max(limit, 0) // hash_block_size * hash_block_size
    if eagle_drop:
        pos -= hash_block_size
    return max(pos, 0)


def mamba_prefill_clip_python(
    start: int,
    num_new: int,
    prefill_end: int,
    num_tokens: int,
    prompt_tokens: int,
    block_size: int,
    hash_block_size: int,
    eagle_drop: bool,
    use_internal_checkpoint: bool,
    max_prefill_tokens: int,
    partial_tail_hit: bool,
    fine_grained: bool,
    junction: int,
    lookahead: int = 0,
) -> int:
    if block_size <= 0 or hash_block_size <= 0:
        raise ValueError("block_size and hash_block_size must be > 0")
    if min(start, num_new, prefill_end, num_tokens, prompt_tokens, junction) < 0:
        raise ValueError("token indices must be >= 0")
    if start >= prefill_end:
        return num_new

    last_cache = mamba_checkpoint_position_python(
        num_tokens, block_size, eagle_drop, lookahead
    )
    end = start + num_new
    if use_internal_checkpoint:
        last_cache = 0

    if end < prefill_end:
        aligned_end = end // block_size * block_size
        # Snap only when alignment still advances. The old
        # `or block_size <= max_prefill_tokens` disjunct assigned
        # aligned_end <= start whenever this step's chunk was shorter
        # than one page and the page still fit the budget, returning 0.
        # Scheduler reads 0 as cannot-schedule; the cap recurs; the
        # request holds KV forever. A short unaligned chunk cannot
        # straddle two pages (aligned_end <= start ⇒ end < next boundary).
        if aligned_end > start:
            end = aligned_end

    next_block = (start // block_size + 1) * block_size
    tail = (
        mamba_checkpoint_position_python(
            prompt_tokens, hash_block_size, eagle_drop, lookahead
        )
        if partial_tail_hit and not use_internal_checkpoint
        else 0
    )
    block_floored = start + (junction - start) // block_size * block_size
    junction_stop = (
        junction if fine_grained and junction <= prompt_tokens else block_floored
    )
    stops = (
        next_block
        if start % block_size != 0 and not use_internal_checkpoint
        else 0,
        last_cache,
        tail if last_cache < tail < prompt_tokens else 0,
        junction_stop if start < junction < end else 0,
    )
    end = min((s for s in stops if start < s < end), default=end)
    return max(end - start, 0)


def mamba_prefill_clip(
    start: int,
    num_new: int,
    prefill_end: int,
    num_tokens: int,
    prompt_tokens: int,
    block_size: int,
    hash_block_size: int,
    eagle_drop: bool,
    use_internal_checkpoint: bool,
    max_prefill_tokens: int,
    partial_tail_hit: bool,
    fine_grained: bool,
    junction: int,
    lookahead: int = 0,
) -> int:
    py_fn = lambda: mamba_prefill_clip_python(
        start,
        num_new,
        prefill_end,
        num_tokens,
        prompt_tokens,
        block_size,
        hash_block_size,
        eagle_drop,
        use_internal_checkpoint,
        max_prefill_tokens,
        partial_tail_hit,
        fine_grained,
        junction,
        lookahead,
    )
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = int(
            ops.mamba_prefill_clip(
                int(start),
                int(num_new),
                int(prefill_end),
                int(num_tokens),
                int(prompt_tokens),
                int(block_size),
                int(hash_block_size),
                1 if eagle_drop else 0,
                1 if use_internal_checkpoint else 0,
                int(max_prefill_tokens),
                1 if partial_tail_hit else 0,
                1 if fine_grained else 0,
                int(junction),
                int(lookahead),
            )
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_MAMBA_PREFILL_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"mamba_prefill_clip cpp={cpp} py={py}")
    return cpp


def mamba_align_pages_to_allocate_python(
    tokens: int,
    page: int,
    have: int,
    spec_blocks: int,
    evictable: Sequence[int],
    partial_hit: bool,
    checkpoint_block: bool,
    blocks_allocated: bool,
) -> int:
    """Mamba-align free-list drain this step.

    Cover-style overestimate, capped at 1 live state + CoW + checkpoint
    + spec scratch (first alloc only, vLLM #59759), plus prefix-hit
    pages still on the free list.
    """
    from vllm.v1.core.kv_cache_pages import need_pages

    if page <= 0:
        raise ValueError(f"page length must be > 0, got {page}")
    if min(tokens, have, spec_blocks) < 0:
        raise ValueError("tokens/have/spec_blocks must be >= 0")
    flags = [int(x) for x in evictable]
    for f in flags:
        if f not in (0, 1):
            raise ValueError(f"evictable flags must be 0 or 1, got {f}")
    # Already holding enough (spec length shrank): 0 new pages, never a
    # negative that eats the evictable count or trips can_allocate_pages.
    neu = max(0, need_pages(tokens, page) + spec_blocks - len(flags) - have)
    if partial_hit:
        neu += 1
    if neu > 0:
        cap = 1 + int(partial_hit) + int(checkpoint_block)
        if not blocks_allocated:
            cap += spec_blocks
        neu = min(neu, cap)
    return neu + sum(flags)


def mamba_align_pages_to_allocate(
    tokens: int,
    page: int,
    have: int,
    spec_blocks: int,
    evictable: Sequence[int],
    partial_hit: bool,
    checkpoint_block: bool,
    blocks_allocated: bool,
) -> int:
    py_fn = lambda: mamba_align_pages_to_allocate_python(
        tokens,
        page,
        have,
        spec_blocks,
        evictable,
        partial_hit,
        checkpoint_block,
        blocks_allocated,
    )
    from vllm.v1.core.kv_cache_pages import _core, check_enabled

    core = _core()
    if core is not None:
        out = core.mamba_align_pages_to_allocate(
            tokens,
            page,
            have,
            spec_blocks,
            evictable,
            bool(partial_hit),
            bool(checkpoint_block),
            bool(blocks_allocated),
        )
        if check_enabled("VLLM_MAMBA_PREFILL_CHECK") and out != py_fn():
            raise RuntimeError(
                f"mamba_align_pages_to_allocate core={out} py={py_fn()}"
            )
        return out
    ops = _ops()
    if ops is None:
        return py_fn()
    try:
        cpp = int(
            ops.mamba_align_pages_to_allocate(
                int(tokens),
                int(page),
                int(have),
                int(spec_blocks),
                torch.tensor([int(x) for x in evictable], dtype=torch.uint8),
                1 if partial_hit else 0,
                1 if checkpoint_block else 0,
                1 if blocks_allocated else 0,
            )
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_MAMBA_PREFILL_CHECK", "0") == "1":
        py = py_fn()
        if cpp != py:
            raise RuntimeError(f"mamba_align_pages_to_allocate cpp={cpp} py={py}")
    return cpp


def mamba_align_warmup_pages(tokens: int, page: int, spec_blocks: int) -> int:
    """Mamba-align pages warmup must hold for a cold request of ``tokens``.

    Original warmup used ``cover(T) + spec``. Live ``allocate_slots`` uses
    the physical cap (1 live + CoW + checkpoint + spec), not cover(T).
    Graphs capture this count; under-count EngineDeads. Cold warmup has
    no prefix CoW and no checkpoint (``enable_caching=False`` trajectory).
    """
    return mamba_align_pages_to_allocate(
        tokens,
        page,
        0,
        spec_blocks,
        (),
        False,
        False,
        False,
    )
