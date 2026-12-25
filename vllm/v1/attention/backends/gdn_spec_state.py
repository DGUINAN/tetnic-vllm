# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN speculative-decode state-slot integers.

From: ``vllm/v1/attention/backends/gdn_attn.py``
  ``gather_gdn_state_block_ids`` / ``select_gdn_state_block_ids`` /
  ``build_gdn_spec_decode_state_contract`` (1Cat).

Intent, not a port of the 2508-line builder / DDTree Triton metadata:

- Spec GDN keeps ``width = num_spec + 1`` state slots per request.
- ``spec_state_slot_selectors[i]`` is in ``[1, width]`` and picks column
  ``selector - 1``. Default is ``num_accepted_tokens`` (linear DFlash2).
  DDTree may pick a different committed slot; the two integers are not
  the same name.
- ``mamba_cache_mode == "all"``: slots start at the current page
  ``(seq_len - 1) // page``, not column 0 (prefix of the table).
- Non-spec rows use column ``accepted - 1``, not always column 0.
- Selected slot must be a live block id (not PAD ``-1``, not sealed
  null ``0``). 1Cat only asserted this behind an env flag; the SSM
  Triton path silently skips ``state_idx <= 0``.

C++ is CPU. GPU live uses the Python ATen walk (no D2H). Dual-check
``VLLM_KV_CACHE_PAGES_CHECK=1`` on CPU.
"""

from __future__ import annotations

import os

import torch

PAD_SLOT_ID = -1

_CPP = None
_CPP_TRIED = False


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


def _cpu_i32(t: torch.Tensor) -> bool:
    return (
        t.device.type == "cpu"
        and t.dtype == torch.int32
        and t.is_contiguous()
        and not t.is_sparse
    )


def gdn_gather_state_block_ids_python(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    width: int,
) -> torch.Tensor:
    """Gather ``width`` block-table columns from the current GDN page.

    From: ``gather_gdn_state_block_ids``. 1Cat clamped a short table to
    the last column. That duplicates the last page. CPU raises.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    if block_table.dim() != 2:
        raise ValueError("block_table must be 2D")
    if seq_lens.dim() != 1:
        raise ValueError("seq_lens must be 1D")
    n = int(block_table.size(0))
    if int(seq_lens.size(0)) != n:
        raise ValueError("seq_lens length must match block_table rows")
    cols = int(block_table.size(1))
    seq = seq_lens.to(dtype=torch.long)
    if torch.any(seq < 0).item() if seq.device.type == "cpu" else False:
        raise ValueError("seq_lens must be >= 0")
    current = torch.clamp((seq - 1) // block_size, min=0)
    if n > 0 and block_table.device.type == "cpu":
        need = current + width
        if bool((need > cols).any().item()):
            raise ValueError(
                f"GDN gather needs {width} slots from the current page but "
                f"the table has {cols} columns"
            )
    offsets = torch.arange(
        width, device=block_table.device, dtype=torch.long
    )
    idx = current.unsqueeze(1) + offsets
    if block_table.device.type != "cpu":
        idx = torch.clamp(idx, max=max(cols - 1, 0))
    return torch.gather(block_table, 1, idx)


def gdn_select_state_block_ids_python(
    block_table: torch.Tensor,
    accepted: torch.Tensor,
    num_spec: int,
) -> torch.Tensor:
    """Pick column ``accepted - 1`` (clamped only on GPU).

    From: ``select_gdn_state_block_ids``. 1Cat clamped out-of-range
    accepted into the table. CPU requires ``accepted in [1, num_spec+1]``
    and that column to exist.
    """
    if num_spec < 0:
        raise ValueError(f"num_spec must be >= 0, got {num_spec}")
    if block_table.dim() != 2:
        raise ValueError("block_table must be 2D")
    n = int(block_table.size(0))
    if n == 0:
        return block_table.new_empty((0,), dtype=block_table.dtype)
    if accepted.dim() != 1 or int(accepted.size(0)) != n:
        raise ValueError("accepted length must match block_table rows")
    cols = int(block_table.size(1))
    width = num_spec + 1
    acc = accepted.to(dtype=torch.long)
    if block_table.device.type == "cpu":
        if bool(((acc < 1) | (acc > width)).any().item()):
            raise ValueError(
                f"accepted must be in [1, {width}], got {acc.tolist()}"
            )
        if bool((acc - 1 >= cols).any().item()):
            raise ValueError(
                f"accepted column exceeds table cols={cols}: {acc.tolist()}"
            )
        col = acc - 1
    else:
        col = torch.clamp(acc - 1, min=0, max=max(min(num_spec, cols - 1), 0))
    rows = torch.arange(n, device=block_table.device, dtype=torch.long)
    return block_table[rows, col]


def gdn_check_spec_state_python(
    spec_ids: torch.Tensor,
    accepted: torch.Tensor,
    selectors: torch.Tensor | None,
    num_spec: int,
    pad_id: int = PAD_SLOT_ID,
) -> torch.Tensor:
    """Selectors default to accepted. Selected slot must be a live id.

    From: ``build_gdn_spec_decode_state_contract`` (the asserts were
    behind ``VLLM_SM70_GDN_STATE_CONTRACT_ASSERT``).
    """
    if num_spec < 0:
        raise ValueError(f"num_spec must be >= 0, got {num_spec}")
    if spec_ids.dim() != 2:
        raise ValueError("spec_ids must be 2D [rows, width]")
    n = int(spec_ids.size(0))
    width = num_spec + 1
    if n > 0 and int(spec_ids.size(1)) < width:
        raise ValueError(
            f"spec_ids width {int(spec_ids.size(1))} < num_spec+1={width}"
        )
    if accepted.dim() != 1 or int(accepted.size(0)) != n:
        raise ValueError("accepted rows must match spec_ids rows")
    if selectors is None or selectors.numel() == 0:
        out = accepted.to(dtype=spec_ids.dtype)
    else:
        if selectors.dim() != 1 or int(selectors.size(0)) != n:
            raise ValueError("selector rows must match spec_ids rows")
        out = selectors.to(dtype=spec_ids.dtype)
    if n == 0:
        return out
    if spec_ids.device.type != "cpu":
        return out
    acc = accepted.to(dtype=torch.long)
    sel = out.to(dtype=torch.long)
    if bool(((acc < 1) | (acc > width)).any().item()):
        raise ValueError(
            f"num_accepted_tokens must be in [1, {width}], got {acc.tolist()}"
        )
    if bool(((sel < 1) | (sel > width)).any().item()):
        raise ValueError(
            f"spec_state_slot_selectors must be in [1, {width}], got "
            f"{sel.tolist()}"
        )
    rows = torch.arange(n, dtype=torch.long)
    picked = spec_ids[rows, sel - 1]
    # SSM Triton skips state_idx <= 0 (PAD and sealed null).
    if bool((picked.to(torch.long) <= 0).any().item()):
        raise ValueError(
            f"GDN selected slot is PAD/null, pad_id={pad_id}, got "
            f"{picked.tolist()}"
        )
    return out


def gdn_gather_state_block_ids(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    width: int,
) -> torch.Tensor:
    py_fn = lambda: gdn_gather_state_block_ids_python(
        block_table, seq_lens, block_size, width
    )
    ops = _ops()
    if (
        ops is None
        or not _cpu_i32(block_table)
        or not _cpu_i32(seq_lens)
    ):
        return py_fn()
    try:
        cpp = ops.gdn_gather_state_block_ids(
            block_table, seq_lens, int(block_size), int(width)
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if not torch.equal(cpp, py):
            raise RuntimeError(
                f"gdn_gather_state_block_ids cpp={cpp.tolist()} py={py.tolist()}"
            )
    return cpp


def gdn_select_state_block_ids(
    block_table: torch.Tensor,
    accepted: torch.Tensor,
    num_spec: int,
) -> torch.Tensor:
    py_fn = lambda: gdn_select_state_block_ids_python(
        block_table, accepted, num_spec
    )
    ops = _ops()
    if ops is None or not _cpu_i32(block_table) or not _cpu_i32(accepted):
        return py_fn()
    try:
        cpp = ops.gdn_select_state_block_ids(
            block_table, accepted, int(num_spec)
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if not torch.equal(cpp, py):
            raise RuntimeError(
                f"gdn_select_state_block_ids cpp={cpp.tolist()} py={py.tolist()}"
            )
    return cpp


def gdn_check_spec_state(
    spec_ids: torch.Tensor,
    accepted: torch.Tensor,
    selectors: torch.Tensor | None,
    num_spec: int,
    pad_id: int = PAD_SLOT_ID,
) -> torch.Tensor:
    empty = spec_ids.new_empty((0,), dtype=torch.int32)
    sel = selectors if selectors is not None else empty
    py_fn = lambda: gdn_check_spec_state_python(
        spec_ids, accepted, selectors, num_spec, pad_id
    )
    ops = _ops()
    cpu_ok = (
        _cpu_i32(spec_ids)
        and _cpu_i32(accepted)
        and (sel.numel() == 0 or _cpu_i32(sel))
    )
    if ops is None or not cpu_ok:
        return py_fn()
    try:
        cpp = ops.gdn_check_spec_state(
            spec_ids, accepted, sel, int(num_spec), int(pad_id)
        )
    except AttributeError:
        return py_fn()
    if os.environ.get("VLLM_KV_CACHE_PAGES_CHECK", "0") == "1":
        py = py_fn()
        if not torch.equal(cpp, py):
            raise RuntimeError(
                f"gdn_check_spec_state cpp={cpp.tolist()} py={py.tolist()}"
            )
    return cpp


def gdn_selected_state_ids(
    spec_ids: torch.Tensor,
    selectors: torch.Tensor,
    num_spec: int,
) -> torch.Tensor:
    """Committed GDN block ids: ``spec_ids[row, selector - 1]``."""
    return gdn_select_state_block_ids(spec_ids, selectors, num_spec)
