# SPDX-License-Identifier: Apache-2.0
"""Loader for 1Cat's 79T SM70 prefill attention, built standalone.

Sources: csrc/sm70_79t (1Cat 4d57473db, Apache-2.0), built by
tools/tetnic/build_sm70_79t.py into build/sm70_79t/tetnic_sm70_79t.so under
the op namespace ``_tetnic_79t``. A production tree carries its own copy of
build/ (T11), like build/sm70_int8_decode.
"""

from __future__ import annotations

from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ROOT = Path(__file__).resolve().parents[4]
_SO = _ROOT / "build" / "sm70_79t" / "tetnic_sm70_79t.so"
_ops = None  # None = not tried, False = unavailable


def ops():
    """torch.ops._tetnic_79t, or None when the library is not built."""
    global _ops
    if _ops is None:
        try:
            if not _SO.exists():
                raise FileNotFoundError(str(_SO))
            torch.ops.load_library(str(_SO))
            loaded = torch.ops._tetnic_79t
            if loaded.sm70_d256_gqa_accumulation_bits() != 32:
                raise RuntimeError("79T build accumulates QK in FP16")
            _ops = loaded
            logger.info("SM70 79T prefill attention loaded from %s", _SO)
        except Exception as e:  # noqa: BLE001
            logger.warning("SM70 79T prefill attention unavailable: %s", e)
            _ops = False
    return _ops or None
