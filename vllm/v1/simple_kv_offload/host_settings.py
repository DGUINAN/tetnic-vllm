# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host tier settings, read from the environment at startup.

Every host-tier choice is a startup knob, not a constant. The launch script
(``launch-fp8-dflash2-prod.sh``) exports these with the production defaults;
``progress-reports/HOST-TIER.md`` documents each one. Invalid values fail the
boot instead of silently falling back. Capacity is ``--kv-offloading-size``
(launch knob ``KV_OFFLOAD_GB``) and is not repeated here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from vllm.logger import init_logger

logger = init_logger(__name__)

PIN_CHOICES = ("auto", "on", "off")
PRIORITY_CHOICES = ("low", "normal")
MODE_CHOICES = ("eager", "lazy")
PREEMPT_SNAPSHOT_CHOICES = ("async", "sync", "off")


@dataclass(frozen=True)
class HostTierSettings:
    # VLLM_KV_HOST_PIN: page-lock the host KV buffers (cudaHostRegister).
    # auto = when the platform supports pinned memory; on = required (boot
    # fails without it); off = pageable memory (slower DMA, no locked RAM).
    pin: str = "auto"
    # VLLM_KV_HOST_DRAFT=1: every page-class pool transfers (the draft window
    # too), so a host hit re-prefills nothing.
    draft: bool = False
    # VLLM_KV_HOST_DRAFT_FRACTION: share of host bytes for the pools other
    # than the largest one (the draft slab). Unset = the GPU pools' ratio.
    draft_fraction: float | None = None
    # VLLM_KV_HOST_STREAM_PRIORITY: CUDA stream priority of the host copies.
    # low = yield to compute (default); normal = compete with it.
    stream_priority: str = "low"
    # VLLM_KV_HOST_MODE: eager = store pages as they are computed; lazy =
    # store only blocks about to be evicted (one transferable pool only).
    mode: str = "eager"
    # VLLM_KV_HOST_PREEMPT_SNAPSHOT: what a preempted request leaves on host
    # so it resumes where it stopped (design doc S5d). Eager mode only.
    # async = its unstored pages (and GDN state at its last page boundary)
    # are copied after the step's forward while the GPU blocks stay pinned;
    # the request that needed the room waits for them instead of preempting
    # another. sync = the copy runs before the step's forward and the blocks
    # are free at once (preemption steps stall for the copy). off = upstream:
    # the unstored pages are dropped.
    preempt_snapshot: str = "async"
    # VLLM_KV_HOST_PREEMPT_FLUSH: on a step with preemptions, the worker
    # waits for every in-flight host load/store before the forward
    # (upstream). Every transfer already holds a ref on its GPU blocks until
    # the worker reports it done, and sync snapshots are GPU-ordered, so a
    # preempted request's freed blocks cannot be reused under a transfer;
    # 0 skips the wait. Default 1 until measured on GPU.
    preempt_flush: bool = True


def _choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = os.environ.get(name, default).strip().lower()
    if value not in choices:
        raise ValueError(f"{name}={value!r}: expected one of {', '.join(choices)}")
    return value


def _flag(name: str, default: str = "0") -> bool:
    value = os.environ.get(name, default).strip()
    if value not in ("0", "1"):
        raise ValueError(f"{name}={value!r}: expected 0 or 1")
    return value == "1"


def host_tier_settings() -> HostTierSettings:
    fraction = os.environ.get("VLLM_KV_HOST_DRAFT_FRACTION", "").strip()
    draft_fraction = None
    if fraction and fraction.lower() != "auto":
        draft_fraction = float(fraction)
        if not 0.0 < draft_fraction < 1.0:
            raise ValueError(
                f"VLLM_KV_HOST_DRAFT_FRACTION={fraction!r}: expected 0 < f < 1 or auto"
            )
    return HostTierSettings(
        pin=_choice("VLLM_KV_HOST_PIN", "auto", PIN_CHOICES),
        draft=_flag("VLLM_KV_HOST_DRAFT"),
        draft_fraction=draft_fraction,
        stream_priority=_choice(
            "VLLM_KV_HOST_STREAM_PRIORITY", "low", PRIORITY_CHOICES
        ),
        mode=_choice("VLLM_KV_HOST_MODE", "eager", MODE_CHOICES),
        preempt_snapshot=_choice(
            "VLLM_KV_HOST_PREEMPT_SNAPSHOT", "async", PREEMPT_SNAPSHOT_CHOICES
        ),
        preempt_flush=_flag("VLLM_KV_HOST_PREEMPT_FLUSH", "1"),
    )


def resolve_pin(settings: HostTierSettings) -> bool:
    """Whether to page-lock the host KV buffers."""
    from vllm.utils.torch_utils import PIN_MEMORY

    if settings.pin == "off":
        return False
    if settings.pin == "on" and not PIN_MEMORY:
        raise RuntimeError(
            "VLLM_KV_HOST_PIN=on but pinned memory is not available on this platform"
        )
    return bool(PIN_MEMORY)


def log_host_tier_settings(role: str) -> None:
    s = host_tier_settings()
    logger.info(
        "Host tier settings (%s): pin=%s (resolved %s) draft=%s draft_fraction=%s "
        "stream_priority=%s mode=%s preempt_snapshot=%s preempt_flush=%d",
        role,
        s.pin,
        "pinned" if resolve_pin(s) else "pageable",
        int(s.draft),
        "auto" if s.draft_fraction is None else f"{s.draft_fraction:.3f}",
        s.stream_priority,
        s.mode,
        s.preempt_snapshot,
        int(s.preempt_flush),
    )
