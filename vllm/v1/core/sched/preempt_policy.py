# SPDX-License-Identifier: Apache-2.0
"""Preemption victim policy (tetnic KV core S4, Python oracle).

Design: progress-reports/2026-09-25-kv-core-cpp-design.md §5 and "S4".

vLLM (FCFS) preempts the newest running request. Under memory pressure that is
often the request that just paid a full re-prefill to resume, so it is evicted
again before it makes progress (preemption test 1: 343 preemptions, 25-30x
slower). Intent here:

- **Cost to bring back.** Preempting frees a request's blocks and resets its
  progress; on resume it recomputes what is not served from the prefix cache.
  Cost = tokens it would recompute (computed, not cached) + a small weight on
  cached tokens (they may be evicted before it resumes). Cheapest goes first.
- **Anti-thrash window.** A request admitted or resumed fewer than
  ``min_steps`` scheduler steps ago is not eligible, unless nobody else is.
- **Never the requester** while another candidate exists (as vLLM).
- Ties go to the newest arrival (vLLM's FCFS fairness).

``policy="vllm"`` (default) keeps vLLM's choice exactly. Knobs:
``VLLM_PREEMPT_POLICY`` (vllm | cost), ``VLLM_PREEMPT_MIN_STEPS``,
``VLLM_PREEMPT_CACHED_WEIGHT``. The C++ port (S4 in the core) takes this as
its parity oracle.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass
class PreemptSettings:
    policy: str = "vllm"
    min_steps: int = 32
    cached_weight: float = 0.1

    @classmethod
    def from_env(cls) -> PreemptSettings:
        policy = os.environ.get("VLLM_PREEMPT_POLICY", "vllm").strip().lower()
        if policy not in ("vllm", "cost"):
            raise ValueError(f"VLLM_PREEMPT_POLICY must be vllm or cost, got {policy!r}")
        return cls(
            policy=policy,
            min_steps=int(os.environ.get("VLLM_PREEMPT_MIN_STEPS", "32")),
            cached_weight=float(os.environ.get("VLLM_PREEMPT_CACHED_WEIGHT", "0.1")),
        )


def resume_cost(num_computed: int, num_cached: int, cached_weight: float) -> float:
    """Tokens a preempted request would pay to come back."""
    cached = min(max(num_cached, 0), num_computed)
    return (num_computed - cached) + cached_weight * cached


def choose_victim(
    running: Sequence[Any],
    requester: Any,
    step: int,
    settings: PreemptSettings,
    num_cached_tokens: Callable[[Any], int],
) -> Any:
    """The running request to preempt so ``requester`` can allocate.

    ``running`` is the candidate slice of the scheduler's running list,
    starting at ``requester`` (requests after it are not scheduled yet this
    step; earlier ones may hold in-flight output); each
    request has ``num_computed_tokens``, ``arrival_time`` and
    ``_admit_step`` (the scheduler step it was last admitted or resumed at).
    Returns ``requester`` itself only when nobody else can go.
    """
    if settings.policy == "vllm" or len(running) == 0:
        return running[-1]
    others = [r for r in running if r is not requester]
    if not others:
        return requester
    settled = [
        r
        for r in others
        if step - getattr(r, "_admit_step", -(10**9)) >= settings.min_steps
    ]
    pool = settled or others

    def key(r: Any) -> tuple[float, float]:
        cost = resume_cost(
            r.num_computed_tokens, num_cached_tokens(r), settings.cached_weight
        )
        # Lower cost first; on ties the newest arrival (largest arrival_time).
        return (cost, -r.arrival_time)

    return min(pool, key=key)
