# SPDX-License-Identifier: Apache-2.0
"""Per-round draft length for spec decode (tetnic 2026-11-10).

The drafter always drafts the longest level. The scheduler verifies only the
first K tokens of the draft, K picked each round from each request's recent
acceptance, so predictable text gets long drafts and hard text stops paying
to verify tokens that are rarely accepted. Output is unchanged: every token is
still verified by the target.

``VLLM_SPEC_K_LEVELS`` is an ascending comma list ("" = off); its last entry
must equal ``num_speculative_tokens``. ``VLLM_SPEC_K_PIN_ABOVE`` keeps requests
longer than that many tokens at the lowest level (-1 = off): verify attention
costs grow with context, so long contexts pay more for extra drafts.
"""

from __future__ import annotations

import os


def parse_levels(num_speculative_tokens: int) -> list[int] | None:
    raw = os.getenv("VLLM_SPEC_K_LEVELS", "").strip()
    if not raw or not num_speculative_tokens:
        return None
    levels = [int(x) for x in raw.split(",")]
    if (
        levels != sorted(set(levels))
        or levels[0] <= 0
        or levels[-1] != num_speculative_tokens
    ):
        raise ValueError(
            f"VLLM_SPEC_K_LEVELS={raw!r} must be ascending, positive, and end "
            f"at num_speculative_tokens={num_speculative_tokens}"
        )
    return levels


class SpecKController:
    """Move each request up a level after a fully accepted round, down a level
    after a round that accepted under half of its drafts. A batch runs at the
    lowest level among its requests."""

    def __init__(self, levels: list[int]) -> None:
        self.levels = levels
        self.pin_above = int(os.getenv("VLLM_SPEC_K_PIN_ABOVE", "-1"))

    def observe(self, request, num_drafted: int, num_accepted: int) -> None:
        level = request.spec_k_level
        if num_drafted >= self.levels[level] and num_accepted >= num_drafted:
            request.spec_k_level = min(level + 1, len(self.levels) - 1)
        elif num_accepted * 2 < num_drafted:
            request.spec_k_level = max(level - 1, 0)

    def choose(self, requests) -> int:
        return self.levels[min((self._level(r) for r in requests), default=0)]

    def _level(self, request) -> int:
        if 0 <= self.pin_above < request.num_tokens:
            return 0
        return request.spec_k_level
