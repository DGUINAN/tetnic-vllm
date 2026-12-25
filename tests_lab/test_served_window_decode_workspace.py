#!/usr/bin/env python3
"""Capture dummy seq_len=1 must not become the e5m2 XQA envelope."""
from __future__ import annotations

from vllm.v1.attention.backends.flash_attn_v100 import (
    _DEFAULT_FP8_XQA_MIN_SEQ_LEN,
    served_decode_workspace_tokens,
)


def main() -> int:
    # Cycle 72: 262k table, Triton capture seq_lens=1, max_model_len=262144.
    table = 160 * 1648  # 262k-class FA pages
    captured = served_decode_workspace_tokens(
        table_tokens=table,
        live_hint=1,
        common_max_seq_len=1,
        max_model_len=262144,
        static_decode=True,
    )
    assert captured == 262144, captured
    assert captured >= _DEFAULT_FP8_XQA_MIN_SEQ_LEN, captured

    eager = served_decode_workspace_tokens(
        table_tokens=table,
        live_hint=128,
        common_max_seq_len=128,
        max_model_len=262144,
        static_decode=False,
    )
    assert eager == 128, eager

    # Table shorter than max_model_len: never claim more tokens than pages.
    short_table = served_decode_workspace_tokens(
        table_tokens=4096,
        live_hint=1,
        common_max_seq_len=1,
        max_model_len=262144,
        static_decode=True,
    )
    assert short_table == 4096, short_table
    print("PASS served-window decode envelope")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
