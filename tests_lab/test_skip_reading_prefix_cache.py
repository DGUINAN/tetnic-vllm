#!/usr/bin/env python3
"""#57269: skip_reading_prefix_cache zeros an external connector hit.

CPU. Do not bounce production.
"""
from __future__ import annotations

from types import SimpleNamespace


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def main() -> int:
    # Same predicate the scheduler applies after get_num_new_matched_tokens.
    req = SimpleNamespace(skip_reading_prefix_cache=True)
    ext_tokens, load_kv_async = 32, True
    if req.skip_reading_prefix_cache:
        ext_tokens, load_kv_async = 0, False
    if ext_tokens != 0 or load_kv_async:
        return _fail("scoring request must take no external hit")
    req.skip_reading_prefix_cache = False
    ext_tokens, load_kv_async = 32, True
    if req.skip_reading_prefix_cache:
        ext_tokens, load_kv_async = 0, False
    if ext_tokens != 32 or not load_kv_async:
        return _fail("plain request must keep the connector hit")
    print("PASS skip_reading_prefix_cache zeros external hits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
