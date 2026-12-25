# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression pairs for the tokenizer-prefix cache thread-safety fix.

Parity  : a real Qwen chat template (multi-turn, with tool calls, >2048
          chars) through the plan->lookup->record path yields EXACTLY the
          full-encode token ids.
Hammer  : one shared cache, renderer_num_workers=4 pool, tiny eviction
          budget; per-step parity must hold and two full runs must be
          bitwise identical.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from vllm.renderers.base import _PrefixTokenizeCache

_tok_cache: "dict[str, object]" = {}


def _load_tokenizer():
    from transformers import AutoTokenizer

    candidates = [
        os.environ.get("TETNIC_QWEN_TOKENIZER", ""),
        "/opt/models/Qwen3.8-27B-FP8",
    ]
    if _tok_cache:
        return _tok_cache["tok"]
    last_err = None
    for path in candidates:
        if not path:
            continue
        try:
            tok = AutoTokenizer.from_pretrained(path)
            _tok_cache["tok"] = tok
            return tok
        except Exception as err:  # noqa: BLE001 - any load failure -> next
            last_err = err
    pytest.skip(f"no local Qwen tokenizer available ({last_err})")


def _tool_call_message(call_id: str, name: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "content": "Let me look that up.",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        ],
    }


def _make_messages(turn_count: int) -> list[dict]:
    """Multi-turn agent conversation: system, then tool-using turns."""
    msgs: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are Garkbit, an engineering assistant for the TETNIC "
                "stack. Answer with code when asked. Keep replies terse. "
            )
            * 12,
        }
    ]
    users = [
        "What is the state of the prefix-tokenize cache branch and which tests pass?",
        "How does the renderer executor bind workers? Show the relevant code path.",
        "Explain the LRU eviction order and when a lookup can miss after a plan hit.",
        "Give me the exact SQL for a one-off CI schedule insert and its cleanup.",
    ]
    tools = [
        ("git_status", {"ref": "garkbit/prefix-tokenize-cache-1120", "verbose": True}),
        ("file_read", {"path": "vllm/renderers/base.py", "decode_content": True}),
        ("log_tail", {"file": "logs/garkbit-14-8-17.log", "n": 40}),
        ("sql_query", {"db": "forge", "readonly": True, "table": "ci_pipeline_schedules"}),
    ]
    for turn in range(turn_count):
        name, args = tools[turn % len(tools)]
        msgs.append(
            {
                "role": "user",
                "content": users[turn % len(users)] + " " + "context " * 20,
            }
        )
        msgs.append(_tool_call_message(f"call_{turn + 1:04d}", name, args))
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{turn + 1:04d}",
                "content": f"{name} -> ok: verified, no residual state. "
                + f"(turn {turn + 1}) " * 4,
            }
        )
        msgs.append(
            {"role": "assistant", "content": f"Turn {turn + 1} summary: done, evidence attached."}
        )
    return msgs


@pytest.fixture(scope="module")
def qwen_text_pair() -> tuple[str, str]:
    tok = _load_tokenizer()
    text1 = tok.apply_chat_template(
        _make_messages(3), add_generation_prompt=True, tokenize=False
    )
    text2 = tok.apply_chat_template(
        _make_messages(5), add_generation_prompt=True, tokenize=False
    )
    assert len(text1) > 2048, f"rendered template too short: {len(text1)}"
    assert len(text2) > len(text1)
    return text1, text2


def _tokenize_full(tok, text: str) -> list[int]:
    return list(tok.encode(text, add_special_tokens=False))


def _cache_step(tok, cache: _PrefixTokenizeCache, text: str) -> list[int]:
    """One _tokenize_prompt cache-path step (vllm/renderers/base.py)."""
    starts, checkpoints, hit_idx = cache.plan(text, {"add_special_tokens": False})
    prefix_ids = cache.lookup(checkpoints[hit_idx][2]) if hit_idx >= 0 else None
    if prefix_ids is not None:
        _, hit_pos, _ = checkpoints[hit_idx]
        tail = list(tok.encode(text[hit_pos:], truncation=False, add_special_tokens=False))
        ids = prefix_ids + tail
        cache.record_full(starts, checkpoints, ids, hit_idx)
    else:
        ids = list(tok.encode(text, truncation=False, add_special_tokens=False))
        cache.record_full(starts, checkpoints, ids)
    return ids


def test_qwen_chat_template_cached_equals_full_encode(qwen_text_pair):
    """Parity: cached ids == uncached ids for a real multi-turn Qwen chat
    template with tool calls (>2048 chars)."""
    tok = _load_tokenizer()
    cache = _PrefixTokenizeCache(tok)
    assert cache._im_start_id is not None, "atomicity probe (see _PrefixTokenizeCache.__init__) failed"
    text1, text2 = qwen_text_pair

    # Step 1: cold miss -> full encode + record.
    ids1 = _cache_step(tok, cache, text1)
    assert ids1 == _tokenize_full(tok, text1)
    # Step 2: identical text -> takes the HIT path (lookup + tail encode);
    # this is the exact code under the lock. Parity must still hold.
    ids1b = _cache_step(tok, cache, text1)
    assert ids1b == ids1 == _tokenize_full(tok, text1)
    # Step 3: longer conversation (shared prefix) -> hit on an earlier
    # checkpoint or clean miss; either way ids must equal the full encode.
    ids2 = _cache_step(tok, cache, text2)
    assert ids2 == _tokenize_full(tok, text2)
    assert len(ids2) > 200, f"sanity: rendered chat template too small ({len(ids2)} tokens)"


def test_hammer_renderer_num_workers4_iteration_stable(qwen_text_pair):
    """Hammer: one shared cache under a 4-thread pool (renderer_num_workers=4
    equivalent, _SwappableExecutor backes one pool) with an eviction budget
    too small to hold every digest. Per-step parity must hold and two runs
    must be bitwise identical."""
    tok = _load_tokenizer()
    text_a, text_b = qwen_text_pair

    def run_shared(texts: tuple[str, str], steps: int) -> list[list[int]]:
        cache = _PrefixTokenizeCache(tok, max_entries=4)  # eviction every step
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(_cache_step, tok, cache, texts[i % 2]) for i in range(steps)
            ]
        out = [f.result() for f in futs]
        for i, ids in enumerate(out):
            assert ids == _tokenize_full(tok, texts[i % 2]), (
                f"worker parity broke at step {i} (len {len(ids)})"
            )
        return out

    r1 = run_shared(qwen_text_pair, 16)
    r2 = run_shared(qwen_text_pair, 16)
    assert len(r1) == len(r2) == 16
    for step, (a, b) in enumerate(zip(r1, r2)):
        assert a == b, f"two full hammer runs differ at step {step}"
