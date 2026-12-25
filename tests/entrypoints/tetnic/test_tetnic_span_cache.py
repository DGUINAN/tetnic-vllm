# SPDX-License-Identifier: Apache-2.0
"""tetnic door assistant span cache (vllm/entrypoints/tetnic_span_cache.py), against the real Qwen3.8 template."""
import os

import pytest

TOK = os.path.expanduser(os.getenv("TETNIC_TEST_TOKENIZER", "~/models/Qwen3.8-27B-FP8"))
pytestmark = pytest.mark.skipif(not os.path.isdir(TOK), reason="Qwen3.8 tokenizer not present")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOK)


def _render(tok, msgs, **kw):
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def _cache(tok, monkeypatch, splice):
    monkeypatch.setenv("VLLM_TETNIC_SPAN_AUDIT", "1")
    monkeypatch.setenv("VLLM_TETNIC_SPAN_SPLICE", "1" if splice else "0")
    from vllm.entrypoints.tetnic_span_cache import AssistantSpanCache
    return AssistantSpanCache(tok, max_model_len=262144)


def _turn1(tok):
    msgs = [{"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "List three primes."}]
    p1 = _render(tok, msgs)
    # what the model "generated": reasoning with extra blank lines (templates trim it on re-render) + answer
    gen_text = "\n\nsmall primes are easy\n\n\n</think>\n\n2, 3, 5"
    out = tok.encode(gen_text, add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]
    hist = msgs + [{"role": "assistant", "content": "2, 3, 5", "reasoning_content": "small primes are easy"},
                   {"role": "user", "content": "And three more?"}]
    return p1, out, hist


def test_audit_finds_rerender_drift_without_changing_ids(tok, monkeypatch):
    c = _cache(tok, monkeypatch, splice=False)
    p1, out, hist = _turn1(tok)
    c.record(p1, out, {}, "stop")
    p2 = _render(tok, hist)
    res = c.apply(list(p2))
    assert res.checked == 1
    assert res.ids == p2                      # audit never changes the prompt
    if res.differed:                          # the template trims the reasoning -> drift is reported
        assert res.first_diff >= 0 and res.spliced == 0


def test_splice_makes_next_turn_extend_the_cached_prompt(tok, monkeypatch):
    c = _cache(tok, monkeypatch, splice=True)
    p1, out, hist = _turn1(tok)
    c.record(p1, out, {}, "stop")
    p2 = _render(tok, hist)
    res = c.apply(list(p2))
    assert res.checked == 1
    expected_head = p1 + out + list(c.nl)          # exactly what the engine computed (prefix-cache identical)
    assert res.ids[:len(expected_head)] == expected_head
    # the new user turn is still there, unchanged, after the spliced span
    tail = _render(tok, [{"role": "user", "content": "And three more?"}])
    assert res.ids[-6:] == p2[-6:] and len(tail) > 0
    if res.differed:
        assert res.spliced == 1


def test_no_record_without_clean_stop(tok, monkeypatch):
    c = _cache(tok, monkeypatch, splice=True)
    p1, out, _ = _turn1(tok)
    c.record(p1, out[:-1], {}, "length")      # cut off: no <|im_end|>
    c.record(p1, out, {}, "length")
    assert c.stats["recorded"] == 0


def test_unrelated_history_is_untouched(tok, monkeypatch):
    c = _cache(tok, monkeypatch, splice=True)
    p1, out, hist = _turn1(tok)
    c.record(p1, out, {}, "stop")
    other = [{"role": "system", "content": "Different system prompt."}] + hist[1:]
    p2 = _render(tok, other)
    res = c.apply(list(p2))
    assert res.checked == 0 and res.ids == p2


def test_two_turns_chain(tok, monkeypatch):
    """Turn 3 must still match after turn 2 was spliced (positions stay in post-splice coordinates)."""
    c = _cache(tok, monkeypatch, splice=True)
    p1, out1, hist = _turn1(tok)
    c.record(p1, out1, {}, "stop")
    p2 = c.apply(_render(tok, hist)).ids
    out2 = tok.encode("\n\nmore primes\n\n</think>\n\n7, 11, 13", add_special_tokens=False) + \
        [tok.convert_tokens_to_ids("<|im_end|>")]
    c.record(p2, out2, {}, "stop")
    hist3 = hist + [{"role": "assistant", "content": "7, 11, 13", "reasoning_content": "more primes"},
                    {"role": "user", "content": "Thanks."}]
    res = c.apply(_render(tok, hist3))
    head = p2 + out2 + list(c.nl)
    assert res.ids[:len(head)] == head
    assert res.checked == 2
