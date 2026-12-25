# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

def test_prefix_tokenize_cache_exact_parity_and_incremental_encode():
    from vllm.renderers.base import _PrefixTokenizeCache

    class _CountingChatTokenizer:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def get_vocab(self):
            return {"<|im_start|>": 1000, "<|im_end|>": 1001}

        def encode(self, text: str, **kwargs) -> list[int]:
            self.calls.append(text)
            out: list[int] = []
            idx = 0
            while idx < len(text):
                if text.startswith("<|im_start|>", idx):
                    out.append(1000)
                    idx += len("<|im_start|>")
                elif text.startswith("<|im_end|>", idx):
                    out.append(1001)
                    idx += len("<|im_end|>")
                else:
                    out.append(ord(text[idx]))
                    idx += 1
            return out

    tok = _CountingChatTokenizer()
    cache = _PrefixTokenizeCache(tok)
    assert cache.enabled
    tok.calls.clear()

    sys_part = "<|im_start|>system\n" + ("S" * 1800) + "<|im_end|>\n"
    u1_part = "<|im_start|>user\n" + ("U" * 600) + "<|im_end|>\n"
    gen_part = "<|im_start|>assistant\n<think>\n"
    t1_text = sys_part + u1_part + gen_part

    plan1 = cache.plan(t1_text, {"add_special_tokens": False})
    assert plan1 is not None
    starts1, ckpts1, hit1 = plan1
    assert hit1 == -1
    ids1 = tok.encode(t1_text, add_special_tokens=False)
    cache.record_full(starts1, ckpts1, ids1)
    assert len(tok.calls) == 1

    # Turn 2 appends assistant_1 + tool_1 + gen_part; prefix cache must hit sys+u1!
    a1_part = "<|im_start|>assistant\n<think>\nok\n</think>\nhi<|im_end|>\n"
    u2_part = "<|im_start|>user\nfollow up<|im_end|>\n"
    t2_text = sys_part + u1_part + a1_part + u2_part + gen_part

    tok.calls.clear()
    plan2 = cache.plan(t2_text, {"add_special_tokens": False})
    assert plan2 is not None
    starts2, ckpts2, hit2 = plan2
    assert hit2 >= 0
    _, hit_pos, hit_digest = ckpts2[hit2]
    assert hit_pos == len(sys_part + u1_part)
    tail_ids = tok.encode(t2_text[hit_pos:], add_special_tokens=False)
    assert tok.calls == [a1_part + u2_part + gen_part]
    ids2 = cache.lookup(hit_digest) + tail_ids
    cache.record_full(starts2, ckpts2, ids2, hit2)

    ref_tok = _CountingChatTokenizer()
    assert ids2 == ref_tok.encode(t2_text, add_special_tokens=False)
