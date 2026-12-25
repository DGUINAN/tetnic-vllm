# SPDX-License-Identifier: Apache-2.0
"""Assistant token-span cache for the tetnic door (tetnic 2026-11-20).

Intent from 1Cat #1559 (93fe60d763, "agent prefix cache hit-rate"; credit: yangzhuxinyzx / 1Cat). Reimplemented for
the tetnic IPC door, which renders the whole conversation with the chat template on every turn.

Problem: an agent's next turn re-renders the previous assistant reply from its TEXT. Templates that trim reasoning,
re-serialize tool-call arguments or normalize whitespace can produce token ids that differ from the ids the model
actually generated, often by one or two tokens near the start of the reply. Everything after the first differing
token misses the prefix cache, so the engine recomputes the reply and every later message (thousands of tokens per
turn at agent context lengths).

Fix: when a chat finishes cleanly, remember the exact span the model produced (generation prompt + output ids +
the newline after the end-of-turn token), keyed by a digest of the prompt before it. When a later prompt renders
that same history (same digest up to the span start) the re-rendered span is replaced by the exact one, so the
prompt is token-identical to what the engine already has cached.

Knobs:
  VLLM_TETNIC_SPAN_AUDIT=1 (default)  log, per chat, whether a recorded span re-rendered differently (no change to
                                      the prompt). Cheap: one digest per distinct span start.
  VLLM_TETNIC_SPAN_SPLICE=0 (default) 1 = replace differing re-rendered spans with the exact ids.
  VLLM_TETNIC_SPAN_ENTRIES=256        LRU size.
Safety: a splice only happens when the prefix digest matches exactly, the span starts at <|im_start|> and the
rendered message ends at <|im_end|> + newline, the think marker presence agrees, and the result fits
max_model_len. Otherwise the rendered ids are used unchanged.
"""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from vllm.logger import init_logger

logger = init_logger(__name__)


def _digest(tokens) -> bytes:
    return hashlib.blake2b(np.asarray(tokens, dtype=np.int32).tobytes(), digest_size=16).digest()


@dataclass(frozen=True)
class _Span:
    prefix_len: int          # tokens before the span (the span starts with <|im_start|>)
    span: tuple[int, ...]    # generation prompt + generated ids + newline after <|im_end|>


@dataclass
class SpanResult:
    ids: list[int]
    checked: int = 0         # recorded spans found in this prompt's history
    differed: int = 0        # of those, re-rendered differently
    spliced: int = 0         # replaced by the exact ids
    first_diff: int = -1     # earliest token position where a re-render differed (-1 = none)
    detail: str = ""         # first differing span: rendered vs recorded length, offset of the first difference,
                             # and the two token windows there (decoded), for the audit log


class AssistantSpanCache:
    def __init__(self, tokenizer, max_model_len: int):
        self.audit = os.getenv("VLLM_TETNIC_SPAN_AUDIT", "1") == "1"
        self.splice = os.getenv("VLLM_TETNIC_SPAN_SPLICE", "0") == "1"
        self.max_entries = max(1, int(os.getenv("VLLM_TETNIC_SPAN_ENTRIES", "256")))
        self.max_model_len = max_model_len
        self.tok = tokenizer
        vocab = tokenizer.get_vocab()
        self.im_start = vocab.get("<|im_start|>")
        self.im_end = vocab.get("<|im_end|>")
        self.think = vocab.get("<think>")
        self.nl = tuple(tokenizer.encode("\n", add_special_tokens=False))
        self.enabled = (self.audit or self.splice) and None not in (self.im_start, self.im_end) and bool(self.nl)
        self._spans: OrderedDict[bytes, _Span] = OrderedDict()   # key = digest(prompt[:prefix_len])
        self._gen_suffix: dict[str, tuple[int, ...]] = {}
        self.stats = {"recorded": 0, "chats": 0, "checked": 0, "differed": 0, "spliced": 0}
        if not self.enabled and (self.audit or self.splice):
            logger.info("tetnic span cache off: tokenizer has no <|im_start|>/<|im_end|> (not a ChatML template)")

    # -- generation prompt (e.g. "<|im_start|>assistant\n<think>\n") for a chat_template_kwargs set
    def gen_suffix(self, kwargs: dict) -> tuple[int, ...]:
        key = repr(sorted(kwargs.items()))
        hit = self._gen_suffix.get(key)
        if hit is None:
            msgs = [{"role": "user", "content": "x"}]
            with_gen = list(self._ids(self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                                                   **kwargs)))
            without = list(self._ids(self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False,
                                                                  **kwargs)))
            hit = tuple(with_gen[len(without):]) if with_gen[:len(without)] == without else ()
            self._gen_suffix[key] = hit
        return hit

    @staticmethod
    def _ids(x):
        return x["input_ids"] if hasattr(x, "keys") and "input_ids" in x else x

    def record(self, prompt_ids: list[int], output_ids: list[int], kwargs: dict, finish_reason) -> None:
        """A chat finished: remember the exact assistant span if it ended cleanly on <|im_end|>."""
        if not self.enabled or finish_reason != "stop" or not output_ids or output_ids[-1] != self.im_end:
            return
        suffix = self.gen_suffix(kwargs)
        if not suffix or len(prompt_ids) <= len(suffix) or tuple(prompt_ids[-len(suffix):]) != suffix:
            return
        prefix_len = len(prompt_ids) - len(suffix)
        key = _digest(prompt_ids[:prefix_len])
        self._spans[key] = _Span(prefix_len, tuple(suffix) + tuple(output_ids) + self.nl)
        self._spans.move_to_end(key)
        while len(self._spans) > self.max_entries:
            self._spans.popitem(last=False)
        self.stats["recorded"] += 1

    def apply(self, ids: list[int]) -> SpanResult:
        """Audit (and with SPLICE on, repair) the recorded assistant spans inside a freshly rendered prompt."""
        res = SpanResult(ids=ids)
        if not self.enabled or not self._spans:
            return res
        self.stats["chats"] += 1
        # Every recorded span starts at an <|im_start|> of this prompt: digest each candidate start once.
        lens = sorted({s.prefix_len for s in self._spans.values() if s.prefix_len < len(ids)})
        tokens = ids
        # Positions are already in post-splice coordinates: each turn's recorded prompt contains the earlier
        # splices, and spans are visited in ascending order, so a span's start is unchanged by later splices.
        for p in lens:
            plen = p
            if p >= len(tokens) or tokens[p] != self.im_start:
                continue
            span = self._spans.get(_digest(tokens[:p]))
            if span is None or span.prefix_len != plen:
                continue
            try:
                end = tokens.index(self.im_end, p + 1)
            except ValueError:
                continue
            after = end + 1 + len(self.nl)
            if tuple(tokens[end + 1:after]) != self.nl:
                continue
            res.checked += 1
            rendered = tokens[p:after]
            if tuple(rendered) == span.span:
                continue
            res.differed += 1
            if res.first_diff < 0:
                k = next((i for i, (a, b) in enumerate(zip(rendered, span.span)) if a != b),
                         min(len(rendered), len(span.span)))
                res.first_diff = p + k
                try:
                    dec = lambda t: repr(self.tok.decode(list(t[max(0, k - 3):k + 12]))[:120])  # noqa: E731
                    res.detail = (f"rendered {len(rendered)} vs generated {len(span.span)} tokens, first difference "
                                  f"{k} tokens into the reply: rendered {dec(rendered)} generated {dec(span.span)}")
                except Exception:  # noqa: BLE001
                    res.detail = f"rendered {len(rendered)} vs generated {len(span.span)} tokens, offset {k}"
            if not self.splice:
                continue
            if self.think is not None and (self.think in span.span) != (self.think in rendered):
                continue
            new_len = len(tokens) - len(rendered) + len(span.span)
            if new_len >= self.max_model_len:
                continue
            tokens = tokens[:p] + list(span.span) + tokens[after:]
            res.spliced += 1
        res.ids = tokens
        for k in ("checked", "differed", "spliced"):
            self.stats[k] += getattr(res, k)
        return res
