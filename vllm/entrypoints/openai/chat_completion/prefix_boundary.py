# SPDX-License-Identifier: Apache-2.0
"""Where the next chat turn will diverge from this prompt (1Cat #1297 intent).

A follow-up turn repeats the conversation up to the end of the last message,
but not always the generation prompt after it: reasoning templates render a
finished assistant turn differently from the prompt that started it. For a
hybrid (GDN/Mamba) model a prefix hit can only resume where a recurrent state
was saved, so this position is worth a checkpoint. It is found by rendering a
two-token probe with and without the generation prompt (the difference is the
generation-prompt suffix) and accepted only if the real prompt ends with it.

The engine takes it from ``SamplingParams.extra_args["prefix_checkpoint"]``
as the request's shared-prefix junction (vLLM's existing mechanism; see
``Scheduler._requested_junction``). Knob: ``VLLM_PREFIX_BOUNDARY_HINT=1``.
"""

from __future__ import annotations

import json
import os
from typing import Any

EXTRA_ARGS_KEY = "prefix_checkpoint"

# apply_chat_template arguments this helper sets itself.
_OWN_ARGS = ("add_generation_prompt", "continue_final_message", "tokenize",
             "tools", "chat_template", "conversation", "messages")


def enabled() -> bool:
    return os.environ.get("VLLM_PREFIX_BOUNDARY_HINT", "0") == "1"


def _tokens(rendered: Any) -> list[int] | None:
    if rendered is None:
        return None
    if isinstance(rendered, dict) or hasattr(rendered, "keys"):
        rendered = rendered["input_ids"]
    return list(rendered)


class GenerationSuffixBoundary:
    """Caches the generation-prompt suffix per (template, kwargs)."""

    def __init__(self) -> None:
        self._suffix: dict[str, tuple[int, ...] | None] = {}

    @staticmethod
    def _render(tokenizer, chat_template, kwargs, generation: bool):
        kwargs = {k: v for k, v in kwargs.items() if k not in _OWN_ARGS}
        try:
            return _tokens(tokenizer.apply_chat_template(
                [{"role": "user", "content": "x"}],
                chat_template=chat_template,
                add_generation_prompt=generation,
                tokenize=True,
                **kwargs,
            ))
        except Exception:  # noqa: BLE001 - a template we cannot probe: no hint
            return None

    def suffix(self, tokenizer, chat_template, kwargs) -> tuple[int, ...] | None:
        key = json.dumps([chat_template, kwargs], sort_keys=True, default=str)
        if key not in self._suffix:
            with_prompt = self._render(tokenizer, chat_template, kwargs, True)
            without = self._render(tokenizer, chat_template, kwargs, False)
            value = None
            if (with_prompt is not None and without is not None
                    and len(with_prompt) > len(without)
                    and with_prompt[: len(without)] == without):
                value = tuple(with_prompt[len(without):])
            self._suffix[key] = value
        return self._suffix[key]

    def __call__(self, tokenizer, prompt_token_ids, chat_template,
                 kwargs: dict[str, Any]) -> int | None:
        """Token position of the end of the last message, or None."""
        if not prompt_token_ids or not hasattr(tokenizer, "apply_chat_template"):
            return None
        suffix = self.suffix(tokenizer, chat_template, kwargs)
        n = len(prompt_token_ids)
        if (suffix and n > len(suffix)
                and tuple(prompt_token_ids[-len(suffix):]) == suffix):
            return n - len(suffix)
        return None
