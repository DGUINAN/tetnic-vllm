# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reasoning parser for LFM2.5-24B-A2B (tetnic).

The model's chat template opens ``<think>`` itself, so the model output holds only the closing ``</think>``: reasoning, then
``</think>``, then the answer. This parser puts everything before ``</think>`` in ``reasoning`` and the rest in ``content``
(streaming and not), so a client (e.g. a HumanEval harness) never sees the think markup in ``content``.

With ``chat_template_kwargs={"enable_thinking": false}`` (tetnic's patched template pre-closes the block) there is no
``</think>`` in the output and the whole output is ``content``. A generation cut off while still reasoning has
``content`` None and the text in ``reasoning`` (raise max_tokens; the model always reasons first).
"""

from collections.abc import Iterable, Sequence

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.reasoning.deepseek_r1_reasoning_parser import DeepSeekR1ReasoningParser


class Lfm2ReasoningParser(DeepSeekR1ReasoningParser):
    def __init__(self, tokenizer, *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)
        enable = (kwargs.get("chat_template_kwargs") or {}).get("enable_thinking", True)
        self._thinking = True if enable is None else bool(enable)

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        return True if not self._thinking else super().is_reasoning_end(input_ids)

    def is_reasoning_end_streaming(self, input_ids: Sequence[int], delta_ids: Iterable[int]) -> bool:
        return True if not self._thinking else super().is_reasoning_end_streaming(input_ids, delta_ids)

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        return input_ids if not self._thinking else super().extract_content_ids(input_ids)

    def extract_reasoning(self, model_output: str, request) -> tuple[str | None, str | None]:
        if not self._thinking:
            return None, model_output
        return super().extract_reasoning(model_output, request)

    def extract_reasoning_streaming(self, previous_text, current_text, delta_text, previous_token_ids,
                                    current_token_ids, delta_token_ids) -> DeltaMessage | None:
        if not self._thinking:
            return DeltaMessage(content=delta_text) if delta_text else None
        return super().extract_reasoning_streaming(previous_text, current_text, delta_text, previous_token_ids,
                                                   current_token_ids, delta_token_ids)
