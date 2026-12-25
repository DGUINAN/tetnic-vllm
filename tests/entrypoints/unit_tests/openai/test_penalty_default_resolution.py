# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for presence_penalty / frequency_penalty resolution from
default_sampling_params in ChatCompletionRequest, BatchChatCompletionRequest
and CompletionRequest.

Regression test for https://github.com/vllm-project/vllm/issues/50767:
these two penalties defaulted to 0.0 (not None) and to_sampling_params()
forwarded them straight through, so server-side defaults coming from
--override-generation-config / generation_config.json were silently
discarded on the /v1/chat/completions and /v1/completions endpoints.
"""

import vllm.envs as envs
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.completion.protocol import (
    CompletionRequest,
)

_DEFAULTS = {"presence_penalty": 1.5, "frequency_penalty": 0.5}


def _chat(**kwargs):
    return ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        **kwargs,
    )


def _batch(**kwargs):
    conversation = [{"role": "user", "content": "hi"}]
    request = BatchChatCompletionRequest(
        model="test-model", messages=[conversation], **kwargs
    )
    return request.to_chat_completion_request(conversation)


class TestChatCompletionPenaltyDefaults:
    def test_defaults_applied_when_client_omits(self):
        """Server-default penalties are applied when the client sends none."""
        sp = _chat().to_sampling_params(100, _DEFAULTS)
        assert sp.presence_penalty == 1.5
        assert sp.frequency_penalty == 0.5

    def test_client_value_overrides_default(self):
        """An explicit client penalty wins over the server default."""
        sp = _chat(presence_penalty=0.2).to_sampling_params(100, _DEFAULTS)
        assert sp.presence_penalty == 0.2
        assert sp.frequency_penalty == 0.5

    def test_falls_back_to_zero_without_default(self):
        """Without a server default the neutral 0.0 is used (no regression)."""
        sp = _chat().to_sampling_params(100, {})
        assert sp.presence_penalty == 0.0
        assert sp.frequency_penalty == 0.0


class TestBatchChatCompletionPenaltyDefaults:
    def test_defaults_applied_when_client_omits(self):
        """Server-default penalties reach every conversation of a batch."""
        sp = _batch().to_sampling_params(100, _DEFAULTS)
        assert sp.presence_penalty == 1.5
        assert sp.frequency_penalty == 0.5

    def test_client_value_overrides_default(self):
        """An explicit client penalty, even 0.0, wins over the server default."""
        sp = _batch(presence_penalty=0.0, frequency_penalty=0.2).to_sampling_params(
            100, _DEFAULTS
        )
        assert sp.presence_penalty == 0.0
        assert sp.frequency_penalty == 0.2


class TestCompletionPenaltyDefaults:
    def test_defaults_applied_when_client_omits(self):
        sp = CompletionRequest(model="test-model", prompt="hi").to_sampling_params(
            16, _DEFAULTS
        )
        assert sp.presence_penalty == 1.5
        assert sp.frequency_penalty == 0.5

    def test_client_value_overrides_default(self):
        sp = CompletionRequest(
            model="test-model", prompt="hi", frequency_penalty=0.9
        ).to_sampling_params(16, _DEFAULTS)
        assert sp.presence_penalty == 1.5
        assert sp.frequency_penalty == 0.9


GREEDY_DEFAULTS = {
    "temperature": 0.0,
    "presence_penalty": 1.5,
    "frequency_penalty": 0.5,
    "repetition_penalty": 1.8,
}


def _chat_greedy(**kwargs):
    return ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        **kwargs,
    )


def _compl(**kwargs):
    return CompletionRequest(model="test-model", prompt="hi", **kwargs)


class TestGreedyNeutralPenalties1564:
    """1Cat #1564 (commit 90000203bb): at temperature=0 the argmax is
    deterministic, so neutral penalties must be used even when a server
    default sets non-neutral values; explicit user values always win."""

    def test_greedy_neutralizes_server_defaults_chat(self):
        sp = _chat_greedy(temperature=0.0).to_sampling_params(100, GREEDY_DEFAULTS)
        assert sp.temperature == 0.0
        assert sp.presence_penalty == 0.0
        assert sp.frequency_penalty == 0.0
        assert sp.repetition_penalty == 1.0

    def test_greedy_neutralizes_server_defaults_completion(self):
        sp = _compl(temperature=0.0).to_sampling_params(100, GREEDY_DEFAULTS)
        assert sp.temperature == 0.0
        assert sp.presence_penalty == 0.0
        assert sp.frequency_penalty == 0.0
        assert sp.repetition_penalty == 1.0

    def test_explicit_penalty_wins_under_greedy(self):
        sp = _chat_greedy(
            temperature=0.0,
            presence_penalty=0.4,
            frequency_penalty=0.3,
            repetition_penalty=1.2,
        ).to_sampling_params(100, GREEDY_DEFAULTS)
        assert sp.presence_penalty == 0.4
        assert sp.frequency_penalty == 0.3
        assert sp.repetition_penalty == 1.2

    def test_non_greedy_still_applies_server_defaults_chat(self):
        # Regression guard: the 1564 change must not affect temp>0 paths.
        sp = _chat_greedy(temperature=0.8).to_sampling_params(100, GREEDY_DEFAULTS)
        assert sp.presence_penalty == 1.5
        assert sp.frequency_penalty == 0.5
        assert sp.repetition_penalty == 1.8

    def test_non_greedy_still_applies_server_defaults_completion(self):
        sp = _compl(temperature=0.8).to_sampling_params(100, GREEDY_DEFAULTS)
        assert sp.presence_penalty == 1.5
        assert sp.frequency_penalty == 0.5
        assert sp.repetition_penalty == 1.8

    def test_greedy_neutralizes_server_defaults_responses(self):
        from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

        req = ResponsesRequest(
            model="test-model",
            input="hi",
            temperature=0.0,
            presence_penalty=None,
            frequency_penalty=None,
            repetition_penalty=None,
        )
        sp = req.to_sampling_params(100, GREEDY_DEFAULTS)
        assert sp.presence_penalty == 0.0
        assert sp.frequency_penalty == 0.0
        assert sp.repetition_penalty == 1.0


class TestGreedyNeutralKnoff1564:
    """VLLM_GREEDY_NEUTRAL_PENALTIES=0 restores the pre-1564 behavior: at
    temperature=0 the server default applies when the user left the penalty
    unset (no neutralization)."""

    @staticmethod
    def _set_knob_off(monkeypatch):
        monkeypatch.setenv("VLLM_GREEDY_NEUTRAL_PENALTIES", "0")
        try:
            envs.__getattr__.cache_clear()
        except AttributeError:
            pass  # envs cache not enabled in this process

    def test_knob_off_greedy_applies_server_defaults_chat(self, monkeypatch):
        self._set_knob_off(monkeypatch)
        sp = _chat_greedy(temperature=0.0).to_sampling_params(100, GREEDY_DEFAULTS)
        assert sp.presence_penalty == 1.5
        assert sp.frequency_penalty == 0.5
        assert sp.repetition_penalty == 1.8

    def test_knob_off_greedy_applies_server_defaults_completion(self, monkeypatch):
        self._set_knob_off(monkeypatch)
        sp = _compl(temperature=0.0).to_sampling_params(100, GREEDY_DEFAULTS)
        assert sp.presence_penalty == 1.5
        assert sp.frequency_penalty == 0.5
        assert sp.repetition_penalty == 1.8

    def test_knob_off_explicit_penalty_still_wins(self, monkeypatch):
        self._set_knob_off(monkeypatch)
        sp = _chat_greedy(
            temperature=0.0,
            presence_penalty=0.4,
            frequency_penalty=0.3,
            repetition_penalty=1.2,
        ).to_sampling_params(100, GREEDY_DEFAULTS)
        assert sp.presence_penalty == 0.4
        assert sp.frequency_penalty == 0.3
        assert sp.repetition_penalty == 1.2
