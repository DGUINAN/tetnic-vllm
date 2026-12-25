# SPDX-License-Identifier: Apache-2.0
"""Preemption victim policy (KV core S4 oracle)."""

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.preempt_policy import (
    PreemptSettings,
    choose_victim,
    resume_cost,
)


def _req(name, computed, cached, admit_step, arrival):
    r = SimpleNamespace(
        name=name,
        num_computed_tokens=computed,
        arrival_time=arrival,
        _admit_step=admit_step,
    )
    r.cached = cached
    return r


def _cached(r):
    return r.cached


COST = PreemptSettings(policy="cost", min_steps=32, cached_weight=0.1)


def test_vllm_policy_is_the_newest_running_request():
    a, b = _req("a", 100, 0, 0, 1.0), _req("b", 5000, 0, 0, 2.0)
    assert choose_victim([a, b], a, 100, PreemptSettings(), _cached) is b


def test_resume_cost_counts_uncached_tokens_and_a_share_of_cached():
    assert resume_cost(1000, 600, 0.1) == pytest.approx(400 + 60)
    assert resume_cost(100, 500, 0.1) == pytest.approx(10)  # capped at computed
    assert resume_cost(100, -1, 0.1) == pytest.approx(100)


def test_cost_picks_the_cheapest_to_bring_back():
    old_big = _req("old_big", 20000, 0, 0, 1.0)
    cheap = _req("cheap", 3000, 2900, 0, 2.0)
    new_big = _req("new_big", 15000, 0, 0, 3.0)
    requester = _req("req", 10, 0, 0, 4.0)
    running = [old_big, cheap, new_big, requester]
    assert choose_victim(running, requester, 100, COST, _cached) is cheap


def test_cost_skips_requests_inside_the_anti_thrash_window():
    # `resumed` just paid a full re-prefill (vLLM would preempt it: newest).
    settled = _req("settled", 8000, 0, 0, 1.0)
    resumed = _req("resumed", 6000, 0, 95, 2.0)
    requester = _req("req", 10, 0, 0, 3.0)
    running = [settled, resumed, requester]
    assert choose_victim(running, requester, 100, COST, _cached) is settled
    assert choose_victim(running, requester, 127, COST, _cached) is resumed


def test_window_falls_back_when_everyone_is_inside_it():
    a = _req("a", 9000, 0, 99, 1.0)
    b = _req("b", 4000, 0, 99, 2.0)
    requester = _req("req", 10, 0, 99, 3.0)
    assert choose_victim([a, b, requester], requester, 100, COST, _cached) is b


def test_never_the_requester_while_someone_else_can_go():
    a = _req("a", 50000, 0, 0, 1.0)
    requester = _req("req", 10, 0, 0, 2.0)
    assert choose_victim([a, requester], requester, 100, COST, _cached) is a
    assert choose_victim([requester], requester, 100, COST, _cached) is requester


def test_ties_go_to_the_newest_arrival():
    a = _req("a", 1000, 0, 0, 1.0)
    b = _req("b", 1000, 0, 0, 2.0)
    requester = _req("req", 10, 0, 0, 3.0)
    assert choose_victim([a, b, requester], requester, 100, COST, _cached) is b


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("VLLM_PREEMPT_POLICY", "cost")
    monkeypatch.setenv("VLLM_PREEMPT_MIN_STEPS", "8")
    monkeypatch.setenv("VLLM_PREEMPT_CACHED_WEIGHT", "0.5")
    s = PreemptSettings.from_env()
    assert (s.policy, s.min_steps, s.cached_weight) == ("cost", 8, 0.5)
    monkeypatch.setenv("VLLM_PREEMPT_POLICY", "random")
    with pytest.raises(ValueError):
        PreemptSettings.from_env()


@pytest.mark.parametrize(("policy", "victim"), [("vllm", 2), ("cost", 1)])
def test_scheduler_uses_the_policy(monkeypatch, policy, victim):
    """Three requests fill the pool; the oldest needs a new block. vLLM
    preempts the newest (80 computed tokens); "cost" preempts the cheapest to
    bring back (48)."""
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    from .utils import create_requests, create_scheduler

    monkeypatch.setenv("VLLM_PREEMPT_POLICY", policy)
    monkeypatch.setenv("VLLM_PREEMPT_MIN_STEPS", "0")
    scheduler = create_scheduler(
        max_num_batched_tokens=512,
        block_size=16,
        num_blocks=13,  # 12 usable (block 0 is the null block)
        enable_prefix_caching=False,
    )
    reqs = [
        create_requests(1, num_tokens=n, block_size=16, req_ids=[f"r{i}"])[0]
        for i, n in enumerate((64, 48, 80))
    ]
    for r in reqs:
        scheduler.add_request(r)
    out = scheduler.schedule()
    assert len(out.num_scheduled_tokens) == 3
    # tetnic 11-08: dropped req_id_to_index from ModelRunnerOutput; vLLM #63373 removed the
    # field (rows follow req_ids order). Intent unchanged: same scheduler asserts below.
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=[r.request_id for r in reqs],
            sampled_token_ids=[[0], [0], [0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    scheduler.schedule()
    preempted = [i for i, r in enumerate(reqs) if r.status == RequestStatus.PREEMPTED]
    assert preempted == [victim]
