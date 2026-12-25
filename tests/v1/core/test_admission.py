# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission when a waiter cannot get KV blocks: fcfs vs backfill."""

from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler

# 16-token blocks; 11 blocks = 10 usable + the null block.
NUM_BLOCKS = 11


def _setup(**kwargs):
    """A running request holding 6 blocks (4 free), then a 5-block waiter
    ("big") ahead of a 2-block waiter ("small")."""
    scheduler = create_scheduler(num_blocks=NUM_BLOCKS, **kwargs)
    (run,) = create_requests(1, num_tokens=88, req_ids=["run"])
    scheduler.add_request(run)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"run": 88}
    big, small = (
        create_requests(1, num_tokens=80, req_ids=["big"])[0],
        create_requests(1, num_tokens=24, req_ids=["small"])[0],
    )
    scheduler.add_request(big)
    scheduler.add_request(small)
    return scheduler, run, big, small


def test_fcfs_stops_at_first_refusal():
    scheduler, _, big, small = _setup(admission_policy="fcfs")
    out = scheduler.schedule()
    assert "big" not in out.num_scheduled_tokens
    assert "small" not in out.num_scheduled_tokens
    assert scheduler.num_admission_skips == 0
    assert scheduler._admission_head is None


def test_backfill_admits_work_that_fits():
    scheduler, _, big, small = _setup(admission_head_age_s=1000.0)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens.get("small") == 24
    assert "big" not in out.num_scheduled_tokens
    # Skipped (deferred) and back at the front of the waiting queue.
    assert big in scheduler.deferred_waiting
    assert scheduler.waiting.peek_request() is big
    assert scheduler.num_admission_skips == 1
    # Not old enough to become the head.
    assert scheduler._admission_head is None


def test_head_reserves_its_blocks_then_runs_first():
    scheduler, run, big, small = _setup(admission_head_age_s=0.0)
    out = scheduler.schedule()
    # big is refused and becomes the head at once; small fits the 4 free
    # blocks but not while leaving the head's 5, so it waits too.
    assert scheduler._admission_head is big
    assert list(scheduler._admission_head_need.values()) == [5]
    assert "big" not in out.num_scheduled_tokens
    assert "small" not in out.num_scheduled_tokens

    # A later arrival cannot jump the head either.
    (late,) = create_requests(1, num_tokens=8, req_ids=["late"])
    scheduler.add_request(late)
    out = scheduler.schedule()
    assert not {"big", "small", "late"} & out.num_scheduled_tokens.keys()

    # The running request finishes: the head is admitted and released, and
    # the rest backfill behind it.
    scheduler.finish_requests("run", RequestStatus.FINISHED_ABORTED)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens.get("big") == 80
    assert out.num_scheduled_tokens.get("small") == 24
    assert out.num_scheduled_tokens.get("late") == 8
    assert scheduler._admission_head is None
    assert scheduler._admission_head_need == {}


def test_aborted_head_is_released():
    scheduler, _, big, small = _setup(admission_head_age_s=0.0)
    scheduler.schedule()
    assert scheduler._admission_head is big
    scheduler.finish_requests("big", RequestStatus.FINISHED_ABORTED)
    out = scheduler.schedule()
    assert scheduler._admission_head is None
    assert out.num_scheduled_tokens.get("small") == 24


def test_request_larger_than_empty_cache_is_rejected():
    scheduler = create_scheduler(num_blocks=NUM_BLOCKS)
    huge, small = (
        create_requests(1, num_tokens=200, req_ids=["huge"])[0],
        create_requests(1, num_tokens=24, req_ids=["small"])[0],
    )
    scheduler.add_request(huge)
    scheduler.add_request(small)
    out = scheduler.schedule()
    # Refused by an empty cache: finished with an error, and the waiter
    # behind it still runs.
    assert scheduler.admission_reject_reqs == {"huge"}
    assert "huge" not in out.num_scheduled_tokens
    assert out.num_scheduled_tokens.get("small") == 24

    # tetnic 11-08: dropped req_id_to_index from ModelRunnerOutput; vLLM #63373 removed the
    # field (rows follow req_ids order). Intent unchanged: same scheduler asserts below.
    outputs = scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=["small"],
            sampled_token_ids=[[1000]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    finished = [
        o.request_id
        for eco in outputs.values()
        for o in eco.outputs
        if o.finish_reason is not None
    ]
    assert finished == ["huge"]
    assert huge.status == RequestStatus.FINISHED_ERROR
    assert huge not in scheduler.deferred_waiting
    assert huge not in scheduler.kv_holding_waiting
    assert huge not in scheduler.waiting


def test_refusal_while_blocks_held_is_not_rejected():
    # The same 5-block waiter behind a running request: blocks are held, so
    # it waits instead of being rejected.
    scheduler, _, big, _ = _setup(admission_head_age_s=1000.0)
    scheduler.schedule()
    assert scheduler.admission_reject_reqs == set()
    assert big.status == RequestStatus.WAITING


def test_stats_report_skips_and_head_age():
    scheduler, _, big, _ = _setup(admission_head_age_s=0.0)
    scheduler.schedule()
    stats = scheduler.make_stats()
    assert stats is not None
    assert stats.num_admission_skips == 2  # big and small
    assert stats.admission_head_age_s >= 0.0
    # Counted since the last stats only.
    assert scheduler.make_stats().num_admission_skips == 0
