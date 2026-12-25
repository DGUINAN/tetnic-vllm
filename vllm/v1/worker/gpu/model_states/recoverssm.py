# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import time
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.recoverssm_metadata import RecoverSSMMetadata
from vllm.v1.worker.utils import AttentionGroup, groups_with_metadata_builders

logger = init_logger(__name__)


class _CommitProfile:
    """``VLLM_GDN_COMMIT_PROFILE=N``: time the recover-state commit (host
    time of the Python loop, GPU time between CUDA events around it) and log
    averages every N committed steps. Events are read once complete, so the
    profile never synchronizes the step. Diagnostic only; off by default."""

    def __init__(self, every: int) -> None:
        self.every = every
        self.pending: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.steps = 0
        self.host_s = 0.0
        self.gpu_ms = 0.0
        self.gpu_n = 0
        self.groups = 0
        self.last_stop: float | None = None
        self.period_s = 0.0
        self.periods = 0

    @classmethod
    def from_env(cls) -> "_CommitProfile | None":
        every = int(os.environ.get("VLLM_GDN_COMMIT_PROFILE", "0") or 0)
        return cls(every) if every > 0 else None

    def start(self) -> tuple[float, torch.cuda.Event]:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return time.perf_counter(), ev

    def stop(self, started: tuple[float, torch.cuda.Event], groups: int) -> None:
        t0, ev0 = started
        now = time.perf_counter()
        self.host_s += now - t0
        if self.last_stop is not None and now - self.last_stop < 1.0:
            self.period_s += now - self.last_stop  # back-to-back decode steps
            self.periods += 1
        self.last_stop = now
        ev1 = torch.cuda.Event(enable_timing=True)
        ev1.record()
        self.pending.append((ev0, ev1))
        self.steps += 1
        self.groups += groups
        still = []
        for a, b in self.pending:
            if b.query():
                self.gpu_ms += a.elapsed_time(b)
                self.gpu_n += 1
            else:
                still.append((a, b))
        self.pending = still
        if self.steps % self.every == 0:
            logger.info(
                "gdn commit profile: steps=%d groups/step=%.1f host=%.1f us/step "
                "gpu=%.1f us/step (%d timed) step period=%.2f ms (%d)",
                self.steps,
                self.groups / self.steps,
                1e6 * self.host_s / self.steps,
                1e3 * self.gpu_ms / max(self.gpu_n, 1),
                self.gpu_n,
                1e3 * self.period_s / max(self.periods, 1),
                self.periods,
            )


class RecoverSSMState:
    """Coordinates RecoverSSM metadata between attention and postprocessing."""

    def __init__(self) -> None:
        self._step: tuple[RecoverSSMMetadata, ...] | None = None
        self._profile = _CommitProfile.from_env()

    def record_step(
        self,
        attn_metadata: dict[str, Any],
        attn_groups: list[list[AttentionGroup]],
        *,
        for_capture: bool,
    ) -> None:
        if for_capture:
            self._step = None
            return

        step: list[RecoverSSMMetadata] = []
        for group_list in attn_groups:
            for group in groups_with_metadata_builders(group_list):
                metadata = attn_metadata[group.layer_names[0]]
                if isinstance(metadata, RecoverSSMMetadata):
                    step.append(metadata)
        self._step = tuple(step)

    def commit_step(
        self,
        num_sampled: torch.Tensor | int,
        idx_mapping: torch.Tensor,
        *,
        state_indices: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor,
    ) -> None:
        step = self._step
        self._step = None
        if isinstance(num_sampled, int) or step is None:
            return

        prof = self._profile
        started = prof.start() if prof is not None else None
        for metadata in step:
            postprocess_meta = metadata.commit_recoverssm_state(num_sampled)
            if postprocess_meta is None:
                continue
            assert state_indices is not None
            # RecoverSSM already restored the accepted state. Update its running
            # column and reset the next-step copy bias to the neutral value.
            _postprocess_recoverssm_align_kernel[(postprocess_meta.num_spec_decodes,)](
                idx_mapping,
                num_sampled,
                postprocess_meta.request_indices,
                postprocess_meta.num_computed_tokens,
                state_indices,
                num_accepted_tokens,
                MAMBA_BLOCK_SIZE=postprocess_meta.block_size,
                BLOCK_TABLE_WIDTH=postprocess_meta.block_table.shape[1],
            )

        if prof is not None:
            prof.stop(started, len(step))


@triton.heuristics(
    {"HAS_REQUEST_INDICES": lambda args: args["request_indices_ptr"] is not None}
)
@triton.jit
def _postprocess_recoverssm_align_kernel(
    idx_mapping_ptr,
    num_sampled_ptr,
    request_indices_ptr,
    num_computed_ptr,
    state_idx_ptr,
    num_accepted_ptr,
    HAS_REQUEST_INDICES: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    BLOCK_TABLE_WIDTH: tl.constexpr,
):
    spec_idx = tl.program_id(0)
    batch_idx = spec_idx
    if HAS_REQUEST_INDICES:
        batch_idx = tl.load(request_indices_ptr + spec_idx)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
    if req_state_idx < 0:
        return
    num_sampled = tl.load(num_sampled_ptr + batch_idx)
    num_computed = tl.load(num_computed_ptr + batch_idx)
    tl.store(
        state_idx_ptr + req_state_idx,
        tl.minimum(
            tl.maximum(num_computed + num_sampled - 1, 0) // MAMBA_BLOCK_SIZE,
            BLOCK_TABLE_WIDTH - 1,
        ),
    )
    tl.store(num_accepted_ptr + req_state_idx, 1)
