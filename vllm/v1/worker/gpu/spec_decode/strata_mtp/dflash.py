# SPDX-License-Identifier: Apache-2.0
"""tetnic 2026-12-13: DFlash-family drafts for Qwen4ExpStrataForCausalLM (the V100 GGUF expert-streaming path).

The target keeps each request's verify window open until it learns how many rows were accepted. This mixin commits
those windows (Qwen4ExpStrataForCausalLM.strata_commit) before the speculator the drafter names (DFlash, DFlash2, ...)
drafts from the target's taps (the attention input of the drafter's target layers, returned as aux hidden states). The
served model loads with --load-format dummy (the runner reads the GGUF itself), so the drafter gets its own load format.

Draft CUDA graphs: the target runs with enforce_eager because it captures its own graphs, which left the drafter
eager too (~40 ms of launches per step on a V100). With VLLM_STRATA_DRAFT_GRAPHS (default 1) the drafter captures
full decode graphs of its own; the worker calls GPUModelRunner.capture_speculator_only for it.
"""

from __future__ import annotations

import inspect
import logging
import os

import torch

from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.decode_stage_timer import decode_stage

logger = logging.getLogger(__name__)


class StrataCommitMixin:
    def __init__(self, vllm_config: VllmConfig, *args, **kwargs):
        spec = vllm_config.speculative_config
        assert spec is not None
        if spec.draft_load_config is None and vllm_config.load_config.load_format == "dummy":
            spec.draft_load_config = replace(vllm_config.load_config, load_format="auto")
        cc = vllm_config.compilation_config
        own = os.environ.get("VLLM_STRATA_DRAFT_GRAPHS", "1") == "1" and cc.cudagraph_mode == CUDAGraphMode.NONE
        saved = cc.cudagraph_mode
        if own:
            # The speculator sizes its fixed-address graph inputs (aux staging) from the compilation mode.
            cc.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
            self._strata_set_capture_max(vllm_config)
        try:
            super().__init__(vllm_config, *args, **kwargs)
        finally:
            cc.cudagraph_mode = saved
        self.captures_without_target = own
        self._strata_propose_sig = inspect.signature(super().propose)

    @staticmethod
    def _strata_set_capture_max(vllm_config: VllmConfig) -> None:
        """enforce_eager leaves the recorded max at 0, which caps every decode graph shape at 0 tokens: the 12-13
        captures recorded nothing (0.00 GiB) and each draft ran op by op (~12.7 ms). Attention metadata builders
        size their graph buffers by it, so it must hold before they exist. VllmConfig.__post_init__ zeroes it again
        under enforce_eager, also for the drafter's config copy (it shares this compilation_config), hence the
        second call after load_model. Kept: the eager target has no graph dispatch of its own."""
        cc = vllm_config.compilation_config
        if not cc.max_cudagraph_capture_size:
            cc.max_cudagraph_capture_size = vllm_config.scheduler_config.max_num_seqs * 16

    def load_model(self, target_model) -> None:
        super().load_model(target_model)
        if self.captures_without_target:
            self._strata_set_capture_max(self.vllm_config)

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if not self.captures_without_target:
            return super().init_cudagraph_manager(cudagraph_mode)
        super().init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
        m = self.query_cudagraph_manager
        if m is None or m.cudagraph_mode == CUDAGraphMode.NONE:
            self.captures_without_target = False  # draft attention cannot run in full graphs: stays eager
            return
        from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager  # noqa: PLC0415

        # An eager target leaves the compilation capture sizes empty: name the request counts here.
        sizes = [n for n in (1, 2, 3, 4, 6, 8, 12, 16) if n <= self.max_num_reqs]
        self.query_cudagraph_manager = DFlashCudaGraphManager(
            self.vllm_config, self.device, CUDAGraphMode.FULL_DECODE_ONLY,
            decode_query_lens={self.num_query_per_req: self.max_num_reqs}, decode_request_sizes=sizes)
        logger.info("Strata target: %s captures its own draft CUDA graphs for %s requests (%d graphs, max %d tokens)",
                    type(self).__name__, sizes, sum(len(v) for v in (getattr(self.query_cudagraph_manager, "_capture_descs", None) or {}).values()),
                    self.vllm_config.compilation_config.max_cudagraph_capture_size)

    @torch.inference_mode()
    def propose(self, *args, **kwargs):
        from vllm.models.qwen4_exp.strata.vllm_model import ACTIVE  # noqa: PLC0415

        a = self._strata_propose_sig.bind(*args, **kwargs).arguments
        if ACTIVE and not (a.get("dummy_run", False) or a.get("is_profile", False)):
            n = a["input_batch"].num_reqs
            with decode_stage("strata_commit"):
                ACTIVE[0].strata_commit(a["num_sampled"][:n].tolist())
        prof = self._strata_profile_step(a)
        if prof is not None:
            with prof:
                out = super().propose(*args, **kwargs)
                torch.cuda.synchronize()
            self._strata_profile_done(prof)
            return out
        with decode_stage("draft_only"):
            return super().propose(*args, **kwargs)

    _strata_prof_seen = 0

    def _strata_profile_step(self, a):
        """VLLM_STRATA_PROFILE_DRAFT=N: profile the drafter (kernels, CPU) on N single-request drafts after 300 warm ones."""
        n = int(os.environ.get("VLLM_STRATA_PROFILE_DRAFT", "0") or 0)
        if n <= 0 or a.get("dummy_run", False) or a.get("is_profile", False) or a["input_batch"].num_reqs != 1:
            return None
        StrataCommitMixin._strata_prof_seen += 1
        k = StrataCommitMixin._strata_prof_seen - 300
        if not 1 <= k <= n:
            return None
        from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

        if not hasattr(self, "_strata_prof_rows"):
            self._strata_prof_rows = []
        return profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])

    def _strata_profile_done(self, prof) -> None:
        self._strata_prof_rows.append(prof)
        n = int(os.environ.get("VLLM_STRATA_PROFILE_DRAFT", "0") or 0)
        if len(self._strata_prof_rows) == n:
            for i, p in enumerate(self._strata_prof_rows[-2:]):
                print(f"[strata draft profile {i}] by CUDA time\n"
                      + p.key_averages().table(sort_by="cuda_time_total", row_limit=22, max_name_column_width=70),
                      flush=True)
                print(f"[strata draft profile {i}] by CPU time\n"
                      + p.key_averages().table(sort_by="cpu_time_total", row_limit=14, max_name_column_width=70),
                      flush=True)


def with_strata_commit(speculator_cls: type) -> type:
    """The speculator class the drafter names, committing the target's open verify windows first."""
    return type(f"Strata{speculator_cls.__name__}", (StrataCommitMixin, speculator_cls), {})
