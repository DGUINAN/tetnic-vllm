# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import torch

from vllm.utils.import_utils import resolve_obj_by_qualname

# Keep this light: vllm.config imports the speculator configs in this package.
if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
    from vllm.v1.worker.gpu.states import RequestState


def init_speculator(
    vllm_config: "VllmConfig",
    device: torch.device,
    req_states: "RequestState",
):
    """Build the speculator named by `speculative_config.speculator_config`.

    The speculator is constructed with `(vllm_config, device)`, plus
    `req_states` if its constructor accepts it.
    """
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    speculator_config = speculative_config.speculator_config
    if os.environ.get("VLLM_STRATA_MTP") == "1" and speculative_config.use_ngram():
        # tetnic: Flash-Next on the Strata kernels drafts with its own MTP
        # layer (the model owns the drafter).
        from vllm.v1.worker.gpu.spec_decode.strata_mtp.speculator import (
            StrataMTPSpeculator,
        )

        return StrataMTPSpeculator(vllm_config, device)
    qualname = speculator_config.speculator_class
    if qualname is None:
        raise NotImplementedError(f"{speculative_config.method} is not supported yet.")
    speculator_cls = resolve_obj_by_qualname(qualname)
    if not (
        isinstance(speculator_cls, type) and issubclass(speculator_cls, BaseSpeculator)
    ):
        raise TypeError(
            f"speculator_class '{qualname}' of {type(speculator_config).__name__} "
            f"must be a subclass of {BaseSpeculator.__module__}."
            f"{BaseSpeculator.__qualname__}."
        )
    if os.environ.get("VLLM_STRATA_GGUF") and speculative_config.method == "dflash":
        # tetnic 2026-12-13: Qwen4 on the V100 GGUF expert-streaming path keeps each verify window open until it is
        # committed; the drafter's own speculator (DFlash2 here) runs after that commit.
        from vllm.v1.worker.gpu.spec_decode.strata_mtp.dflash import with_strata_commit

        speculator_cls = with_strata_commit(speculator_cls)
    # BaseSpeculator doesn't define the constructor signature.
    factory = cast(Callable[..., "BaseSpeculator"], speculator_cls)
    if "req_states" in inspect.signature(factory).parameters:
        return factory(vllm_config, device, req_states=req_states)
    return factory(vllm_config, device)
