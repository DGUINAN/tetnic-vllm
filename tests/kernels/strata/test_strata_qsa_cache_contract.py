# SPDX-License-Identifier: Apache-2.0
"""The Strata QSA cache layer must satisfy AttentionLayerBase: upstream (12-20 merge) made get_kv_cache_config the
abstract entry point, and a missing override kept the Qwen4 Strata path from starting (TypeError at model build)."""
import inspect


def test_strata_qsa_cache_is_concrete():
    from vllm.models.qwen4_exp.strata.vllm_model import StrataQSACache

    assert not inspect.isabstract(StrataQSACache), sorted(StrataQSACache.__abstractmethods__)
    assert "get_kv_cache_config" in StrataQSACache.__dict__
