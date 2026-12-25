# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Ported into tetnic-vllm 2026-11-22 (Claude, for Daniel) from XHToken/Spark-plugin
# (https://github.com/XHToken/Spark-plugin @62f1193, Apache-2.0, Copyright 2026 XHToken Authors),
# itself extracted from upstream vLLM PR commit 81efe7883f ("Add Spark3 Model", KnightYao).
# Native in-tree support: no trust_remote_code, no out-of-tree plugin.
"""Transformers configuration for Spark2_5 checkpoints.

Originally vendored from vLLM commit
81efe7883f30582696b69f9b9ea93c4819a8c608; adapted for runtime tag v0.32.0.
"""

from typing import Any

from transformers.configuration_utils import PretrainedConfig

class Spark2_5Config(PretrainedConfig):
    model_type = "spark2_5"

    def __init__(
        self,
        hidden_size: int = 2048,
        intermediate_size: int = 6656,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        head_dim: int = 256,
        headwise_attn_output_gate: bool = True,
        sliding_window: int = 512,
        vocab_size: int = 131072,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 8192,
        rope_parameters: dict[str, Any] | None = None,
        layer_types: list[str] | None = None,
        tie_word_embeddings: bool | None = False,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.headwise_attn_output_gate = headwise_attn_output_gate
        self.sliding_window = sliding_window
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.tie_word_embeddings = tie_word_embeddings

        if layer_types is not None:
            layer_types = layer_types[: self.num_hidden_layers]
        else:
            layer_types = [
                "sliding_attention" if bool((i + 1) % 4) else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        if rope_parameters is not None:
            spark_rope_parameters = rope_parameters
        else:
            spark_rope_parameters = {
                "full_attention": {
                    "rope_theta": 5000000,
                    "partial_rotary_factor": 0.25,
                },
                "sliding_attention": {
                    "rope_theta": 10000,
                    "partial_rotary_factor": 1.0,
                },
            }

        # Transformers' generic RoPE validator expects a flat parameter
        # dictionary. Spark uses one dictionary per attention type, so defer
        # assigning it until after the base configuration has been validated.
        super().__init__(rope_parameters=None, **kwargs)
        self.layer_types = layer_types
        self.rope_parameters = spark_rope_parameters

    def get_partial_rotary_factor(self, layer_type: str) -> float:
        """Partial-rotary fraction for an attention layer type.

        The GGUF plugin builds its meta-device reference model from the HF custom
        code (modeling_spark.py), which calls this on whatever config class wins
        resolution — vLLM's map makes that class ours, so it must carry the method
        (measured on amd5900 11-23: AttributeError without it)."""
        params = self.rope_parameters.get(layer_type, {})
        return params.get("partial_rotary_factor", 1.0)
