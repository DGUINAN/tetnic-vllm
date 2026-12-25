# SPDX-License-Identifier: Apache-2.0
"""Qwen4Exp (Flash-Next) on the vendored Strata kernels (torch.ops._strata_C), for GGUF files on small cards.

Design: progress-reports/STRATA-DESIGN.md (fork A). Step 2 = the loader (this package's loader.py); the layer
orchestration (step 3) follows.
"""

from .gguf_index import GGML_TYPES, GGUFIndex, TensorInfo, split_paths
from .loader import ExpertArena, FlashNextConfig, FlashNextGGUF

__all__ = ["GGML_TYPES", "ExpertArena", "FlashNextConfig", "FlashNextGGUF", "GGUFIndex", "TensorInfo", "split_paths"]
