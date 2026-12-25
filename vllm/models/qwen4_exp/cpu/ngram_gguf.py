# SPDX-License-Identifier: Apache-2.0
"""CPU PLE n-gram table read in place from a GGUF file.

The table (~160M rows x 128, IQ4_NL ~11 GB) is never materialised: each
lookup gathers the needed 72-byte rows from the file's memory map and
dequantises them (IQ4_NL: blocks of 32 = f16 scale + 16 bytes of nibbles,
low nibbles are elements 0..15, high nibbles 16..31).
"""

import glob
import os

import numpy as np
import torch
from torch import nn

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger

logger = init_logger(__name__)

GGUF_TENSOR = "per_layer_token_embd.weight"
_IQ4NL = torch.tensor(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=torch.float32,
)


def _gguf_files() -> list[str]:
    cfg = get_current_vllm_config().model_config
    override = os.environ.get("VLLM_QWEN4_PLE_GGUF")
    path = override or cfg.model
    if os.path.isfile(path):
        path = os.path.dirname(path)
    files = sorted(f for f in glob.glob(os.path.join(path, "*.gguf")) if "mmproj" not in f)
    if not files:
        raise FileNotFoundError(f"no GGUF files for the PLE table under {path}")
    return files


def iq4nl_dequant_rows(raw: torch.Tensor, dim: int) -> torch.Tensor:
    """raw [N, dim/32*18] uint8 -> [N, dim] float32."""
    n = raw.shape[0]
    blocks = raw.view(n, dim // 32, 18)
    d = blocks[..., :2].contiguous().view(torch.float16).to(torch.float32)  # [N, nb, 1]
    qs = blocks[..., 2:].to(torch.int64)  # [N, nb, 16]
    vals = torch.cat([_IQ4NL[qs & 0xF], _IQ4NL[qs >> 4]], dim=-1)  # [N, nb, 32]
    return (vals * d).reshape(n, dim)


class Qwen4ExpPLEGGUFRowEmbedding(nn.Module):
    """Drop-in for the device embedding: forward(ids [T, H]) -> [T, H, D]."""

    supports_prefetch = False

    def __init__(self, num_embeddings: int, embedding_dim: int, *, params_dtype=None, prefix: str = "", **_):
        super().__init__()
        self.org_vocab_size = num_embeddings
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.params_dtype = params_dtype or torch.bfloat16
        self.prefix = prefix
        # Plain attribute, not a parameter: nothing for the loader to fill.
        self.weight = torch.empty(0, embedding_dim, dtype=self.params_dtype)
        self._rows = None
        self._open()

    def _open(self) -> None:
        from gguf import GGMLQuantizationType, GGUFReader

        for f in _gguf_files():
            for t in GGUFReader(f).tensors:
                if t.name != GGUF_TENSOR:
                    continue
                if t.tensor_type != GGMLQuantizationType.IQ4_NL:
                    raise NotImplementedError(f"PLE table type {t.tensor_type.name}: only IQ4_NL on CPU")
                rows, row_bytes = t.data.shape
                if row_bytes != self.embedding_dim // 32 * 18:
                    raise ValueError(f"PLE row is {row_bytes} bytes, expected dim {self.embedding_dim}")
                if rows < self.org_vocab_size:
                    raise ValueError(f"PLE table has {rows} rows, model needs {self.org_vocab_size}")
                self._rows = t.data
                logger.info("Qwen4Exp PLE table: %d x %d IQ4_NL read in place from %s",
                            rows, self.embedding_dim, f)
                return
        raise KeyError(f"{GGUF_TENSOR} not found in the GGUF files")

    def dequantize(self, embeddings: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        return embeddings.to(output_dtype)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).to(torch.int64).numpy()
        raw = torch.from_numpy(np.ascontiguousarray(self._rows[flat]))
        out = iq4nl_dequant_rows(raw, self.embedding_dim)
        return out.reshape(*ids.shape, self.embedding_dim).to(self.params_dtype)
