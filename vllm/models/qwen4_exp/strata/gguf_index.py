# SPDX-License-Identifier: Apache-2.0
"""A GGUF v3 index for Flash-Next (qwen4exp) files: header, metadata, tensors across split shards, zero-copy views.

gguf-py cannot open these files (it has no ggml type 42 = Q2_0, the GSQ-RCO expert encoding), so this reads the
header itself. Tensor data is never copied here: `raw` / `typed` return tensors backed by a read-only memory map of the
shard, and the loader decides what to copy where.
"""

from __future__ import annotations

import dataclasses
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

_MAGIC = 0x46554747  # "GGUF"

# ggml type id -> (name, elements per block, bytes per block)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 42: ("Q2_0", 64, 18),
}
_TORCH_DTYPE = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16, 24: torch.int8, 26: torch.int32}

# metadata value types: id -> (struct format, size); 8 = string, 9 = array
_SCALARS = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4),
            7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


@dataclasses.dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]  # GGUF order: shape[0] = ne0, the fastest (reduction) axis
    type_id: int
    shard: int
    offset: int  # absolute byte offset in its shard
    nbytes: int

    @property
    def type_name(self) -> str:
        return GGML_TYPES[self.type_id][0]


def _nbytes(shape: tuple[int, ...], type_id: int) -> int:
    if type_id not in GGML_TYPES:
        raise ValueError(f"unknown ggml type {type_id}")
    _, blk, size = GGML_TYPES[type_id]
    n = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if n % blk:
        raise ValueError(f"{n} elements are not whole {GGML_TYPES[type_id][0]} blocks of {blk}")
    return n // blk * size


class _Reader:
    def __init__(self, fh):
        self.fh = fh

    def scalar(self, t: int):
        fmt, size = _SCALARS[t]
        return struct.unpack(fmt, self.fh.read(size))[0]

    def string(self) -> str:
        (n,) = struct.unpack("<Q", self.fh.read(8))
        return self.fh.read(n).decode("utf-8", errors="replace")

    def value(self, t: int) -> Any:
        if t == 8:
            return self.string()
        if t == 9:
            et, n = struct.unpack("<IQ", self.fh.read(12))
            if et in _SCALARS:
                fmt, size = _SCALARS[et]
                return list(struct.unpack(f"<{n}{fmt[1]}", self.fh.read(n * size)))
            return [self.value(et) for _ in range(n)]
        return self.scalar(t)


def split_paths(first: str | Path) -> list[Path]:
    """Every shard of a split GGUF given any one of them (<name>-0000N-of-0000M.gguf); [first] when not split."""
    p = Path(first)
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", p.name)
    if not m:
        return [p]
    n = int(m.group(3))
    paths = [p.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]
    missing = [str(q) for q in paths if not q.exists()]
    if missing:
        raise FileNotFoundError(f"missing GGUF shards: {missing}")
    return paths


class GGUFIndex:
    """All shards of one model: `metadata` (shard 1's, which holds the model keys), `tensors` by name."""

    def __init__(self, path: str | Path):
        self.paths = split_paths(path)
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, TensorInfo] = {}
        self._maps: list[np.memmap | None] = [None] * len(self.paths)
        for si, sp in enumerate(self.paths):
            meta, infos = self._parse(sp, si)
            if si == 0:
                self.metadata = meta
            for t in infos:
                if t.name in self.tensors:
                    raise ValueError(f"tensor {t.name} is in two shards")
                self.tensors[t.name] = t

    @staticmethod
    def _parse(path: Path, shard: int) -> tuple[dict[str, Any], list[TensorInfo]]:
        with path.open("rb") as fh:
            magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", fh.read(24))
            if magic != _MAGIC or version != 3:
                raise ValueError(f"{path.name}: not a GGUF v3 file (magic {magic:#x}, version {version})")
            r = _Reader(fh)
            meta: dict[str, Any] = {}
            for _ in range(n_kv):
                key = r.string()
                (vt,) = struct.unpack("<I", fh.read(4))
                meta[key] = r.value(vt)
            raw = []
            for _ in range(n_tensors):
                name = r.string()
                (nd,) = struct.unpack("<I", fh.read(4))
                shape = struct.unpack(f"<{nd}Q", fh.read(8 * nd))
                type_id, rel = struct.unpack("<IQ", fh.read(12))
                raw.append((name, tuple(int(x) for x in shape), type_id, rel))
            align = int(meta.get("general.alignment", 32))
            start = (fh.tell() + align - 1) // align * align
        size = path.stat().st_size
        infos = []
        for name, shape, type_id, rel in raw:
            t = TensorInfo(name, shape, type_id, shard, start + rel, _nbytes(shape, type_id))
            if t.offset + t.nbytes > size:
                raise ValueError(f"{path.name}: tensor {name} runs past the end of the file")
            infos.append(t)
        return meta, infos

    def _map(self, shard: int) -> np.memmap:
        m = self._maps[shard]
        if m is None:
            m = self._maps[shard] = np.memmap(self.paths[shard], dtype=np.uint8, mode="r")
        return m

    def info(self, name: str) -> TensorInfo:
        return self.tensors[name]

    def raw(self, name: str, start: int = 0, nbytes: int | None = None) -> torch.Tensor:
        """uint8 CPU tensor over the tensor's bytes [start, start + nbytes), zero-copy (read-only memory map)."""
        t = self.tensors[name]
        n = t.nbytes - start if nbytes is None else nbytes
        if start < 0 or n < 0 or start + n > t.nbytes:
            raise ValueError(f"{name}: byte range [{start}, {start + n}) outside its {t.nbytes} bytes")
        a = self._map(t.shard)[t.offset + start:t.offset + start + n]
        import warnings  # noqa: PLC0415

        with warnings.catch_warnings():  # read-only map: the loader copies before anything writes
            warnings.simplefilter("ignore", UserWarning)
            return torch.from_numpy(a)

    def typed(self, name: str) -> torch.Tensor:
        """A float/int tensor (F32, F16, BF16, I8, I32) in torch's row-major order: shape reversed from GGUF's."""
        t = self.tensors[name]
        if t.type_id not in _TORCH_DTYPE:
            raise TypeError(f"{name} is {t.type_name}, not a plain dtype; use raw()")
        return self.raw(name).view(_TORCH_DTYPE[t.type_id]).reshape(tuple(reversed(t.shape)))
