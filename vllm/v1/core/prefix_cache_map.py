# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integer prefix-cache map + FA/mamba/SWA hit walks.

Intent: a prefix-cache key is (hash, group) → physical ids. The sealed
null id is never a hit. FA is a chained left-to-right walk (a miss
stops the chain). Mamba is the rightmost checkpoint at page or hash-unit
stride; leftover tokens are not a hit. SWA is the rightmost contiguous
window run. Python objects are not the map.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

from vllm.v1.core.kv_cache_pages import full_pages, need_pages

_CPP_MOD = None
_CPP_TRIED = False
MISS = -1


def _cpp_mod():
    global _CPP_MOD, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP_MOD
    _CPP_TRIED = True
    if os.environ.get("VLLM_PREFIX_CACHE_CPP", "1") == "0":
        _CPP_MOD = None
        return None
    try:
        import vllm._prefix_cache_C as mod

        _CPP_MOD = mod
    except Exception:
        _CPP_MOD = None
    return _CPP_MOD


def cpp_prefix_cache_available() -> bool:
    return _cpp_mod() is not None


def pack_hashes(hashes: Sequence[bytes]) -> torch.Tensor:
    if not hashes:
        return torch.empty((0, 0), dtype=torch.uint8)
    hlen = len(hashes[0])
    if hlen <= 0:
        raise ValueError("hash length must be > 0")
    if any(len(b) != hlen for b in hashes):
        i = next(i for i, b in enumerate(hashes) if len(b) != hlen)
        raise ValueError(f"hash {i} length {len(hashes[i])} != {hlen}")
    buf = b"".join(hashes)
    # One copy of the joined bytes (bytearray: frombuffer needs a writable
    # buffer). A per-hash torch.tensor cost ~13 µs each: 54 ms for a
    # 64k-token prompt, on every hit walk.
    return torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(len(hashes), hlen)


class PrefixHashMapPython:
    """Oracle: hash+group → ids. First id wins. Sealed null never inserted."""

    def __init__(self, null_id: int = -1) -> None:
        self.null_id = int(null_id)
        self._fwd: dict[tuple[bytes, int], list[int]] = {}

    def _check_id(self, block_id: int, op: str) -> None:
        if block_id < 0:
            raise RuntimeError(f"{op} of negative block id {block_id}")
        if self.null_id >= 0 and block_id == self.null_id:
            raise RuntimeError(
                f"{op} of null block id {block_id} is not a prefix-cache hit"
            )

    def insert(self, hash_bytes: bytes, group: int, block_id: int) -> None:
        self._check_id(int(block_id), "insert")
        key = (bytes(hash_bytes), int(group))
        vec = self._fwd.setdefault(key, [])
        bid = int(block_id)
        if bid not in vec:
            vec.append(bid)

    def get(self, hash_bytes: bytes, group: int) -> int:
        vec = self._fwd.get((bytes(hash_bytes), int(group)))
        if not vec:
            return MISS
        bid = vec[0]
        if self.null_id >= 0 and bid == self.null_id:
            raise RuntimeError(f"null block {bid} is not a prefix-cache hit")
        return bid

    def contain(self, hash_bytes: bytes, group: int, block_id: int) -> bool:
        vec = self._fwd.get((bytes(hash_bytes), int(group)))
        return bool(vec) and int(block_id) in vec

    def pop(self, hash_bytes: bytes, group: int, block_id: int) -> bool:
        key = (bytes(hash_bytes), int(group))
        vec = self._fwd.get(key)
        if not vec:
            return False
        bid = int(block_id)
        if bid not in vec:
            return False
        vec.remove(bid)
        if not vec:
            del self._fwd[key]
        return True

    def size(self) -> int:
        return len(self._fwd)

    def clear(self) -> None:
        self._fwd.clear()


def longest_fa_python(
    mmap: PrefixHashMapPython,
    hashes: Sequence[bytes],
    groups: Sequence[int],
    page: int,
    alignment: int,
    max_tokens: int,
    eagle_drop: bool,
) -> tuple[list[list[int]], int]:
    if page <= 0 or alignment <= 0 or page % alignment != 0:
        raise ValueError(f"page={page} alignment={alignment}")
    if max_tokens < 0:
        raise ValueError("max_tokens must be >= 0")
    scale = page // alignment
    n = len(hashes)
    groups_i = [int(g) for g in groups]
    kept: list[list[int]] = []

    def lookup(idx: int) -> list[int] | None:
        if idx < 0 or idx >= n:
            return None
        row: list[int] = []
        for g in groups_i:
            bid = mmap.get(hashes[idx], g)
            if bid == MISS:
                return None
            row.append(bid)
        return row

    n_full = 0
    for p in range(full_pages(max_tokens, page)):
        row = lookup((p + 1) * scale - 1)
        if row is None:
            break
        kept.append(row)
        n_full += 1
    hit_length = n_full * page
    if scale > 1:
        first_partial = n_full * scale
        max_partial = min(
            first_partial + scale - 1,
            full_pages(max_tokens, alignment) - 1,
            n - 1,
        )
        for idx in range(max_partial, first_partial - 1, -1):
            row = lookup(idx)
            if row is None:
                continue
            kept.append(row)
            hit_length = (idx + 1) * alignment
            break
    if eagle_drop and hit_length > 0:
        hit_length -= min(alignment, page, hit_length)
    hit_length -= hit_length % alignment
    n_keep = need_pages(hit_length, page)
    if len(kept) < n_keep:
        raise IndexError(
            f"FA cover short: have={len(kept)} need_cover_pages={n_keep} "
            f"hit_length={hit_length} page={page}"
        )
    return kept[:n_keep], hit_length


def longest_mamba_python(
    mmap: PrefixHashMapPython,
    hashes: Sequence[bytes],
    groups: Sequence[int],
    page: int,
    alignment: int,
    max_tokens: int,
    hash_stride: int | None = None,
) -> tuple[list[list[int]], int]:
    if page <= 0 or alignment <= 0:
        raise ValueError(f"page={page} alignment={alignment}")
    stride = int(hash_stride) if hash_stride is not None else int(page)
    if stride <= 0 or page % stride != 0:
        raise ValueError(f"page={page} hash_stride={stride}")
    n_units = min(len(hashes), full_pages(max_tokens, stride))
    groups_i = [int(g) for g in groups]
    pad = mmap.null_id if mmap.null_id >= 0 else 0
    for i in range(n_units - 1, -1, -1):
        tokens = (i + 1) * stride
        if tokens % alignment != 0:
            continue
        row: list[int] = []
        miss = False
        for g in groups_i:
            bid = mmap.get(hashes[i], g)
            if bid == MISS:
                miss = True
                break
            row.append(bid)
        if miss:
            continue
        block_idx = i * stride // page
        pages = [[pad] * len(groups_i) for _ in range(block_idx)]
        pages.append(row)
        return pages, tokens
    return [], 0


def longest_swa_python(
    mmap: PrefixHashMapPython,
    hashes: Sequence[bytes],
    groups: Sequence[int],
    page: int,
    alignment: int,
    max_tokens: int,
    window_size: int,
    eagle_drop: bool,
) -> tuple[list[list[int]], int]:
    if page <= 0 or alignment <= 0:
        raise ValueError(f"page={page} alignment={alignment}")
    if window_size < 1:
        raise ValueError(f"sliding_window must be >= 1, got {window_size}")
    n_pages = min(len(hashes), full_pages(max_tokens, page))
    groups_i = [int(g) for g in groups]
    pad = mmap.null_id if mmap.null_id >= 0 else 0
    need = need_pages(window_size - 1, page)
    if eagle_drop:
        need += 1
    if need < 1:
        need = 1
    table: list[list[int]] = [[pad] * len(groups_i) for _ in range(n_pages)]
    contig = 0
    keep = -1
    run_start = -1
    for i in range(n_pages - 1, -1, -1):
        row: list[int] = []
        miss = False
        for g in groups_i:
            bid = mmap.get(hashes[i], g)
            if bid == MISS:
                miss = True
                break
            row.append(bid)
        if miss:
            contig = 0
            continue
        if contig == 0 and page != alignment:
            post = i if eagle_drop else i + 1
            if (post * page) % alignment != 0:
                continue
        table[i] = row
        contig += 1
        if contig >= need:
            run_start = i
            keep = i + contig
            break
    if keep < 0:
        keep = contig
    # Pages left of the window run stay null: never attended, so not pinned.
    # Align before the eagle pop only for the opening-prefix fallback.
    if run_start < 0:
        while keep > 0 and (keep * page) % alignment != 0:
            keep -= 1
    if eagle_drop and keep > 0:
        keep -= 1
        while keep > 0 and (keep * page) % alignment != 0:
            keep -= 1
    return table[:keep], keep * page


class PrefixHashMap:
    """C++ sidecar when present; Python oracle otherwise."""

    def __init__(self, null_id: int = -1) -> None:
        self.null_id = int(null_id)
        self._py = PrefixHashMapPython(null_id)
        mod = _cpp_mod()
        self._cpp = mod.PrefixHashMap(int(null_id)) if mod is not None else None

    def insert(self, hash_bytes: bytes, group: int, block_id: int) -> None:
        if self._cpp is not None:
            self._cpp.insert(bytes(hash_bytes), int(group), int(block_id))
        self._py.insert(hash_bytes, group, block_id)
        if os.environ.get("VLLM_PREFIX_CACHE_CHECK", "0") == "1" and self._cpp is not None:
            cg = int(self._cpp.get(bytes(hash_bytes), int(group)))
            pg = self._py.get(hash_bytes, group)
            if cg != pg:
                raise RuntimeError(f"prefix insert desync cpp={cg} py={pg}")

    def get(self, hash_bytes: bytes, group: int) -> int:
        if self._cpp is None:
            return self._py.get(hash_bytes, group)
        cid = int(self._cpp.get(bytes(hash_bytes), int(group)))
        if os.environ.get("VLLM_PREFIX_CACHE_CHECK", "0") == "1":
            pid = self._py.get(hash_bytes, group)
            if cid != pid:
                raise RuntimeError(f"prefix get desync cpp={cid} py={pid}")
        return cid

    def contain(self, hash_bytes: bytes, group: int, block_id: int) -> bool:
        if self._cpp is None:
            return self._py.contain(hash_bytes, group, block_id)
        c = bool(self._cpp.contain(bytes(hash_bytes), int(group), int(block_id)))
        if os.environ.get("VLLM_PREFIX_CACHE_CHECK", "0") == "1":
            p = self._py.contain(hash_bytes, group, block_id)
            if c != p:
                raise RuntimeError(f"prefix contain desync cpp={c} py={p}")
        return c

    def pop(self, hash_bytes: bytes, group: int, block_id: int) -> bool:
        if self._cpp is not None:
            c = bool(self._cpp.pop(bytes(hash_bytes), int(group), int(block_id)))
        else:
            c = False
        p = self._py.pop(hash_bytes, group, block_id)
        if self._cpp is None:
            return p
        if os.environ.get("VLLM_PREFIX_CACHE_CHECK", "0") == "1" and c != p:
            raise RuntimeError(f"prefix pop desync cpp={c} py={p}")
        return c

    def size(self) -> int:
        if self._cpp is None:
            return self._py.size()
        return int(self._cpp.size())

    def clear(self) -> None:
        if self._cpp is not None:
            self._cpp.clear()
        self._py.clear()

    def longest_fa(
        self,
        hashes: Sequence[bytes],
        groups: Sequence[int],
        page: int,
        alignment: int,
        max_tokens: int,
        eagle_drop: bool = False,
    ) -> tuple[list[list[int]], int]:
        py_fn = lambda: longest_fa_python(
            self._py, hashes, groups, page, alignment, max_tokens, eagle_drop
        )
        if self._cpp is None:
            return py_fn()
        t_h = pack_hashes(hashes)
        t_g = torch.tensor([int(g) for g in groups], dtype=torch.int32)
        ids_t, hit = self._cpp.longest_fa(
            t_h, t_g, int(page), int(alignment), int(max_tokens), bool(eagle_drop)
        )
        ids = [[int(x) for x in row] for row in ids_t.tolist()]
        hit_i = int(hit)
        if os.environ.get("VLLM_PREFIX_CACHE_CHECK", "0") == "1":
            py_ids, py_hit = py_fn()
            if ids != py_ids or hit_i != py_hit:
                raise RuntimeError(
                    f"longest_fa desync cpp=({ids},{hit_i}) py=({py_ids},{py_hit})"
                )
        return ids, hit_i

    def longest_mamba(
        self,
        hashes: Sequence[bytes],
        groups: Sequence[int],
        page: int,
        alignment: int,
        max_tokens: int,
        hash_stride: int | None = None,
    ) -> tuple[list[list[int]], int]:
        stride = int(page if hash_stride is None else hash_stride)
        py_fn = lambda: longest_mamba_python(
            self._py, hashes, groups, page, alignment, max_tokens, stride
        )
        if self._cpp is None:
            return py_fn()
        t_h = pack_hashes(hashes)
        t_g = torch.tensor([int(g) for g in groups], dtype=torch.int32)
        ids_t, hit = self._cpp.longest_mamba(
            t_h, t_g, int(page), int(alignment), int(max_tokens), stride
        )
        ids = [[int(x) for x in row] for row in ids_t.tolist()]
        hit_i = int(hit)
        if os.environ.get("VLLM_PREFIX_CACHE_CHECK", "0") == "1":
            py_ids, py_hit = py_fn()
            if ids != py_ids or hit_i != py_hit:
                raise RuntimeError(
                    f"longest_mamba desync cpp=({ids},{hit_i}) py=({py_ids},{py_hit})"
                )
        return ids, hit_i

    def longest_swa(
        self,
        hashes: Sequence[bytes],
        groups: Sequence[int],
        page: int,
        alignment: int,
        max_tokens: int,
        window_size: int,
        eagle_drop: bool = False,
    ) -> tuple[list[list[int]], int]:
        py_fn = lambda: longest_swa_python(
            self._py,
            hashes,
            groups,
            page,
            alignment,
            max_tokens,
            window_size,
            eagle_drop,
        )
        if self._cpp is None:
            return py_fn()
        t_h = pack_hashes(hashes)
        t_g = torch.tensor([int(g) for g in groups], dtype=torch.int32)
        ids_t, hit = self._cpp.longest_swa(
            t_h,
            t_g,
            int(page),
            int(alignment),
            int(max_tokens),
            int(window_size),
            bool(eagle_drop),
        )
        ids = [[int(x) for x in row] for row in ids_t.tolist()]
        hit_i = int(hit)
        if os.environ.get("VLLM_PREFIX_CACHE_CHECK", "0") == "1":
            py_ids, py_hit = py_fn()
            if ids != py_ids or hit_i != py_hit:
                raise RuntimeError(
                    f"longest_swa desync cpp=({ids},{hit_i}) py=({py_ids},{py_hit})"
                )
        return ids, hit_i
