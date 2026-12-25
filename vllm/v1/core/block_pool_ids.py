# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integer free-list for BlockPool.

Intent (not a translation of the Python object links):

- Free list is block ids in eviction order.
- After ``take_null()``, id 0 is sealed. Never pop / insert / remove it.
  Dummy-run mamba writes go through the null block; handing id 0 out as
  a real page corrupts the next owner.
- Double-insert and remove-of-not-in-list are bugs.
- Fake head/tail are never returned.

C++ sidecar is the walk when present. Python is the oracle.
``BlockPool`` still owns KVCacheBlock objects (hashes, events).
ref_cnt is integer state: free (ref==0, on the list) or owned
(ref>=1, off the list). Null is neither. Skipping pin during async
LOAD/STORE is dest[0] class.
"""

from __future__ import annotations

import os

import torch

_CPP = None
_CPP_TRIED = False
_NONE = -1


def _ops():
    global _CPP, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP
    _CPP_TRIED = True
    if os.environ.get("VLLM_BLOCK_POOL_CPP", "1") == "0":
        _CPP = None
        return None
    try:
        import vllm._block_pool_C  # noqa: F401

        _CPP = torch.ops.vllm_block_pool
    except Exception:
        _CPP = None
    return _CPP


def cpp_block_pool_available() -> bool:
    return _ops() is not None


class BlockIdPoolPython:
    """Oracle. prev/next are int lists of length n+2 (head=n, tail=n+1)."""

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be > 0")
        self.n = int(num_blocks)
        self.head = self.n
        self.tail = self.n + 1
        self.prev = [_NONE] * (self.n + 2)
        self.next = [_NONE] * (self.n + 2)
        self.prev[self.head] = _NONE
        self.next[self.tail] = _NONE
        self.next[self.head] = 0
        self.prev[0] = self.head
        for i in range(self.n):
            if i > 0:
                self.prev[i] = i - 1
            if i + 1 < self.n:
                self.next[i] = i + 1
            else:
                self.next[i] = self.tail
        self.prev[self.tail] = self.n - 1
        self.num_free = self.n
        self.null_id = -1
        self.ref = [0] * self.n

    def _in_list(self, i: int) -> bool:
        return 0 <= i < self.n and self.prev[i] != _NONE and self.next[i] != _NONE

    def _check_real(self, i: int, op: str) -> None:
        if not (0 <= i < self.n):
            raise ValueError(f"{op} id {i} out of range [0, {self.n})")

    def _check_not_null(self, i: int, op: str) -> None:
        if self.null_id >= 0 and i == self.null_id:
            raise RuntimeError(
                f"{op} of null block id {i} "
                "(dummy-run / mamba state slot; never a real page)"
            )

    def take_null(self) -> int:
        if self.null_id >= 0:
            raise RuntimeError("null block already taken")
        ids = self.popleft_n(1)
        if ids != [0]:
            raise RuntimeError(
                f"null block must be id 0 (initial order 0..n-1), got {ids}"
            )
        self.null_id = 0
        return 0

    def popleft_n(self, n: int) -> list[int]:
        if n < 0:
            raise ValueError("n must be >= 0")
        if n > self.num_free:
            raise ValueError(f"Cannot get {n} free blocks; have {self.num_free}")
        if n == 0:
            return []
        out: list[int] = []
        cur = self.next[self.head]
        for _ in range(n):
            if cur == self.tail or cur == self.head or cur == _NONE:
                raise RuntimeError("free list ended early (num_free out of sync)")
            self._check_real(cur, "popleft")
            self._check_not_null(cur, "popleft")
            out.append(cur)
            nxt = self.next[cur]
            self.prev[cur] = _NONE
            self.next[cur] = _NONE
            cur = nxt
        self.next[self.head] = cur
        self.prev[cur] = self.head
        self.num_free -= n
        return out

    def _insert(self, ids: list[int], front: bool) -> None:
        if not ids:
            return
        for i in ids:
            self._check_real(i, "insert")
            self._check_not_null(i, "insert")
            if self._in_list(i):
                raise RuntimeError(
                    f"insert of id {i} that is already on the free list"
                )
        if len(set(ids)) != len(ids):
            raise RuntimeError(f"insert of an id twice in one call: {ids}")
        for k, i in enumerate(ids):
            self.prev[i] = _NONE if k == 0 else ids[k - 1]
            self.next[i] = _NONE if k + 1 == len(ids) else ids[k + 1]
        first, last = ids[0], ids[-1]
        if front:
            old = self.next[self.head]
            self.next[self.head] = first
            self.prev[first] = self.head
            self.next[last] = old
            self.prev[old] = last
        else:
            old = self.prev[self.tail]
            self.next[old] = first
            self.prev[first] = old
            self.next[last] = self.tail
            self.prev[self.tail] = last
        self.num_free += len(ids)

    def append_n(self, ids: list[int]) -> None:
        self._insert(ids, front=False)

    def prepend_n(self, ids: list[int]) -> None:
        self._insert(ids, front=True)

    def remove(self, i: int) -> None:
        self._check_real(i, "remove")
        self._check_not_null(i, "remove")
        if not self._in_list(i):
            raise RuntimeError(f"remove of id {i} that is not on the free list")
        p, nx = self.prev[i], self.next[i]
        self.next[p] = nx
        self.prev[nx] = p
        self.prev[i] = _NONE
        self.next[i] = _NONE
        self.num_free -= 1

    def pin(self, ids: list[int]) -> None:
        for i in ids:
            self._check_real(i, "pin")
            self._check_not_null(i, "pin")
            rc = self.ref[i]
            if rc < 0:
                raise RuntimeError(f"pin of id {i} with negative ref {rc}")
            if rc == 0:
                if self._in_list(i):
                    self.remove(i)
            elif self._in_list(i):
                raise RuntimeError(
                    f"pin of id {i} with ref={rc} still on the free list"
                )
            self.ref[i] = rc + 1

    def release(self, ids: list[int]) -> list[int]:
        zeros: list[int] = []
        for i in ids:
            self._check_real(i, "release")
            self._check_not_null(i, "release")
            if self._in_list(i):
                raise RuntimeError(
                    f"release of id {i} that is still on the free list"
                )
            if self.ref[i] <= 0:
                raise RuntimeError(f"release of id {i} with ref {self.ref[i]}")
            self.ref[i] -= 1
            if self.ref[i] == 0:
                zeros.append(i)
        return zeros

    def ids_after(self, cursor: int, limit: int) -> list[int]:
        if limit < 0:
            raise ValueError("ids_after limit must be >= 0")
        if cursor < 0 or not self._in_list(int(cursor)):
            cur = self.next[self.head]
        else:
            self._check_real(int(cursor), "ids_after")
            cur = self.next[int(cursor)]
        out: list[int] = []
        while cur != self.tail and len(out) < limit:
            if cur == self.head or cur == _NONE:
                raise RuntimeError("ids_after: broken list")
            self._check_real(cur, "ids_after")
            self._check_not_null(cur, "ids_after")
            out.append(cur)
            cur = self.next[cur]
        return out

    def get_all(self) -> list[int]:
        out: list[int] = []
        cur = self.next[self.head]
        while cur != self.tail:
            if cur == self.head or cur == _NONE:
                raise RuntimeError("get_all: broken list")
            self._check_real(cur, "get_all")
            self._check_not_null(cur, "get_all")
            out.append(cur)
            cur = self.next[cur]
        if len(out) != self.num_free:
            raise RuntimeError(
                f"get_all: walked {len(out)} nodes, num_free {self.num_free}"
            )
        return out


class BlockIdPool:
    """C++ sidecar when present; Python oracle otherwise."""

    def __init__(self, num_blocks: int) -> None:
        ops = _ops()
        self._py = BlockIdPoolPython(num_blocks)
        self._ops = ops
        if ops is None:
            self.prev = self.next = self.num_free_t = self.null_id_t = None
            self.ref = None
            return
        # Factory with no tensor args does not dispatch; Python builds the
        # initial 0..n-1 chain and C++ mutates copies.
        self.prev = torch.tensor(self._py.prev, dtype=torch.int32)
        self.next = torch.tensor(self._py.next, dtype=torch.int32)
        self.num_free_t = torch.tensor([self._py.num_free], dtype=torch.int64)
        self.null_id_t = torch.tensor([self._py.null_id], dtype=torch.int64)
        self.ref = torch.tensor(self._py.ref, dtype=torch.int32)
        if os.environ.get("VLLM_BLOCK_POOL_CHECK", "0") == "1":
            self._check_all("init")

    def _check_all(self, op: str) -> None:
        if self._ops is None:
            return
        cpp = self._ops.get_all(
            self.prev, self.next, self.num_free_t, self.null_id_t
        ).tolist()
        py = self._py.get_all()
        if cpp != py:
            raise RuntimeError(f"C++ free list diverged after {op}: cpp={cpp} py={py}")
        nf = int(self.num_free_t.item())
        if nf != self._py.num_free:
            raise RuntimeError(
                f"num_free diverged after {op}: cpp={nf} py={self._py.num_free}"
            )
        if self.ref is not None:
            cpp_ref = self.ref.tolist()
            if cpp_ref != self._py.ref:
                raise RuntimeError(
                    f"ref diverged after {op}: cpp={cpp_ref} py={self._py.ref}"
                )

    def take_null(self) -> int:
        if self._ops is None:
            return self._py.take_null()
        cpp = int(
            self._ops.take_null(
                self.prev, self.next, self.num_free_t, self.null_id_t
            )
        )
        py = self._py.take_null()
        if cpp != py:
            raise RuntimeError(f"take_null cpp={cpp} py={py}")
        if os.environ.get("VLLM_BLOCK_POOL_CHECK", "0") == "1":
            self._check_all("take_null")
        return cpp

    def popleft_n(self, n: int) -> list[int]:
        if self._ops is None:
            return self._py.popleft_n(n)
        cpp = self._ops.popleft_n(
            self.prev, self.next, self.num_free_t, self.null_id_t, int(n)
        ).tolist()
        py = self._py.popleft_n(n)
        if cpp != py:
            raise RuntimeError(f"popleft_n cpp={cpp} py={py}")
        if os.environ.get("VLLM_BLOCK_POOL_CHECK", "0") == "1":
            self._check_all("popleft_n")
        return cpp

    def append_n(self, ids: list[int]) -> None:
        if self._ops is None:
            self._py.append_n(ids)
            return
        t = torch.tensor(ids, dtype=torch.int64)
        self._ops.append_n(
            self.prev, self.next, self.num_free_t, self.null_id_t, t
        )
        self._py.append_n(ids)
        if os.environ.get("VLLM_BLOCK_POOL_CHECK", "0") == "1":
            self._check_all("append_n")

    def prepend_n(self, ids: list[int]) -> None:
        if self._ops is None:
            self._py.prepend_n(ids)
            return
        t = torch.tensor(ids, dtype=torch.int64)
        self._ops.prepend_n(
            self.prev, self.next, self.num_free_t, self.null_id_t, t
        )
        self._py.prepend_n(ids)
        if os.environ.get("VLLM_BLOCK_POOL_CHECK", "0") == "1":
            self._check_all("prepend_n")

    def remove(self, i: int) -> None:
        if self._ops is None:
            self._py.remove(i)
            return
        self._ops.remove(
            self.prev, self.next, self.num_free_t, self.null_id_t, int(i)
        )
        self._py.remove(i)
        if os.environ.get("VLLM_BLOCK_POOL_CHECK", "0") == "1":
            self._check_all("remove")

    def pin(self, ids: list[int]) -> None:
        if self._ops is None:
            self._py.pin(ids)
            return
        t = torch.tensor(ids, dtype=torch.int64)
        self._ops.pin(
            self.prev, self.next, self.num_free_t, self.null_id_t, self.ref, t
        )
        self._py.pin(ids)
        if os.environ.get("VLLM_BLOCK_POOL_CHECK", "0") == "1":
            self._check_all("pin")

    def release(self, ids: list[int]) -> list[int]:
        if self._ops is None:
            return self._py.release(ids)
        t = torch.tensor(ids, dtype=torch.int64)
        cpp = self._ops.release(
            self.prev, self.next, self.num_free_t, self.null_id_t, self.ref, t
        ).tolist()
        py = self._py.release(ids)
        if cpp != py:
            raise RuntimeError(f"release cpp={cpp} py={py}")
        if os.environ.get("VLLM_BLOCK_POOL_CHECK", "0") == "1":
            self._check_all("release")
        return cpp

    def ids_after(self, cursor: int, limit: int) -> list[int]:
        py = self._py.ids_after(cursor, limit)
        if self._ops is None:
            return py
        cpp = self._ops.ids_after(
            self.prev,
            self.next,
            self.num_free_t,
            self.null_id_t,
            int(cursor),
            int(limit),
        ).tolist()
        if cpp != py:
            raise RuntimeError(f"ids_after cpp={cpp} py={py}")
        return cpp

    def get_all(self) -> list[int]:
        py = self._py.get_all()
        if self._ops is None:
            return py
        cpp = self._ops.get_all(
            self.prev, self.next, self.num_free_t, self.null_id_t
        ).tolist()
        if cpp != py:
            raise RuntimeError(f"get_all cpp={cpp} py={py}")
        return cpp

    @property
    def num_free(self) -> int:
        return self._py.num_free
