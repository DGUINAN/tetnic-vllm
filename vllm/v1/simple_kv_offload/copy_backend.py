# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMA copy backend for GPU<->CPU block transfers."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import torch

from vllm.platforms import current_platform
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchMemcpyParams,
    build_params,
    copy_blocks,
)


class DmaCopyBackend:
    """cuMemcpyBatchAsync copy backend (background thread)."""

    def __init__(self) -> None:
        self._store_params: BatchMemcpyParams | None = None
        self._load_params: BatchMemcpyParams | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        self._queue: queue.SimpleQueue | None = None
        self._thread: threading.Thread | None = None
        self._shutdown: bool = False

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        cpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        self._load_stream = load_stream
        self._store_stream = store_stream

        # Stores read the live KV cache -> STREAM (paired with the compute-done
        # wait in get_finished); loads read stable pinned host memory -> ANY.
        self._store_params = build_params(
            gpu_caches,
            cpu_caches,
            store_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        )
        self._load_params = build_params(
            cpu_caches,
            gpu_caches,
            load_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
        )

        self._queue = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._copy_loop,
            args=(self._queue, device, load_stream, store_stream),
            daemon=True,
        )
        self._thread.start()

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, torch.Event]],
        wait_event: torch.Event | None = None,
    ) -> None:
        params = self._store_params if is_store else self._load_params
        assert params is not None and self._queue is not None
        self._queue.put(
            (
                src_blocks,
                dst_blocks,
                params,
                is_store,
                event_idx,
                events_list,
                wait_event,
                None,
                None,
            )
        )

    def launch_store_before(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        compute_stream: torch.cuda.Stream,
    ) -> torch.Event:
        """Store GPU blocks to host between the work already queued on
        ``compute_stream`` and the work queued after this call: the copy
        waits for the former and the stream waits for the copy (GPU-side
        ordering, the CPU does not wait for the GPU). Returns the copy's
        completion event. Used for sync preemption snapshots (S5d)."""
        assert self._store_params is not None and self._queue is not None
        compute_done = torch.Event()
        compute_done.record(compute_stream)
        copy_done = torch.Event()
        enqueued = threading.Event()
        self._queue.put(
            (
                src_blocks,
                dst_blocks,
                self._store_params,
                True,
                -1,
                None,
                compute_done,
                copy_done,
                enqueued,
            )
        )
        # A stream can only wait on an event already recorded.
        enqueued.wait()
        compute_stream.wait_event(copy_done)
        return copy_done

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        if self._queue is not None:
            self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    @staticmethod
    def _copy_loop(
        q: queue.SimpleQueue,
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        current_platform.set_device(device)
        while True:
            item = q.get()
            if item is None:
                return
            (
                src_blocks,
                dst_blocks,
                params,
                is_store,
                event_idx,
                events_list,
                wait_event,
                record_event,
                enqueued,
            ) = item
            stream = store_stream if is_store else load_stream
            try:
                if wait_event is not None:
                    stream.wait_event(wait_event)
                # C++ copy_blocks DMAs on the current stream (swap_blocks_batch
                # contract). ctypes still uses params.stream_handle.
                with torch.cuda.stream(stream):
                    if isinstance(params, _BackingSplit):
                        params.copy(src_blocks, dst_blocks)
                    else:
                        copy_blocks(src_blocks, dst_blocks, params)
                if record_event is not None:
                    record_event.record(stream)
                else:
                    event = torch.Event()
                    event.record(stream)
                    events_list.append((event_idx, event))
            finally:
                # Never leave a launch_store_before caller waiting.
                if enqueued is not None:
                    enqueued.set()


@dataclass
class BackingCopySpec:
    """One transferable backing: its GPU regions and host tensors, and where
    its blocks sit in the global id spaces (``tier_pools``)."""

    gpu_base: int
    gpu_blocks: int
    cpu_base: int
    gpu_caches: dict[str, torch.Tensor]
    cpu_caches: dict[str, torch.Tensor]


class _BackingSplit:
    """Copies a global-id transfer as one DMA batch per backing. Pairs never
    cross backings; the GPU-side id picks the backing."""

    def __init__(
        self, parts: list[BackingCopySpec], params: list[BatchMemcpyParams], is_store: bool
    ) -> None:
        self.parts = parts
        self.params = params
        self.is_store = is_store

    def copy(self, src_blocks: list[int], dst_blocks: list[int]) -> None:
        gpu_ids, cpu_ids = (
            (src_blocks, dst_blocks) if self.is_store else (dst_blocks, src_blocks)
        )
        for part, params in zip(self.parts, self.params):
            lo, hi = part.gpu_base, part.gpu_base + part.gpu_blocks
            pairs = [(g - lo, c - part.cpu_base) for g, c in zip(gpu_ids, cpu_ids) if lo <= g < hi]
            if not pairs:
                continue
            g_local = [g for g, _ in pairs]
            c_local = [c for _, c in pairs]
            if self.is_store:
                copy_blocks(g_local, c_local, params)
            else:
                copy_blocks(c_local, g_local, params)


class MultiBackingDmaCopyBackend(DmaCopyBackend):
    """``DmaCopyBackend`` over several backings: one queue, one stream per
    direction and one completion event per transfer, as with one backing."""

    def init_multi(
        self,
        parts: list[BackingCopySpec],
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        self._load_stream = load_stream
        self._store_stream = store_stream
        store = [
            build_params(
                p.gpu_caches, p.cpu_caches, store_stream,
                src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            )
            for p in parts
        ]
        load = [
            build_params(
                p.cpu_caches, p.gpu_caches, load_stream,
                src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
            )
            for p in parts
        ]
        self._store_params = _BackingSplit(parts, store, is_store=True)  # type: ignore[assignment]
        self._load_params = _BackingSplit(parts, load, is_store=False)  # type: ignore[assignment]
        self._queue = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._copy_loop,
            args=(self._queue, device, load_stream, store_stream),
            daemon=True,
        )
        self._thread.start()
