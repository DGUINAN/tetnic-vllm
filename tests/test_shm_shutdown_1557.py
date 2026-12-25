# SPDX-License-Identifier: Apache-2.0
"""Shutdown/leak guards for the SHM distributor finalizers.

Adapts 1Cat #1557 B2 (commit 5166c459f5) to our tree: creators must clean up
their /dev/shm segments and resource-tracker entries on close() and via the
weakref finalizer; readers must clean up their attachment on teardown.

NOTE: run standalone when the tests/ conftest deps are unavailable:
    cd <worktree> && python -m pytest tests/test_shm_shutdown_1557.py
(or python tests/test_shm_shutdown_1557.py — no fixtures used)
"""

from __future__ import annotations

import gc
import glob
import os
import time
from multiprocessing import shared_memory

import pytest

from vllm.distributed.device_communicators.shm_broadcast import (
    _close_shm,
    ShmRingBuffer,
)
from vllm.distributed.device_communicators.shm_object_storage import (
    _close_single_writer_shm,
    SingleWriterShmRingBuffer,
)


def _shm_segment_names() -> set[str]:
    # /dev/shm segments are named exactly <shm.name>.
    return {
        os.path.basename(p)
        for p in glob.glob("/dev/shm/*")
        if os.path.isfile(p)
    }


def test_shm_broadcast_creator_close_releases_segment():
    before = _shm_segment_names()
    buf = ShmRingBuffer(1, 64, 2)  # name=None -> creator
    name = buf.shared_memory.name
    assert name not in before
    try:
        buf.close()
    finally:
        gc.collect()
    assert name not in _shm_segment_names()


def test_shm_broadcast_creator_finalizer_releases_segment():
    buf = ShmRingBuffer(1, 64, 2)
    name = buf.shared_memory.name
    del buf
    gc.collect()
    time.sleep(0.2)
    assert name not in _shm_segment_names()


def test_shm_storage_writer_close_releases_segment():
    before = _shm_segment_names()
    buf = SingleWriterShmRingBuffer(data_buffer_size=4096, create=True)
    name = buf.shared_memory.name
    assert name not in before
    try:
        buf.close()
    finally:
        gc.collect()
    assert name not in _shm_segment_names()


def test_close_shm_creator_unlinks():
    shm = shared_memory.SharedMemory(create=True, size=1024)
    name = shm.name
    try:
        assert name in _shm_segment_names()
        _close_shm(shm, is_creator=True)
    finally:
        gc.collect()
    assert name not in _shm_segment_names()


def test_close_shm_reader_only_closes():
    shm = shared_memory.SharedMemory(create=True, size=1024)
    name = shm.name
    try:
        _close_shm(shm, is_creator=False)
    finally:
        gc.collect()
    # reader must NOT unlink: the segment survives until the creator cleans.
    assert name in _shm_segment_names()
    shm2 = shared_memory.SharedMemory(name=name)
    shm2.unlink()
    shm2.close()


def test_close_single_writer_shm_writer_unlinks():
    shm = shared_memory.SharedMemory(create=True, size=1024)
    name = shm.name
    try:
        _close_single_writer_shm(shm, is_writer=True)
    finally:
        gc.collect()
    assert name not in _shm_segment_names()
