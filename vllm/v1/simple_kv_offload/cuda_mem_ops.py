# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-level CUDA/HIP batch DMA transfers."""

from __future__ import annotations

import ctypes
import os
from typing import Any, NamedTuple

import numpy as np
import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_CPP_ASSEMBLE = None
_CPP_COPY = None
_CPP_TRIED = False


def _cpp_ops():
    """Load the lab sidecar. Missing .so → ctypes walk (production 1.5.0)."""
    global _CPP_ASSEMBLE, _CPP_COPY, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP_ASSEMBLE, _CPP_COPY
    _CPP_TRIED = True
    if os.environ.get("VLLM_KV_OFFLOAD_CPP_COPY", "1") == "0":
        return None, None
    try:
        import vllm._kv_offload_copy_C  # noqa: F401

        _CPP_ASSEMBLE = torch.ops.vllm_kv_copy.assemble_copy_ops
        _CPP_COPY = torch.ops.vllm_kv_copy.copy_blocks
    except Exception:
        _CPP_ASSEMBLE, _CPP_COPY = None, None
    return _CPP_ASSEMBLE, _CPP_COPY


def cpp_copy_available() -> bool:
    assemble, copy = _cpp_ops()
    return assemble is not None and copy is not None


# CUmemcpySrcAccessOrder values (CUDA driver API). STREAM(1): source read in
# stream order, safe when the source may still be written. ANY(3): source may
# be read early, only safe for a stable source (e.g. pinned host memory).
CU_MEMCPY_SRC_ACCESS_ORDER_STREAM = 1
CU_MEMCPY_SRC_ACCESS_ORDER_ANY = 3


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint), ("id", ctypes.c_int)]


class _CUmemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_uint),
        ("srcLocHint", _CUmemLocation),
        ("dstLocHint", _CUmemLocation),
        ("flags", ctypes.c_uint),
    ]


_BATCH_MEMCPY_FUNC_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_uint,  # CUresult / hipError_t
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
)

# Resolved lazily on first use: (entry point, numAttrs to pass).
_batch_memcpy: tuple[Any, int] | None = None

# hipMemcpyAttributes.flags for the batch copies, resolved with _batch_memcpy.
_batch_copy_flags = 0

# hipMemcpyFlagExtPreferCE: run host <-> device batches on the SDMA engines
# rather than as a blit kernel on the CUs (HIP 7.16+).
_HIP_MEMCPY_FLAG_EXT_PREFER_CE = 0x100

# Max copy descriptors per batch call, resolved lazily on first use.
_max_batch_descriptors: int | None = None

# ROCm hipMemcpyBatchAsync faults for count > 8192 (MI350X/gfx950), so we chunk
# at that ceiling. Override via VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS.
_ROCM_DEFAULT_MAX_BATCH_DESCRIPTORS = 8192


def _resolve_max_batch_descriptors() -> int:
    """Max copy descriptors to pass to one batch-memcpy call (0 = unlimited).

    ROCm's `hipMemcpyBatchAsync` faults above 8192 descriptors per call, so
    on ROCm we cap and chunk larger transfers. CUDA's `cuMemcpyBatchAsync`
    handles arbitrary counts and is left uncapped. Set
    `VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS` (>0) to override on any platform.
    """
    global _max_batch_descriptors
    if _max_batch_descriptors is None:
        override = envs.VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPTORS
        if override > 0:
            _max_batch_descriptors = override
        else:
            _max_batch_descriptors = (
                _ROCM_DEFAULT_MAX_BATCH_DESCRIPTORS if current_platform.is_rocm() else 0
            )
    return _max_batch_descriptors


def _resolve_batch_memcpy() -> tuple[Any, int]:
    """Resolve the batch-memcpy entry point and its `numAttrs` (one-time).

    CUDA uses `cuMemcpyBatchAsync`; ROCm uses `hipMemcpyBatchAsync`.
    Raises `RuntimeError` if the symbol is unavailable (old CUDA driver,
    ROCm < 7.1, unusual install).
    """
    if current_platform.is_rocm():
        try:
            lib = _load_hip_runtime()
            fn = lib.hipMemcpyBatchAsync
        except (OSError, AttributeError) as e:
            raise RuntimeError(
                "hipMemcpyBatchAsync is unavailable in this ROCm install; "
                "SimpleCPUOffloadConnector requires ROCm 7.1+."
            ) from e
        fn.restype = ctypes.c_uint
        fn.argtypes = [
            ctypes.c_void_p,  # dsts
            ctypes.c_void_p,  # srcs
            ctypes.c_void_p,  # sizes
            ctypes.c_size_t,  # count
            ctypes.c_void_p,  # attrs
            ctypes.c_void_p,  # attrIdxs
            ctypes.c_size_t,  # numAttrs
            ctypes.c_void_p,  # failIdx
            ctypes.c_void_p,  # stream
        ]
        global _batch_copy_flags
        version = _hip_runtime_version(lib)
        _batch_copy_flags = _copy_flags_for_hip_version(version)
        return fn, _num_attrs_for_hip_version(version)

    from cuda.bindings import driver as drv

    err, ptr, _ = drv.cuGetProcAddress(b"cuMemcpyBatchAsync", 12080, 0)
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuGetProcAddress(cuMemcpyBatchAsync) failed: {err}")
    return _BATCH_MEMCPY_FUNC_TYPE(ptr), 1


def _load_hip_runtime() -> ctypes.CDLL:
    """Load `libamdhip64`, tolerating installs without the devel symlink.

    The unversioned `libamdhip64.so` only ships with the ROCm devel package;
    runtime-only and wheel-packaged ROCm installs provide just the versioned
    soname. `dlopen` returns the already-mapped library when asked for a
    soname the process has loaded — torch loads HIP at import — so the
    versioned names resolve even when they are not on the loader search path.
    """
    errors = []
    for name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
        try:
            return ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        except OSError as e:
            errors.append(f"{name}: {e}")
    raise OSError("could not load the HIP runtime: " + "; ".join(errors))


def _hip_runtime_version(lib: ctypes.CDLL) -> int:
    """`hipRuntimeGetVersion` of the running HIP runtime, 0 if unknown."""
    ver = ctypes.c_int(0)
    try:
        if lib.hipRuntimeGetVersion(ctypes.byref(ver)) != 0:
            ver.value = 0
    except (OSError, AttributeError):
        ver.value = 0
    return ver.value


def _num_attrs_for_hip_version(version: int) -> int:
    """`numAttrs` for `hipMemcpyBatchAsync` given a HIP runtime version int.

    ROCm 7.2.1-7.2.3 reject `numAttrs > 0` (ROCm/clr @ rocm-7.2.1
    hipamd/src/hip_memory.cpp:2819-2822); 7.13+ accept it. `version` 0
    (unknown) yields the conservative 0.
    """
    # HIP encodes version as major*10_000_000 + minor*100_000 + patch.
    major, minor = version // 10_000_000, (version // 100_000) % 100
    return 1 if (major, minor) >= (7, 13) else 0


def _copy_flags_for_hip_version(version: int) -> int:
    """`hipMemcpyAttributes.flags` for the batch copies on HIP `version`.

    Without `hipMemcpyFlagExtPreferCE`, HIP 7.16 runs the batch as a blit
    kernel (`__amd_rocclr_copyBufferBatch`) on the CUs, which slows decode
    running next to it; with the flag the batch stays on SDMA at the same
    bandwidth. Older runtimes keep flags 0.
    """
    major, minor = version // 10_000_000, (version // 100_000) % 100
    return _HIP_MEMCPY_FLAG_EXT_PREFER_CE if (major, minor) >= (7, 16) else 0


class BatchMemcpyParams(NamedTuple):
    src_bases: np.ndarray  # [num_layers] uint64 — data_ptr per layer
    dst_bases: np.ndarray  # [num_layers] uint64
    bpb: np.ndarray  # [num_layers] uint64 — bytes per block
    num_layers: int
    # One attributes entry carrying srcAccessOrder. Ignored when num_attrs is
    # 0, which is what ROCm runtimes older than 7.13 require (see
    # _num_attrs_for_hip_version).
    attrs: _CUmemcpyAttributes
    attrs_idx: ctypes.c_size_t
    num_attrs: int
    # NOTE: cuMemcpyBatchAsync_v2() removed fail_idx field, but we use
    # cuMemcpyBatchAsync() with fail_idx for backward compatibility
    fail_idx: ctypes.c_size_t
    stream_handle: int  # raw cudaStream_t / CUstream
    # Page counts for the C++ assembler. Empty → ctypes fallback (unit tests).
    src_nblocks: np.ndarray = np.array([], dtype=np.int64)
    dst_nblocks: np.ndarray = np.array([], dtype=np.int64)


def build_params(
    src_caches: dict[str, torch.Tensor],
    dst_caches: dict[str, torch.Tensor],
    stream: torch.cuda.Stream,
    src_access_order: int = CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
) -> BatchMemcpyParams:
    global _batch_memcpy
    if _batch_memcpy is None:
        _batch_memcpy = _resolve_batch_memcpy()
    _, num_attrs = _batch_memcpy

    assert list(src_caches.keys()) == list(dst_caches.keys())
    src_tensors = list(src_caches.values())
    dst_tensors = list(dst_caches.values())

    src_bases, dst_bases, bpb, src_nblocks, dst_nblocks = [], [], [], [], []
    for s, d in zip(src_tensors, dst_tensors):
        s_bpb = s.stride(0) * s.element_size()
        assert s_bpb == d.stride(0) * d.element_size()
        if s_bpb <= 0:
            raise ValueError(f"page length in bytes must be > 0, got {s_bpb}")
        src_bases.append(s.data_ptr())
        dst_bases.append(d.data_ptr())
        bpb.append(s_bpb)
        src_nblocks.append(int(s.size(0)))
        dst_nblocks.append(int(d.size(0)))

    attrs = _CUmemcpyAttributes(
        srcAccessOrder=src_access_order, flags=_batch_copy_flags
    )

    return BatchMemcpyParams(
        src_bases=np.array(src_bases, dtype=np.uint64),
        dst_bases=np.array(dst_bases, dtype=np.uint64),
        bpb=np.array(bpb, dtype=np.uint64),
        num_layers=len(src_tensors),
        attrs=attrs,
        attrs_idx=ctypes.c_size_t(0),
        num_attrs=num_attrs,
        fail_idx=ctypes.c_size_t(0),
        stream_handle=stream.cuda_stream,
        src_nblocks=np.array(src_nblocks, dtype=np.int64),
        dst_nblocks=np.array(dst_nblocks, dtype=np.int64),
    )


def assemble_copy_ops_python(
    src_bases: np.ndarray,
    dst_bases: np.ndarray,
    bpb: np.ndarray,
    src_nblocks: np.ndarray,
    dst_nblocks: np.ndarray,
    src_ids: list[int],
    dst_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oracle: ptr = base + id * page_bytes. Layer-major, like numpy ravel."""
    n = len(src_ids)
    if n != len(dst_ids):
        raise ValueError(
            f"src_ids and dst_ids length mismatch: {n} vs {len(dst_ids)}"
        )
    n_layers = int(len(src_bases))
    if n == 0 or n_layers == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z.copy(), z.copy()
    src_ptrs = np.empty(n_layers * n, dtype=np.int64)
    dst_ptrs = np.empty(n_layers * n, dtype=np.int64)
    sizes = np.empty(n_layers * n, dtype=np.int64)
    for l in range(n_layers):
        page = int(bpb[l])
        if page <= 0:
            raise ValueError(f"layer {l} page length in bytes must be > 0")
        nsrc = int(src_nblocks[l])
        ndst = int(dst_nblocks[l])
        for i, (sid, did) in enumerate(zip(src_ids, dst_ids)):
            sid_i = int(sid)
            did_i = int(did)
            if sid_i < 0 or sid_i >= nsrc:
                raise IndexError(
                    f"src page id out of range: layer={l} id={sid_i} nblocks={nsrc}"
                )
            if did_i < 0 or did_i >= ndst:
                raise IndexError(
                    f"dst page id out of range: layer={l} id={did_i} nblocks={ndst}"
                )
            idx = l * n + i
            src_ptrs[idx] = int(src_bases[l]) + sid_i * page
            dst_ptrs[idx] = int(dst_bases[l]) + did_i * page
            sizes[idx] = page
    return src_ptrs, dst_ptrs, sizes


def _params_have_nblocks(params: BatchMemcpyParams) -> bool:
    return (
        params.src_nblocks is not None
        and params.dst_nblocks is not None
        and len(params.src_nblocks) == params.num_layers
        and len(params.dst_nblocks) == params.num_layers
    )


def copy_blocks(
    src_block_ids: list[int],
    dst_block_ids: list[int],
    params: BatchMemcpyParams,
) -> None:
    """Copy blocks. C++ sidecar assembles pointers and DMAs when present."""
    n = len(src_block_ids)
    if n == 0:
        return
    if n != len(dst_block_ids):
        raise ValueError(
            f"src_ids and dst_ids length mismatch: {n} vs {len(dst_block_ids)}"
        )

    assemble, copy = _cpp_ops()
    if copy is not None and _params_have_nblocks(params):
        i64 = torch.int64
        src_bases = torch.tensor(params.src_bases.astype(np.int64), dtype=i64)
        dst_bases = torch.tensor(params.dst_bases.astype(np.int64), dtype=i64)
        bpb = torch.tensor(params.bpb.astype(np.int64), dtype=i64)
        src_nb = torch.as_tensor(params.src_nblocks, dtype=i64)
        dst_nb = torch.as_tensor(params.dst_nblocks, dtype=i64)
        src_ids = torch.tensor(src_block_ids, dtype=i64)
        dst_ids = torch.tensor(dst_block_ids, dtype=i64)
        is_any = params.attrs.srcAccessOrder == CU_MEMCPY_SRC_ACCESS_ORDER_ANY
        try:
            copy(
                src_bases,
                dst_bases,
                bpb,
                src_nb,
                dst_nb,
                src_ids,
                dst_ids,
                bool(is_any),
            )
        except RuntimeError as e:
            msg = str(e)
            if "out of range" in msg:
                raise IndexError(msg) from e
            raise
        if os.environ.get("VLLM_KV_OFFLOAD_COPY_CHECK", "0") == "1" and assemble is not None:
            py_s, py_d, py_z = assemble_copy_ops_python(
                params.src_bases.astype(np.int64),
                params.dst_bases.astype(np.int64),
                params.bpb.astype(np.int64),
                params.src_nblocks,
                params.dst_nblocks,
                src_block_ids,
                dst_block_ids,
            )
            cpp_s, cpp_d, cpp_z = assemble(
                src_bases, dst_bases, bpb, src_nb, dst_nb, src_ids, dst_ids
            )
            if (
                py_s.tolist() != cpp_s.tolist()
                or py_d.tolist() != cpp_d.tolist()
                or py_z.tolist() != cpp_z.tolist()
            ):
                raise RuntimeError(
                    "C++ copy assemble diverged from Python oracle: "
                    f"cpp src={cpp_s.tolist()} dst={cpp_d.tolist()} "
                    f"py src={py_s.tolist()} dst={py_d.tolist()}"
                )
        return

    assert _batch_memcpy is not None, "build_params() must run before copy_blocks()"
    fn, _ = _batch_memcpy

    src_ids = np.array(src_block_ids, dtype=np.uint64)
    dst_ids = np.array(dst_block_ids, dtype=np.uint64)

    src_all = (
        params.src_bases[:, None] + src_ids[None, :] * params.bpb[:, None]
    ).ravel()
    dst_all = (
        params.dst_bases[:, None] + dst_ids[None, :] * params.bpb[:, None]
    ).ravel()
    sz_all = np.repeat(params.bpb, n)
    total = n * params.num_layers

    # Chunk on ROCm: hipMemcpyBatchAsync faults above 8192 descriptors/call.
    # CUDA is uncapped (max_desc == 0) and issues a single call.
    max_desc = _resolve_max_batch_descriptors()
    step = total if max_desc <= 0 else max_desc
    for off in range(0, total, step):
        cnt = min(step, total - off)
        err = fn(
            dst_all[off : off + cnt].ctypes.data,
            src_all[off : off + cnt].ctypes.data,
            sz_all[off : off + cnt].ctypes.data,
            cnt,
            ctypes.addressof(params.attrs),
            ctypes.byref(params.attrs_idx),
            params.num_attrs,
            ctypes.byref(params.fail_idx),
            params.stream_handle,
        )
        if err != 0:
            raise RuntimeError(
                f"batch memcpy failed: err={err} failIdx={params.fail_idx.value}"
            )
