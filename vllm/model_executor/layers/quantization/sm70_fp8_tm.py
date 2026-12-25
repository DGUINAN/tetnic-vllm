# SPDX-License-Identifier: Apache-2.0
# From: 1Cat model_executor/layers/quantization/fp8.py  SM70 TurboMind W8A16
# Dense decode GEMM only. Not QPN8 (TP=4). Not 1Cat fp8.py blob.
"""SM70 TurboMind FP8 W8A16 via copied 1Cat ``torch.ops._C``."""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _env_on(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _dflash2_lm_head_fp8_requested() -> bool:
    """The DFlash2 FP8 LM-head path is explicitly turned on."""
    return _env_on("VLLM_SM70_DFLASH2_LM_HEAD_FP8", False)


# NOTE (Claude's review 2026-12-14 fix 1): VLLM_SM70_FP8_TURBOMIND is NOT a
# request signal in require_ops_or_fail(). Its "1" default made every SM70
# start count as requested; even an explicit =1 must not force a refusal --
# the V100 GGUF expert-streaming path exports it and never runs the
# TurboMind GEMMs. "Requested" is tied to ACTUAL use only: the model's
# quant config selecting the sm70_fp8_tm method (_selects_sm70_turbomind_
# quant) or the DFlash2 FP8 LM head being enabled (_dflash2_lm_head_fp8_
# requested), plus the explicit FLASH_ATTN_V100 backend pass. The env keeps
# its layer-level role in enabled() (kill-switch for the linear path).


def _selects_sm70_turbomind_quant(vllm_config) -> bool:
    """True when the model's quantization config selects the FP8 block
    method whose linear path goes through sm70_fp8_tm (Claude's review
    2026-12-14 fix 1: tie "requested" to ACTUAL use).

    Deliberately narrow: fp8 + block quant [128, 128] is the exact
    selection crciteria of Fp8LinearMethod.use_sm70_fp8_turbomind
    (fp8.py:294-298); anything else (awq, gptq, gguf expert streaming,
    unquantized) never calls the vendored ops. A config that wrongly
    matches only costs a loud startup error the same decision-6 semantics
    as an exact match — an sm70 box that cannot load its kernels should
    fail before a mid-run gap killed DFlash2 in window 3."""
    quant_config = getattr(vllm_config, "quant_config", None)
    if quant_config is None:
        return False
    if getattr(quant_config, "get_name", lambda: None)() != "fp8":
        return False
    return list(getattr(quant_config, "weight_block_size", None) or []) == [
        128,
        128,
    ]


def _load_sm70_prod() -> tuple[bool, BaseException | None]:
    """Import the vendored SM70 production extension (csrc/sm70_prod,
    1Cat-vLLM 949728e891 kernels; registers into torch.ops._C).

    Vendored 2026-12-14 (progress-reports/1CAT-VENDOR-PLAN-1214-
    bistromath.md): the TurboMind SM70 FP8/F16 ops no longer come from
    1Cat's prebuilt _C. On a non-SM70 box the extension is simply absent
    and this is a no-op -- the SM70 paths below are capability-gated anyway.

    Claude's review 2026-12-14 fix 2: the import exception is KEPT in
    _SM70_PROD_IMPORT_ERROR instead of swallowed. A .so that exists but
    fails to load (undefined symbol, ABI mismatch, the duplicate _C op
    clash seen 12-14) previously surfaced downstream as a bare
    "missing [ops]"; require_ops_or_fail() now puts the real reason in
    its RuntimeError. Absence stays a plain ExceptionNotFound -> no error,
    silent no-op as before."""
    global _SM70_PROD_LOADED, _SM70_PROD_IMPORT_ERROR
    if _SM70_PROD_LOADED:
        return _SM70_PROD_IMPORT_ERROR is None
    _SM70_PROD_LOADED = True
    try:
        import vllm._sm70_prod_C  # noqa: F401
    except ModuleNotFoundError:
        pass  # extension genuinely absent (non-SM70 box): no-op
    except BaseException as exc:  # ImportError/OSError runtime load failures
        _SM70_PROD_IMPORT_ERROR = exc
    return _SM70_PROD_IMPORT_ERROR is None


_SM70_PROD_LOADED = False
_SM70_PROD_IMPORT_ERROR: BaseException | None = None


def _loaded_sm70_ops() -> bool:
    return hasattr(torch.ops._C, "fp8_sm70_prepare") and hasattr(
        torch.ops._C, "fp8_gemm_sm70_out"
    )


def ops_available() -> bool:
    _load_sm70_prod()
    try:
        import vllm.kernels  # noqa: F401
    except Exception:
        pass
    return _loaded_sm70_ops()


def require_ops_or_fail(
    vllm_config=None, *, name: str = "require_sm70_prod_ops"
) -> None:
    """Fail LOUDLY when the TurboMind path is requested on SM70 but the
    vendored extension is missing or fails to load (decision 6, Claude
    2026-12-14: a silent gap here is exactly what killed DFlash2 in window
    3). Claude's review 2026-12-14 fixes:

      1. "Requested" is tied to ACTUAL use, not the env default: the
         model's quant config selects the sm70_fp8_tm method (fp8 block
         [128,128]), the DFlash2 FP8 LM head is explicitly enabled, or the
         caller explicitly names the check (the FLASH_ATTN_V100 backend
         path). VLLM_SM70_FP8_TURBOMIND's "1" default alone no longer
         counts: a box that never uses TurboMind starts with the .so
         ABSENT and is not refused (no false refusal).
      2. The import exception is kept: when the .so exists but fails to
         load, the RuntimeError carries the loader's real message instead
         of "missing [ops]".

    Returns silently when it should not fire: non-CUDA, sm >= 80, nothing
    requested. The (vllm_config, name) interface keeps this call from
    Platform.check_and_update_config; name only shapes the error."""
    requested = (
        name == "require_sm70_prod_fa2_splitd"
        or _dflash2_lm_head_fp8_requested()
        or _selects_sm70_turbomind_quant(vllm_config)
    )
    if not requested:
        return
    if not current_platform.is_cuda():
        return
    if not current_platform.has_device_capability(70):
        return
    if current_platform.has_device_capability(80):
        return
    if _load_sm70_prod() and _loaded_sm70_ops():
        return
    missing = [
        n
        for n in (
            "fp8_sm70_prepare",
            "fp8_gemm_sm70_out",
            "fp8_gemm_sm70_prefill_dispatch_out",
            "sm70_f16_prepare",
            "sm70_f16_gemm_out",
        )
        if not hasattr(torch.ops._C, n)
    ]
    if _SM70_PROD_IMPORT_ERROR is not None:
        exc = _SM70_PROD_IMPORT_ERROR
        detail = (
            f"vllm._sm70_prod_C EXISTS but FAILED TO LOAD: "
            f"{type(exc).__name__}: {exc}. This is a loader failure "
            "(undefined symbol, ABI mismatch, or a duplicate torch.ops._C "
            "registration), NOT an unmet dependency to build around; the "
            "missing ops "
            f"{missing} are downstream of it. Fix the load failure "
            "(check for a stale/1Cat _C .so in the tree first)."
        )
    else:
        detail = (
            f"vllm._sm70_prod_C did not register; missing {missing}. "
            "Build it with csrc/sm70_prod/setup_sm70_prod.py (see its "
            "TETNIC.md for the pinned toolchain)."
        )
    raise RuntimeError(
        f"{'SM70 TurboMind' if name != 'require_sm70_prod_fa2_splitd' else 'SM70 Split-D (FLASH_ATTN_V100)'} "
        "kernels requested "
        f"({name}) on SM70 but {detail}"
    )


def enabled() -> bool:
    """The TurboMind path is live for this process. Teleology: env on
    (explicitly or by default, unchanged) AND sm70 AND the ops actually
    loaded. This is the mid-run capability query the linear layers call;
    it must NOT hard-fail — process_weights_after_loading catches the
    prepare RuntimeError and keeps generic FP8 (fp8.py). The loud-at-
    startup contract is require_ops_or_fail()'s."""
    if not _env_on("VLLM_SM70_FP8_TURBOMIND", True):
        return False
    _load_sm70_prod()
    if not current_platform.is_cuda():
        return False
    if not current_platform.has_device_capability(70):
        return False
    if current_platform.has_device_capability(80):
        return False
    return ops_available()


def prepare(
    weight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    gated_silu: bool = False,
    dense_prefill: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack block-FP8 weights into TurboMind layout. Returns weight, scales, meta.

    dense_prefill=False: the caller never routes this weight through the
    dense prefill op, so it does not size that workspace (the FP8 LM head
    would grow it from ~250 MiB to ~1.2 GiB per GPU at TP=2)."""
    packed = torch.ops._C.fp8_sm70_prepare(
        weight.contiguous(),
        scales.contiguous(),
        int(group_size),
        bool(gated_silu),
    )
    dev = packed[0].device
    if dense_prefill:
        _max_packed_numel[dev] = max(_max_packed_numel.get(dev, 0), packed[0].numel())
    return packed[0], packed[1], packed[2]


# tetnic P5: prefill-sized GEMMs through 1Cat's exact-dense op, which
# dequantizes the packed FP8 weight into an FP16 workspace and runs a dense
# FP16 GEMM (V100, M=2048: 76-80 vs 59-64 TFLOPS for the TurboMind W8A16
# kernel; decode sizes unchanged). Shape-generic, unlike 1Cat's allowlist of
# TP=4 shapes: any block-FP8 layer, one workspace per device sized to the
# largest packed weight seen by prepare() (so it follows the TP degree).
# VLLM_SM70_FP8_DENSE_PREFILL_MIN_M: tokens from which the dense path is
# used; 0 = off. The workspace is allocated on the first large-M call (the
# startup profiling run), so it is part of the boot memory peak.
_max_packed_numel: dict[torch.device, int] = {}
_dense_workspace: dict[torch.device, torch.Tensor] = {}
_DENSE_MIN_M: int | None = None


def _dense_min_m() -> int:
    global _DENSE_MIN_M
    if _DENSE_MIN_M is None:
        raw = os.environ.get("VLLM_SM70_FP8_DENSE_PREFILL_MIN_M", "1024").strip()
        try:
            value = int(raw)
        except ValueError as e:
            raise ValueError(
                f"VLLM_SM70_FP8_DENSE_PREFILL_MIN_M={raw!r}: expected an integer"
            ) from e
        if value < 0:
            raise ValueError("VLLM_SM70_FP8_DENSE_PREFILL_MIN_M must be >= 0")
        if value and not hasattr(torch.ops._C, "fp8_gemm_sm70_prefill_dispatch_out"):
            logger.warning(
                "VLLM_SM70_FP8_DENSE_PREFILL_MIN_M=%d but the dense prefill op is "
                "missing; using the TurboMind kernel for all sizes", value
            )
            value = 0
        _DENSE_MIN_M = value
    return _DENSE_MIN_M


def _workspace(device: torch.device) -> torch.Tensor:
    ws = _dense_workspace.get(device)
    if ws is None:
        numel = _max_packed_numel.get(device, 0)
        ws = torch.empty(numel, dtype=torch.float16, device=device)
        _dense_workspace[device] = ws
        logger.info(
            "SM70 FP8 dense prefill: M >= %d, workspace %.0f MiB on %s",
            _dense_min_m(), ws.numel() * 2 / 2**20, device,
        )
    return ws


def apply(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    out_features = int(layer.output_size_per_partition)
    if getattr(layer, "sm70_fp8_gated_silu", False):
        out_features = out_features // 2
    out_shape = (*x.shape[:-1], out_features)
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    out_2d = torch.empty(
        (x_2d.shape[0], out_features), device=x.device, dtype=x.dtype
    )
    if x_2d.shape[0] == 0:
        return out_2d.reshape(out_shape)
    min_m = _dense_min_m()
    if (
        min_m
        and x_2d.shape[0] >= min_m
        and x_2d.dtype == torch.float16
        and layer.weight.numel() <= _max_packed_numel.get(x_2d.device, 0)
    ):
        torch.ops._C.fp8_gemm_sm70_prefill_dispatch_out(
            out_2d,
            _workspace(x_2d.device).data_ptr(),
            x_2d,
            layer.weight,
            layer.weight_scale_inv,
            128,
            int(layer.sm70_fp8_k_ld),
            int(layer.sm70_fp8_q_ld),
            bool(getattr(layer, "sm70_fp8_gated_silu", False)),
            min_m,
        )
        out = out_2d.reshape(out_shape)
        return out if bias is None else out + bias
    torch.ops._C.fp8_gemm_sm70_out(
        out_2d,
        x_2d,
        layer.weight,
        layer.weight_scale_inv,
        128,
        int(layer.sm70_fp8_k_ld),
        int(layer.sm70_fp8_q_ld),
        bool(getattr(layer, "sm70_fp8_gated_silu", False)),
    )
    out = out_2d.reshape(out_shape)
    if bias is not None:
        out = out + bias
    return out
