# SPDX-License-Identifier: Apache-2.0
"""Parity tests: vendored SM70 production kernels (csrc/sm70_prod) vs the
1Cat prebuilt _C (built by tools/tetnic/build_1cat_C.sh @ 949728e891).

Two halves, deliberately separable:

  * SELF-CONSISTENCY (runs anywhere the extension is built, no 1Cat .so
    needed): the ops exist, produce finite output, and internal identities
    hold. Catches build breakage, wrong schemas, wrong workspace plumbing.

  * BITWISE PARITY vs 1Cat (runs only when the reference .so exists at
    $SM70_PARITY_1CAT_C, default vllm/_C.abi3.so). The vendored source is
    byte-identical to 1Cat 949728e891 (one approved edit: the vestigial
    custom_all_reduce.cuh include dropped from awq_sm70_gemm.cu), so the
    same op under BOTH libraries must return torch.equal results. A process
    cannot load both libraries (duplicate _C op registration aborts at
    load), so each half runs in its own subprocess via
    test_sm70_prod_parity_child.py and the outputs are compared on disk.

Run (V100 box, extension built):
    pytest tests/kernels/test_sm70_prod_parity.py -v
The bitwise half skips automatically when the reference .so is absent.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    pytest.skip("needs an sm_70 GPU", allow_module_level=True)

_OPS = torch.ops._C

_REFERENCE_SO = os.environ.get(
    "SM70_PARITY_1CAT_C",
    str(Path(__file__).resolve().parents[2] / "vllm" / "_C.abi3.so"),
)

_VENDORED_OPS = (
    "fp8_sm70_prepare",
    "fp8_gemm_sm70_out",
    "fp8_gemm_sm70_prefill_dispatch_out",
    "fp8_sm70_dequantize_out",
    "sm70_f16_prepare",
    "sm70_f16_gemm_out",
)


def _have_ops(ops) -> bool:
    return all(hasattr(ops, name) for name in _VENDORED_OPS)


if not _have_ops(_OPS):
    pytest.skip(
        "vendored SM70 ops missing (build csrc/sm70_prod/setup_sm70_prod.py)",
        allow_module_level=True,
    )


# --------------------------------------------------------------------------
# helpers (shared with the child script by re-import; keep them pure)
# --------------------------------------------------------------------------

def block_fp8(w: torch.Tensor):
    n, k = w.shape
    wf = w.float().reshape(n // 128, 128, k // 128, 128)
    s = wf.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
    q = (wf / s[:, None, :, None]).clamp(-448, 448).reshape(n, k)
    return q.to(torch.float8_e4m3fn), s.float()


def tm_layer(ops, n: int, k: int, seed: int):
    torch.manual_seed(seed)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    q, s = block_fp8(w)
    packed = ops.fp8_sm70_prepare(q.contiguous(), s.contiguous(), 128, False)
    return SimpleNamespace(
        weight=packed[0],
        weight_scale_inv=packed[1],
        meta=packed[2],
        k_ld=int(packed[2][0].item()),
        q_ld=int(packed[2][1].item()),
        n=n,
        k=k,
    )


def fp8_gemm_case(ops, which: str, seed: int, m: int) -> dict:
    n, k = (2 * 17408, 5120) if which == "gate_up" else (5120, 17408)
    lay = tm_layer(ops, n, k, seed)
    torch.manual_seed(seed + 1)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    out = torch.empty(m, n, device="cuda", dtype=torch.float16)
    ops.fp8_gemm_sm70_out(
        out, x, lay.weight, lay.weight_scale_inv, 128, lay.k_ld, lay.q_ld, False
    )
    return {
        "k_ld": lay.k_ld,
        "q_ld": lay.q_ld,
        "out": out.cpu(),
        "packed_w": lay.weight.cpu(),
    }


def f16_gemm_case(ops, seed: int, m: int) -> dict:
    n, k = 5120, 5120
    torch.manual_seed(seed)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    prepared = ops.sm70_f16_prepare(w)
    tw, k_ld = prepared[0], int(prepared[1][0].item())
    torch.manual_seed(seed + 1)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    out = torch.empty(m, n, device="cuda", dtype=torch.float16)
    ops.sm70_f16_gemm_out(out, x, tw, k_ld, False)
    return {"k_ld": k_ld, "out": out.cpu()}


# --------------------------------------------------------------------------
# Half 1: self-consistency
# --------------------------------------------------------------------------

@pytest.mark.parametrize("which", ["gate_up", "down"])
def test_fp8_prepare_shapes(which):
    ops = _OPS
    n, k = (2 * 17408, 5120) if which == "gate_up" else (5120, 17408)
    lay = tm_layer(ops, n, k, seed=hash(which) % 1000)
    assert lay.weight.is_cuda and lay.weight_scale_inv.is_cuda
    assert lay.k_ld > 0 and lay.q_ld > 0
    assert lay.weight.dtype == torch.float16


def test_fp8_gemm_matches_dequant_matmul():
    """fp8_gemm_sm70_out vs dequantize-then-mm: same math, different
    accumulation order -> close. Bitwise-vs-reference is the half below."""
    ops = _OPS
    n, k, m = 5120, 5120, 64
    lay = tm_layer(ops, n, k, seed=7)
    torch.manual_seed(11)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    out = torch.empty(m, n, device="cuda", dtype=torch.float16)
    ops.fp8_gemm_sm70_out(out, x, lay.weight, lay.weight_scale_inv, 128,
                          lay.k_ld, lay.q_ld, False)
    assert torch.isfinite(out.float()).all()
    dense = torch.empty(n * k, device="cuda", dtype=torch.float16)
    ops.fp8_sm70_dequantize_out(dense, lay.weight, lay.weight_scale_inv, 128)
    ref = x @ dense.reshape(n, k).t()
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 2e-2, f"fp8 GEMM vs dequant-matmul rel err {rel:.2e}"


def test_f16_gemm_matches_plain_matmul():
    ops = _OPS
    n, k, m = 5120, 5120, 32
    torch.manual_seed(3)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    prepared = ops.sm70_f16_prepare(w)
    tw, k_ld = prepared[0], int(prepared[1][0].item())
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    out = torch.empty(m, n, device="cuda", dtype=torch.float16)
    ops.sm70_f16_gemm_out(out, x, tw, k_ld, False)
    ref = x @ w.t()
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 2e-2, f"f16 GEMM rel err {rel:.2e}"


def test_prefill_dispatch_matches_turbomind_small_m(monkeypatch):
    """M below the dense gate must stay on the TurboMind kernel: dispatch
    with min_prefill_m huge == plain fp8_gemm_sm70_out, bitwise."""
    ops = _OPS
    n, k, m = 5120, 5120, 64
    lay = tm_layer(ops, n, k, seed=19)
    torch.manual_seed(23)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    out_a = torch.empty(m, n, device="cuda", dtype=torch.float16)
    out_b = torch.empty(m, n, device="cuda", dtype=torch.float16)
    ops.fp8_gemm_sm70_out(out_a, x, lay.weight, lay.weight_scale_inv, 128,
                          lay.k_ld, lay.q_ld, False)
    ws = torch.empty(n * k, device="cuda", dtype=torch.float16)
    ops.fp8_gemm_sm70_prefill_dispatch_out(
        out_b, ws.data_ptr(), x, lay.weight, lay.weight_scale_inv, 128,
        lay.k_ld, lay.q_ld, False, 1 << 30,
    )
    assert torch.equal(out_a, out_b), (
        "prefill_dispatch (small M) diverges from fp8_gemm_sm70_out"
    )


# --------------------------------------------------------------------------
# Half 2: bitwise parity vs 1Cat _C (subprocess per library)
# --------------------------------------------------------------------------

def _child_run(which: str, seed: int, m: int, out_path: str, lib: str | None):
    """Run one case in a subprocess. lib=None -> load only the vendored
    extension (import vllm); lib -> torch.ops.load_library(lib) and do NOT
    import vllm (avoid pulling the tree's _C on top of the reference)."""
    script = f"""
import json, os, sys, torch
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_sm70_prod_parity_child import fp8_gemm_case, f16_gemm_case
lib = {lib!r}
if lib is not None:
    torch.ops.load_library(lib)
else:
    import vllm  # noqa: F401  (registers vllm._C = vendored fragment)
    import vllm._sm70_prod_C  # noqa: F401
which, seed, m = {which!r}, {seed}, {m}
ops = torch.ops._C
if which == "f16":
    res = f16_gemm_case(ops, seed, m)
else:
    res = fp8_gemm_case(ops, which, seed, m)
with open({out_path!r}, "w") as f:
    json.dump({{k: (v.tolist() if isinstance(v, torch.Tensor) else v)
               for k, v in res.items()}}, f)
"""
    r = subprocess.run([sys.executable, "-c", script],
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"child failed: {r.stderr[-800:]}")
    with open(out_path) as f:
        return json.load(f)


def _load_child(d: dict) -> dict:
    return {
        k: (torch.tensor(v, device="cuda") if isinstance(v, list) else v)
        for k, v in d.items()
    }


def _parity_runner(which: str, seed: int, m: int, tmp_path):
    vend = _child_run(which, seed, m, str(tmp_path / "v.json"), lib=None)
    ref = _child_run(which, seed, m, str(tmp_path / "r.json"),
                     lib=str(_REFERENCE_SO))
    v, r = _load_child(vend), _load_child(ref)
    assert v["k_ld"] == r["k_ld"] and v.get("q_ld") == r.get("q_ld"), (
        "prepared layout differs (k_ld/q_ld) — source divergence, not math"
    )
    return v, r


@pytest.mark.parametrize("which", ["gate_up", "down"])
def test_bitwise_parity_fp8_prepare_and_gemm_vs_1cat(which, tmp_path):
    if not os.path.exists(_REFERENCE_SO):
        pytest.skip(f"1Cat reference _C not found at {_REFERENCE_SO}")
    v, r = _parity_runner(which, seed=17, m=64, tmp_path=tmp_path)
    assert torch.equal(v["packed_w"], r["packed_w"]), (
        "fp8_sm70_prepare packed weight NOT bitwise vs 1Cat _C"
    )
    assert torch.equal(v["out"], r["out"]), (
        "fp8_gemm_sm70_out NOT bitwise vs 1Cat _C"
    )


def test_bitwise_parity_f16_gemm_vs_1cat(tmp_path):
    if not os.path.exists(_REFERENCE_SO):
        pytest.skip(f"1Cat reference _C not found at {_REFERENCE_SO}")
    v, r = _parity_runner("f16", seed=29, m=32, tmp_path=tmp_path)
    assert torch.equal(v["out"], r["out"]), (
        "sm70_f16_gemm_out NOT bitwise vs 1Cat _C"
    )