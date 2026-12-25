# SPDX-License-Identifier: BSD-3-Clause
"""Bitwise parity: vendored FA sm_70 Split-D dense/paged prefill
(csrc/sm70_prod/fa2_splitd, fork c2eda5e6 + 1Cat patches 1-3) vs the
1Cat-built _vllm_fa2_C (vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so from
build_1cat_C.sh @ 949728e891).

The vendored TU is the byte-exact result of applying the same patches to
the same pinned base, compiled for the same arch (sm_70) with the same
flag set — so the same call under both libraries must be torch.equal.
Both libraries register torch.ops._vllm_fa2_C op names, which aborts on
duplicate registration, so each side runs in its own subprocess
(test_sm70_fa2_splitd_parity_child.py) and outputs are compared on disk.

Shapes mirror tests_lab/bench_sm70_prefill_attn.py:122 usage: D256, GQA
Hq6/Hkv1 (Qwen3.8 heads at TP=2), kv multiples of 32 (kernel requirement),
q multiples of 64 (dispatch eligibility, flash_attn_v100.py:2340-2346).

Run (V100 box):
    pytest tests/kernels/test_sm70_fa2_splitd_parity.py -v
Skips when the vendored ops are missing or the reference .so is absent.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    pytest.skip("needs an sm_70 GPU", allow_module_level=True)

_REFERENCE_SO = os.environ.get(
    "SM70_PARITY_1CAT_FA2_C",
    str(
        Path(__file__).resolve().parents[2]
        / "vllm"
        / "vllm_flash_attn"
        / "_vllm_fa2_C.abi3.so"
    ),
)

_OPS = getattr(torch.ops, "_vllm_fa2_C", None)
_REQUIRED = ("sm70_d256_splitd_n32_dense_fwd", "sm70_d256_splitd_n32_paged_fwd")

if _OPS is None or not all(hasattr(_OPS, n) for n in _REQUIRED):
    # try the vendored extension explicitly (torch.ops appears lazily)
    try:
        import vllm._sm70_prod_C  # noqa: F401

        _OPS = torch.ops._vllm_fa2_C
    except (ImportError, AttributeError):
        pass

if _OPS is None or not all(
    hasattr(_OPS, n) for n in ("sm70_d256_splitd_n32_dense_fwd",)
):
    pytest.skip(
        "vendored Split-D ops missing "
        "(build csrc/sm70_prod/setup_sm70_prod.py)",
        allow_module_level=True,
    )


def _run_side(which: str, lib: str | None, out_path: str):
    script = f"""
import json, sys, torch
sys.path.insert(0, {str(Path(__file__).parent)!r})
import test_sm70_fa2_splitd_parity_child as case
lib = {lib!r}
if lib is not None:
    torch.ops.load_library(lib)
else:
    import vllm  # noqa: F401
    import vllm._sm70_prod_C  # noqa: F401
res = case.run({which!r})
with open({out_path!r}, "w") as f:
    json.dump({{k: v.tolist() for k, v in res.items()}}, f)
"""
    r = subprocess.run([sys.executable, "-c", script],
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"child failed: {r.stderr[-800:]}")
    import json

    with open(out_path) as f:
        return {k: torch.tensor(v, device="cuda") for k, v in json.load(f).items()}


@pytest.mark.parametrize(
    "which",
    ["dense", "paged"],
)
def test_splitd_bitwise_vs_1cat_fa2(which, tmp_path):
    if not os.path.exists(_REFERENCE_SO):
        pytest.skip(f"1Cat _vllm_fa2_C reference not found at {_REFERENCE_SO}")
    v = _run_side(which, lib=None, out_path=str(tmp_path / "v.json"))
    r = _run_side(which, lib=str(_REFERENCE_SO), out_path=str(tmp_path / "r.json"))
    assert torch.equal(v["out"], r["out"]), (
        f"sm70_d256_splitd_n32_{which}_fwd NOT bitwise vs 1Cat _vllm_fa2_C"
    )