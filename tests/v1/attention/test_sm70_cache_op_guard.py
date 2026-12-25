# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""tetnic: reshape_and_cache_flash on SM70 with fp8 KV caches (2026-10-31).

The 1Cat-built _C writes nothing for bf16 K/V into an fp8 cache on SM70 and
raises no error (found while classifying test_dflash2's beam fp8 test in the
10-31 upstream merge). fp16 K/V is exact. tetnic runs float16 on V100, so prod
never hits it; the wrapper now raises instead of leaving the cache unwritten.
See progress-reports/TEST-CHANGES.md.
"""

import pytest
import torch

from vllm import _custom_ops as ops

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="SM70 (V100) behaviour of the 1Cat-built cache op",
)

HEADS, DIM, PAGE, N = 2, 128, 16, 64


def _cache(dtype=torch.uint8):
    k = torch.zeros(N // PAGE, PAGE, HEADS, DIM, device="cuda", dtype=dtype)
    return k, torch.zeros_like(k)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "fp8_e4m3", "fp8_e5m2"])
def test_bf16_into_fp8_cache_raises(kv_cache_dtype):
    x = torch.randn(N, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    k, v = _cache()
    one = torch.tensor(1.0, device="cuda")
    with pytest.raises(NotImplementedError, match="bf16"):
        ops.reshape_and_cache_flash(
            x, x, k, v, torch.arange(N, device="cuda"), kv_cache_dtype, one, one
        )


@pytest.mark.parametrize("scale", [0.01, 0.5, 3.0])
def test_fp16_into_e5m2_cache_matches_torch_rounding(scale):
    torch.manual_seed(0)
    x = (torch.randn(N, HEADS, DIM, device="cuda") * 4).half()
    k, v = _cache()
    s = torch.tensor(scale, device="cuda")
    ops.reshape_and_cache_flash(
        x, x, k, v, torch.arange(N, device="cuda"), "fp8_e5m2", s, s
    )
    ref = (x.float() / scale).to(torch.float8_e5m2).view(torch.uint8)
    got = k.view(-1, HEADS, DIM)
    assert (got != 0).any(), "cache op wrote nothing"
    torch.testing.assert_close(got, ref, rtol=0, atol=0)
