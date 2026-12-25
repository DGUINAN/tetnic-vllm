"""Arithmetic proof for the MuseGlimmerVisionMLP scale fold.

The 1.5 port switched the vision MLP from nn.Linear to parallel linears
(tuple returns), so the fork's scale fold now runs on RowParallelLinear,
which adds its bias exactly once. The implementation compensates with a
`(scale - 1) * bias` correction after c_proj.

Reference: the unfolded computation the fork always did,
    F.linear(F.gelu(F.linear(x, c_fc.w, c_fc.b)) * scale, c_proj.w, c_proj.b * scale)
i.e. scale the activation before c_proj and scale the bias too.
The fold is exact only for a scalar scale (W.(s.x) == s.(W.x)); callers
pass only 1.0 or FP16_LAST_BLOCK_SCALE, both floats.
"""

import socket

import pytest
import torch
import torch.nn.functional as F

from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.models.muse_glimmer import (
    FP16_LAST_BLOCK_SCALE,
    MuseGlimmerVisionMLP,
)


@pytest.fixture
def _tp_group(default_vllm_config):
    # The parallel linears look up the TP group in Parameter.__init__ even
    # with disable_tp=True; give them a one-rank gloo group.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    init_distributed_environment(
        1, 0, f"tcp://127.0.0.1:{port}", 0, backend="gloo"
    )
    initialize_model_parallel(tensor_model_parallel_size=1, backend="gloo")
    yield
    destroy_model_parallel()
    destroy_distributed_environment()


def _reference(mlp: MuseGlimmerVisionMLP, x: torch.Tensor, scale: float) -> torch.Tensor:
    h = F.gelu(F.linear(x, mlp.c_fc.weight, mlp.c_fc.bias))
    return F.linear(h * scale, mlp.c_proj.weight, mlp.c_proj.bias * scale)


def _make_mlp() -> MuseGlimmerVisionMLP:
    torch.manual_seed(0)
    mlp = MuseGlimmerVisionMLP(
        hidden_size=16, intermediate_size=32, disable_tp=True
    ).eval()
    # Parallel-linear parameters are torch.empty at construction (no
    # nn.Linear kaiming init) -- init explicitly or the fold overflows.
    for lin in (mlp.c_fc, mlp.c_proj):
        torch.nn.init.kaiming_uniform_(lin.weight, a=5**0.5)
        if lin.bias is not None:
            torch.nn.init.normal_(lin.bias, std=0.1)
    # process_weights_after_loading() installs these at model load; the
    # parallel-linears CPU path looks them up on every forward.
    mlp.c_fc.cpu_linear = F.linear
    mlp.c_proj.cpu_linear = F.linear
    return mlp


def test_vision_mlp_scale_fold_matches_unfolded_reference(_tp_group):
    mlp = _make_mlp()
    x = torch.randn(4, 9, 16)
    for scale in (1.0, 0.5, FP16_LAST_BLOCK_SCALE, 2.0, -1.3):
        assert isinstance(scale, float)
        with torch.no_grad():
            got = mlp(x, scale)
            expected = _reference(mlp, x, scale)
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


def test_vision_mlp_scale_is_scalar_only(_tp_group):
    assert isinstance(FP16_LAST_BLOCK_SCALE, float)
    mlp = _make_mlp()
    x = torch.randn(2, 4, 16)
    # A per-channel scale would need the factor in the weight columns;
    # the forward refuses anything but a float.
    with pytest.raises(AssertionError):
        mlp(x, torch.full((16,), 2.0))
