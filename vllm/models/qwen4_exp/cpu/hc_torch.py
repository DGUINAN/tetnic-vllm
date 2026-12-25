# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyTorch equivalents of the Qwen4Exp hyper-connection Triton helpers.

Same signatures and math as ``nvidia/ops/hc.py`` (fp32 accumulation, output in
the input dtype), for platforms without Triton/CUDA (tetnic CPU + Vulkan path).
"""

import torch


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    # In place on one f32 copy: y * (1 + w) instead of y + y * w (prefill sizes are
    # memory-bound: 2.4x faster at T=2048 on the 5900HX; <= 1 bf16 ulp, rel 7e-6).
    n, dim = x.shape
    g = dim // num_groups
    x32 = x.view(n, num_groups, g).to(torch.float32)
    r = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True).add_(eps))
    w = weight.view(1, 1, g) if weight.numel() == g else weight.view(1, num_groups, g)
    return x32.mul_(r).mul_(1.0 + w.to(torch.float32)).view(n, dim).to(x.dtype)


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    x32 = x.to(torch.float32) / hc_count
    return (x32 * torch.sigmoid(x32)).to(x.dtype)


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    n, dim = gate.shape
    hd = dim // hc_count
    acc = torch.sigmoid(gate.to(torch.float32)).mul_(x.to(torch.float32)).view(n, hc_count, hd)
    return acc.sum(dim=1).div_(hc_count).to(x.dtype)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    # residual + block * (2 sigmoid(inj / hc)) per stream (unit weight without inj), accumulated
    # in place on one f32 copy of the residual (1.9x faster at prefill sizes; <= 1 bf16 ulp).
    n, dim = residual.shape
    hd = dim // hc_count
    out = residual.view(n, hc_count, hd).to(torch.float32)
    b = block_output.to(torch.float32).unsqueeze(1)
    if injection_logits is None:
        out.add_(b)
    else:
        s = torch.sigmoid(injection_logits.to(torch.float32) / hc_count).mul_(2.0)
        out.addcmul_(b, s.unsqueeze(-1))
    return out.view(n, dim).to(residual.dtype)


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Rounds the combine result to the residual dtype before normalizing,
    # exactly like the fused kernel (matches the unfused combine -> RMSNorm).
    out = hc_combine(residual, block_output, injection_logits, hc_count)
    return out, grouped_gemma_rmsnorm(out, norm_weight, eps, hc_count)


__all__ = [
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
]
