# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyTorch equivalents of the Qwen4Exp PLE Triton ops (``common/ops/ple.py``).

Same signatures and rounding boundaries as the kernels; for platforms without
Triton/CUDA (tetnic CPU + Vulkan path). Spec-decode mode is not supported yet.
"""

from typing import Literal

import torch

NULL_STATE_ID = -1  # PAD_SLOT_ID


def ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = hidden.dtype
    t = hidden.shape[0]
    h = value.shape[-1]
    hc = hidden.shape[-1] // h

    def norm(x32: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * (
            1.0 + w.to(torch.float32).view(1, hc, h)
        )

    k = key.to(torch.float32).reshape(t, hc, h)
    q = hidden.to(torch.float32).view(t, hc, h)
    k_n = norm(k, norm_key_w).to(dt)
    q_n = norm(q, norm_query_w).to(dt)
    products = (k_n.to(torch.float32) * q_n.to(torch.float32)).to(dt)
    dot = products.to(torch.float32).sum(-1).to(dt).to(torch.float32)
    d = (dot / (float(h) ** 0.5)).to(dt).to(torch.float32)
    magnitude = torch.sqrt(torch.clamp(d.abs(), min=1e-6)).to(dt).to(torch.float32)
    g = torch.sigmoid(torch.sign(d) * magnitude).to(dt).to(torch.float32)
    v = value.to(torch.float32).reshape(t, 1, h)
    gated = (g.unsqueeze(-1) * v).to(dt)
    normed = norm(gated.to(torch.float32), norm_conv_w).to(dt)
    return gated.reshape(t, hc * h), normed.reshape(t, hc * h)


def ple_conv(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    mode: Literal["decode", "spec", "prefill"],
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Dilated depthwise causal conv + SiLU over [state | tokens] per request.

    conv_state is [slots, C, window] (window >= state_len); the last state_len
    window entries hold the most recent inputs. Writes the activated conv
    (plus both residuals when outer_residual is given) into ``residual`` in
    place and advances each state by the request query length.
    """
    if mode == "spec":
        raise NotImplementedError("Qwen4Exp PLE spec-decode short conv: not ported to CPU yet")
    if token_indices is not None:
        raise NotImplementedError("Qwen4Exp PLE short conv with a token map: not ported to CPU yet")
    dt = residual.dtype
    c = inputs.shape[1]
    k_size = conv_weights.shape[1]
    state_len = (k_size - 1) * dilation
    w = conv_weights.to(torch.float32)  # [C, K]
    n = state_indices.numel()
    if mode == "decode":
        qsl = torch.arange(n + 1, dtype=torch.int64)
    else:
        assert query_start_loc is not None
        qsl = query_start_loc.to(torch.int64).cpu()
    win = conv_state.shape[-1]
    for r in range(n):
        q0, q1 = int(qsl[r]), int(qsl[r + 1])
        if q1 <= q0:
            continue
        sid = int(state_indices[r])
        if sid < 0:  # null slot: inactive row, output only the residuals
            if outer_residual is not None:
                residual[q0:q1] = (residual[q0:q1].to(torch.float32)
                                   + outer_residual[q0:q1].to(torch.float32)).to(dt)
            else:
                residual[q0:q1] = 0
            continue
        has_init = True if has_initial_states is None else bool(has_initial_states[r])
        st = conv_state[sid, :, win - state_len :]  # [C, state_len]
        prev = st.to(torch.float32) if has_init else torch.zeros(c, state_len, dtype=torch.float32)
        x = inputs[q0:q1].to(torch.float32).t()  # [C, L]
        seq = torch.cat([prev, x], dim=1)  # [C, state_len + L]
        length = q1 - q0
        acc = torch.zeros(c, length, dtype=torch.float32)
        for k in range(k_size):
            acc += w[:, k : k + 1] * seq[:, k * dilation : k * dilation + length]
        conv = acc.to(dt).to(torch.float32)
        y = (conv * torch.sigmoid(conv)).to(dt).t()  # [L, C]
        if outer_residual is not None:
            out = (residual[q0:q1] + y).to(dt)
            residual[q0:q1] = (outer_residual[q0:q1].to(torch.float32)
                               + out.to(torch.float32)).to(dt)
        else:
            residual[q0:q1] = y
        st.copy_(seq[:, length : length + state_len].to(st.dtype))


__all__ = ["ple_conv", "ple_gate"]
