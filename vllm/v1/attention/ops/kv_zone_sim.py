"""KV precision zones: fidelity SIMULATION (lab only; KVZ=1, eager only).

Question (KV-PRECISION-SWITCHING.md, 2026-10-27; Daniel 11-01: "make space and time"):
how much of INT4's capacity can we take at close to INT8's fidelity if only the OLD MIDDLE of a
context is INT4?

    [ sink: KVZ_SINK tokens, INT8 ][ old middle: INT4 ][ recent: KVZ_RECENT tokens, INT8 ]

The cache stays FP16; values are fake-quantized with the SAME math as the real writers:
  INT8  = triton_reshape_and_cache_flash per-token-head: scale = max(absmax / 127, 1e-6),
          round half away from zero, clamp [-128, 127].
  INT4  = int4_per_token_head: randomized Hadamard rotation (single_rht), asymmetric 15 levels
          with a zero point, scale stored with its low 4 bits replaced by the zero point;
          dequantized and rotated back (inverse / block norm).
Zones are by AGE, as a real system would do it: every write is quantized to the base precision
(KVZ_BASE: 8 or 16); before a layer's attention, every WHOLE page that lies in
[KVZ_SINK, seq_len - KVZ_RECENT) and is not yet demoted is re-quantized to KVZ_MID bits (double
rounding INT8 -> INT4 included, like a real demotion). Pages that get rewritten lose the mark.

Sanity arms: KVZ_BASE=8 KVZ_SINK=0 KVZ_RECENT=huge -> must match the real I8 arm;
KVZ_BASE=16 KVZ_SINK=0 KVZ_RECENT=0 -> must approximate the real I4 arm (I4 writes FP16->INT4
directly; demotion after write is the same values).
"""
from __future__ import annotations

import os

import torch

ON = os.environ.get("KVZ", "0") == "1"
SINK = int(os.environ.get("KVZ_SINK", "64"))
RECENT = int(os.environ.get("KVZ_RECENT", "4096"))
BASE = int(os.environ.get("KVZ_BASE", "8"))     # 8: INT8 everywhere first; 16: leave FP16
MID = int(os.environ.get("KVZ_MID", "4"))       # 4: INT4 old middle; 8: INT8 (control)
_masks: dict[int, torch.Tensor] = {}
_stats = {"demoted_pages": 0, "steps": 0}


def q8(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    s = torch.clamp(xf.abs().amax(-1, keepdim=True) / 127.0, min=1e-6)
    q = xf / s
    q = torch.where(q >= 0, q + 0.5, q - 0.5).trunc().clamp(-128, 127)
    return (q * s).to(x.dtype)


def q4(x: torch.Tensor) -> torch.Tensor:
    from vllm.v1.attention.ops.int4_per_token_head import largest_power_of_2_divisor, single_rht
    xf = single_rht(x.float())
    mn, mx = xf.amin(-1, keepdim=True), xf.amax(-1, keepdim=True)
    s0 = torch.clamp((mx - mn) / 15.0, min=1e-6)
    zp = -mn / s0
    zp = torch.where(zp >= 0, zp + 0.5, zp - 0.5).trunc().clamp(0, 15)
    y = xf / s0 + zp
    q = torch.where(y >= 0, y + 0.5, y - 0.5).trunc().clamp(0, 15)
    s = (s0.contiguous().view(torch.int32) & -16).view(torch.float32)   # what the cache stores
    d = (q - zp) * s
    return (single_rht(d, inverse=True) / largest_power_of_2_divisor(x.shape[-1])).to(x.dtype)


def _quant(x: torch.Tensor, bits: int) -> torch.Tensor:
    return x if bits >= 16 else q8(x) if bits == 8 else q4(x)


def on_write(key: torch.Tensor, value: torch.Tensor):
    """Base precision for every newly written cell ([tokens, heads, D])."""
    return _quant(key, BASE), _quant(value, BASE)


@torch.inference_mode()
def demote(layer, key_cache: torch.Tensor, value_cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
    """key_cache/value_cache: [num_blocks, block_size, heads, D] (NHD views). Eager only (syncs)."""
    from vllm.forward_context import get_forward_context
    md = get_forward_context().attn_metadata
    if isinstance(md, dict):
        md = md.get(getattr(layer, "layer_name", None))
    if md is None or not hasattr(md, "seq_lens") or not hasattr(md, "block_table"):
        return
    nb, bs = key_cache.shape[0], key_cache.shape[1]
    mask = _masks.get(key_cache.data_ptr())
    if mask is None:
        mask = _masks[key_cache.data_ptr()] = torch.zeros(nb, dtype=torch.bool, device=key_cache.device)
    sm = slot_mapping[slot_mapping >= 0]
    if sm.numel():
        mask[torch.unique(sm // bs)] = False
    L = md.seq_lens[: md.block_table.shape[0]].long()
    b0 = -(-SINK // bs)
    b1 = torch.div(L - RECENT, bs, rounding_mode="floor")
    ar = torch.arange(md.block_table.shape[1], device=L.device)
    sel = (ar[None, :] >= b0) & (ar[None, :] < b1[:, None])
    blocks = torch.unique(md.block_table[sel].long())
    blocks = blocks[(blocks >= 0) & (blocks < nb)]
    blocks = blocks[~mask[blocks]]
    if blocks.numel():
        key_cache[blocks] = _quant(key_cache[blocks], MID)
        value_cache[blocks] = _quant(value_cache[blocks], MID)
        mask[blocks] = True
        _stats["demoted_pages"] += int(blocks.numel())
    _stats["steps"] += 1
    if _stats["steps"] % 20000 == 1:
        print(f"[kvz] sink {SINK} recent {RECENT} base {BASE} mid {MID} page {bs}: "
              f"{_stats['demoted_pages']} pages demoted over {_stats['steps']} layer-steps", flush=True)


def selftest() -> None:
    torch.manual_seed(0)
    x = torch.randn(64, 8, 256, device="cuda", dtype=torch.float16)
    e8 = (q8(x).float() - x.float()).abs().mean().item()
    e4 = (q4(x).float() - x.float()).abs().mean().item()
    from vllm.v1.attention.ops.int4_per_token_head import largest_power_of_2_divisor, single_rht
    rt = (single_rht(single_rht(x.float()), inverse=True) / largest_power_of_2_divisor(256) - x.float()).abs().max().item()
    idem = (q4(q4(x)).float() - q4(x).float()).abs().max().item()
    print(f"kvz selftest: rht round-trip max err {rt:.2e}; mean |err| int8 {e8:.4f} int4 {e4:.4f}; "
          f"int4 re-quant drift {idem:.4f}")
    assert rt < 1e-3 and e8 < e4 < 0.2, (rt, e8, e4)


if __name__ == "__main__":
    selftest()
