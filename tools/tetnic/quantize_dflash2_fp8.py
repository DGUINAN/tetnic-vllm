#!/usr/bin/env python3
"""Block-FP8 copy of the DFlash2 draft checkpoint (tetnic D1, 2026-09-27).

Decode on 2x V100 is memory-bandwidth bound and the draft (5 full-width
layers + fc, 1.93 B params in BF16) is read every step: ~1.9 GB per GPU.
This writes the draft's linear weights in the target model's format (FP8
e4m3, one scale per 128x128 block as ``weight_scale_inv``, BF16), so the
draft loads through the same Fp8LinearMethod / SM70 TurboMind W8A16 path as
the target and reads half the bytes.

Quantized: layers.*.self_attn.o_proj, layers.*.mlp.{gate,up,down}_proj, fc,
and with CONV_FP8=1 the attention/mlp conv kernel projections.
Kept BF16 and listed in modules_to_not_convert (draft module names,
model.layers.{START + i}.*, START = the target's layer count): the attention
q/k/v projections (DFlash precomputes one fused K/V weight from them for
context KV and runs it with F.linear, so they must stay plain) and, by
default, the conv kernel projections (upstream #57934 builds them with the
draft quant config, so unlisted BF16 ones would load as FP8 without scales).
Kept BF16, not linear layers: norms, conv base kernels, the candidate selector
(projection and codebooks), everything else.

usage: [CONV_FP8=1] quantize_dflash2_fp8.py SRC_DIR DST_DIR [TARGET_NUM_LAYERS=64]
"""

import json
import os
import re
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448
BLOCK = 128
QUANTIZE = re.compile(
    r"^(layers\.\d+\.self_attn\.o_proj|layers\.\d+\.mlp\.(gate|up|down)_proj|fc)"
    r"\.weight$"
)
# CONV_FP8=1 also quantizes the conv kernel projections (upstream #57934 builds
# them with the draft quant config); default keeps them BF16 and lists them in
# modules_to_not_convert.
CONV_FP8 = os.environ.get("CONV_FP8", "0") == "1"
CONV = re.compile(r"^layers\.\d+\.(attention|mlp)_conv\.kernel_projection\.weight$")


def quantize_block(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w [out, in] -> (fp8 [out, in], scale_inv [out/128, in/128] bf16), with
    w ~= fp8 * scale_inv per block."""
    out_f, in_f = w.shape
    assert out_f % BLOCK == 0 and in_f % BLOCK == 0, w.shape
    wf = w.float().reshape(out_f // BLOCK, BLOCK, in_f // BLOCK, BLOCK)
    amax = wf.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    # Round the scale to its stored dtype first, so dequant uses exactly it.
    scale = (amax / FP8_MAX).to(torch.bfloat16)
    q = (wf / scale.float()[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX)
    return q.reshape(out_f, in_f).to(torch.float8_e4m3fn), scale


def main(src: str, dst: str, start_layer: int = 64) -> None:
    os.makedirs(dst, exist_ok=True)
    tensors = load_file(os.path.join(src, "model.safetensors"))
    out = {}
    n_q = n_keep = 0
    err_max = 0.0
    for name, t in tensors.items():
        if QUANTIZE.match(name) or (CONV_FP8 and CONV.match(name)):
            q, s = quantize_block(t)
            deq = q.float().reshape(t.shape[0] // BLOCK, BLOCK, t.shape[1] // BLOCK, BLOCK)
            deq = (deq * s.float()[:, None, :, None]).reshape(t.shape)
            rel = ((deq - t.float()).norm() / t.float().norm()).item()
            err_max = max(err_max, rel)
            out[name] = q
            out[name.replace(".weight", ".weight_scale_inv")] = s
            n_q += t.numel()
        else:
            out[name] = t
            n_keep += t.numel()
    save_file(out, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(src, "config.json")) as f:
        cfg = json.load(f)
    keep = []
    for i in range(cfg["num_hidden_layers"]):
        base = f"model.layers.{start_layer + i}.self_attn"
        keep += [f"{base}.qkv_proj", f"{base}.q_proj", f"{base}.k_proj", f"{base}.v_proj"]
        if not CONV_FP8:
            keep += [
                f"model.layers.{start_layer + i}.{conv}.kernel_projection"
                for conv in ("attention_conv", "mlp_conv")
            ]
    cfg["quantization_config"] = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [BLOCK, BLOCK],
        "modules_to_not_convert": keep,
    }
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    for extra in os.listdir(src):
        p = os.path.join(src, extra)
        if extra not in ("model.safetensors", "config.json", ".cache") and os.path.isfile(p):
            shutil.copy2(p, os.path.join(dst, extra))
    print(f"quantized {n_q / 1e9:.3f} B params, kept {n_keep / 1e9:.3f} B in BF16; "
          f"max relative weight error {err_max:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 64)
