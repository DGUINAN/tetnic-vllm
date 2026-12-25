#!/usr/bin/env python3
"""Convert the ISTA-DASLab Qwen3.6-35B-A3B 2-bit GSQ checkpoint (compressed-tensors `pack-quantized`) to GGUF, losslessly.

* routed experts (2-bit, group 128)  -> GGML Q2_0 (block 64, fp16 d, 2-bit LSB-first; value = (q-1)*d).
  GSQ value = (u-2)*s  ==  (q-1)*d with q = 3-u (= u ^ 3) and d = -s; one GSQ scale feeds two Q2_0 blocks.
* INT8 parts (attention, linear_attn, shared experts, lm_head) -> GGML Q8_0 (s8 = u ^ 0x80; GSQ group 128 = 4 blocks of 32).
* embed -> F16, norms / router / SSM small tensors -> F32 (llama.cpp conventions: +1 on RMS norms except linear_attn.norm; ssm_a = -exp(A_log)).
* linear_attn V heads are reordered grouped -> tiled exactly as llama.cpp's converter does (verified against the unsloth GGUF, see
  progress-reports/AMD5900-SMALLQUANT-TEST.md).
Skeleton: an existing Qwen3.6-35B-A3B GGUF supplies metadata (tokenizer, arch keys) and the tensor list/order/shapes; all tensor DATA comes from GSQ.
Needs a gguf-py with GGMLQuantizationType.Q2_0 (llama.cpp master gguf-py).  MTP and vision tensors are not converted.

usage: gsq_to_gguf.py --gsq DIR --skeleton FILE.gguf --out OUT.gguf [--gguf-py PATH]
"""
import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsq", required=True)
    ap.add_argument("--skeleton", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gguf-py", default=None, help="path to llama.cpp/gguf-py (must know Q2_0)")
    a = ap.parse_args()
    if a.gguf_py:
        sys.path.insert(0, a.gguf_py)
    import gguf
    from gguf import GGMLQuantizationType as QT
    from safetensors import safe_open

    assert hasattr(QT, "Q2_0"), "gguf-py too old: no Q2_0"
    idx = json.load(open(os.path.join(a.gsq, "model.safetensors.index.json")))["weight_map"]
    handles = {}

    def get(name):
        shard = idx[name]
        if shard not in handles:
            handles[shard] = safe_open(os.path.join(a.gsq, shard), "pt")
        return handles[shard].get_tensor(name)

    P = "model.language_model."
    H, HD = 32, 128
    PERM = np.array([i // 2 if i % 2 == 0 else 16 + i // 2 for i in range(H)])  # HF V head i -> GGUF head PERM[i]

    def f32(name):
        return get(name).float().numpy()

    def scatter_rows(x, group, perm=PERM):  # x [n*group, ...]: block i goes to block perm[i]
        n = x.shape[0] // group
        y = np.empty_like(x)
        y.reshape(n, group, *x.shape[1:])[perm] = x.reshape(n, group, *x.shape[1:])
        return y

    def i8_unpack(prefix):
        """-> packed uint8 codes [N, K], scales float32 [N, K/128 or 1]"""
        p = get(prefix + ".weight_packed").numpy()
        s = get(prefix + ".weight_scale").float().numpy()
        return p, s

    def q8_0_from(p, s, row_perm=None, col_perm=None):
        # p int32 [N, K/4] (4 int8 codes per word, LSB-first), s [N, K/128] (or [N,1] per-channel)
        if row_perm is not None:
            p, s = scatter_rows(p, HD, row_perm), scatter_rows(s, HD, row_perm)
        if col_perm is not None:  # columns permuted in groups of 128 (= 32 int32 words, 1 scale)
            n = p.shape[1] // 32
            p2 = np.empty_like(p); p2.reshape(p.shape[0], n, 32)[:, col_perm] = p.reshape(p.shape[0], n, 32)
            s2 = np.empty_like(s); s2[:, col_perm] = s
            p, s = p2, s2
        N = p.shape[0]
        codes = p.astype("<i4").view(np.uint8).reshape(N, -1) ^ 0x80           # [N, K] int8 bytes
        K = codes.shape[1]
        d = np.repeat(s, 4, axis=1) if s.shape[1] > 1 else np.repeat(s, K // 32, axis=1)
        d16 = d.astype(np.float16).view(np.uint8).reshape(N, K // 32, 2)
        blk = np.concatenate([d16, codes.reshape(N, K // 32, 32)], axis=2)   # [N, K/32, 34]
        return blk.reshape(N, -1)

    def q2_0_from(p, s):
        # p int32 [N, K/16] (16 codes per word), s [N, K/128]
        N = p.shape[0]
        qs = (p.astype("<i4").view(np.uint8).reshape(N, -1) ^ 0xFF)            # [N, K/4]: q = 3-u
        K = qs.shape[1] * 4
        d16 = np.repeat(-s, 2, axis=1).astype(np.float16).view(np.uint8).reshape(N, K // 64, 2)
        blk = np.concatenate([d16, qs.reshape(N, K // 64, 16)], axis=2)       # [N, K/64, 18]
        return blk.reshape(N, -1)

    def experts(L, proj):
        rows = []
        for e in range(256):
            rows.append(q2_0_from(*i8_unpack(f"{P}layers.{L}.mlp.experts.{e}.{proj}")))
        return np.stack(rows)

    # ---------------- producers: skeleton tensor name -> (qtype or None for float, fn -> ndarray) ----------------
    def producer(name, shape_np):
        if name == "token_embd.weight":
            return None, lambda: get(P + "embed_tokens.weight").float().numpy().astype(np.float16)
        if name == "output_norm.weight":
            return None, lambda: f32(P + "norm.weight") + 1
        if name == "output.weight":
            return QT.Q8_0, lambda: q8_0_from(*i8_unpack("lm_head"))
        L = int(name.split(".")[1]); n = name.split(".", 2)[2]; lp = f"{P}layers.{L}."
        m = {
            "attn_norm.weight": (None, lambda: f32(lp + "input_layernorm.weight") + 1),
            "post_attention_norm.weight": (None, lambda: f32(lp + "post_attention_layernorm.weight") + 1),
            "ffn_gate_inp.weight": (None, lambda: f32(lp + "mlp.gate.weight")),
            "ffn_gate_inp_shexp.weight": (None, lambda: f32(lp + "mlp.shared_expert_gate.weight").reshape(shape_np)),
            "ffn_gate_shexp.weight": (QT.Q8_0, lambda: q8_0_from(*i8_unpack(lp + "mlp.shared_expert.gate_proj"))),
            "ffn_up_shexp.weight": (QT.Q8_0, lambda: q8_0_from(*i8_unpack(lp + "mlp.shared_expert.up_proj"))),
            "ffn_down_shexp.weight": (QT.Q8_0, lambda: q8_0_from(*i8_unpack(lp + "mlp.shared_expert.down_proj"))),
            "ffn_gate_exps.weight": (QT.Q2_0, lambda: experts(L, "gate_proj")),
            "ffn_up_exps.weight": (QT.Q2_0, lambda: experts(L, "up_proj")),
            "ffn_down_exps.weight": (QT.Q2_0, lambda: experts(L, "down_proj")),
            # full attention layers
            "attn_q.weight": (QT.Q8_0, lambda: q8_0_from(*i8_unpack(lp + "self_attn.q_proj"))),
            "attn_k.weight": (QT.Q8_0, lambda: q8_0_from(*i8_unpack(lp + "self_attn.k_proj"))),
            "attn_v.weight": (QT.Q8_0, lambda: q8_0_from(*i8_unpack(lp + "self_attn.v_proj"))),
            "attn_output.weight": (QT.Q8_0, lambda: q8_0_from(*i8_unpack(lp + "self_attn.o_proj"))),
            "attn_q_norm.weight": (None, lambda: f32(lp + "self_attn.q_norm.weight") + 1),
            "attn_k_norm.weight": (None, lambda: f32(lp + "self_attn.k_norm.weight") + 1),
            # linear-attention (GDN) layers
            "attn_gate.weight": (QT.Q8_0, lambda: q8_0_from(*i8_unpack(lp + "linear_attn.in_proj_z"), row_perm=PERM)),
            "ssm_out.weight": (QT.Q8_0, lambda: q8_0_from(*i8_unpack(lp + "linear_attn.out_proj"), col_perm=PERM)),
            "ssm_alpha.weight": (None, lambda: scatter_rows(f32(lp + "linear_attn.in_proj_a.weight"), 1)),
            "ssm_beta.weight": (None, lambda: scatter_rows(f32(lp + "linear_attn.in_proj_b.weight"), 1)),
            "ssm_a": (None, lambda: scatter_rows(-np.exp(f32(lp + "linear_attn.A_log")), 1)),
            "ssm_dt.bias": (None, lambda: scatter_rows(f32(lp + "linear_attn.dt_bias"), 1)),
            "ssm_norm.weight": (None, lambda: f32(lp + "linear_attn.norm.weight")),
        }
        if n == "attn_qkv.weight":
            def qkv():
                p, s = i8_unpack(lp + "linear_attn.in_proj_qkv")
                pv, sv = scatter_rows(p[4096:], HD), scatter_rows(s[4096:], HD)
                return q8_0_from(np.concatenate([p[:4096], pv]), np.concatenate([s[:4096], sv]))
            return QT.Q8_0, qkv
        if n == "ssm_conv1d.weight":
            def conv():
                c = f32(lp + "linear_attn.conv1d.weight").reshape(8192, 4)
                return np.concatenate([c[:4096], scatter_rows(c[4096:], HD)])
            return None, conv
        return m[n]

    reader = gguf.GGUFReader(a.skeleton)
    arch = reader.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(a.out, arch)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]
        sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if field.name == "general.file_type":
            val = int(gguf.LlamaFileType.MOSTLY_Q2_0)
        w.add_key_value(field.name, val, vt, sub_type=sub)
    w.add_string("general.source.url", "https://huggingface.co/ISTA-DASLab/Qwen3.6-35B-A3B-2Bit-GSQ")

    plan = []
    for t in reader.tensors:
        shape_np = tuple(int(x) for x in t.shape[::-1])
        qt, fn = producer(t.name, shape_np)
        plan.append((t.name, shape_np, qt, fn))
        if qt is None:
            dt = np.float16 if t.name == "token_embd.weight" else np.float32
            w.add_tensor_info(t.name, shape_np, np.dtype(dt), int(np.prod(shape_np)) * np.dtype(dt).itemsize)
        else:
            bs, ts = gguf.constants.GGML_QUANT_SIZES[qt]
            rb = shape_np[-1] // bs * ts
            bshape = shape_np[:-1] + (rb,)
            w.add_tensor_info(t.name, bshape, np.dtype(np.uint8), int(np.prod(bshape)), raw_dtype=qt)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for i, (name, shape_np, qt, fn) in enumerate(plan):
        arr = fn()
        if qt is None:
            arr = arr.astype(np.float16 if name == "token_embd.weight" else np.float32).reshape(shape_np)
        else:
            bs, ts = gguf.constants.GGML_QUANT_SIZES[qt]
            assert arr.dtype == np.uint8 and arr.reshape(-1).size == int(np.prod(shape_np)) // bs * ts, (name, arr.shape, shape_np)
        w.write_tensor_data(np.ascontiguousarray(arr))
        if i % 40 == 0:
            print(f"[{i}/{len(plan)}] {name} {shape_np} {qt.name if qt else 'float'}", flush=True)
    w.close()
    print("done", a.out)


if __name__ == "__main__":
    main()
