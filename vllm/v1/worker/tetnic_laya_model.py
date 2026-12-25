# SPDX-License-Identifier: Apache-2.0
"""Laya decision model, in-tree: local weights, torch + transformers only, no `laya` package.

Laya is Convai Innovations' decision model (huggingface.co/convaiinnovations/laya, Apache 2.0). Its weights repo
ships a small reference implementation (rl_common.py / rl_agent_api.py); this file is that model and its input
layout, reduced to what the tetnic IPC door uses (choice questions), with the safety rules of laya 0.4.29 kept:

* option texts capped at 48 tokens, the head budget shared evenly when options do not fit (as laya's build_head);
* the state cut to the room the question leaves, and the cut REPORTED (laya build_sequence truncation stats);
* options that collapse to the same token span after the cap are counted (laya #538), so the caller can refuse;
* a fitted temperature outside [0.5, 5] is clamped (laya clamp_temperature, issue #394), and the answer says
  which temperature it got: "fitted", "clamped" or "none";
* answer_confidence = max(p) (the gate); confidence = 1 - H(p)/log k (spread, not a gate).

Why in-tree: Daniel 2026-11-09 -- local weights only, no Python dependencies for Laya beyond the engine's own;
Java drives it through the IPC door. Parity with laya.load proven 2026-11-09 on amd5900 (identical probabilities,
offline, empty HF cache) and re-checked by tests_lab/test_laya_inline_parity.py.
"""
import contextlib
import json
import math
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

QTYPES = {"choice": 0, "score": 1, "noul": 2}
QTYPE_NAMES = {v: k for k, v in QTYPES.items()}
OPTION_TOKENS = 48
TEMP_MIN, TEMP_MAX = 0.5, 5.0


class DecisionModel(nn.Module):
    """Bidirectional encoder + decision head: one [MASK] marker per option, scored, softmax over the options.
    Layout and parameter names match the shipped model.safetensors (load is strict)."""

    def __init__(self, encoder: nn.Module, head_layers: int = 2, n_act: int = 2, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        d = encoder.config.hidden_size
        nhead = max(1, d // 64)
        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True, norm_first=True)
        self.head = nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False) if head_layers > 0 else None
        self.type_emb = nn.Embedding(3, d)
        self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.act_head = nn.Sequential(nn.Linear(d + 4, 256), nn.GELU(), nn.Linear(256, n_act))
        self.register_buffer("temperature", torch.ones(3))

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = h + self.type_emb(qtype)[:, None, :]
        if self.head is not None:
            pad = ~attention_mask.bool()
            for layer in self.head.layers:
                h = layer(h, src_key_padding_mask=pad)
        idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
        logits = self.scorer(torch.gather(h, 1, idx)).squeeze(-1).float()
        return logits.masked_fill(~marker_mask, -1e4)
    # the act head (act_probability, AUROC 0.30 upstream) is loaded for a strict state dict but never run


def serialize_state(state) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def render_choice_options(crit: Dict) -> List[str]:
    return [str(k) if v is None or v == "" else "%s: %s" % (k, v if isinstance(v, str) else
                                                           json.dumps(v, ensure_ascii=False, separators=(", ", ": ")))
            for k, v in crit.items()]


def to_internal(qdef: Dict) -> Dict:
    if qdef["type"] != "choice":
        raise ValueError("only choice questions are supported here, got %r" % qdef["type"])
    crit = qdef.get("criteria")
    if isinstance(crit, list):
        crit = {c: None for c in crit}
    ins = qdef["instructions"]
    return {"t": "choice", "ins": ins if isinstance(ins, str) else json.dumps(ins, ensure_ascii=False), "crit": crit}


def build_head(tok, q: Dict, head_max_len: int):
    """[CLS] <type> question: instructions [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] -> (ids, markers, distinct)."""
    mask = tok.mask_token
    head_ids = tok("%s question: %s" % (q["t"], str(q["ins"]).replace(mask, " ")), add_special_tokens=False)["input_ids"]
    opt_ids = [[tok.mask_token_id] + tok(" " + o.replace(mask, " "), add_special_tokens=False, truncation=True,
                                         max_length=OPTION_TOKENS)["input_ids"]
               for o in render_choice_options(q["crit"])]
    budget = head_max_len - sum(len(o) for o in opt_ids)
    if budget < 16:  # too many / too long options: every option text shrinks evenly
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
        opt_ids = [o[:per] for o in opt_ids]
        budget = head_max_len - sum(len(o) for o in opt_ids)
    ids = [tok.cls_token_id] + head_ids[:max(8, budget)] + [tok.sep_token_id]
    markers = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)
    return ids, markers, len({tuple(o) for o in opt_ids})


def state_room(tok, q: Dict, max_len: int, head_max_len: int) -> int:
    head, _, _ = build_head(tok, q, head_max_len)
    return max(0, max_len - len(head) - 1)  # -1 for the [SEP] closing the state


def build_sequence(tok, state, q: Dict, max_len: int, head_max_len: int):
    ids, markers, distinct = build_head(tok, q, head_max_len)
    room = max(0, max_len - len(ids) - 1)
    st = tok(serialize_state(state).replace(tok.mask_token, " "), add_special_tokens=False)["input_ids"]
    used = st[:room]
    ids = (ids + used + [tok.sep_token_id])[:max_len]
    return ids, [m for m in markers if m < max_len], {
        "state_tokens": len(st), "state_tokens_dropped": len(st) - len(used), "truncated": len(used) < len(st),
        "options_distinct": distinct}


def temp_bucket(qtype: int, k: int) -> str:
    return "%s:%s" % (QTYPE_NAMES[int(qtype)], "2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+")


def clamp_temperature(t) -> float:
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
        return 1.0
    return min(TEMP_MAX, max(TEMP_MIN, float(t)))


def confidence_from_probs(p: np.ndarray, k: int) -> float:
    if k < 2:
        return 1.0
    pk = p[:k]
    score = 1.0 - (-float((pk * np.log(np.clip(pk, 1e-12, 1.0))).sum())) / math.log(k)
    return min(1.0, max(0.0, score))


def _no_init():
    try:
        from transformers.initialization import no_init_weights  # transformers >= 5
    except ImportError:
        from transformers.modeling_utils import no_init_weights
    return no_init_weights()


class LayaModel:
    """One checkpoint directory: rl_agent_config.json, encoder/config.json, tokenizer/, model.safetensors.
    Nothing is fetched: the encoder is built from its local config and every weight comes from the checkpoint."""

    def __init__(self, ckpt_dir: str, device=None):
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        with open(os.path.join(ckpt_dir, "rl_agent_config.json")) as f:
            self.cfg = json.load(f)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(os.path.join(ckpt_dir, "tokenizer"), local_files_only=True)
        ecfg = AutoConfig.from_pretrained(os.path.join(ckpt_dir, "encoder"), local_files_only=True)
        # Every weight is overwritten by the strict load below, so random init is skipped (12 s -> ~0 for
        # ModernBERT-large on amd5900). Buffers computed in __init__ (rotary inv_freq) are still built; answers were
        # checked identical both ways. VLLM_TETNIC_LAYA_SKIP_INIT=0 restores the slow path.
        with _no_init() if os.environ.get("VLLM_TETNIC_LAYA_SKIP_INIT", "1") == "1" else contextlib.nullcontext():
            enc = AutoModel.from_config(ecfg, attn_implementation="sdpa")
            self.model = DecisionModel(enc, self.cfg["head_layers"], len(self.cfg["act_costs"]) + 1)
        self.model.load_state_dict(load_file(os.path.join(ckpt_dir, "model.safetensors")), strict=True)
        self.model.to(self.device).eval()
        self.model.encoder.config.reference_compile = False
        self.temperature_raw = list(self.cfg.get("temperature", [1.0, 1.0, 1.0]))
        self.temperature_by_options_raw = dict(self.cfg.get("temperature_by_options", {}))
        self.amp = None
        if self.device.type == "cuda":  # CPU stays fp32 (bf16 on CPU is opt-in upstream too)
            self.amp = torch.bfloat16 if self.cfg.get("amp_dtype") == "bf16" else torch.float16
            if torch.cuda.get_device_capability(self.device)[0] < 8:
                self.amp = torch.float16

    def temperature(self, qtype: int, k: int):
        """(value applied, source): a fitted per-option-count value, clamped if out of range, or none fitted."""
        raw = self.temperature_by_options_raw.get(temp_bucket(qtype, k))
        if raw is None:
            t = self.temperature_raw[qtype] if qtype < len(self.temperature_raw) else 1.0
            fitted = isinstance(t, (int, float)) and not isinstance(t, bool) and abs(float(t) - 1.0) > 1e-6
            return clamp_temperature(t), ("fitted" if fitted else "none")
        t = clamp_temperature(raw)
        return t, ("fitted" if isinstance(raw, (int, float)) and t == float(raw) else "clamped")

    @torch.no_grad()
    def decide(self, state, qdef: Dict, max_len: int, head_max_len: int) -> Dict:
        q = to_internal(qdef)
        ids, markers, stats = build_sequence(self.tok, state, q, max_len, head_max_len)
        keys = list(q["crit"].keys())
        if len(markers) != len(keys):
            raise ValueError("options do not fit in head_max_len=%d tokens" % head_max_len)
        dev = self.device
        t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
        att = torch.ones_like(t_ids)
        mpos = torch.tensor([markers], dtype=torch.long, device=dev)
        mmask = torch.ones_like(mpos, dtype=torch.bool)
        qt = torch.tensor([QTYPES["choice"]], device=dev)
        with torch.autocast(device_type=dev.type, dtype=self.amp or torch.float32, enabled=self.amp is not None):
            logits = self.model(t_ids, att, mpos, mmask, qt)
        k = len(keys)
        temp, source = self.temperature(QTYPES["choice"], k)
        z = logits[0, :k].float().cpu().numpy() / temp
        p = np.exp(z - z.max())
        p = p / p.sum()
        return {"choice": keys[int(p.argmax())],
                "probabilities": {kk: round(float(v), 4) for kk, v in zip(keys, p)},
                "answer_confidence": round(min(1.0, max(0.0, float(p.max()))), 4),
                "confidence": round(confidence_from_probs(p, k), 4),
                "temperature": source, "temperature_value": round(temp, 4),
                "options_distinct": stats["options_distinct"],
                "truncated": stats["truncated"], "state_tokens_dropped": stats["state_tokens_dropped"],
                "input_tokens": len(ids)}
