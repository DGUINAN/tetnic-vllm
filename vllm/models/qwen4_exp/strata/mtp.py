# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's MTP draft layer on the vendored Strata kernels (STRATA-DESIGN step 5b), after Strata's
src/core/mtp.cpp (record_front / record_rest) with --kv int8 and the draft-vocabulary head.

The layer's files are Strata's runtime form (<mtp>/rt): dense.txt (name type out in offset bytes) over dense.bin
(Q8_0 projections, BF16 hyper-connection / router / gate weights, F32 norms), experts.bin (all 512 routed experts in
the S2 blob format, resident in VRAM) and draft_vocab.bin (int32 token ids: the head is those rows of the main
model's output.weight).

Cell p of the layer's own K/V cache holds the layer's input at main position p: the main model's final residual
there (all hc streams) and the token at p + 1; the full layer at cell p predicts the token at p + 2. A draft chain
then feeds the layer its own output residual and its last draft at cells p + 1, p + 2, ...
"""

from __future__ import annotations

import collections
import os
from pathlib import Path

import numpy as np
import torch

EPS = 1e-6
# tetnic: the drafter's device work (front's per row count, rest's per row) replayed as CUDA graphs, captured on a
# key's second use; 0 = eager.
MTP_GRAPHS = os.environ.get("VLLM_STRATA_MTP_GRAPHS", "1") == "1"
# The GGUF-form drafter's head over a vocabulary subset (int32 token ids, as the rt form's draft_vocab.bin) instead
# of every row of the main head: the drafter proposes only those tokens, the verify still reads the full head.
MTP_DRAFT_VOCAB = os.environ.get("VLLM_STRATA_MTP_DRAFT_VOCAB", "")
Q8_0 = 8
GGML_TYPES = {"q8_0": Q8_0}


def _nextn_layer(r) -> int | None:
    """The block index of the GGUF's MTP (nextn) layer among the runner's tensors, or None."""
    for name in r.w:
        if name.endswith(".nextn.eh_proj.weight"):
            return int(name.split(".")[1])
    return None


class MtpShapeMismatch(ValueError):
    """The MTP artifact was built for a model of another shape."""


class MtpDrafter:
    def __init__(self, runner, rt_dir: str, max_cells: int | None = None, seats: int = 1):
        self.r = r = runner
        self.ops = ops = runner.ops
        c = r.c
        self.c, self.dev, self.MT = c, r.dev, r.MT
        rt = Path(rt_dir)
        d = self.dev
        # the weights: Strata's runtime form (rt_dir) when it is built for this model; else the GGUF's own MTP block
        # (blk.<L>.nextn, llama.cpp's layout: Qwen4-35B-A3B and other qwen4exp GGUFs that carry one)
        self.native_ty = self.native_d_ty = None
        self.per_stream_hnorm = False
        if rt_dir != "gguf" and (rt / "dense.txt").exists() and self._rt_fits(rt):
            self._load_rt(rt)
        elif _nextn_layer(r) is not None:
            self._load_gguf(_nextn_layer(r))
        else:
            raise MtpShapeMismatch(f"mtp: {rt} is for another model and the GGUF has no nextn (MTP) block")
        # ---- the layer's own K/V (INT8, as the main model's) and dense attention over every cell
        self.max_cells = max_cells or r.max_cells
        n_pages = self.max_cells // 4
        # tetnic 2026-12-09, more than one seat: one page region per seat in one pool (codes and scales are page-major,
        # so a seat's region is one slice of each). The graphs capture the page TABLE's address, so binding a seat =
        # copying its page ids into that table; nothing is re-captured.
        self.seats, self.n_pages = max(1, int(seats)), n_pages
        kq = torch.zeros(self.seats * n_pages * c.n_head_kv * 4 * c.head_dim, dtype=torch.int8, device=d)
        self.kv = {"k_q": kq, "v_q": torch.zeros_like(kq),
                   "k_s": torch.zeros(kq.numel() // 64, dtype=torch.float16, device=d),
                   "v_s": torch.zeros(kq.numel() // 64, dtype=torch.float16, device=d),
                   "table": torch.arange(n_pages, dtype=torch.int32, device=d)}
        self._seat_tables = [torch.arange(i * n_pages, (i + 1) * n_pages, dtype=torch.int32, device=d)
                             for i in range(self.seats)]
        self._seat_of: collections.OrderedDict = collections.OrderedDict()  # request key -> seat, least recent first
        self._bound = 0
        self.cap = (self.max_cells + 63) // 64 * 64
        self.ident = torch.arange(self.cap, dtype=torch.int32, device=d)
        self.attn_scratch = torch.zeros(ops.qsa_decode_attn_scratch_floats(self.cap, r.qs), device=d)
        # ---- buffers (MT rows for the front; the rest runs one row)
        f = lambda *s: torch.zeros(*s, device=d)  # noqa: E731
        N, HC, MT, K = c.n_embd, c.hc, self.MT, c.n_expert_used
        self.R = f(MT, HC * N)
        self.R_in = f(MT, HC * N)  # front()'s input rows, at a fixed address for its graphs
        self._graphs: dict = {}
        self._seen: set = set()
        self.inj, self.inj2 = f(MT, HC), f(MT, HC)
        self.lo, self.rs = f(MT, c.hc_lr), f(MT, HC)
        self.mixed = f(MT, N)
        self.xn = f(MT, HC * N)
        self.q8 = torch.empty(ops.q8_1_bytes(max(HC * N, c.n_head * c.head_dim, 12288), 8) * ((MT * HC + 7) // 8),
                              dtype=torch.uint8, device=d)  # the widest read: fc_hidden over MT x hc rows, 8 at a time
        self.gr_ws = torch.empty(ops.gr_workspace_bytes(N, HC, c.hc_lr), dtype=torch.uint8, device=d)
        self.grp_ptr = torch.zeros(K, dtype=torch.int64, device=d)
        self.grp_start = torch.zeros(K + 1, dtype=torch.int32, device=d)
        self.counts = torch.zeros(2, dtype=torch.int32, device=d)
        self.ent_dst = torch.zeros(K, dtype=torch.int32, device=d)
        self.ent_tok = torch.zeros(K, dtype=torch.int32, device=d)
        self.xq0 = torch.empty(N // 32 * 34, dtype=torch.uint8, device=d)
        self.xs = f(N // 32)
        self.s2_scratch = torch.empty(ops.moe_hit_grouped_scratch_bytes(K, N, c.n_ff), dtype=torch.uint8, device=d)
        if self.native_ty is not None:
            self.xq1 = torch.empty(ops.q8_1_bytes(N, 1), dtype=torch.uint8, device=d)
            self.nat_scratch = torch.empty(ops.native_expert_scratch_bytes(K, c.n_ff), dtype=torch.uint8, device=d)
        self.ids = torch.zeros(K, dtype=torch.int32, device=d)
        self.wts = f(K)
        # per-call inputs: tokens [MT], steps [MT, 4], positions [MT * n_head] (one pinned mirror, one copy)
        self.in_len = MT * (5 + c.n_head)
        self.in_dev = torch.zeros(self.in_len, dtype=torch.int32, device=d)
        self.in_host = torch.zeros(self.in_len, dtype=torch.int32, pin_memory=True, device="cpu")

    def _rt_fits(self, rt: Path) -> bool:
        """The rt artifact is built for ONE model: its router must be n_expert x n_embd of the model being served."""
        c = self.c
        gate = [l.split() for l in (rt / "dense.txt").read_text().splitlines() if l.split()[:1] == ["mlp.gate.weight"]]
        if not gate or (int(gate[0][2]), int(gate[0][3])) != (c.n_expert, c.n_embd):
            got = f"{gate[0][2]} x {gate[0][3]}" if gate else "no mlp.gate.weight"
            print(f"[strata mtp] {rt} is for another model (router {got}, this model {c.n_expert} x {c.n_embd})",
                  flush=True)
            return False
        return True

    def _load_rt(self, rt: Path):
        r, ops, c, d = self.r, self.ops, self.c, self.dev
        # ---- dense weights: one device buffer, views by offset
        blob = torch.from_numpy(np.fromfile(rt / "dense.bin", dtype=np.uint8)).to(d)
        self.w = {}
        for line in (rt / "dense.txt").read_text().splitlines():
            name, ty, n_out, n_in, off, nbytes = line.split()
            n_out, n_in, off, nbytes = int(n_out), int(n_in), int(off), int(nbytes)
            raw = blob[off:off + nbytes]
            if ty == "f32":
                self.w[name] = raw.view(torch.float32)
            elif ty == "bf16":
                self.w[name] = raw.view(torch.bfloat16)
            elif ty in GGML_TYPES:
                self.w[name] = (GGML_TYPES[ty], raw, n_in, n_out)
            else:
                raise ValueError(f"mtp: {name} has type {ty}")
        # ---- the routed experts, resident (S2 blobs)
        ex = np.fromfile(rt / "experts.bin", dtype=np.uint8)
        self.blob = ex.size // c.n_expert
        if self.blob * c.n_expert != ex.size:
            raise ValueError("mtp: experts.bin is not n_expert equal blobs")
        self.experts = torch.from_numpy(ex).to(d)
        del ex
        # tetnic: experts.txt ("native <name> <ggml type> <blob>", from mtp_rt.py) = experts in a type the native
        # expert kernels read (Q4_0 / Q5_0 / Q8_0); absent = Strata's Q2_0 S2 blobs
        meta = rt / "experts.txt"
        if meta.exists():
            kind, _, ty, nb = meta.read_text().split()
            if kind != "native" or int(nb) != self.blob:
                raise ValueError(f"mtp: experts.txt {meta.read_text()!r} does not match experts.bin")
            self.native_ty = self.native_d_ty = int(ty)
            if not ops.native_expert_supported(self.native_ty, self.native_ty, c.n_embd, c.n_ff):
                raise ValueError(f"mtp: no native expert kernels for type {self.native_ty}")
            want = ops.native_expert_layout(self.native_ty, self.native_ty, c.n_embd, c.n_ff)[4]
            if want != self.blob:
                raise ValueError(f"mtp: native blob {self.blob} B, the kernels' layout wants {want} B")
        self._draft_head(rt / "draft_vocab.bin")

    def _draft_head(self, vocab_file):
        """The draft head: the rows of the main head for the token ids in vocab_file, or every row when it is None."""
        c, d = self.c, self.dev
        self.head_type, head = self.r.w["output.weight"]
        if vocab_file is None:
            self.dhead, self.dvocab = head, torch.arange(c.vocab, dtype=torch.int32, device=d)
        else:
            self.dvocab = torch.from_numpy(np.fromfile(vocab_file, dtype=np.int32)).to(d)
            if self.dvocab.numel() == 0 or int(self.dvocab.min()) < 0 or int(self.dvocab.max()) >= c.vocab:
                raise ValueError(f"mtp: {vocab_file} holds token ids outside the vocabulary of {c.vocab}")
            self.dhead = head.view(c.vocab, head.numel() // c.vocab)[self.dvocab.long()].contiguous()
        self.n_dvocab = self.dvocab.numel()

    def _load_gguf(self, L: int):
        """tetnic 2026-12-09: the MTP layer from the served GGUF's blk.<L> (llama.cpp qwen4exp names), on the runner's
        own loaded tensors: the same kernels as the rt form, mapped name for name. Differences from the rt form
        (llama.cpp src/models/qwen4exp.cpp, the MTP graph): nextn.eh_proj is ONE [2 n_embd -> n_embd] projection of
        [enorm(e) ; hnorm(h_s)] per hc stream, split here at its input midpoint into fc_embedding / fc_hidden (whole
        quant blocks); hnorm normalizes each stream over n_embd with that stream's weight slice (the rt form: one RMS
        over all hc x n_embd); the routed experts stay in the GGUF's type (native expert kernels); the head is the
        full vocabulary (no draft subset). The attention is dense over the layer's own cells, as in the rt form
        (llama.cpp runs the layer's indexer)."""
        from .runner import _q5_k_rows_to_bf16, _q8_0_to_bf16  # noqa: PLC0415

        r, ops, c, d = self.r, self.ops, self.c, self.dev
        N, HD, NH, NKV, FS = c.n_embd, c.head_dim, c.n_head, c.n_head_kv, c.n_ff_shared
        p = f"blk.{L}."

        def q(name: str, n_in: int, n_out: int):
            ty, raw = r.w[p + name]
            return (ty, raw.reshape(-1), n_in, n_out)

        def bf16(name: str) -> torch.Tensor:
            v = r.w[p + name]
            if isinstance(v, tuple):
                ty, raw = v
                if ty == 13:
                    return _q5_k_rows_to_bf16(raw.reshape(-1)).reshape(-1).contiguous()
                if ty == 8:
                    return _q8_0_to_bf16(raw.reshape(-1)).reshape(-1).contiguous()
                raise ValueError(f"mtp: {p + name} has type {ty}, no BF16 conversion")
            return v.reshape(-1).to(torch.bfloat16) if v.dtype != torch.bfloat16 else v.reshape(-1)

        ty, raw = r.w[p + "nextn.eh_proj.weight"]
        m = raw.reshape(N, -1)
        half = m.shape[1] // 2
        if half * 2 != m.shape[1]:
            raise ValueError(f"mtp: {p}nextn.eh_proj rows of {m.shape[1]} B do not split at the input midpoint")
        w = {"pre_fc_norm_embedding.weight": r.w[p + "nextn.enorm.weight"],
             "pre_fc_norm_hidden.weight": r.w[p + "nextn.hnorm.weight"],
             "fc_embedding.weight": (ty, m[:, :half].contiguous().reshape(-1), N, N),
             "fc_hidden.weight": (ty, m[:, half:].contiguous().reshape(-1), N, N),
             "self_attn.q_proj.weight": q("attn_q.weight", N, NH * 2 * HD),
             "self_attn.k_proj.weight": q("attn_k.weight", N, NKV * HD),
             "self_attn.v_proj.weight": q("attn_v.weight", N, NKV * HD),
             "self_attn.o_proj.weight": q("attn_output.weight", NH * HD, N),
             "self_attn.q_norm.weight": r.w[p + "attn_q_norm.weight"],
             "self_attn.k_norm.weight": r.w[p + "attn_k_norm.weight"],
             "mlp.gate.weight": bf16("ffn_gate_inp.weight"),
             "mlp.shared_expert.gate_proj.weight": q("ffn_gate_shexp.weight", N, FS),
             "mlp.shared_expert.up_proj.weight": q("ffn_up_shexp.weight", N, FS),
             "mlp.shared_expert.down_proj.weight": q("ffn_down_shexp.weight", FS, N),
             "mlp.shared_expert_gate.weight": bf16("ffn_gate_inp_shexp.weight"),
             "hyper_connection_mixer.hc_norm.weight": r.w[p + "nextn.hc_head_norm.weight"],
             "hyper_connection_mixer.input_mix_weight_down.weight": bf16("nextn.hc_head_down.weight"),
             "hyper_connection_mixer.input_mix_weight_up.weight": bf16("nextn.hc_head_up.weight")}
        for pre, half_name in (("attn_hyper_connection.", "attn"), ("mlp_hyper_connection.", "ffn")):
            for k, t in zip(("hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"),
                            r._hc(L, half_name)):
                w[pre + k + ".weight"] = t
        self.w = w
        self.per_stream_hnorm = True
        # the routed experts, resident, in the GGUF's own type: per expert [gate rows | up rows | down rows]
        g = r.mtp_g if getattr(r, "mtp_g", None) is not None else r.fn.g  # VLLM_STRATA_MTP_GGUF
        names = [p + f"ffn_{x}_exps.weight" for x in ("gate", "up", "down")]
        tys = [g.info(n).type_id for n in names]
        if tys[0] != tys[1]:
            raise ValueError(f"mtp: {p} gate/up experts differ in type ({tys[0]} vs {tys[1]})")
        if not ops.native_expert_supported(tys[0], tys[2], N, c.n_ff):
            raise ValueError(f"mtp: no native expert kernels for {p} experts (types {tys[0]}/{tys[2]})")
        lay = ops.native_expert_layout(tys[0], tys[2], N, c.n_ff)  # gu_row, d_row, up_off, down_off, bytes
        raws = [g.raw(n).reshape(c.n_expert, -1) for n in names]
        if [x.shape[1] for x in raws] != [lay[2], lay[3] - lay[2], lay[4] - lay[3]]:
            raise ValueError(f"mtp: {p} expert rows {[x.shape[1] for x in raws]} do not match the layout {lay}")
        self.experts = torch.cat(raws, dim=1).reshape(-1).to(d)
        self.blob = int(lay[4])
        self.native_ty, self.native_d_ty = int(tys[0]), int(tys[2])
        self._draft_head(MTP_DRAFT_VOCAB or None)
        print(f"[strata mtp] GGUF MTP layer blk.{L}: experts type {tys[0]}/{tys[2]} "
              f"({self.experts.numel() / 2**20:.0f} MiB), head over {self.n_dvocab} of {c.vocab} tokens", flush=True)

    def vram_bytes(self) -> int:
        return (sum(t.numel() * t.element_size() for t in [self.experts, self.dhead, self.dvocab]) +
                sum(v[1].numel() if isinstance(v, tuple) else v.numel() * v.element_size() for v in self.w.values()) +
                sum(t.numel() * t.element_size() for t in self.kv.values()))

    def reset(self):
        """Zero the bound seat's K/V region."""
        i, S = self._bound, self.seats
        for name, t in self.kv.items():
            if name != "table":
                n = t.numel() // S
                t[i * n:(i + 1) * n].zero_()

    def bind(self, key, fresh: bool = False):
        """Use the seat of request `key` (a new key takes a free seat, else the least recently used one); fresh =
        a new request on that key: its region is zeroed. Copies the seat's page ids into the table the graphs read."""
        i = self._seat_of.pop(key, None)
        if i is None:
            used = set(self._seat_of.values())
            free = [j for j in range(self.seats) if j not in used]
            i = free[0] if free else self._seat_of.popitem(last=False)[1]
            fresh = True
        self._seat_of[key] = i
        if i != self._bound:
            self.kv["table"].copy_(self._seat_tables[i])
            self._bound = i
        if fresh:
            self.reset()

    # ---------------------------------------------------------------- pieces
    def _mmvq(self, name: str, x: torch.Tensor, rows: int, quantize: bool = True) -> torch.Tensor:
        ty, w, n_in, n_out = self.w[name]
        if quantize:
            self.ops.quantize_q8_1(x, self.q8, n_in, rows)
        y = torch.empty(rows, n_out, device=self.dev)
        self.ops.mmvq(ty, w, self.q8, y, n_in, n_out, rows)
        return y

    def _inputs(self, tokens: list[int], cells: list[int]):
        c, MT = self.c, self.MT
        inp = self.in_host.numpy()
        step4 = torch.empty(4, dtype=torch.int32, device="cpu")
        for j, (t, cell) in enumerate(zip(tokens, cells)):
            inp[j] = t
            self.ops.qsa_step_fill(step4, cell, self.r.qs)
            inp[MT + 4 * j:MT + 4 * j + 4] = step4.numpy()
            inp[5 * MT + j * c.n_head:5 * MT + (j + 1) * c.n_head] = cell
        self.in_dev.copy_(self.in_host, non_blocking=True)

    def _step(self, j: int) -> torch.Tensor:
        return self.in_dev[self.MT + 4 * j:self.MT + 4 * j + 4]

    def _pos(self, j: int, rows: int) -> torch.Tensor:
        o = 5 * self.MT + j * self.c.n_head
        return self.in_dev[o:o + rows]

    # ---------------------------------------------------------------- the layer
    @torch.inference_mode()
    def front(self, R_in: torch.Tensor, tokens: list[int], cells: list[int]):
        """Rows j < T: the layer's input (R_in[j]: the hc streams of a residual; tokens[j]: the token after it) up to
        the attention, and their K/V into cells[j]. Leaves R / inj / mixed rows for rest()."""
        T = len(tokens)
        torch.cuda.current_stream().synchronize()  # the pinned input mirror may still feed the previous copy
        self._inputs(tokens, cells)
        self.R_in[:T].copy_(R_in[:T])
        self._graphed(("front", T), lambda: self._front(T))

    def _graphed(self, key, fn):
        """fn() eagerly on a key's first use, then as a CUDA graph (its outputs are the graph's, overwritten by the
        next replay of that key)."""
        if not MTP_GRAPHS:
            return fn()
        ent = self._graphs.get(key)
        if ent is None:
            if key not in self._seen:
                self._seen.add(key)
                return fn()
            torch.cuda.current_stream().synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = fn()
            ent = self._graphs[key] = (g, out)
        ent[0].replay()
        return ent[1]

    def _front(self, T: int):
        c, ops = self.c, self.ops
        N, HC, HD, NKV = c.n_embd, c.hc, c.head_dim, c.n_head_kv
        R_in = self.R_in
        # the two input branches
        ty, table = self.r.w["token_embd.weight"]
        emb = torch.empty(T, N, device=self.dev)
        ops.iq_embed_rows(ty, table, self.in_dev[:T], T, N, emb)
        ops.qsa_rms_norm_weighted(emb, self.w["pre_fc_norm_embedding.weight"], emb, N, T, EPS)
        e2 = self._mmvq("fc_embedding.weight", emb, T)
        if self.per_stream_hnorm:  # GGUF form: each stream over n_embd, its own weight slice
            x = R_in[:T].view(T, HC, N)
            hn = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
                  * self.w["pre_fc_norm_hidden.weight"].view(HC, N)).reshape(T, HC * N)
        else:
            hn = torch.empty(T, HC * N, device=self.dev)
            ops.qsa_rms_norm_weighted(R_in[:T].contiguous(), self.w["pre_fc_norm_hidden.weight"], hn, HC * N, T, EPS)
        h2 = torch.empty(T * HC, N, device=self.dev)
        hn_rows = hn.view(T * HC, N)
        for c0 in range(0, T * HC, 8):
            nc = min(8, T * HC - c0)
            h2[c0:c0 + nc] = self._mmvq("fc_hidden.weight", hn_rows[c0:c0 + nc].contiguous(), nc)
        self.R[:T].view(T, HC, N).copy_(h2.view(T, HC, N) + e2.view(T, 1, N))
        # the attention hyper-connection
        p = "attn_hyper_connection."
        wn, wd, wu, wi = (self.w[p + k] for k in ("hc_norm.weight", "input_mix_weight_down.weight",
                                                  "input_mix_weight_up.weight", "block_inject_weight.weight"))
        if self.r.gr_fused:
            ops.fused_gr_read(self.R, wn, wd, wu, wi, EPS, False, None, None, self.lo, self.rs, self.inj, self.mixed,
                              N, HC, c.hc_lr, T, self.xn if T > 1 or self.r.gr_xn1 else None)
        else:  # no fused kernel for this shape (Qwen4-35B-A3B): the runner's own fallback, row by row
            for j in range(T):
                ops.gr_read(self.R[j], wn, wd, wu, wi, EPS, N, HC, c.hc_lr, self.gr_ws, self.mixed[j], self.inj[j])
        # K/V into the layer's own cache
        ops.quantize_q8_1(self.mixed, self.q8, N, T)
        kcur = self._mmvq("self_attn.k_proj.weight", None, T, quantize=False)
        vcur = self._mmvq("self_attn.v_proj.weight", None, T, quantize=False)
        ops.qsa_rms_norm_weighted(kcur, self.w["self_attn.k_norm.weight"], kcur, HD, T * NKV, EPS)
        for j in range(T):
            ops.rope_apply(kcur[j], kcur[j], NKV, HD, c.n_rot, self._pos(j, NKV))
            ops.kv_append_q8_step(self.kv["k_q"], self.kv["v_q"], self.kv["k_s"], self.kv["v_s"], self.kv["table"],
                                  self._step(j), kcur[j], vcur[j], self.r.qs)

    @torch.inference_mode()
    def rest(self, j: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Row j of the last front(): the rest of the layer and the draft head. (draft token id [1] int64, its
        probability [1], the layer's output residual [hc * n_embd]) - all on the device; the id and probability are
        valid until the next rest()."""
        d, pr, Rr = self._graphed(("rest", j), lambda: self._rest(j))
        return d, pr, Rr.clone()

    def _rest(self, j: int):
        c, ops = self.c, self.ops
        N, HC, HD, NH, K = c.n_embd, c.hc, c.head_dim, c.n_head, c.n_expert_used
        x = self.mixed[j].contiguous()
        R = self.R[j]
        # dense attention over every cell
        ops.quantize_q8_1(x, self.q8, N, 1)
        qfull = self._mmvq("self_attn.q_proj.weight", None, 1, quantize=False)
        qcur = qfull.view(NH, 2 * HD)[:, :HD].contiguous()
        ops.qsa_rms_norm_weighted(qcur, self.w["self_attn.q_norm.weight"], qcur, HD, NH, EPS)
        ops.rope_apply(qcur, qcur, NH, HD, c.n_rot, self._pos(j, NH))
        attn = torch.empty(NH * HD, device=self.dev)
        kv = self.kv
        ops.qsa_decode_attn_step(qcur.view(-1), kv["k_q"], kv["v_q"], kv["k_s"], kv["v_s"], kv["table"], self.ident,
                                 self._step(j), self.cap, self.r.qs, self.attn_scratch, attn)
        attn32 = torch.empty_like(attn)
        ops.qsa_gate_apply(attn, qfull, attn32, NH, HD)
        bo = self._mmvq("self_attn.o_proj.weight", attn32, 1)
        # the MLP hyper-connection (the attention write folded in)
        p = "mlp_hyper_connection."
        mixed2 = torch.empty(N, device=self.dev)
        Rr = R.clone()
        lo, rs = torch.empty(c.hc_lr, device=self.dev), torch.empty(HC, device=self.dev)
        inj2 = torch.empty(HC, device=self.dev)
        wn, wd, wu, wi = (self.w[p + k] for k in ("hc_norm.weight", "input_mix_weight_down.weight",
                                                  "input_mix_weight_up.weight", "block_inject_weight.weight"))
        if self.r.gr_fused:
            ops.fused_gr_read(Rr, wn, wd, wu, wi, EPS, True, bo.view(-1), self.inj[j].contiguous(), lo, rs, inj2,
                              mixed2, N, HC, c.hc_lr, 1, self.xn if self.r.gr_xn1 else None)
        else:
            ops.gr_write(Rr.view(1, -1), bo.view(1, -1), self.inj[j].contiguous().view(1, -1), Rr.view(1, -1), N, HC,
                         c.hc_lr, 1)
            ops.gr_read(Rr, wn, wd, wu, wi, EPS, N, HC, c.hc_lr, self.gr_ws, mixed2, inj2)
        # MoE: router, the resident S2 experts, the shared expert, the combine, the write
        logits = torch.empty(c.n_expert, device=self.dev)
        ops.bf16_gemv(mixed2, self.w["mlp.gate.weight"], logits, N, c.n_expert, 1)
        ops.router_top10(logits, self.ids, self.wts, 1, c.n_expert, c.n_expert_used)
        ops.moe_group_resident(self.ids, K, K, self.experts, self.blob, self.grp_ptr, self.grp_start, self.counts,
                               self.ent_dst, self.ent_tok)
        parts = torch.empty(K, N, device=self.dev)
        if self.native_ty is None:
            ops.quantize_q8_0_scaled(mixed2, self.xq0, self.xs, N)
            ops.moe_grouped_s2(self.grp_ptr, self.grp_start, self.counts[:1], self.ent_dst, self.ent_tok, K, K,
                               self.xq0, self.xs, self.s2_scratch, parts)
        else:
            ops.quantize_q8_1(mixed2, self.xq1, N, 1)
            ops.native_expert_grouped(self.native_ty, self.native_d_ty, N, c.n_ff, self.grp_ptr, self.grp_start,
                                      self.counts[:1], self.ent_dst, self.ent_tok, K, K, self.xq1, 1,
                                      self.nat_scratch, parts, K, 0)
        (gt, gw, _, _), (ut, uw, _, _), (dt, dw, _, _) = (self.w[f"mlp.shared_expert.{r}_proj.weight"]
                                                          for r in ("gate", "up", "down"))
        q8 = torch.empty(max(ops.q8_1_bytes(N, 1), ops.q8_1_bytes(c.n_ff_shared, 1)), dtype=torch.uint8,
                         device=self.dev)
        gate, up = torch.empty(c.n_ff_shared, device=self.dev), torch.empty(c.n_ff_shared, device=self.dev)
        g = torch.empty(1, device=self.dev)
        shared = torch.empty(N, device=self.dev)
        ops.shared_expert(1, mixed2, None, gt, gw, ut, uw, dt, dw, q8, self.w["mlp.shared_expert_gate.weight"], gate,
                          up, g, shared, N, c.n_ff_shared, None)
        y = torch.empty(N, device=self.dev)
        ops.moe_combine(parts, self.wts, shared, y, N, K, 1)
        ops.gr_write(Rr, y, inj2, Rr, N, HC, c.hc_lr, 1)
        # the final mixer and the draft head
        p = "hyper_connection_mixer."
        sample = torch.empty(N, device=self.dev)
        ops.gr_read(Rr, self.w[p + "hc_norm.weight"], self.w[p + "input_mix_weight_down.weight"],
                    self.w[p + "input_mix_weight_up.weight"], None, EPS, N, HC, c.hc_lr, self.gr_ws, sample, None)
        ops.quantize_q8_1(sample, self.q8, N, 1)
        hl = torch.empty(self.n_dvocab, device=self.dev)
        ops.mmvq(self.head_type, self.dhead, self.q8, hl, N, self.n_dvocab, 1)
        top = torch.softmax(hl, 0).max(0)
        return self.dvocab.index_select(0, top.indices.view(1)).long(), top.values.view(1), Rr
