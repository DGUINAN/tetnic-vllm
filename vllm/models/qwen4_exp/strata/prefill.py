# SPDX-License-Identifier: Apache-2.0
"""Flash-Next's prompt path on the vendored Strata prefill kernels (STRATA-INTEGRATION P0), after Strata's
src/prefill/prefill.cpp (run_impl), unfused variant.

A chunk of T prompt tokens goes through the layers at once: projections as GEMMs (native GGUF blocks dequantized to
FP16, or BF16, through cuBLAS), the hyper-connection read / write over the chunk, GDN as one chunk recurrence, QSA with
a batched K/V and indexer append, tensor-core block selection and prompt attention, and the routed experts by Strata's
fused int8 kernels reading each expert where it is (a VRAM cache slot, or the pinned host arena over PCIe: no staging
copies). Layers whose expert types the fused kernels do not cover (IQ1_M) use the decode dispatch 8 tokens at a time.
The chunk leaves the same state a run of 1-row decode steps would (K/V, indexer, GDN, PLE history) and the final
residual rows (the MTP layer's prompt input).
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

EPS = 1e-6
# Tokens per chunk: VRAM ~0.5 MB per token of buffers (+ the GEMM scratch); bigger chunks read each streamed expert
# for more tokens (nearly every expert is streamed per layer from ~512 tokens on). Knob: VLLM_STRATA_PREFILL_CHUNK.
CHUNK = int(os.environ.get("VLLM_STRATA_PREFILL_CHUNK", "2048"))
# Prompts shorter than this go through the decode windows (staging the experts costs more than it saves).
MIN_TOKENS = int(os.environ.get("VLLM_STRATA_PREFILL_MIN", "64"))
# VRAM per chunk token for the chunk's buffers (measured at 512 tokens + margin); the expert cache lends segments when
# the free VRAM is short of chunk x this.
TOKEN_BYTES = int(os.environ.get("VLLM_STRATA_PREFILL_TOKEN_BYTES", "600000"))
PROF = os.environ.get("VLLM_STRATA_PREFILL_PROF") == "1"  # per-phase GPU time of the chunks (events; syncs at the end)
SEL_BATCH = 64
# PLE in the prompt path as Strata's prefill does it (10-16): key / value projections as GEMMs over the chunk, the rest
# by native_ple_postops_batch. The per-token path re-read the 52 MB key + 13 MB value weights for every token (~190 us
# per token, 15% of a 28K prefill). Knobs: VLLM_STRATA_PREFILL_PLE_BATCH (1 = batched), _PLE_SUB (tokens per sub-batch).
PLE_BATCH = os.environ.get("VLLM_STRATA_PREFILL_PLE_BATCH", "1") == "1"
PLE_SUB = int(os.environ.get("VLLM_STRATA_PREFILL_PLE_SUB", "1024"))
# _EXACT=1: the postops variant whose norms divide exactly as the per-token path (bitwise per token; it also writes
# history snapshots, 9 x 10240 floats per token, so sub-batches shrink to 256)
PLE_EXACT = os.environ.get("VLLM_STRATA_PREFILL_PLE_EXACT", "0") == "1"
# Non-resident experts reach the GPU through a ring of VRAM staging slots by DMA (12.3 GB/s on the 3060's x16 link):
# reading them in place from pinned host memory ran at ~1 GB/s. The ring is two halves of RING_HALF slots: the copies
# of the next expert range overlap the compute of this one. Knob: VLLM_STRATA_PREFILL_RING_HALF (experts per range).
RING_HALF = int(os.environ.get("VLLM_STRATA_PREFILL_RING_HALF", "64"))  # queries per block-selection launch (the scores buffer is SEL_BATCH x max_blocks)
os.environ.setdefault("STRATA_PF_FUSED", "1")  # the fused kernels for the native IQ layers (sm_80+), read once
# tetnic: where the fused kernels do not run (sm_80+ only; a V100 is sm_70), llama.cpp's MMQ (Strata's Volta default)
# instead of the per-expert FP16 GEMMs: the weights stay quantized, a range's experts are gathered into one buffer and
# multiplied in one launch per product. Knob VLLM_STRATA_PREFILL_MMQ (0 = the FP16 GEMMs).
MMQ = os.environ.get("VLLM_STRATA_PREFILL_MMQ", "1") == "1"
# tetnic: the dense prompt GEMMs as MMQ on the quantized weights (STRATA_DENSE_MMQ, the TETNIC_DENSE_MMQ build) instead
# of dequantize + cuBLAS. Default on from sm_80 (RTX 3060 IQ3_S, share balance: 150/250/500/1000/1280 tokens
# 950/1103/1582/2101/2347 -> 767/999/1406/2031/2289 ms, argmax equal); off below (V100: no int8 tensor cores, Q4 a
# wash, IQ3_S 150 tokens 879 -> 732 ms but 1000 tokens 2019 -> 2099). Set in FlashNextPrefill (needs the device).
# tetnic: the CPU share (Strata's STRATA_PREFILL_CPU_SHARE, from its intent): in a chunk below CPU_SHARE_MAX tokens, the
# CPU pool (idle while a prompt is read) computes a fraction of the layer's non-resident routed experts, those the
# fewest tokens route to, instead of the GPU streaming them over PCIe; both run at once. "auto": the fraction where both
# sides end together, g / (c + g) from running means of the CPU's time per expert and the GPU's per streamed expert
# (CUDA events, read after the next layer's routing sync); a number: that fixed fraction; 0 = off.
# RTX 3060, IQ3_S, 250 / 500 / 1000-token prompts: fixed 0.6 -43 / -40 / -31% (0.5: -37 / -35 / -31%, 0.7: -49 / -37 /
# -16%); argmax equal, last-row KL <= 0.02. Default 0.6. "auto" is opt-in: its GPU side still counts all the layer's
# expert work per streamed expert, which drives the share to its cap (1000 tokens: 4.6 s vs 2.2 s fixed). Fused
# and MMQ layers.
# "balance": per layer, the CPU takes the k least-used non-resident experts for the k where both sides end together:
# CPU time a * k + b * (their tokens), a and b fitted online from the pool's measured times; GPU time (the rest) x the
# measured DMA time per streamed expert (copy-stream events around the staging copies, no compute in them). The first
# layers, before a fit, use BALANCE_START. RTX 3060 30 Oct, fixed shares: the best fraction falls with the length
# (150 tokens: 0.8 928 ms vs 0.6 1059; 500: 0.6 1544 vs 0.8 2000), which a fixed fraction cannot follow.
_share = os.environ.get("VLLM_STRATA_PREFILL_CPU_SHARE", "0.6")
CPU_SHARE_AUTO = _share == "auto"
CPU_SHARE_BALANCE = _share == "balance"
BALANCE_START = 0.6
CPU_SHARE = 0.5 if CPU_SHARE_AUTO else BALANCE_START if CPU_SHARE_BALANCE else float(_share)
# RTX 3060: 1280 tokens 3355 -> 2611 ms with the cap at 4096 instead of 1024 (share 0.6), shorter prompts the same.
CPU_SHARE_MAX = int(os.environ.get("VLLM_STRATA_PREFILL_CPU_SHARE_MAX", "1024"))
MMQ_TAIL = 4096  # bytes zeroed after a group's last expert (MMQ's tiles may read past it), as Strata's prefill does
# tetnic: the continuous expert stream (expert_stream.py; Strata's stream-every-expert walk): in a chunk of STREAM_MIN
# tokens or more, one copy stream walks every non-resident expert of every layer through a byte ring of STREAM_MIB, lent
# from the expert cache per prompt like the chunk buffers, so PCIe works through attention / GDN instead of waiting for
# each layer's routing. Knobs VLLM_STRATA_PREFILL_STREAM (1 = on), _STREAM_MIN (tokens, default CPU_SHARE_MAX: the
# chunks without a CPU share), _STREAM_MIB (ring size; at least RING_HALF experts).
STREAM = os.environ.get("VLLM_STRATA_PREFILL_STREAM", "1") == "1"
STREAM_MIN = int(os.environ.get("VLLM_STRATA_PREFILL_STREAM_MIN", str(CPU_SHARE_MAX)))
# VLLM_STRATA_PF_GROUP_SCRATCH=1: the MMQ path's GU / H hold one staged range's rows instead of the whole chunk's
# (~84 KB a token less at the prod chunk; same products, same bits - the range loop is done with them before the
# next range starts). Intent port of Strata fbf6e1c75 to our allocation path. Default OFF until the ai-2 A/B.
PF_GROUP_SCRATCH = os.environ.get("VLLM_STRATA_PF_GROUP_SCRATCH", "0") == "1"
# 0 (default): the stream runs in the staging ring already allocated (2 x RING_HALF experts, no extra VRAM: at the
# production chunk the prompt path already borrows every expert segment, 11-02 window OOM with 512-768 MiB extra).
# -1 (default): auto - the runner sizes a ring per prompt from the VRAM actually free after the loan (minus the chunk
# peak, TOKEN_PEAK per token, and a margin), at most STREAM_MAX_MIB, and falls back to the staging ring when that is
# smaller than it.
STREAM_MIB = int(os.environ.get("VLLM_STRATA_PREFILL_STREAM_MIB", "-1"))
# Stream every expert only while the prompt routes to nearly all of them (Strata streams all only when "nearly all 512 are
# routed"). The fraction of non-resident experts the previous streamed-size chunk actually routed decides the next one:
# >= STREAM_ROUTED stream, else the per-layer staging (routed experts only). 11-02 window: real text (code / prose)
# routes nearly all and the stream cut expert time 17%; a needle's repetitive filler routes few and the stream raised
# it 42-50%. The first chunk of a server streams (no measurement yet).
STREAM_ROUTED = float(os.environ.get("VLLM_STRATA_PREFILL_STREAM_ROUTED", "0.85"))
STREAM_MAX_MIB = int(os.environ.get("VLLM_STRATA_PREFILL_STREAM_MAX_MIB", "1536"))
# measured peak of the prompt path per chunk token (RTX 3060, IQ3_S, chunk 6656: 393 KB, 11-02) + margin
TOKEN_PEAK = int(os.environ.get("VLLM_STRATA_PREFILL_TOKEN_PEAK", "430000"))
# split a prompt call into equal chunks of at most CHUNK (8992 -> 2 x 4496, not 6656 + 2336: the same chunk count,
# so the same expert traffic, with smaller buffers that leave room for the stream ring)
EVEN = os.environ.get("VLLM_STRATA_PREFILL_EVEN", "1") == "1"


def stream_bytes(store) -> int:
    """Extra VRAM the stream ring borrows per prompt: 0 when it runs in the staging ring (STREAM_MIB=0), else
    STREAM_MIB, at least two staging ranges of the largest expert."""
    if STREAM_MIB <= 0:
        return 0
    return max(STREAM_MIB << 20, 2 * RING_HALF * (-(-store.max_blob // 256) * 256))


class FlashNextPrefill:
    def __init__(self, runner):
        if torch.cuda.get_device_capability()[0] >= 8:
            os.environ.setdefault("STRATA_DENSE_MMQ", "1")
        self.r = r = runner
        self.ops = ops = runner.ops
        if not ops.prefill_available():
            raise RuntimeError("_strata_C was built without the prefill kernels")
        c = r.c
        self.c = c
        self.dims = {n: r.fn.g.info(n).shape for n in r.fn.dense_names() if n != "per_layer_token_embd.weight"}
        # Claude 12-09: packed GGUF tensors (Qwen4) that the runner split under the Flash-Next kernel keys
        for n, sh in list(self.dims.items()):
            if n.endswith(".ssm_beta_alpha.weight"):
                b = n[: -len("beta_alpha.weight")]
                self.dims[b + "alpha.weight"] = self.dims[b + "beta.weight"] = (sh[0], c.ssm_heads)
            elif n.endswith("_down_inject.weight"):   # hyper-connection down (hc_lr rows) + inject (hc rows)
                b = n[: -len("down_inject.weight")]
                self.dims[b + "down.weight"] = (sh[0], c.hc_lr)
                self.dims[b + "inject.weight"] = (sh[0], c.hc)
            elif n.endswith(".attn_qkv_gate.weight"):
                b = n[: -len("qkv_gate.weight")]
                self.dims[b + "qkv.weight"] = (sh[0], sh[1] - c.ssm_inner)
                self.dims[b + "gate.weight"] = (sh[0], c.ssm_inner)
        if ops.pf_select_shape(c.n_embd, c.hc_lr, c.ssm_heads, c.n_head, c.n_ff, c.n_expert_used) < 0:
            raise RuntimeError(f"_strata_C has no prompt kernels for this shape (n_embd {c.n_embd}, hc_lr {c.hc_lr}, "
                               f"ssm heads {c.ssm_heads}, heads {c.n_head}, n_ff {c.n_ff}, top-k {c.n_expert_used}): "
                               "add a row to csrc/strata/include/strata/prefill/shapes.def")
        biggest = max(int(np.prod(s)) for n, s in self.dims.items()
                      if isinstance(r.w.get(n), tuple) and n not in ("token_embd.weight", "output.weight"))
        self.gemm = ops.gemm_create(biggest)
        self.fused = [ops.pf_fused_native_supported(a.gu_type, a.d_type) for a in r.store.arena]
        self.mmq = [MMQ and not f and ops.pf_mmq_fits(a.gu_type, 2 * c.n_ff) and ops.pf_mmq_fits(a.d_type, c.n_embd)
                    for f, a in zip(self.fused, r.store.arena)]
        self.mmq_ctx = ops.pf_mmq_create() if any(self.mmq) else 0
        self.host_ptr = [np.array([a.data[e].data_ptr() for e in range(c.n_expert)], dtype=np.int64)
                         for a in r.store.arena]
        self.geo = []
        for a in r.store.arena:
            gu_row = a.up_off // c.n_ff
            d_row = (a.blob - a.down_off) // c.n_embd
            self.geo.append((a.gu_type, a.d_type, gu_row, d_row, a.up_off, a.down_off))
        st = r.store
        self.ring = torch.empty(2 * RING_HALF, st.max_blob, dtype=torch.uint8, device=r.dev)
        self.copy_stream = torch.cuda.Stream()
        self._dma: list = []  # balance share: (start, end, experts) of staging copies not read yet
        self.ring_free = [None, None]  # per half: the event of the last compute that read it
        self.stream = None  # ExpertStream while a prompt holds its ring (lent from the expert cache), else None
        self.R_last = None
        self.tap_row = 0  # DFlash2 (tetnic 2026-12-13): first row of this chunk in runner.tap_out
        self.prof: dict[str, float] = {}
        self._marks: list[tuple[str, torch.cuda.Event]] = []

    def _mark(self, phase: str):
        """Charge the GPU time from here to the next mark to `phase`."""
        if PROF:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._marks.append((phase, ev))

    def _flush_marks(self):
        if PROF and self._marks:
            torch.cuda.synchronize()
            chunk: dict[str, float] = {}
            for (ph, a), (_, b) in zip(self._marks, self._marks[1:]):
                dt = a.elapsed_time(b)
                chunk[ph] = chunk.get(ph, 0.0) + dt
                self.prof[ph] = self.prof.get(ph, 0.0) + dt
            self._marks = []
            fmt = lambda d: ", ".join(f"{k} {v:.0f}" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))  # noqa: E731
            print(f"[strata prefill prof] chunk ms: {fmt(chunk)} | total {sum(chunk.values()):.0f}", flush=True)
            print(f"[strata prefill prof] cumulative ms: {fmt(self.prof)}", flush=True)

    def close(self):
        if getattr(self, "gemm", 0):
            self.ops.gemm_destroy(self.gemm)
            self.gemm = 0

    # ---------------------------------------------------------------- GEMMs
    def _native(self, name: str, X16: torch.Tensor, T: int, out: torch.Tensor | None = None, ldy: int = 0):
        ty, w = self.r.w[name]
        K, N = self.dims[name][0], self.dims[name][1]
        y = out if out is not None else torch.empty(T, N, device=self.r.dev)
        self.ops.gemm_native(self.gemm, X16, ty, w, y, T, N, K, ldy)
        return y

    def _bf16(self, name: str, X16: torch.Tensor, T: int, out: torch.Tensor | None = None, ldy: int = 0):
        w = self.r.w[name].view(torch.bfloat16)
        K = self.dims[name][0]
        N = self.dims[name][1] if len(self.dims[name]) > 1 else 1
        y = out if out is not None else torch.empty(T, N, device=self.r.dev)
        self.ops.gemm_bf16(self.gemm, X16, w, y, T, N, K, ldy)
        return y

    # ---------------------------------------------------------------- the chunk
    @torch.inference_mode()
    def chunk(self, tokens: list[int]):
        r, c, ops, dev = self.r, self.c, self.ops, self.r.dev
        T, p0 = len(tokens), r.pos
        n, hc, k = c.n_embd, c.hc, c.n_expert_used
        f = lambda *s: torch.empty(*s, device=dev)  # noqa: E731
        f16 = lambda *s, dt=torch.bfloat16: torch.empty(*s, dtype=dt, device=dev)  # noqa: E731
        # per-position inputs: tokens, QSA step records, PLE rows
        _w = [time.perf_counter()] if PROF else None
        steps_h = np.zeros((T, 4), dtype=np.int32)
        step4 = torch.empty(4, dtype=torch.int32, device="cpu")
        for j in range(T):
            ops.qsa_step_fill(step4, p0 + j, r.qs)
            steps_h[j] = step4.numpy()
        self._mark("inputs")
        if PROF: _w.append(time.perf_counter())
        steps = torch.from_numpy(steps_h).to(dev)
        tok = torch.tensor(tokens, dtype=torch.int32, device=dev)
        ple = self._ple(tokens)
        if PROF: _w.append(time.perf_counter())
        # embeddings -> the four streams
        R = f(T, hc * n)
        ty, table = r.w["token_embd.weight"]
        emb = f(T, n)
        ops.iq_embed_rows(ty, table, tok, T, n, emb)
        ops.pf_gr_broadcast(emb, R, T)
        xn, xn16, gated = f(T, hc * n), f16(T, hc * n), f(T, hc * n)
        lo, lo16, inj = f(T, c.hc_lr), f16(T, c.hc_lr), f(T, hc)
        mixed, mixed16, mixed_h = f(T, n), f16(T, n), f16(T, n, dt=torch.float16)
        frac = getattr(self, "_routed_frac", 1.0)
        streaming = STREAM and T >= STREAM_MIN and frac >= STREAM_ROUTED
        self._route_seen = 0  # this chunk: non-resident experts routed / non-resident experts (all layers)
        self._route_total = 0
        if streaming:
            if self.stream is None:
                from .expert_stream import ExpertStream  # noqa: PLC0415
                buf = getattr(self, "stream_buf", None)  # auto: sized by the runner after the loan
                if buf is None:
                    nb = stream_bytes(r.store)
                    buf = self.ring.view(-1) if nb == 0 else torch.empty(nb, dtype=torch.uint8, device=dev)
                self.stream = ExpertStream(r.store, buf, self.copy_stream)
            self.stream.begin(range(r.n_layer))
        if PROF:
            _w.append(time.perf_counter())
            print(f"[strata prefill host] T {T}: steps {1e3*(_w[1]-_w[0]):.0f} ms, ple {1e3*(_w[2]-_w[1]):.0f} ms, "
                  f"embed+stream {1e3*(_w[3]-_w[2]):.0f} ms (streaming {streaming})", flush=True)
        try:
            self._layers(R, ple, steps, steps_h, T, p0, xn, xn16, gated, lo, lo16, inj, mixed, mixed16, mixed_h)
        finally:
            if streaming:
                self.stream.end()
                # the staging ring path of a later chunk must not overwrite ring bytes this chunk still reads
                ev = torch.cuda.Event()
                ev.record()
                self.ring_free = [ev, ev]
        if T >= STREAM_MIN and self._route_total:
            self._routed_frac = self._route_seen / self._route_total
            if PROF:
                print(f"[strata stream gate] chunk {T}: routed {self._routed_frac:.2f} of non-resident experts; "
                      f"this chunk streamed {streaming}", flush=True)
        self._mark("head")
        self.R_last = R
        return self._head(R, tokens, T)

    def release_stream(self):
        """Free the stream ring (before the runner returns the lent expert segments)."""
        self.stream = None
        self.stream_buf = None

    def _layers(self, R, ple, steps, steps_h, T, p0, xn, xn16, gated, lo, lo16, inj, mixed, mixed16, mixed_h):
        r, c, ops = self.r, self.c, self.ops
        hc = c.hc
        for layer in range(r.n_layer):
            for half in ("attn", "ffn"):
                if half == "attn" and layer in c.ple_layers:
                    self._mark("ple")
                    self._ple_block(layer, R, ple, T)
                self._mark("hc_read")
                p = f"blk.{layer}.hc_{half}_"
                ops.pf_gr_norm(R, r.w[p + "norm.weight"], EPS, xn, xn16, T)
                self._bf16(p + "down.weight", xn16, T, out=lo)
                ops.pf_gr_silu(lo, lo16, T)
                self._bf16(p + "up.weight", lo16, T, out=gated)
                self._bf16(p + "inject.weight", xn16, T, out=inj)
                ops.pf_gr_mix(xn, gated, mixed, mixed16, mixed_h, T)
                if half == "attn" and r.tap_out is not None and layer in r.tap_idx:  # DFlash2 tap
                    r.tap_out[r.tap_idx[layer], self.tap_row:self.tap_row + T].copy_(mixed[:T])
                self._mark("qsa" if half == "attn" and c.is_attention(layer) else "gdn" if half == "attn" else "moe_dense")
                if half == "attn":
                    bo = (self._qsa(layer, mixed16, mixed_h, steps, steps_h, T, p0) if c.is_attention(layer)
                          else self._gdn(layer, mixed16, mixed_h, T))
                else:
                    bo = self._moe(layer, mixed, mixed16, mixed_h, T)
                self._mark("hc_write")
                ops.pf_gr_write(R, bo, inj, hc, T)

    def _head(self, R, tokens, T):
        r, c, ops = self.r, self.c, self.ops
        n, hc = c.n_embd, c.hc
        # the head, last row only
        ops.gr_read(R[T - 1], r.w["output_hc_norm.weight"], r.w["output_hc_down.weight"].view(torch.bfloat16),
                    r.w["output_hc_up.weight"].view(torch.bfloat16), None, EPS, n, hc, c.hc_lr, r.gr_ws, r.mixed[0],
                    None)
        ty, w = r.w["output.weight"]
        ops.quantize_q8_1(r.mixed[0], r.q8, n, 1)
        ops.mmvq(ty, w, r.q8, r.logits[0], n, c.vocab, 1)
        self._mark("end")
        self._flush_marks()
        for t in tokens:
            r.ple_prev = [r.ple_prev[1], t]
        r.pos += T
        return r.logits[0]

    def _ple(self, tokens: list[int]) -> torch.Tensor:
        if PLE_BATCH:
            return self._ple_rows_batched(tokens)
        return self._ple_per_token(tokens)

    def _ple_rows_batched(self, tokens: list[int]) -> torch.Tensor:
        """The PLE table rows of every token in one n-gram call, one gather and one dequant."""
        r, n = self.r, len(tokens)
        seq = list(r.ple_prev) + list(tokens)
        tok = torch.tensor(tokens, dtype=torch.int32, device="cpu")
        prev = torch.tensor([[seq[j], seq[j + 1]] for j in range(n)], dtype=torch.int32, device="cpu")
        rows = torch.empty(n, 16, dtype=torch.int32, device="cpu")
        self.ops.ngram_rows(tok, prev, rows, n, self.c.ple_consts)
        raw = torch.from_numpy(np.ascontiguousarray(r.ple_rows[rows.view(-1).long().numpy()]))
        out = torch.empty(n, 16 * self.c.ple_dim, device="cpu")
        self.ops.ple_rows_dequant(r.ple_fmt, 1.0, raw, out.view(n * 16, -1), n * 16, self.c.ple_dim)
        return out.to(r.dev)

    def _ple_per_token(self, tokens: list[int]) -> torch.Tensor:
        r = self.r
        out = torch.empty(len(tokens), 16 * self.c.ple_dim, device="cpu")
        prev = list(r.ple_prev)
        rows = torch.empty(1, 16, dtype=torch.int32, device="cpu")
        for j, t in enumerate(tokens):
            self.ops.ngram_rows(torch.tensor([t], dtype=torch.int32, device="cpu"), torch.tensor([prev], dtype=torch.int32, device="cpu"), rows, 1, self.c.ple_consts)
            raw = torch.from_numpy(np.ascontiguousarray(r.ple_rows[rows.view(-1).long().numpy()]))
            self.ops.ple_rows_dequant(r.ple_fmt, 1.0, raw, out[j].view(16, -1), 16, self.c.ple_dim)
            prev = [prev[1], t]
        return out.to(r.dev)

    def _ple_block(self, layer: int, R: torch.Tensor, ple: torch.Tensor, T: int):
        if PLE_BATCH:
            return self._ple_block_batched(layer, R, ple, T)
        return self._ple_block_per_token(layer, R, ple, T)

    def _ple_block_batched(self, layer: int, R: torch.Tensor, ple: torch.Tensor, T: int):
        r, ops, p = self.r, self.ops, f"blk.{layer}.ple_"
        HD = self.c.hc * self.c.n_embd
        nk, nq, nc = r.w[p + "norm_key.weight"], r.w[p + "norm_query.weight"], r.w[p + "norm_conv.weight"]
        conv = r.w[p + "conv1d.weight"].view(torch.float16)
        sub = min(PLE_SUB, 256) if PLE_EXACT else PLE_SUB
        snap = torch.empty(sub * 9 * HD, device=r.dev) if PLE_EXACT else None
        for s0 in range(0, T, sub):
            nb = min(sub, T - s0)
            e16 = ple[s0:s0 + nb].to(torch.bfloat16)   # the per-token kernel multiplies BF16 activations too
            key = self._bf16(p + "key.weight", e16, nb)     # [nb, 10240], FP32
            val = self._bf16(p + "value.weight", e16, nb)   # [nb, 2560], FP32
            qn = torch.empty(nb, HD, device=r.dev)
            gated = torch.empty(nb, HD, device=r.dev)
            gate = torch.empty(nb, 4, device=r.dev)
            ops.ple_postops_batch(key, R[s0:s0 + nb], val, r.ple_hist, nk, nq, nc, conv, qn, gated, gate, nb,
                                  snap[: nb * 9 * HD] if snap is not None else None)

    def _ple_block_per_token(self, layer: int, R: torch.Tensor, ple: torch.Tensor, T: int):
        r, ops = self.r, self.ops
        p = f"blk.{layer}.ple_"
        for j in range(T):
            ops.ple_block(ple[j], R[j], r.ple_hist, r.w[p + "value.weight"].view(torch.bfloat16),
                          r.w[p + "norm_key.weight"], r.w[p + "norm_query.weight"], r.w[p + "norm_conv.weight"],
                          r.w[p + "conv1d.weight"].view(torch.float16), r.w[p + "key.weight"].view(torch.bfloat16),
                          None, -1, None, r.ple_scratch, R[j], r.ple_norm, None, None, None, None, None)
            ops.ple_history_advance(r.ple_hist, r.ple_norm)

    def _gdn(self, layer: int, mixed16, mixed_h, T: int) -> torch.Tensor:
        r, ops, c = self.r, self.ops, self.c
        p = f"blk.{layer}."
        st = r.gdn[layer]
        qkv = self._native(p + "attn_qkv.weight", mixed_h, T)
        z = self._native(p + "attn_gate.weight", mixed_h, T)
        hv = c.ssm_heads
        ab = torch.empty(T, 2 * hv, device=r.dev)
        self._bf16(p + "ssm_alpha.weight", mixed16, T, out=ab, ldy=2 * hv)
        self._bf16(p + "ssm_beta.weight", mixed16, T, out=ab.view(-1)[hv:], ldy=2 * hv)
        gate, beta = torch.empty(T, hv, device=r.dev), torch.empty(T, hv, device=r.dev)
        ops.pf_gdn_gates(ab, r.w[p + "ssm_dt.bias"], r.w[p + "ssm_a"], gate, beta, T)
        h = torch.empty(T, r.C, device=r.dev)
        self._mark("gdn_rec")  # PROF: the conv + recurrence (+ output norm) apart from the projections
        ops.pf_gdn_conv(st["conv"], qkv, r.w[p + "ssm_conv1d.weight"], h, T, EPS)
        y = torch.empty(T, c.ssm_inner, device=r.dev)
        y16 = torch.empty(T, c.ssm_inner, dtype=torch.float16, device=r.dev)
        ops.pf_gdn_recurrence(st["ssm"], h, gate, beta, z, r.w[p + "ssm_norm.weight"], EPS, y, y16, T)
        self._mark("gdn_out")
        return self._native(p + "ssm_out.weight", y16, T)

    def _qsa(self, layer: int, mixed16, mixed_h, steps, steps_h, T: int, p0: int) -> torch.Tensor:
        r, ops, c = self.r, self.ops, self.c
        p = f"blk.{layer}."
        st = r.qsa[layer]
        if "host" in st:  # streamed: the prefix staged from the host copy into an identity pool, the new cells back after
            st = self._stage_in(st, p0)
        Kc = self._native(p + "attn_k.weight", mixed_h, T)
        Vc = self._native(p + "attn_v.weight", mixed_h, T)
        Qf = self._native(p + "attn_q.weight", mixed_h, T)
        idx_raw = self._bf16(p + "indexer.k_proj.weight", mixed16, T)
        q_idx = self._bf16(p + "indexer.q_proj.weight", mixed16, T)
        HD, NKV, NH = c.head_dim, c.n_head_kv, c.n_head
        ops.pf_rms_rows(Kc, r.w[p + "attn_k_norm.weight"], T * NKV, HD, HD, EPS)
        ops.pf_rope(Kc, T, NKV, HD, NKV * HD, p0)
        ops.pf_kv_append(Kc, Vc, T, p0, st["table"], r.qs[8], st["k_q"], st["v_q"], st["k_s"], st["v_s"])
        q = torch.empty(T, NH * HD, device=r.dev)
        ops.pf_split_q(Qf, q, T)
        ops.pf_rms_rows(q, r.w[p + "attn_q_norm.weight"], T * NH, HD, HD, EPS)
        ops.pf_rope(q, T, NH, HD, NH * HD, p0)
        ID, NI = c.idx_dim, c.idx_n_head
        ops.pf_rms_rows(q_idx, r.w[p + "indexer.q_norm.weight"], T * NI, ID, ID, EPS)
        ops.pf_rope(q_idx, T, NI, ID, NI * ID, p0)
        ops.qsa_indexer_append_batch(idx_raw, T, p0, 0, r.w[p + "indexer.k_norm.weight"], EPS, st["tail"], st["dead"],
                                     st["pooled"], st["block_pos"], r.max_cells, r.qs)
        ids = torch.empty(T, r.cap, dtype=torch.int32, device=r.dev)
        scores = torch.empty(SEL_BATCH, r.max_blocks, device=r.dev)
        for t0 in range(0, T, SEL_BATCH):
            nb = min(SEL_BATCH, T - t0)
            active = int(steps_h[t0 + nb - 1, 2]) + 1  # the batch's last query's n_bid + 1 (they rise with position)
            ops.qsa_block_scores_active(st["pooled"], st["dead"], q_idx[t0:t0 + nb], steps[t0:t0 + nb], nb,
                                        r.max_blocks, r.qs, scores, active)
            ops.qsa_block_topk_active(scores, steps[t0:t0 + nb], nb, r.max_blocks, r.cap, r.qs, ids[t0:t0 + nb],
                                      active)
        attn = torch.empty(T, NH * HD, device=r.dev)
        if not ops.qsa_prompt_attn(q, st["k_q"], st["v_q"], st["k_s"], st["v_s"], st["table"], ids, steps, r.cap,
                                   r.qs, attn, T):
            for j in range(T):  # the decode kernel, one query at a time
                ops.qsa_decode_attn_step(q[j], st["k_q"], st["v_q"], st["k_s"], st["v_s"], st["table"], ids[j],
                                         steps[j], r.cap, r.qs, r.attn_scratch, attn[j])
        if "home" in st:
            self._stage_out(st, p0, T)
        out16 = torch.empty(T, NH * HD, dtype=torch.float16, device=r.dev)
        ops.pf_gate_attn(attn, Qf, out16, T)
        return self._native(p + "attn_output.weight", out16, T)

    def _stage_in(self, st: dict, p0: int) -> dict:
        """A streamed QSA layer's state with the shared identity staging pool in place of its slots, holding the
        prefix's blocks from the host copy (Strata's prompt path: kv_stage_from_host)."""
        r = self.r
        if getattr(self, "stage", None) is None:
            n_pages = st["table"].numel()
            kq = torch.empty(st["host"][0].numel(), dtype=torch.int8, device=r.dev)
            self.stage = {"k_q": kq, "v_q": torch.empty_like(kq),
                          "k_s": torch.empty(kq.numel() // 64, dtype=torch.float16, device=r.dev),
                          "v_s": torch.empty(kq.numel() // 64, dtype=torch.float16, device=r.dev),
                          "table": torch.arange(n_pages, dtype=torch.int32, device=r.dev)}
        sg = self.stage
        n_prev = -(-p0 // 4)
        if n_prev:
            self.ops.kv_stage_from_host_q8(sg["k_q"], sg["v_q"], sg["k_s"], sg["v_s"], sg["table"], *st["host"],
                                           n_prev, r.qs)
        return {**st, **sg, "home": st}

    @staticmethod
    def _stage_out(st: dict, p0: int, T: int):
        """The chunk's cells (whole blocks [p0 // 4, ceil((p0 + T) / 4))) from the staging pool to the host copy."""
        page = st["k_q"].numel() // st["table"].numel()
        b0, b1 = p0 // 4, -(-(p0 + T) // 4)
        for src, dst in zip((st["k_q"], st["v_q"], st["k_s"], st["v_s"]), st["home"]["host"]):
            per = page if src.dtype == torch.int8 else page // 64
            dst[b0 * per:b1 * per].copy_(src[b0 * per:b1 * per], non_blocking=True)

    def _staged(self, layer: int, routed: np.ndarray):
        """The layer's routed experts in ranges of RING_HALF ids, each range's non-residents copied into one half of
        the staging ring on the copy stream while the previous range computes. Yields (e0, e1, blobs) with blobs[e]
        a uint8 device row holding expert e (its cache slot, or a ring slot); the caller launches the range's work on
        the current stream before the next item (which records the half as free)."""
        r = self.r
        resident = r.store.slot[layer]
        arena = r.store.arena[layer]
        main = torch.cuda.current_stream()
        sm = self.stream
        if sm is not None and sm.active:  # the continuous stream holds every non-resident expert of the chunk
            for e0 in range(0, self.c.n_expert, RING_HALF):
                e1 = min(self.c.n_expert, e0 + RING_HALF)
                a, b = sm.range_items(layer, e0, e1)
                if not routed[e0:e1].any():
                    sm.release(b)  # no compute reads them; later copies into their bytes queue behind theirs
                    continue
                sm.acquire(a, b)
                blobs = {}
                for e in range(e0, e1):
                    if routed[e]:
                        blobs[e] = r.store.resident_row(layer, e) if resident[e] >= 0 else sm.view(layer, e)
                yield e0, e1, blobs
                sm.release(b)
            return
        for i, e0 in enumerate(range(0, self.c.n_expert, RING_HALF)):
            e1 = min(self.c.n_expert, e0 + RING_HALF)
            if not routed[e0:e1].any():
                continue
            half = i % 2
            blobs = {}
            need = [e for e in range(e0, e1) if routed[e] and resident[e] < 0]
            if need:
                if self.ring_free[half] is None:
                    self.copy_stream.wait_stream(main)
                else:
                    self.copy_stream.wait_event(self.ring_free[half])
                with torch.cuda.stream(self.copy_stream):
                    t0 = torch.cuda.Event(enable_timing=True) if CPU_SHARE_BALANCE else None
                    if t0 is not None:
                        t0.record()
                    for j, e in enumerate(need):
                        row = self.ring[half * RING_HALF + j]
                        row[:arena.blob].copy_(arena.data[e], non_blocking=True)
                        blobs[e] = row
                    copied = torch.cuda.Event(enable_timing=t0 is not None)
                    copied.record()
                    if t0 is not None:
                        self._dma.append((t0, copied, len(need)))
                        if len(self._dma) > 64:
                            self._dma_read()
                main.wait_event(copied)
            for e in range(e0, e1):
                if routed[e] and resident[e] >= 0:
                    blobs[e] = r.store.resident_row(layer, e)
            yield e0, e1, blobs
            done = torch.cuda.Event()
            done.record()
            self.ring_free[half] = done

    def _experts_fused(self, layer, ids_h, N, scratch, xa, src, ha, dm, on_cpu=None):
        """Strata's fused int8 kernels, one launch per range (experts in on_cpu: not staged, null blob, skipped)."""
        routed = np.zeros(self.c.n_expert, dtype=bool)
        routed[np.unique(ids_h)] = True
        if on_cpu is not None:
            routed[on_cpu] = False
        gu, d, gu_row, d_row, up_off, down_off = self.geo[layer]
        for e0, e1, blobs in self._staged(layer, routed):
            ptrs = np.zeros(e1 - e0, dtype=np.int64)
            for e, row in blobs.items():
                ptrs[e - e0] = row.data_ptr()
            self.ops.pf_experts_native(torch.from_numpy(ptrs), e0, e1, gu, d, gu_row, d_row, up_off, down_off,
                                       self.c.n_expert, N, scratch, xa, src, ha, dm)

    def _cpu_share_start(self, layer: int, ids_h: np.ndarray, mixed: torch.Tensor, T: int):
        """Start the CPU's share of the layer's experts (see CPU_SHARE); None when there is none. Returns (ticket,
        pair ids, host output rows, the experts)."""
        st = self.r.store
        if CPU_SHARE <= 0 or T >= CPU_SHARE_MAX or not st.pool:
            return None
        c = self.c
        self._share_gpu_read()
        counts = np.bincount(ids_h, minlength=c.n_expert)
        nonres = np.flatnonzero((counts > 0) & (st.slot[layer] < 0))
        n_cpu = self._balance(counts[nonres]) if CPU_SHARE_BALANCE else int(round(self._share_now * nonres.size))
        if n_cpu == 0:
            return None
        experts = nonres[np.argsort(counts[nonres], kind="stable")[:n_cpu]]
        on_cpu = np.zeros(c.n_expert, dtype=bool)
        on_cpu[experts] = True
        pairs = np.flatnonzero(on_cpu[ids_h])
        pairs = pairs[np.argsort(ids_h[pairs], kind="stable")]  # grouped by expert
        pe = torch.from_numpy(np.stack([ids_h[pairs], pairs // c.n_expert_used], 1).astype(np.int32))
        out = torch.empty(pairs.size, c.n_embd)
        a = st.arena[layer]
        ticket = self.ops.tetnic_cpu_experts_start(st.pool, a.gu_type, a.d_type, c.n_embd, c.n_ff, a.data.view(-1),
                                                   a.blob, mixed[:T].float().cpu(), pe, out)
        n_gpu = nonres.size - n_cpu
        self._share_last = (n_cpu, pairs.size)
        if CPU_SHARE_AUTO and n_gpu:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._share_gpu = [ev, None, n_gpu]
        return ticket, pairs, out, experts

    def _balance(self, used: np.ndarray) -> int:
        """How many of the layer's non-resident experts (used: their token counts) the CPU takes, least used first:
        the k minimizing max(CPU(k), GPU(n - k)) under the fitted costs; BALANCE_START's fraction until fitted."""
        n = used.size
        self._dma_read()
        ab, g = getattr(self, "_fit_ab", None), getattr(self, "_dma_ms", None)
        if ab is None or g is None:
            return int(round(BALANCE_START * n))
        k = np.arange(n + 1)
        cpu = ab[0] * k + ab[1] * np.r_[0, np.cumsum(np.sort(used))]
        return int(np.argmin(np.maximum(cpu, (n - k) * g)))

    def _balance_fit(self, k: int, pairs: int, ms: float, decay: float = 0.9):
        """CPU ms ~ a * experts + b * pairs: decayed least squares over the layers' measured pool times."""
        if not hasattr(self, "_fit_m"):
            self._fit_m, self._fit_v = np.zeros((2, 2)), np.zeros(2)
        x = np.array([k, pairs], dtype=np.float64)
        self._fit_m = decay * self._fit_m + np.outer(x, x)
        self._fit_v = decay * self._fit_v + x * ms
        if np.linalg.cond(self._fit_m) < 1e8:
            a, b = np.linalg.solve(self._fit_m, self._fit_v)
            if a >= 0 and b >= 0:
                self._fit_ab = (a, b)

    def _dma_read(self):
        """Fold the finished staging copies' DMA time per expert into a running mean (_dma_ms)."""
        keep = []
        for t0, t1, n in getattr(self, "_dma", []):
            if t1.query():
                self._dma_ms = self._mean(getattr(self, "_dma_ms", None), t0.elapsed_time(t1) / n, 0.1)
            else:
                keep.append((t0, t1, n))
        self._dma = keep

    @staticmethod
    def _mean(old, new, a=0.3):
        return new if old is None else (1 - a) * old + a * new

    def _share_gpu_read(self):
        """The previous layer's GPU time per streamed expert (its events are complete after this layer's routing
        sync) into the running mean, and the share where both sides end together."""
        g = getattr(self, "_share_gpu", None)
        if not hasattr(self, "_share_now"):
            self._share_now, self._share_c, self._share_g, self._share_gpu = CPU_SHARE, None, None, None
            return
        if g is not None and g[1] is not None:
            self._share_g = self._mean(self._share_g, g[0].elapsed_time(g[1]) / g[2])
            self._share_gpu = None
        if CPU_SHARE_AUTO and self._share_c and self._share_g:
            self._share_now = min(0.9, max(0.05, self._share_g / (self._share_c + self._share_g)))

    def _cpu_share_finish(self, share, slot: torch.Tensor, dm: torch.Tensor):
        """Join the CPU's share and put its pair rows into dm (slot: pair -> dm row) before the combine."""
        ticket, pairs, out, experts = share
        cpu_ns = self.ops.tetnic_cpu_experts_wait(ticket)
        if CPU_SHARE_BALANCE:
            self._balance_fit(*self._share_last, cpu_ns / 1e6)
        if CPU_SHARE_AUTO:
            self._share_c = self._mean(self._share_c, cpu_ns / 1e6 / experts.size)
            if self._share_gpu is not None and self._share_gpu[1] is None:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()  # after the GPU's expert launches: read once the next layer's routing has synced
                self._share_gpu[1] = ev
        rows = slot[torch.from_numpy(pairs).to(dm.device)].long()
        dm.index_copy_(0, rows, out.to(dm.device))

    def _experts_mmq(self, layer, ids_h, mixed, dm, on_cpu=None) -> np.ndarray:
        """Per staged range: its routed experts gathered into the group buffers, the range's token rows quantized to
        q8_1, one MMQ launch for gate+up, SwiGLU, one for down into the range's dm rows (grouped by expert, as
        _experts_fp16). Returns slot: pair -> row of dm. Experts in on_cpu (the CPU share): their pairs take the last
        dm rows, which the GPU leaves to the CPU."""
        r, ops, c = self.r, self.ops, self.c
        k, n, ff = c.n_expert_used, c.n_embd, c.n_ff
        cpu_pair = np.zeros(ids_h.size, dtype=bool)
        if on_cpu is not None:
            mask = np.zeros(c.n_expert, dtype=bool)
            mask[on_cpu] = True
            cpu_pair = mask[ids_h]
        order = np.argsort(ids_h.astype(np.int64) + c.n_expert * cpu_pair, kind="stable")
        slot = np.empty_like(order)
        slot[order] = np.arange(order.size)
        counts = np.bincount(ids_h[~cpu_pair], minlength=c.n_expert)
        first = np.r_[0, np.cumsum(counts)]
        tok = torch.from_numpy((order // k).astype(np.int32)).to(r.dev)
        gu, d, _, _, up_off, down_off = self.geo[layer]
        gub, db = ops.pf_mmq_matrix_bytes(gu, 2 * ff, n), ops.pf_mmq_matrix_bytes(d, n, ff)
        grp_gu = torch.empty(RING_HALF * gub + MMQ_TAIL, dtype=torch.uint8, device=r.dev)
        grp_d = torch.empty(RING_HALF * db + MMQ_TAIL, dtype=torch.uint8, device=r.dev)
        N = order.size
        ident = torch.empty(N, dtype=torch.int32, device=r.dev)
        ops.pf_mmq_iota(ident, N)
        xq = torch.empty(ops.pf_mmq_q8_bytes(N, n), dtype=torch.uint8, device=r.dev)
        hq = torch.empty(ops.pf_mmq_q8_bytes(N, ff), dtype=torch.uint8, device=r.dev)
        # VLLM_STRATA_PF_GROUP_SCRATCH=1 (default off): GU / H hold one staged range's rows instead of the whole
        # chunk's T*K: the loop below reads them and is done with them before the next range starts (bounds are
        # per-range already), so the products and the bits are the chunk-sized buffers' with zero cross-range
        # lifetime. Intent port of Strata fbf6e1c75 to OUR allocation path (the vendored engine file it was
        # written against is not linked into this runtime).
        gu_rows = N
        if PF_GROUP_SCRATCH:
            # the max rows any staged range (RING_HALF expert ids) holds; the loop below skips ranges with no
            # routed expert, exactly as these bounds do. Rounded up to a 64-row tile + one spare tile: the MMQ
            # kernels write exact rows today, but the margin costs nothing and removes any tile-rounding doubt.
            gu_rows = max(int(first[min(c.n_expert, e0 + RING_HALF)]) - int(first[e0])
                          for e0 in range(0, c.n_expert, RING_HALF))
            gu_rows = min(N, (gu_rows + 63) // 64 * 64 + 64)
        GU = torch.empty(gu_rows, 2 * ff, device=r.dev)
        H = torch.empty(gu_rows, ff, device=r.dev)
        for _, _, blobs in self._staged(layer, counts > 0):
            es = sorted(blobs)
            for q, e in enumerate(es):
                ops.pf_mmq_gather_native(blobs[e], up_off, down_off, gub // 2, db, grp_gu, q * gub, grp_d, q * db)
            grp_gu[len(es) * gub:len(es) * gub + MMQ_TAIL].zero_()
            grp_d[len(es) * db:len(es) * db + MMQ_TAIL].zero_()
            r0, r1 = int(first[es[0]]), int(first[es[-1] + 1])
            nr, maxr = r1 - r0, int(counts[es].max())
            bounds = torch.from_numpy(np.r_[0, np.cumsum(counts[es])].astype(np.int32)).to(r.dev)
            ops.pf_mmq_quantize(mixed, tok[r0:r1], xq, gu, n, n, nr)
            ops.pf_mmq_run(self.mmq_ctx, grp_gu, gu, 2 * ff, n, gub, len(es), xq, bounds, ident, nr, maxr, GU, 0,
                           2 * ff)
            ops.pf_mmq_swiglu(GU, H, nr, ff)
            ops.pf_mmq_quantize(H, ident, hq, d, ff, ff, nr)
            ops.pf_mmq_run(self.mmq_ctx, grp_d, d, n, ff, db, len(es), hq, bounds, ident, nr, maxr, dm, r0, n)
        return slot

    def _experts_fp16(self, layer, ids_h, mixed_h, dm) -> np.ndarray:
        """Layers the fused kernels do not cover (IQ1_M): per expert, its tokens' rows through FP16 GEMMs (the weights
        dequantized by the GEMM context), into dm rows grouped by expert. Returns slot: pair -> row of dm."""
        r, ops, c = self.r, self.ops, self.c
        k, n, ff = c.n_expert_used, c.n_embd, c.n_ff
        order = np.argsort(ids_h, kind="stable")  # dm row r holds pair order[r]
        slot = np.empty_like(order)
        slot[order] = np.arange(order.size)
        sorted_ids = ids_h[order]
        starts = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
        ends = np.r_[starts[1:], order.size]
        bounds = {int(sorted_ids[s0]): (int(s0), int(s1)) for s0, s1 in zip(starts, ends)}
        tok_dev = torch.from_numpy((order // k).astype(np.int64)).to(r.dev)
        routed = np.zeros(c.n_expert, dtype=bool)
        routed[list(bounds)] = True
        gu, d, _, _, up_off, down_off = self.geo[layer]
        blob_len = r.store.arena[layer].blob
        for _, _, blobs in self._staged(layer, routed):
            for e, row in blobs.items():
                s0, s1 = bounds[e]
                m = s1 - s0
                X = mixed_h[tok_dev[s0:s1]]
                G, U = torch.empty(m, ff, device=r.dev), torch.empty(m, ff, device=r.dev)
                ops.gemm_native(self.gemm, X, gu, row[:up_off], G, m, ff, n, 0)
                ops.gemm_native(self.gemm, X, gu, row[up_off:down_off], U, m, ff, n, 0)
                H = torch.empty(m, ff, dtype=torch.float16, device=r.dev)
                ops.pf_swiglu_pair(G, U, H, m)
                ops.gemm_native(self.gemm, H, d, row[down_off:blob_len], dm[s0:s1], m, n, ff, 0)
        return slot

    def _note_routing(self, layer: int, ids_h):
        """Count how many of this layer's non-resident experts the chunk routed (the stream gate's input)."""
        nonres = self.r.store.slot[layer] < 0
        routed = np.zeros(self.c.n_expert, dtype=bool)
        routed[np.unique(ids_h)] = True
        self._route_seen += int((routed & nonres).sum())
        self._route_total += int(nonres.sum())

    def _moe(self, layer: int, mixed, mixed16, mixed_h, T: int) -> torch.Tensor:
        r, ops, c = self.r, self.ops, self.c
        p = f"blk.{layer}."
        k, E, n = c.n_expert_used, c.n_expert, c.n_embd
        logits = self._bf16(p + "ffn_gate_inp.weight", mixed16, T)
        ids = torch.empty(T * k, dtype=torch.int32, device=r.dev)
        w = torch.empty(T * k, device=r.dev)
        ops.pf_route(logits, ids, w, T, E)
        sg_ = self._native(p + "ffn_gate_shexp.weight", mixed_h, T)
        su = self._native(p + "ffn_up_shexp.weight", mixed_h, T)
        sh16 = torch.empty(T, c.n_ff_shared, dtype=torch.float16, device=r.dev)
        ops.pf_swiglu_pair(sg_, su, sh16, T)
        shared = self._native(p + "ffn_down_shexp.weight", sh16, T)
        sgate = self._bf16(p + "ffn_gate_inp_shexp.weight", mixed16, T)
        bo = torch.empty(T, n, device=r.dev)
        self._mark("moe_experts" if self.fused[layer] else "moe_mmq" if self.mmq[layer] else "moe_fp16")
        if self.fused[layer]:
            N = T * k
            scratch = torch.empty(ops.pf_fused_group_bytes(N, E), dtype=torch.uint8, device=r.dev)
            slot, src = torch.empty(N, dtype=torch.int32, device=r.dev), torch.empty(N, dtype=torch.int32, device=r.dev)
            ops.pf_fused_group(ids, N, k, E, scratch, slot, src)
            xa = torch.empty(ops.pf_fused_act_bytes(T, n), dtype=torch.uint8, device=r.dev)
            ops.pf_quantize_act_native(mixed, T, n, xa)
            ha = torch.empty(ops.pf_fused_act_bytes(N, c.n_ff), dtype=torch.uint8, device=r.dev)
            dm = torch.empty(N, n, device=r.dev)
            ids_h = ids.cpu().numpy()
            self._note_routing(layer, ids_h)
            share = self._cpu_share_start(layer, ids_h, mixed, T)
            self._experts_fused(layer, ids_h, N, scratch, xa, src, ha, dm, share[3] if share else None)
            if share:
                self._cpu_share_finish(share, slot, dm)
            self._mark("moe_combine")
            ops.pf_moe_combine(dm, slot, w, shared, sgate, bo, T)
        else:  # MMQ, or FP16 GEMMs per expert (IQ1_M: no fused / MMQ kernel)
            N = T * k
            dm = torch.empty(N, n, device=r.dev)
            ids_h = ids.cpu().numpy()
            self._note_routing(layer, ids_h)
            share = None
            if self.mmq[layer]:
                share = self._cpu_share_start(layer, ids_h, mixed, T)
                slot = self._experts_mmq(layer, ids_h, mixed, dm, share[3] if share else None)
            else:
                slot = self._experts_fp16(layer, ids_h, mixed_h, dm)
            slot_d = torch.from_numpy(slot.astype(np.int32)).to(r.dev)
            if share:
                self._cpu_share_finish(share, slot_d, dm)
            self._mark("moe_combine")
            ops.pf_moe_combine(dm, slot_d, w, shared, sgate, bo, T)
        return bo
