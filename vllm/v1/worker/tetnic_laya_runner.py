# SPDX-License-Identifier: Apache-2.0
"""A real Laya runner behind the tetnic IPC door.

Configure on the engine:
    VLLM_TETNIC_LAYA_RUNNER=vllm.v1.worker.tetnic_laya_runner:LayaRunner
    VLLM_TETNIC_LAYA_WEIGHTS=/opt/model-data/laya
    VLLM_TETNIC_LAYA_CHECKPOINTS=typed-decisions,multilingual   # all loaded at engine start (first = default)
    (the estimate defaults below were measured on amd5900; re-measure on another box)
    VLLM_TETNIC_LAYA_MAX_PAUSE_MS=600                           # absolute cap; see the estimate below

Why this file exists: the door reported ``model_absent`` forever because no runner was configured, and a
directory of weights on a path is not a runner. This loads them in-process, in the worker's device context,
and answers. (Prax, 2026-11-08; checkpoints / estimate / truncation: Claude, 2026-11-09.)

Knobs (all optional):
    VLLM_TETNIC_LAYA_CHECKPOINTS   comma list of checkpoints to load; "root" = the English checkpoint at the top of
                                   the weights dir. Default: VLLM_TETNIC_LAYA_CHECKPOINT (default typed-decisions).
                                   The first one is the default for requests that do not name a checkpoint.
    VLLM_TETNIC_LAYA_MAX_LEN       sequence length per call: "1024" for all, or "multilingual:2048,typed-decisions:1024".
                                   Default: each checkpoint's own config (root 512, typed-decisions 1024,
                                   multilingual 1024 -- its 8,192 is opt-in, and time grows with length, see below).
    VLLM_TETNIC_LAYA_EST_TABLE     the round-time estimate per checkpoint, measured: "ckpt:tokens=ms,tokens=ms;ckpt:...",
                                   for a 3-choice question. A state of N tokens takes the value of the first point at
                                   or above N (never below a measured time); past the last point, linear from it.
    VLLM_TETNIC_LAYA_EST_MS_PER_CHOICE  added per choice above 3: "ckpt:ms;..." or one number for all.
                                   Defaults: measured on amd5900 (CPU, 2026-11-09, prod idle) x 1.25. Roughly
                                   typed-decisions 130 ms + 1.8 ms/state token, multilingual 30 ms + 0.6 ms/token;
                                   load from other processes can double it. Re-measure per box.
    VLLM_TETNIC_LAYA_MODEL_MIB     memory a round needs (default 1024)
    VLLM_TETNIC_LAYA_BACKEND       inline (default: tetnic_laya_model, no laya package) | package (laya.load,
                                   comparison only; needs laya installed)

Honesty notes, because the door's whole contract is that a number must mean something:

* The estimate is per request. A fixed est_ms (the first version had 200) let a long state pause the engine for
  seconds against a ~300 ms ceiling, and the round only noticed afterwards. The round now asks ``estimate_ms`` and
  refuses with ``too_slow`` BEFORE the pause.
* ``fits`` says, before the pause, whether the state will be cut to fit ``max_len``. The round refuses a state that
  would be truncated (``truncated``) unless VLLM_TETNIC_LAYA_ALLOW_TRUNCATED=1: an answer about part of a state is an
  answer to a different question, the same reason choices are rejected rather than truncated.
* Upstream reports the shipped checkpoints as over-confident until a temperature is refitted on the consumer's own
  data. Scores are returned as-is and ``confidence`` (margin-based, AUROC 0.77 upstream) is passed through, not
  ``act_probability`` (AUROC 0.30).
* The English-trained checkpoints are reported confidently WRONG on non-Latin scripts (Khmer: 0.000 accuracy at
  0.952 confidence), so the caller names ``multilingual`` for such content; a score cannot reveal it afterwards.
"""
import os
import time

from vllm.v1.worker import tetnic_laya_model as _lm

# Laya runs from the in-tree model (tetnic_laya_model: local weights, torch + transformers, no `laya` package;
# Daniel 2026-11-09). "package" keeps the old laya.load path reachable for comparison only; it imports the package
# lazily, so the default path never needs it installed.
BACKEND = os.environ.get("VLLM_TETNIC_LAYA_BACKEND", "inline").strip().lower()

DEFAULT_CHECKPOINT = os.environ.get("VLLM_TETNIC_LAYA_CHECKPOINT", "typed-decisions")
_QUESTION_NAME = "choice"


def _checkpoint_list() -> list:
    raw = os.environ.get("VLLM_TETNIC_LAYA_CHECKPOINTS", "").strip()
    names = [n.strip() for n in raw.split(",") if n.strip()] if raw else [DEFAULT_CHECKPOINT]
    return list(dict.fromkeys(names))  # order kept, duplicates dropped


# Measured on amd5900 2026-11-09 (CPU, 3 choices, max of 3 runs, prod idle) x 1.25: typed-decisions 14/37/103/198/
# 306/434/499/734/991 tokens = 142/179/264/398/572/795/893/1330/1772 ms; multilingual 13/35/96/187/289/410/471/693/936
# = 43/53/80/129/189/259/299/439/598 ms. With prod busy the same calls took up to 2x (499 tok: 1737 ms) - the margin
# covers some of that; the engine is paused during a real round, other processes are not.
_EST_TABLE_DEFAULT = ("typed-decisions:14=180,37=225,70=275,103=330,135=385,198=500,252=605,306=715,372=860,434=995,"
                      "499=1120,606=1360,734=1665,863=1930,991=2215;"
                      "multilingual:13=55,35=65,66=85,96=100,127=120,187=160,237=200,289=235,351=275,410=325,"
                      "471=375,572=440,693=550,814=655,936=750;"
                      "root:14=180,37=225,70=275,103=330,135=385,198=500,252=605,306=715,372=860,434=995,499=1120")
# per choice above 3 (short state, 3 -> 20 choices: typed-decisions +70 ms, multilingual +38 ms), x 1.25
_EST_PER_CHOICE_DEFAULT = "typed-decisions:5;multilingual:3;root:5"


def _per_checkpoint(raw: str) -> dict:
    out = {}
    for part in raw.split(";"):
        name, _, val = part.partition(":")
        if name.strip() and val.strip():
            out[name.strip()] = val.strip()
    return out


def _est_tables() -> dict:
    tables = {}
    for name, pts in _per_checkpoint(os.environ.get("VLLM_TETNIC_LAYA_EST_TABLE", _EST_TABLE_DEFAULT)).items():
        tables[name] = sorted((int(t), float(ms)) for t, _, ms in (p.partition("=") for p in pts.split(",")))
    return tables


def _est_per_choice() -> dict:
    raw = os.environ.get("VLLM_TETNIC_LAYA_EST_MS_PER_CHOICE", _EST_PER_CHOICE_DEFAULT).strip()
    if ":" not in raw:
        return {"*": float(raw)}
    return {k: float(v) for k, v in _per_checkpoint(raw).items()}


def _step_up(table, tokens: int) -> float:
    for t, ms in table:
        if tokens <= t:
            return ms
    (t1, m1), (t2, m2) = (table[-2], table[-1]) if len(table) > 1 else ((0, 0.0), table[-1])
    return m2 + max(0.0, (m2 - m1) / max(1, t2 - t1)) * (tokens - t2)


def _max_len_overrides(names) -> dict:
    raw = os.environ.get("VLLM_TETNIC_LAYA_MAX_LEN", "").strip()
    if not raw:
        return {}
    if ":" not in raw:
        return {n: int(raw) for n in names}
    out = {}
    for part in raw.split(","):
        name, _, val = part.partition(":")
        if name.strip() and val.strip():
            out[name.strip()] = int(val)
    return out


class LayaRunner:
    """Real classifier: loads Laya checkpoints at construction and answers one choice question per round."""

    real = True

    def __init__(self, weights_dir=None):
        if BACKEND not in ("inline", "package"):
            raise RuntimeError("VLLM_TETNIC_LAYA_BACKEND must be inline or package, got %r" % (BACKEND,))
        if not weights_dir or not os.path.isdir(weights_dir):
            raise RuntimeError("Laya weights directory not found: %r" % (weights_dir,))
        self.checkpoints = _checkpoint_list()
        self.default_checkpoint = self.checkpoints[0]
        overrides = _max_len_overrides(self.checkpoints)
        self._agents, self._max_len, self._head_max_len, self.load_ms = {}, {}, {}, {}
        for name in self.checkpoints:  # all at once: a load inside a request would stall the engine for seconds
            t0 = time.perf_counter()
            ckpt_dir = weights_dir if name in ("", "english", "root") else os.path.join(weights_dir, name)
            if BACKEND == "package":
                from laya import load as _laya_load  # noqa: PLC0415 (comparison path only)
                agent = _laya_load(ckpt_dir)
            else:
                agent = _lm.LayaModel(ckpt_dir)
            self._agents[name] = agent
            cfg = getattr(agent, "cfg", {}) or {}
            self._max_len[name] = int(overrides.get(name, cfg.get("max_len", 512)))
            self._head_max_len[name] = int(cfg.get("head_max_len", 192))
            self.load_ms[name] = round((time.perf_counter() - t0) * 1000, 1)
        self.vram_bytes = int(float(os.environ.get("VLLM_TETNIC_LAYA_MODEL_MIB", "1024")) * 1048576)
        tables, per_choice = _est_tables(), _est_per_choice()
        missing = [n for n in self.checkpoints if n not in tables]
        if missing:  # an estimate we cannot back with a measurement is refused, not guessed
            raise RuntimeError("no VLLM_TETNIC_LAYA_EST_TABLE entry for checkpoint(s) %s" % ", ".join(missing))
        self._est_table = {n: tables[n] for n in self.checkpoints}
        self._est_per_choice = {n: per_choice.get(n, per_choice.get("*", 5.0)) for n in self.checkpoints}
        # kept for callers that read a single number: the default checkpoint, 3 choices, a short state
        self.est_ms = self._est_table[self.default_checkpoint][0][1]

    # ------------------------------------------------------------------ helpers (no forward pass; ms at most)
    def _name(self, checkpoint):
        name = self.default_checkpoint if checkpoint in (None, "") else checkpoint
        if name not in self._agents:
            raise ValueError("checkpoint %r is not loaded (loaded: %s)" % (name, ", ".join(self.checkpoints)))
        return name

    @staticmethod
    def _question(choices, choice_criteria):
        return {"type": "choice", "instructions": choice_criteria or "Which option best fits the state?",
                "criteria": list(choices)}

    @staticmethod
    def _state(context_state):
        return {"document": context_state if isinstance(context_state, str) else str(context_state)}

    def measure(self, context_state, choices, choice_criteria=None, checkpoint=None) -> dict:
        """Before a round: the checkpoint, its state room, the state's tokens, whether it fits, the time estimate."""
        name = self._name(checkpoint)
        agent = self._agents[name]
        q = _lm.to_internal(self._question(choices, choice_criteria))
        room = _lm.state_room(agent.tok, q, self._max_len[name], self._head_max_len[name])
        _, _, distinct = _lm.build_head(agent.tok, q, self._head_max_len[name])
        text = _lm.serialize_state(self._state(context_state))
        tokens = len(agent.tok(text, add_special_tokens=False)["input_ids"])
        est = _step_up(self._est_table[name], min(tokens, room)) + \
            self._est_per_choice[name] * max(0, len(choices) - 3)
        return {"checkpoint": name, "state_tokens": tokens, "state_room": room, "fits": tokens <= room,
                "options": len(choices), "options_distinct": distinct,
                "est_ms": round(est, 1), "max_len": self._max_len[name]}

    def estimate_ms(self, context_state, choices, choice_criteria=None, checkpoint=None) -> float:
        return self.measure(context_state, choices, choice_criteria, checkpoint)["est_ms"]

    def describe(self) -> dict:
        """For capabilities: what is loaded and how much state each checkpoint reads."""
        return {"checkpoints": self.checkpoints, "default_checkpoint": self.default_checkpoint,
                "max_len": dict(self._max_len), "head_max_len": dict(self._head_max_len),
                "load_ms": dict(self.load_ms),
                "estimate": {"table_tokens_ms": {n: t for n, t in self._est_table.items()},
                             "ms_per_choice_over_3": dict(self._est_per_choice)}}

    # ------------------------------------------------------------------ the round
    def warm(self, device):
        """Pay first-predict cost at start-up rather than inside the first paused round, for every checkpoint."""
        for agent in self._agents.values():
            try:
                if isinstance(agent, _lm.LayaModel):
                    agent.decide({"document": "warm"}, {"type": "choice", "instructions": "warm",
                                                        "criteria": ["a", "b"]}, 64, 32)
                    continue
                agent.predict({"document": "warm"},
                              {_QUESTION_NAME: {"type": "choice", "instructions": "warm", "criteria": ["a", "b"]}})
            except Exception:
                pass  # warm-up is best effort; a real round reports its own failures

    def decide(self, context_state, choices, choice_criteria, device, workspace=None, checkpoint=None):
        name = self._name(checkpoint)
        agent = self._agents[name]
        criteria = list(choices)
        t0 = time.perf_counter()
        if isinstance(agent, _lm.LayaModel):
            ans = agent.decide(self._state(context_state), self._question(criteria, choice_criteria),
                               self._max_len[name], self._head_max_len[name])
            res = {"answers": {_QUESTION_NAME: ans},
                   "usage": {"truncated": ans["truncated"], "state_tokens_dropped": ans["state_tokens_dropped"]}}
        else:
            res = agent.predict(self._state(context_state), {_QUESTION_NAME: self._question(criteria, choice_criteria)},
                            max_len=self._max_len[name], head_max_len=self._head_max_len[name])
        ans = (res.get("answers") or {}).get(_QUESTION_NAME) or {}
        probs = ans.get("probabilities") or {}
        scores = [float(probs.get(c, 0.0)) for c in criteria]
        picked = ans.get("choice")
        try:
            index = criteria.index(picked)
        except ValueError:
            index = max(range(len(scores)), key=scores.__getitem__) if scores else None
        if index is None:
            # Raise rather than return index 0: a fabricated default answer is the failure the door
            # exists to prevent. The engine turns this into a refusal with a code.
            raise RuntimeError("laya returned no selectable answer")
        usage = res.get("usage") or {}
        return {
            "index": int(index),
            "choice": criteria[index],
            "scores": scores,
            # answer_confidence = max(p) is the gate (what a temperature is fitted to); confidence = 1 - H(p)/log k is
            # the spread, on a scale that moves with the option count -- not a gate. act_probability is never sent.
            "answer_confidence": ans.get("answer_confidence"),
            "confidence": ans.get("confidence"),
            "gate_on": "answer_confidence",
            # which temperature the answer got: "fitted" (the author's), "clamped" (author's value out of [0.5, 5],
            # e.g. typed-decisions choice:11+ = 0.1006) or "none" (multilingual ships none). Only "fitted" carries
            # the author's calibration, and nobody has validated that on our traffic yet.
            "temperature": ans.get("temperature"),
            "temperature_value": ans.get("temperature_value"),
            "checkpoint": name,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            "truncated": bool(usage.get("truncated")),
            "state_tokens_dropped": int(usage.get("state_tokens_dropped") or 0),
        }
