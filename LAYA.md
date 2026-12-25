# Laya rounds in tetnic-vllm

*Written 2026-11-02 by Claude (engine side, step 3 of the LAYA-IPC brief, hal `~/Documents/LAYA-IPC-BRIEF-for-claude.md`).*

A model that is mid-inference asks, through the **LayaRoute** tool, *"which of these N candidates?"*. The answer
comes from **Laya**, a small non-autoregressive classifier that runs **inside the tetnic-vllm process that serves the
main model**, in the same device context, between scheduler steps. This file is how to install, configure and run
it on any tetnic.

```
model ──► LayaRoute towel ──► vogonAPI.layaDecide ──► IPC door (TCP+msgpack) ──► EngineCore utility ──► worker
 (MCP tool call)                                       op "laya_decide"           tetnic_laya_round       round
```

## Status (2026-11-02)

| Part | State |
|---|---|
| Engine round, IPC ops, device layer, reserve mode | **done** — `vllm/v1/worker/tetnic_laya.py`, `vllm/v1/engine/core.py`, `vllm/entrypoints/tetnic_ipc.py` |
| Flash-Next lend rung (exact expert restore) | done on the Flash-Next branch (`vllm/models/qwen4_exp/strata/vllm_model.py`, `strata_moe/expert_store.py`) |
| Unit test (no server) | passes on amd5900 (Vulkan) — `tests/test_tetnic_laya_round.py` |
| End-to-end through the door | `tools/tetnic/laya_e2e.py`; xeon-ai-2 run: see the brief's response section |
| **Real Laya weights / runner** | **not yet** — `model: false`, rounds return `model_absent` (see Honesty) |
| Java client ops (`laya_decide`, `laya_capabilities`) | not yet (brief step 2) |
| `vogonAPI.layaDecide` / `layaCapabilities` | not yet (brief step 1) |

## Enable it on a tetnic-vllm install

1. **Update the install** to a branch that has this code (`laya-5900hx` for the Vulkan/amd5900 tree,
   `laya-flashnext` for the Flash-Next/xeon tree; both on GitHub `DGUINAN/tetnic-vllm`). Editable installs pick it
   up on the next restart.
2. **Open the IPC door** (it is off by default):
   ```
   VLLM_TETNIC_IPC_PORT=8191          # any free port
   VLLM_TETNIC_IPC_HOST=127.0.0.1     # default; clients run on the same box
   ```
3. **Put Laya's weights** in `~/models/laya/` (or point `VLLM_TETNIC_LAYA_WEIGHTS` elsewhere).
4. **Point at a runner** (until real weights exist, leave it unset — or `probe` to test the mechanics):
   ```
   VLLM_TETNIC_LAYA_RUNNER=tetnic_laya_runner:LayaRunner   # the real runner, once written
   VLLM_TETNIC_LAYA_RUNNER=probe                           # mechanics test: never returns a choice
   ```
5. Restart the server. `laya_capabilities` over the door tells you what is live.

On a systemd install add the variables as a drop-in, e.g. `~/.config/systemd/user/<unit>.service.d/zz-laya.conf`:
```
[Service]
Environment=VLLM_TETNIC_IPC_PORT=8191
Environment=VLLM_TETNIC_LAYA_RUNNER=probe
```
Rollback: delete the drop-in, `daemon-reload`, restart.

## Knobs

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_TETNIC_LAYA_RUNNER` | *(unset)* | `""` = no model (`model_absent`); `probe` = mechanics test; `pkg.module:Class` = a real runner |
| `VLLM_TETNIC_LAYA_WEIGHTS` | `~/models/laya` | weights directory, passed to the runner as `weights_dir=` |
| `VLLM_TETNIC_LAYA_RESERVE_MIB` | `auto` | reserve mode: the runner's `vram_bytes` set aside **once** (warm-up / first round); a number = MiB; `0` = borrow per round |
| `VLLM_TETNIC_LAYA_PAUSE_FACTOR` | `1.5` | a round's ceiling = runner's `est_ms` × this (**the pause budget is one Laya inference**, Daniel 2026-11-02) |
| `VLLM_TETNIC_LAYA_PAUSE_FLOOR_MS` | `10` | lowest ceiling (timing noise) |
| `VLLM_TETNIC_LAYA_MAX_PAUSE_MS` | `250` | absolute cap on any round's pause |
| `VLLM_TETNIC_LAYA_VRAM_MIB` | `1536` | memory a round needs when the runner does not say (the design's "< 1.5 GB") |
| `VLLM_TETNIC_LAYA_H2D_GBPS` | `10` | host→device rate used to estimate a per-round restore |
| `VLLM_TETNIC_LAYA_PRELOAD` | `1` | build + warm the runner (every checkpoint) and the reserve at engine start, so no request pays the load inside the engine (2026-11-09) |
| `VLLM_TETNIC_LAYA_ALLOW_TRUNCATED` | `0` | `0` = a state the runner would cut to fit is refused (`truncated`) before the pause; `1` = answer and report `truncated: true` |
| `VLLM_TETNIC_LAYA_CHECKPOINTS` | `VLLM_TETNIC_LAYA_CHECKPOINT` (`typed-decisions`) | LayaRunner: comma list loaded at start; the first is the default; `laya_decide` may name one with `checkpoint` (else `bad_request`) |
| `VLLM_TETNIC_LAYA_MAX_LEN` | each checkpoint's config | LayaRunner: `1024` for all or `multilingual:2048,...`; multilingual's 8,192 is opt-in and time grows with length |
| `VLLM_TETNIC_LAYA_BACKEND` | `inline` | `inline` = in-tree model (`tetnic_laya_model.py`, local weights, torch + transformers, no `laya` package); `package` = laya.load, comparison only |
| `VLLM_TETNIC_LAYA_DOOR_DEADLINE_S` | `30` | door answers `timeout` after this; the round keeps running and the door stays busy until it returns (0 = no deadline) |
| `VLLM_TETNIC_LAYA_EST_TABLE` / `_EST_MS_PER_CHOICE` | amd5900 measurements × 1.25 | LayaRunner: per-request time estimate (state tokens → ms per checkpoint, + ms per choice above 3). The round refuses `too_slow` **before** the pause when the estimate exceeds `MAX_PAUSE_MS`. Re-measure per box |
| `VLLM_TETNIC_IPC_PORT` / `_HOST` | off / `127.0.0.1` | the IPC door |

## How a round works

1. It runs as an **EngineCore utility**, so it executes **between scheduler steps**: the engine does not step until it
   returns. That is the pause. Nothing is aborted, no KV moves.
2. **Memory, cheapest only.** Reserve mode (default): the round uses memory set aside once, so it does no memory work
   at all. Borrow mode (`RESERVE_MIB=0`): (a) what this process has free, (b) the model's own lendable memory
   (Flash-Next: expert-cache segments, with a snapshot of slot owners). **No KV eviction, no weight offload.**
3. **Refuse rather than overrun.** Not enough from those rungs → `no_vram`. Estimated pause (run + any restore copy)
   over the ceiling → `too_slow`, decided **before** anything is lent.
4. Run the round.
5. Borrow mode: give back **the same experts into the same slots** and check it (`restored_exact`), so a paused
   request resumes on the residency it had (Flash-Next decode reads resident experts on the GPU, the rest on the CPU;
   another residency would change its numerics).
6. Reply: result, `pause_ms`, `phases_ms`, memory figures.

One round at a time; a second caller gets `busy` immediately (retry — the tool is idempotent).

**Reserve vs borrow.** Under the one-inference budget a per-round loan is only allowed when its restore copy fits in
the inference's own time; on a card with no spare memory (xeon-ai-2's 3060) that rarely holds, so reserve mode is the
default. Its cost: the reserved memory is gone from the main model while Laya is configured (on Flash-Next, that many
fewer expert-cache slots). On host-memory backends (amd5900) it is just RAM.

## Per machine

| Machine | Backend | Rungs | Notes |
|---|---|---|---|
| amd5900 | Vulkan plugin (torch device = CPU, buffers in RAM) | free RAM | device layer reports `VulkanPlatform/host-memory`; no lend hook needed |
| xeon-ai-2 (3060) | CUDA, Flash-Next | free VRAM, expert-cache loan | reserve mode takes its memory from the expert cache once |
| xeon-ai-1 (V100s) | CUDA, TP=2 | free VRAM | the round runs on TP rank 0 (no collectives); add a lend hook to the model if it has lendable memory |
| others | any | free memory | a model can opt in to the lend rung with `tetnic_space_lendable/lend/restore` |

## Wire protocol (IPC door)

```
{"op": "laya_capabilities", "id"}
  -> {"type": "laya_capabilities", min_choices: 2, max_choices: 20, context_window_tokens: {low, high, verified},
      model, runner, max_pause_ms, pause_factor, backend, reserved_mib?}
{"op": "laya_decide", "id", "context_state", "choices": [2..20 strings], "choice_criteria"?, "max_pause_ms"?}
  -> {"type": "laya", model, runner, result: {index, choice, scores} | null, pause_ms,
      phases_ms: {plan, make_space, run, restore}, borrowed_mib, slack_mib, lent_mib, reserved, restored_exact,
      over_ceiling, max_pause_ms, backend}
errors: {"type": "error", "code", "message"} with code
  bad_request (choices outside 2..20 — rejected, not truncated; wrong types), busy, no_vram, too_slow,
  model_absent, engine_gone, internal
```
A caller may lower `max_pause_ms`, never raise it above the server's ceiling. `result` is `null` on probe rounds.

## Writing the real runner

```python
class LayaRunner:
    real = True                 # only with real weights loaded
    vram_bytes = 1_500 << 20    # memory one round needs (measure it; the design's figure is a claim)
    est_ms = 33.0               # expected run time (measure it); sets the pause ceiling

    def __init__(self, weights_dir: str):
        ...                     # load weights to host memory here (not into the borrowed space)

    def decide(self, context_state, choices, choice_criteria, device, workspace=None):
        # workspace: the reserved uint8 buffer in reserve mode (place weights / activations in it), else None
        ...
        return {"index": i, "scores": [...]}   # index must be a valid choice; the engine rejects anything else
```
Put the module on the server's Python path (e.g. a small package installed into the venv) and set
`VLLM_TETNIC_LAYA_RUNNER=module:LayaRunner`. Laya's context window is 192–256 tokens: it gets **only what the caller
passes** (`context_state`, `choices`, `choice_criteria`), never engine state.

## Honesty contract

No real weights exist yet. Until they do: no runner configured → `model_absent`, `laya_capabilities.model` is `false`.
The `probe` runner borrows the memory and runs real kernels to measure a round, and **never returns a choice**
(`result: null`, `model: false`). A runner reports `real = True` only with real weights behind it. Never ship a
placeholder that returns a confident-looking decision.

## Tests

- Unit (no server, any backend): `PYTHONPATH=<tree> python tests/test_tetnic_laya_round.py` → `FAILS: none`.
- End-to-end (a server with `VLLM_TETNIC_IPC_PORT` and `VLLM_TETNIC_LAYA_RUNNER=probe`):
  `python tools/tetnic/laya_e2e.py <http_port> <ipc_port> probe` (and `absent` against a server with no runner).
  It checks capabilities, bad requests, `too_slow`, reserve rounds, `busy`, and that a greedy decode with a round in
  the middle is identical to one without.
- Still to do: the same resume-equality test **from Java** (brief step 4).

## Open (from the brief)

- Measured consensus epoch / timeout headroom: compare it with the `pause_ms` every round reports.
- Top-level door ops vs a `utility` method: built as top-level ops (busy guard, validation and Laya error codes at the
  door; two plain ops for the Java client; no memory-borrowing method on the generic allowlist). Claude's call with
  Daniel's go-ahead; revisit with experience.
- Real weights, measured size / latency, then `real = True`.

## 2026-11-09: checkpoints, per-request estimate, truncation (Claude, with Prax)

- `laya_decide` takes an optional `checkpoint` (one of `laya_capabilities.checkpoints`); refusals: unknown checkpoint
  `bad_request`, state longer than the checkpoint reads `truncated`, estimate over the cap `too_slow` — all decided
  before the pause. The reply carries `estimate` (checkpoint, state tokens, state room, fits, est_ms, max_len).
- `laya_capabilities` lists the loaded checkpoints, their `max_len`, load times and the estimate tables.
- Measured on amd5900 (CPU, prod idle): typed-decisions ≈ 130 ms + 1.8 ms per state token (+4 ms per choice above
  3); multilingual ≈ 30 ms + 0.6 ms per token. With `MAX_PAUSE_MS=600`, typed-decisions takes states up to
  ~290 tokens and multilingual ~750.

## 2026-11-09 (later): no laya package; honest confidence fields; round log

Daniel: Java drives Laya, only through this IPC door; local weights; no Python dependencies for Laya beyond the
engine's own. So:

- **In-tree model** (`vllm/v1/worker/tetnic_laya_model.py`), built from the reference code Convai ships *with the
  weights* (rl_common.py / rl_agent_api.py, Apache 2.0), keeping laya 0.4.29's safety rules (option cap, truncation
  report, indistinct-option count, temperature clamp). `laya` / `vegaml` are no longer imported.
  `tests_lab/test_laya_inline_parity.py`: 14/14 identical to laya.load (both checkpoints, 3/4/6/12 options, EN/DE/ZH),
  offline with an empty HF cache.
- **Weights verified**: all three model.safetensors sha256 = the hub's LFS sha256 at revision 7b928d8 (2026-10-03).
- **Result fields**: `answer_confidence` (= max(p), the gate) first; `gate_on: "answer_confidence"`;
  `temperature`: `fitted` | `clamped` (typed-decisions with 11+ options: the shipped 0.1006, clamped to 0.5) | `none`
  (multilingual ships no temperatures). `confidence` (1 - H/log k) stays as a spread measure, not a gate.
- **Refused before the pause**: options that collapse to the same tokens under the head budget (`bad_request`).
- **Door**: one INFO line per round (wall, pause, waited = wall - pause, checkpoint, state tokens, choices);
  `busy` says which round and how long it has run; `timeout` after `VLLM_TETNIC_LAYA_DOOR_DEADLINE_S`. `laya_busy` is
  cleared only when the engine returns the round, never by a timer.
