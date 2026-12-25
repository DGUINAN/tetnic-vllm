# Recipe: `vllm/v1/core/sched/token_clip.py`

| | |
|---|---|
| **Status** | **packed** (lookahead, scheduled-token budget, **draft pad -1**). |
| **Gift** | **vLLM** |
| **Python** | `vllm/v1/core/sched/token_clip.py`. Callers: `scheduler.py` `_reserve_prefill_lookahead`, running/waiting token take. |
| **C++** | `vllm_kv_cache.clip_prefill_lookahead` + `clip_scheduled_tokens` (same sidecar; CompositeExplicitAutograd). |
| **Oracle** | `clip_prefill_lookahead_python` / `clip_scheduled_tokens_python` |
| **Kill switch** | `VLLM_TOKEN_CLIP_CPP=0`. `VLLM_TOKEN_CLIP_CHECK=1`. |
| **Build** | `bash ~/.grok/long-running-background-tasks/build_kv_cache_pages.sh` |
| **Tests** | `~/venvs/vllm-main-1cat/bin/python tests_lab/test_token_clip.py` |

## Intent

Never end a prefill chunk inside the MTP lookahead window. Remaining
tokens in `(0, lookahead)` would make multi-module drafters fall back
to sampled drafts and pollute trailing KV. Either finish the prefill
or leave `lookahead` tokens. Eagle (`lookahead<=1`) is a no-op.

Never take more tokens this step than the token/input budget or the
room left in `max_model_len` after computed and the sampled-token
reserve. Python `min()` of those can go **negative**; a negative
`num_scheduled_tokens` crashes the runner. Result is `max(0, n)`.
`long_prefill_threshold` 0 means no cap. Do not fold mamba-align or
encoder caps into this op. `schedule()` stays Python.

## When main updates this Python

- **Extend C++** if the remaining-vs-lookahead rule or the budget/table-room take changes.
- **Stay Python** for Request field gathering, spec padding policy, "chunked off → break", encoder caps, mamba-align, `schedule()` loop.
- **Extend C++** if unused/stale spec draft rows change sentinel. Pad is **-1**; vocab 0 is live. Worker copier must not zero-fill.

## Invariants

- All counts `>= 0`.
- `remaining = num_tokens - computed - num_new`.
- If `0 < remaining < lookahead`: `num_new -= lookahead - remaining`.
- Result `max(num_new, 0)`.
- `clip_scheduled_tokens`: all counts `>= 0`. `n = remaining`, optional
  threshold, `min(token_budget, input_budget - draft_slots)`,
  `max_model_len - computed - sampled_reserve`, then `max(0, n)`.
- Spec draft pad is **-1**. Vocab 0 is a live token. `draft_pad()` CHECKs
  pad != 0. Scheduler already pads invalid spec with -1.

## Complexities / traps

- No tensor arguments → `CompositeExplicitAutograd`, not CPU kernel.

## Main pulls

| When | main SHA | Delta | Decision |
|---|---|---|---|
| 2026-09-18 | `f730a93` | `_reserve_prefill_lookahead` | packed |
| 2026-09-19 | `f730a93` | running/waiting `min(budget, table room)` | packed `clip_scheduled_tokens`; negative table room → 0 |
| 2026-09-19 | `f730a93` | worker stale-draft CPU fill `= 0` | packed `draft_pad` = -1; vocab 0 is live |

## Do not

- Unique-fill.
