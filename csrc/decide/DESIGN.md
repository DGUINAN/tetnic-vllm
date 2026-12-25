# decide: design (2026-10-12, draft)

Delivery: shared libraries consumed directly (libdecide.so with the C ABI below, plus a static libdecide.a); consumers link them, no vendored copies. Installed headers under include/decide/.


## DecisionContext: the unit of work (Daniel, 2026-10-12)
One C++ object per thing we make decisions about, owned by the library, created when the thing appears (a request at arrival; optionally per conversation/prefix and per sequence group) and freed with it. It is filled in as intelligence arrives and read when an event forces a decision.

**Fill phase (gathering).** During normal prompt handling the host code writes what it already knows: token counts, prompt features, tool-result markers, priority, seat, arrival time, prefix-hit length, live counters (acceptance rate so far, tokens generated). Cheap writes, no model call.
**Predict phase (at latency fences).** Wherever the system is waiting anyway, the host passes the context to the predictor (`ctx->predict(budget_us)`): the predictor runs classic models and/or an LLM-style classifier within the time it was given and writes predictions into the context (classes, probabilities, scores) with their provenance. Fences that exist in tetnic today: request waiting in the queue, between prefill chunks, during an H2D/D2H copy, GPU kernel in flight (CPU idle), spec-decode verify, host-tier transfers, an idle scheduler step, expert fetch latency (Flash-Next). A predict call must respect its budget and may do nothing; partial results are valid.
**Decide phase (events).** At a decision (preempt victim, admit, evict, page out, draft length, KV precision, chunk size...) the host reads fields it needs: `ctx->get(F_PAGEOUT_OK)` returns {value, confidence, age, source} or "absent". Absent, stale or low-confidence means the caller's hand rule. The decide call is a plain struct read: no locks, no model, no allocation.

**Ownership rule.** The context is passed by handle to exactly one writer at a time (host fill, or predictor), handed back at the fence end; readers at decision time take a snapshot-by-value of the fields they need. That avoids locking and makes a predict call that outlives its fence harmless (its result is dropped if the generation changed).

**Fields (typed, versioned, extensible).** Each field has an id, a value (float/enum/small array), confidence, a source tag (host, classic model k, LLM classifier j, hand rule), a timestamp and a generation. Examples: `F_WORKLOAD_CLASS` (probabilities over code/prose/agent/chat), `F_EXPECTED_OUT_TOKENS`, `F_P_RETURN` (will the conversation continue), `F_P_RESUME_SOON`, `F_EVICT_PRIORITY`, `F_PAGEOUT_OK`, `F_SPEC_DRAFTER` and `F_SPEC_LEN`, `F_KV_PRECISION`, `F_EXPERT_PRIOR` (a small vector for Flash-Next's starting expert set), `F_CHUNK_HINT`, plus a free-form feature area the classic models read.

**Sub-contexts.** A context can hold per-block or per-prefix children (KV block eviction needs per-block scores that derive from the request's context); children inherit the parent's fields and override them.

**Lifetime across events.** Preemption keeps the context (and records the event as an outcome); host-tier snapshot of a conversation may persist a compact copy so a returning conversation starts with its old predictions; finishing the request emits an outcome record (what happened to each prediction) to the log, which trains and calibrates the models.

**API shape (C++ with a C handle for the shared library):**
```cpp
namespace decide {
class DecisionContext {
 public:
  void note(Feature f, float v);                       // fill phase
  bool predict(Predictor&, uint32_t budget_us);        // at a fence; returns true if it finished
  std::optional<Answer> get(Field f) const;            // decide phase: {value, confidence, age, source}
  void outcome(Field f, float observed);               // feeds calibration/training
};
}  // extern "C" mirror: decide_ctx_new/note/predict/get/outcome/free
```
The hint table described earlier is the degenerate case of this (a context per subject); keep it only for subjects that have no request context (for example global expert residency).

## Two halves
**Fast side (hot path, in-process, lock-free reads).** A hint table keyed by (domain, subject): domain = preempt, admit, kv_block, host_page,
spec, expert, chunk...; subject = request id / block id / prefix hash / (layer, expert). A hint is a few fixed fields
(`float p`, `float score`, `u32 gen`, `u64 expires_ns`, `u8 kind`). `decide_get()` is a table lookup; it never blocks, never allocates, never calls a model.
If the hint is missing, expired or from a stale generation, the caller's **fallback rule** is used (the existing behaviour). A dead or slow model therefore cannot make
things worse than today.

**Slow side (off the hot path).** Asks questions when latency is free: prompt arrival, during prefill, between decode steps, an idle CPU core or spare stream.
A question is typed like the decision-model families: yes/no (`noul`), choice, score. Backends (plug-ins, none linked by default):
1. built-in tiny online models (decayed counts, Beta, 4-feature logistic; validated in tetnic-vllm tools/strata/policy_replay.py),
2. a client for a local llama.cpp server running a d1-style decision model (`/v1/systemone`, CPU or GPU),
3. user-supplied callbacks.
Answers become hints with an expiry. Calibration is checked continuously against outcomes (see Shadow).


## Two model families that cooperate (Daniel, 2026-10-12)
The library supports both, behind the same hint interface:
* **Classic models (fast):** compact decision trees / gradient-boosted tree ensembles (flat node arrays, no allocation, microseconds), linear/logistic models and the online counters. Inputs are the structured numbers we already have (counts, ages, sizes, queue depths). Cheap enough to run on or next to the hot path and to retrain online.
* **LLM-style classifiers / decision networks (slow, per prompt):** d1-omni-600M (Q8_0, about 7 ms for a short question on the 3060), Julia-1 (144M), d1-3B, run off-path via llama.cpp or a small runtime. Inputs are text (the prompt, a tool result, a description of the situation) plus typed questions. Outputs are calibrated probabilities.

How they inform each other:
1. **Neural -> classic (features and priors).** The per-prompt answers (workload class, "will this return", "long answer", expected length) become input features of the trees: `prior_*` slots in `decide_features`. A tree decides evict/admit per block or per step using the prompt-level prior plus live counters.
2. **Classic -> neural (state and gating).** Live statistics (recent hit rate, acceptance rate, queue pressure, the tree's own confidence) are rendered into the text state of the next neural question, and the neural model is asked only when the classic model is uncertain or the situation changed (generation bump), so the expensive model is spent where it helps.
3. **Neural as teacher (distillation).** Neural answers on logged situations are the labels used to train or refresh the trees offline; the tree is the cheap student that runs everywhere.
4. **Disagreement is a signal.** A large gap between the two on the same subject is logged and can force the hand-rule fallback or trigger a re-ask.
5. **Outcomes train both.** `decide_outcome()` feeds calibration for each backend separately, so we can see which family is better per domain and route accordingly (per-domain backend choice, with an ensemble option).

Backend kinds in the ABI: `DECIDE_TREE`, `DECIDE_LINEAR`, `DECIDE_ONLINE` (counters/logistic), `DECIDE_LLM_CLIENT` (llama.cpp `/v1/systemone` or in-process), `DECIDE_CALLBACK`. A decision domain is configured with an ordered list of backends and a combine rule (first-fresh, average, or "classic unless uncertain, then neural").

## C API sketch (stable ABI, plain C)
```c
typedef struct decide_ctx decide_ctx;
typedef enum { DECIDE_TREE, DECIDE_LINEAR, DECIDE_ONLINE, DECIDE_LLM_CLIENT, DECIDE_CALLBACK } decide_backend_kind;
typedef struct { float p; float score; uint32_t gen; uint8_t kind; uint8_t valid; } decide_hint;

decide_ctx* decide_open(const decide_config*);
void        decide_close(decide_ctx*);

// fast side
int  decide_get(decide_ctx*, uint16_t domain, uint64_t subject, decide_hint* out);   // 1 = fresh hint, 0 = use your fallback
void decide_outcome(decide_ctx*, uint16_t domain, uint64_t subject, float observed);  // feeds calibration + online models

// slow side
int  decide_ask(decide_ctx*, uint16_t domain, uint64_t subject, const decide_features*, uint32_t ttl_ms); // enqueue, returns at once
void decide_set_backend(decide_ctx*, uint16_t domain, const decide_backend*);
void decide_bump_generation(decide_ctx*, uint16_t domain);   // invalidate on a regime change
```
Threading: one writer thread per domain (the slow side), any number of lock-free readers. No exceptions across the ABI.

## Rules
* Fallback is the default; the model only ever overrides it with a fresh, calibrated hint above a confidence threshold.
* Every domain has a kill switch and a shadow mode (compute and log the hint, let the hand rule act).
* Hints expire; a regime change (new model, new workload) bumps the generation.
* Log (features, hint, hand-rule choice, observed outcome) in a compact binary format. That log is the dataset for replay and for any later training.
* Per-domain calibration tracked online (reliability bins); if calibration error exceeds a threshold the domain falls back automatically.

## First clients and experiments
1. Expert residency (Flash-Next, tetnic-vllm): `policy_replay.py` logistic as the first built-in model; next-layer prefetch features next.
2. Preempt victim / admission: request-length and resume prediction.
3. KV/prefix reuse probability for block eviction and host-tier admission.
4. Speculative decoding: per-prompt drafter and length.
Evaluation order: log -> offline replay -> shadow -> live behind a knob (the same discipline as the C++ KV core).

## Open
* Name: "decide" is a working name; "Prostetnic/tetnic" names are reserved for Daniel's features, so it stays neutral. Location: csrc/decide/ in tetnic-vllm (Daniel, 2026-10-12); moving it to its own repo is a later decision.
* Whether the d1 weights (licence lfm1.0, unread) may be redistributed with a consumer; default: separate download.
* Python binding (thin, optional) and a Rust/Vulkan consumer path for amd5900.

## Expert-adaptation inputs (Daniel, 10-12)
The adaptive expert model must not rely on the prompt token-frequency profile alone. Inputs, all learned online ("always hot"):
1. prompt token-frequency vector (raw, no stop-token stripping), as before;
2. the list of the most recent experts per layer, in ORDER (lag-1, lag-2, ... rounds back), not just decayed counts;
3. the current expert(s): what the layers already routed this round (layer l-1 -> layer l).
Plan: sparse successor tables per layer (lag-1 and lag-2: "after experts A at lag k, expert B follows") feed extra logistic features
(seq1, seq2, cur) next to the two decayed counters; evaluated prequentially on the five decode traces vs the current 4-feature model.
