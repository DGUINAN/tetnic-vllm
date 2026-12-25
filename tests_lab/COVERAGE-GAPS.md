# KV core parity-gate coverage gaps

## Scope and verification base

The paired gate compares a Python-manager oracle with the C++ core using
`VLLM_KV_CORE=1 VLLM_KV_CORE_TABLES=1`. The branch is rebased onto Marvin's
`marvin/upstream-1219-v2` tip `43b274505a` (which contains the required
`d7a5c800b8`). The final verification tip is `f99acd8f06`; the production tree
used for the fresh ai-2 `_kv_core_C` build was `9af1113922`, and the final
commit changes only the test harness. The exact full `40 x 300` gate passes at
`f99acd8f06`. A successful full tight-pool resume is **not** claimed.

## Deterministic coverage

`tests_lab/test_kv_core_tables.py` includes manager-level cases for partial
hits, CoW copies, retired-state reclamation, and partial-tail finalization.
The deterministic partial-hit case uses seed `0`, a 29-token producer and a
49-token sibling: it reaches a 24-token partial hit, four CoW copies, and three
producer partial-tail offloads. These are manager-level checks, not proof of
scheduler/connector producer reachability.

The tight-pool case is:

- seed `0`, `case=29+20`, `blocks=13`, `preempt_full=True`;
- decode refusal at step `143` with `free 3`, `need 4`;
- preemption and a subsequent resume lookup/allocation.

At resume the measured state is `computed=192`, `num_in_flight_tokens=0`, and
`num_tokens=193`; freeing the preempted request changes the shared pool from
`free 3` to `free 12`. The lookup returns per-group hit lengths `[6,6,6,6]`,
but every returned non-null block has `ref_cnt=0`; admission therefore needs
13 blocks against 12 free non-null blocks. An explicit-touch diagnostic changes
the nine non-null refs to 1 and free to 3, then admission becomes
`[1,1,1,1,0] = 4`; both implementations still refuse. Nine referenced hits plus
four new blocks require 13 physical blocks, exceeding the 12 usable non-null
blocks. A split prefix-adoption/decode diagnostic also leaves free `3` and
still needs four for the following token. At `blocks=14`, the same boundary is
`free 13`, `need 14`. Thus the earlier derived 'needs 4 against 12 free'
success model was not a valid scheduler-shaped transition.

The final harness treats `out is None` as an expected capacity refusal only
after the paired call has established that both implementations returned
`None`. For each pool it asserts `last_refusal_needs[id(pool)] ==
pool.num_gpu_blocks` and `free == pool.num_gpu_blocks - 1`, then marks the
request preempted, frees both sides, compares state, and checks for leaks and
handle leaks. This is a scheduler waiting/refusal case, not a successful
resume. The reason for changing the old must-succeed assertion is the measured
capacity boundary above; production accounting was not changed.

Final targeted log: `/opt/scratch/zaphod-actual-tight.log` on ai-2
(`ACTUAL_RESULT 153`, exit `0`). The earlier red logs at `9af1113922` are
historical pre-fix evidence, not the final result.

## Planted preemption/resume fault

`KV_MUT=preempt_free` plants a core-side leak by skipping the core request free
while the Python request is freed. On final tip `f99acd8f06`, the unmutated
baseline exits `0` with `153` paired ops, while the mutation exits `1` at:

```text
deterministic partial-hit seed 0 case=29+20 preempted: free 12 vs 3
```

Final mutation log: `/opt/scratch/zaphod-actual-mutation.log` on ai-2.
This demonstrates that the paired state check catches the planted free
asymmetry before the expected resume-capacity refusal. It is not an
end-to-end successful-resume claim.

Historical proof, not a current-branch result: at pre-rebase commit
`635f33e93a` (rebased equivalent `f3f5da1334`), the unmutated tight case passed
with `154` paired ops and the same mutation was caught with `free 12 vs 3`.
The historical full gate at `5d1db7dc5c` passed with `804746` paired ops; it is
not evidence for the current rebased tree.

## Current verification on `f99acd8f06`

All commands used ai-2 `/opt/tetnic-vllm` and the torch214-sm70 venv.

| Check | Result | Log |
| --- | --- | --- |
| Exact assigned selection: five scheduler rows + two host-draft rows, CPU command without core knobs | `7 passed in 1.73s` | `zaphod-assigned-seven-exact-f99acd8f06.log` |
| Full `tests/v1/simple_kv_offload/test_host_draft_transfer.py` | `12 passed in 4.81s` | `zaphod-host-draft-full-f99acd8f06.log` |
| `tests/v1/core/test_kv_cache_planning.py` | `91 passed in 35.89s` | `zaphod-planning-f99acd8f06.log` |
| `test_decode_resume_hit_survives_finish_core_on_off` | `2 passed in 1.44s` | `zaphod-resume-probe-f99acd8f06.log` |
| Exact full `python tests_lab/test_kv_core_tables.py 40 300` | `PASS all: 802996 paired ops` | `zaphod-gate-actual-f99acd8f06.log` |
| Assigned priority end-to-end node | fails during CPU worker initialization, before the test body | `zaphod-priority-exact-f99acd8f06.log` |

The priority blocker is environmental on the available ai-2 torch build:
`torch.ops._C.init_cpu_memory_env` is absent. The earlier scratch-shim attempt
then stopped at `ValueError: No common block size for 16 (CPU_ATTN:
[MultipleOf(32)])`; no available ai-2 torch build has both required CPU ops.
The test's expected values were not changed.

A separate diagnostic, not the assigned CPU selection, forced the two MTP/SWA
scheduler rows to run with core tables enabled. Those two rows fail at
`meta.load_gpu_blocks`; they pass with core off or with core enabled but tables
disabled. The exact assigned command above does not set either core knob and
passes. This core-table/offload diagnostic remains a separate open follow-up,
not a hidden pass or a changed expectation.

## Remaining coverage limits

1. Scheduler/connector production of partial tails still needs a KV-transfer
   producer; the deterministic case exercises manager-level finalization only.
2. The sparse 96x3 sequence does not reach eligible retired states. The dense
   case proves request-free reclamation is reachable; this probe does not prove
   sparse retention is unreachable in every sequence.
3. A successful full tight-pool resume remains uncovered. The final test
   explicitly verifies the same capacity refusal on both sides; a connector,
   offload, or a pool large enough for the transient hybrid state is needed to
   test a successful resume.
4. The separate MTP/SWA core-table diagnostic described above remains open;
   it is not included in the passing assigned CPU selection.
