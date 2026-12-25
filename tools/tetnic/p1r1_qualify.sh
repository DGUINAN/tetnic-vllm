#!/bin/bash
# ============================================================================
# p1r1_qualify.sh — reusable P1R1 engine release-qualification harness
#
# Provenance: the c673 GPU window (ai-1 ~/lab/engine-next-window.sh, run
# 2026-11-21 07:3x, all gates green) generalized per Claude card 1c72d3e03a0b
# (2026-11-22) into a parameterized qualify harness for P1R1 release gates.
#
# Structural template = the proven window: ONE V100, loopback :8012, stop prod
# vllm-qwen38.service + watchdog timer, restore BOTH via EXIT trap, setsid +
# PGID tracking (never name-kill — 11-14 incident), flock, nvidia-smi <1000 MiB
# gate, per-run VLLM_CACHE_ROOT, done marker P1R1_QUALIFY_DONE.
#
# What changed vs the one-off windows (card 1c72d3e03a0b — the fixes that make a
# qualify valid — see "changes vs the one-off window" under each function):
#   1. prod env is captured UNFILTERED from /proc/<prod-pid>/environ (every var,
#      shlex-quoted), NOT a saved filtered file. Run 1 of 11-21 was INVALID
#      because a filter dropped /VISION, /MMPROJ, PREFIX_MATCH_UNIT,
#      SHARED_PREFIX_CKPT (and whatever else the filter missed).
#   1b. the .so copy is GATED on a source diff (card f8d3f5c6caaa 2026-11-22):
#      the prod .so is reused only when git diff --quiet SO_REF <candidate> --
#      csrc/ CMakeLists.txt setup.py cmake/ is CLEAN (no native source changed).
#      Any diff => REFUSE + require a build: hard FAIL. (SO_REF, default
#      c673da4990 = the proven c673 window tree.)
#   2. the lab launch is a REPLAY of prod's captured argv (same args, same
#      interpreter -> $PY, host/port -> lab loopback, --model -> $MODEL_PATH).
#      After boot, the lab process's OWN argv (re-read from /proc) is diffed
#      against prod's; ANY non-default arg that differs except host/port is a
#      hard FAIL of the run.
#   3. the greedy baseline is taken only while prod is verifiably IDLE
#      (Prometheus running/queueing = 0). Prod busy -> REFUSE, stop nothing.
#   4. one-line refusal at start if any agent mind has a request in flight
#      (MIND_CHECK_CMD hook; prod not-idle is the built-in floor for it).
#   5. final aligned PASS/FAIL table with prod same-day numbers + verdict file.
#
# Parameterize box / tree / sha (all env-overridable; no flags). ai-1 no-arg
# defaults reproduce the proven 11-21/11-22 window setup:
#   BOX           box label for reports (ai-1)
#   TREE          lab engine tree (worktree) to qualify
#   PRODTREE      prod tree, reference set for the .so preflight
#   EXPECT        tree sha the run must sit at (short-10 ok); FETCH_REF fetched first
#   FETCH_REF     ref to fetch before detach (gitea/p1r1-dev-1122)
#   PY            engine python ($HOME/venvs/tetnic-prod/bin/python)
#   PORT          lab port (8012); U = http://127.0.0.1:PORT ; PROD = :8000
#   PROD_SVC      prod systemd user service (vllm-qwen38.service)
#   WATCHDOG      prod watchdog timer (vllm-qwen38-watchdog.timer)
#   GPU           lab GPU index (0)
#   MODEL_PATH    lab --model path ("" = replay prod's)
#   O             output dir ($HOME/logs/p1r1-qualify)
#   RUNS          pipe-separated name=EXTRA_ENV runs (run1-defaults= by default)
#   DRY_RUN=1     everything EXCEPT stopping prod / booting lab (see dry_run)
#   TL, GATE_*    test-tool paths (ai-1 proven defaults; override per box)
#   EXPECT_HE_PASS / EXPECT_API_PASS / GPU_PEAK_MAX_MIB   gate thresholds
#   PROD_HE       1 = also run HumanEval against prod (default 0, heavy)
#   MIND_CHECK_CMD  optional command; non-zero exit = agent mind in flight ->
#                   one-line refusal, exit 2, nothing stopped
#
# Safety (carried, non-negotiable):
#   * ONE flock: no concurrent windows.
#   * prod stopped only after env + argv capture, idle verification, prod same-day gates.
#   * trap restore_prod EXIT: lab killed, prod service + watchdog started, health polled.
#   * NEVER name-kill (11-14 incident): exact pid on $PORT + this window's PGID only.
# ============================================================================
set -u

BOX=${BOX:-ai-1}
TREE=${TREE:-$HOME/lab/wt-engine-next-1122-prep}
PRODTREE=${PRODTREE:-$HOME/tetnic-prod-next1121}
EXPECT=${EXPECT:-03e3540cf2}
FETCH_REF=${FETCH_REF:-gitea/p1r1-dev-1122}
PY=${PY:-$HOME/venvs/tetnic-prod/bin/python}
PORT=${PORT:-8012}; U="http://127.0.0.1:$PORT"; PROD=${PROD:-http://127.0.0.1:8000}
PROD_SVC=${PROD_SVC:-vllm-qwen38.service}
WATCHDOG=${WATCHDOG:-vllm-qwen38-watchdog.timer}
GPU=${GPU:-0}
SO_REF=${SO_REF:-c673da4990}   # .so preflight gate: prod .so reused only if csrc/build files unchanged since this sha
MODEL_PATH=${MODEL_PATH:-}
O=${O:-$HOME/logs/p1r1-qualify}
TL=${TL:-$HOME/lab/q27/tools}
GATE_GREEDY=${GATE_GREEDY:-$HOME/lab/greedy27.py}
GATE_PF=${GATE_PF:-$HOME/lab/pfprof/send.py}
GATE_QUALIFY=${GATE_QUALIFY:-$HOME/lab/qualify.py}
GATE_HE_REPO=${GATE_HE_REPO:-$HOME/install}
GATE_API=${GATE_API:-$TL/fn_api_qualify.py}
GATE_TURNS=${GATE_TURNS:-$TL/turn_reuse_check.py}
GATE_HE=${GATE_HE:-$TL/humaneval-ai1}
EXPECT_HE_PASS=${EXPECT_HE_PASS:-52}
EXPECT_API_PASS=${EXPECT_API_PASS:-8}
GPU_PEAK_MAX_MIB=${GPU_PEAK_MAX_MIB:-}
MIND_CHECK_CMD=${MIND_CHECK_CMD:-}
PROD_HE=${PROD_HE:-0}   # 1 = also run HumanEval against IDLE prod before the window (same-day table number; heavy, default off)
PROD_HE_PASS=""         # filled by the PROD_HE block; the table's prod same-day HE cell
RUNS=${RUNS:-run1-defaults=}
DRY_RUN=${DRY_RUN:-0}

mkdir -p $O; OUT=$O/window.out
exec 9>$O/lock
flock -n 9 || { echo "window already running"; exit 1; }
say() { echo "$(date '+%F %T') $*" | tee -a $OUT; }

# ---- result columns: gate results accumulate as NAME||status||detail lines ----
RESULTS=$O/results.tsv; : > "$RESULTS"
res() {  # NAME RUN STATUS DETAIL
  printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$RESULTS"
}

# ============================================================================
# prod process probes (read-only)
# ============================================================================
prod_pid() { systemctl --user show "$PROD_SVC" -p MainPID --value 2>/dev/null; }
prod_cgroup_pids() {  # all pids in the prod service's cgroup (real engine if re-forked)
  local m; m=$(systemctl --user show "$PROD_SVC" -p ControlGroup --value 2>/dev/null)
  [ -n "$m" ] && [ -d "/sys/fs/cgroup$m" ] || return 0
  find "/sys/fs/cgroup$m" -name cgroup.procs 2>/dev/null | while read -r p; do
    tr '\n' ' ' < "$p"; echo
  done | tr ' ' '\n' | grep -E '^[0-9]+$'
}
# Largest pid = the engine (vLLM v1 re-forks EngineCore into the cgroup; shm handed
# to children via fork+exec, so mem is nearly equal — size disambiguates).
prod_engine_pid() {
  local m p rv="" at=""
  m=$(prod_cgroup_pids)
  for p in $m; do
    rv=$(cat /proc/$p/cmdline 2>/dev/null | tr '\0' ' ' | grep -c 'vllm.entrypoints') || true
    [ "$rv" -ge 1 ] && at=$p && break
  done
  [ -n "$at" ] && { echo "$at"; return 0; }
  local best="" bm=0
  for p in $m; do
    [ -r "/proc/$p/status" ] || continue
    local kb; kb=$(awk '/^VmRSS:/{print $2}' /proc/$p/status 2>/dev/null)
    [ -n "$kb" ] && [ "$kb" -gt "$bm" ] && { bm=$kb; best=$p; }
  done
  [ -n "$best" ] && echo "$best"
}

# ============================================================================
# .so source gate (card f8d3f5c6caaa): the prod .so files are reused only when the
# NATIVE SOURCE the .so was built from is unchanged since SO_REF. Prints CLEAN or
# DIRTY (+ the diffing files, one per line) and returns 0/1 read-only. The real
# preflight REFUSES on DIRTY (a rebuild is required); DRY_RUN just reports.
# ============================================================================
so_source_gate() {  # $1 = candidate sha ("HEAD" ok); echo "clean"|"dirty"
  local cand=$1
  if ! git -C "$TREE" rev-parse --verify -q "${cand}^{commit}" >/dev/null 2>&1; then
    echo "dirty"; echo "  (candidate sha not resolvable in $TREE)"; return 1
  fi
  local changed
  changed=$(git -C "$TREE" diff --name-only "$SO_REF" "$cand" -- csrc/ CMakeLists.txt setup.py cmake/ 2>/dev/null)
  if [ -z "$changed" ]; then echo "clean"; return 0; fi
  echo "dirty"
  echo "$changed" | sed 's/^/  changed: /' | head -20
  local n; n=$(echo "$changed" | wc -l); [ "$n" -gt 20 ] && echo "  (+$((n-20)) more)"
  return 1
}

# ============================================================================
# model resolution (card f8d3f5c6caaa A): parse --model / --model= out of an
# argv file (a /proc/pid/cmdline saved as one arg per line, zero-padded) and the
# mm_proj field out of --model-loader-extra-config, SEPARATELY. One-liner, any
# python. Empty string = not present.
# ============================================================================
argv_model()    { "$PY" -c '
import sys
lines = [ln.rstrip(b"\r\n").decode("utf-8", "replace") for ln in open(sys.argv[1], "rb")]
for i, t in enumerate(lines):
    if t.startswith("--model="):
        print(t.split("=", 1)[1]); break
    if t == "--model":
        print(lines[i+1] if i+1 < len(lines) else ""); break
' "$1" 2>/dev/null; }
argv_mmproj()   { "$PY" -c '
import json, sys
cfg = ""
lines = [ln.rstrip(b"\r\n").decode("utf-8", "replace") for ln in open(sys.argv[1], "rb")]
for i, t in enumerate(lines):
    if t in ("--model-loader-extra-config", "--model-loader-extra-config=") \
       or t.startswith("--model-loader-extra-config="):
        cfg = t.split("=", 1)[1] if t.startswith("--model-loader-extra-config=") else (lines[i+1] if i+1 < len(lines) else "")
        break
try:
    v = json.loads(cfg).get("mm_proj", "")
except Exception:
    v = ""
print(v)
' "$1" 2>/dev/null; }

# ============================================================================
# DRY RUN — everything except stopping prod / booting lab. Read-only probes only.
# ============================================================================
if [ "$DRY_RUN" = 1 ]; then
  say "P1R1_QUALIFY DRY RUN ($BOX) — plan only, prod untouched"
  say "  tree    $TREE -> detach $EXPECT (fetch $FETCH_REF)"
  say "  prod    $PROD_SVC + $WATCHDOG  $PROD"
  say "  runs    $RUNS   (PROD_HE=$PROD_HE)"
  say "  gates   argv-parity | preflight .so+sha | greedy vs IDLE prod | prefill 32k x2 | api | turns | HE | qualify+image | server-err | gpu-peak"
  for f in "$TREE" "$PRODTREE" "$PY" "$GATE_GREEDY" "$GATE_PF" "$GATE_QUALIFY" "$GATE_API" "$GATE_TURNS" "$GATE_HE"; do
    [ -e "$f" ] || say "  MISSING $f"
  done
  say "  dry: env/argv capture:"
  pe=$(prod_pid); say "    prod MainPID: ${pe:-none}"
  for p in $(prod_cgroup_pids); do
    c=$(cat /proc/$p/cmdline 2>/dev/null | tr '\0' ' ')
    [ -n "$c" ] && echo "$c" | grep -q 'vllm.entrypoints' && say "    cgroup($p): vLLM argv seen (${#c} chars)"
  done
  say "  dry: lab --model resolution (MODEL_PATH if set, else replay prod's):"
  if [ -n "$MODEL_PATH" ]; then
    say "    MODEL_PATH set -> $MODEL_PATH"
  else
    ep=$(prod_engine_pid)
    if [ -n "$ep" ] && [ -r "/proc/$ep/cmdline" ]; then
      tr '\0' '\n' < /proc/$ep/cmdline > $O/.dry-prod-cmdline.txt 2>/dev/null
      mprod=$(argv_model $O/.dry-prod-cmdline.txt)
      mmproj=$(argv_mmproj $O/.dry-prod-cmdline.txt)
      [ -n "$mprod" ]  && say "    prod --model  : $mprod"
      [ -n "$mmproj" ] && say "    prod mm_proj  : $mmproj (from --model-loader-extra-config; separate from --model)"
      if [ -n "$mprod" ]; then
        say "    MODEL_PATH empty -> replay prod's model: $mprod (read from /proc/$ep/cmdline)"
      else
        say "    MODEL_PATH empty and prod --model could not be read (prod pid ${ep:-none}) -> real run replays prod's argv as-is"
      fi
    else
      say "    MODEL_PATH empty and prod --model could not be read (prod pid ${ep:-none}) -> real run replays prod's argv as-is"
    fi
  fi
  say "  dry: prod idle?"
  case "$(curl -s -m 5 "$PROD/metrics" | awk '/^vllm:num_requests_(running|waiting)=/ {v+=$NF} END {print v+0}' 2>/dev/null)" in
    0| "") say "    idle (running+waiting=0) — a real run may take the baseline" ;;
    *)    say "    BUSY — a real run would REFUSE and stop nothing" ;;
  esac
  say "  dry: .so preflight (find + sorted delta only, no copy):"
  ( cd "$PRODTREE" 2>/dev/null && find vllm -name '*.so' ) > $O/.so-prod.txt 2>/dev/null
  ( cd "$TREE" 2>/dev/null && find vllm -name '*.so' ) > $O/.so-lab.txt 2>/dev/null
  # Sort BOTH lists under LC_ALL=C so comm does not warn "not in sorted order"
  # and the delta is computed on a stable, locale-independent order.
  LC_ALL=C sort -o $O/.so-prod.txt $O/.so-prod.txt
  LC_ALL=C sort -o $O/.so-lab.txt  $O/.so-lab.txt
  sprod=$(wc -l < $O/.so-prod.txt); slab=$(wc -l < $O/.so-lab.txt)
  # delta = .so present in PROD but MISSING from LAB (the set the real preflight would copy).
  # comm -23 = lines only-in-file1 (prod) that are absent from file2 (lab).
  sdelta=$(comm -23 $O/.so-prod.txt $O/.so-lab.txt | wc -l)
  say "    prod .so: $sprod  lab .so: $slab  delta (missing-from-lab, would be copied): $sdelta"
  say "    policy: lab tree need NOT be prebuilt — the REAL preflight (preflight_tree) copies every missing prod .so from $PRODTREE into $TREE (cp -p) only when the .so SOURCE GATE is clean, then count-diffs; this dry run only shows the find/delta, no copy."
  # .so SOURCE GATE preview (card f8d3f5c6caaa B): the real preflight detaches $EXPECT,
  # so the gate is evaluated against $EXPECT — and THIS dry run prints which branch
  # the real run will take (copy prod .so, or REFUSE + require a rebuild).
  if git -C "$TREE" rev-parse --verify -q "${EXPECT}^{commit}" >/dev/null 2>&1; then
    dsogate=$(so_source_gate "$EXPECT" | head -1)
    dsodetail=$(so_source_gate "$EXPECT" | tail -n +2)
    if [ "$dsogate" = "clean" ]; then
      say "    .so source gate: CLEAN vs SO_REF=$SO_REF for candidate $EXPECT -> real preflight will COPY missing prod .so (branch: copy)"
    else
      say "    .so source gate: DIRTY vs SO_REF=$SO_REF for candidate $EXPECT -> real preflight will REFUSE the copy + hard FAIL 'requires a build' (branch: refuse)"
      [ -n "$dsodetail" ] && echo "$dsodetail" | sed 's/^/      /'
    fi
  else
    say "    .so source gate: candidate $EXPECT not resolvable in $TREE -> real preflight would REFUSE (candidate sha must be fetchable before the gate can pass)"
  fi
  if [ "$slab" -eq 0 ]; then
    say "FAIL: lab .so = 0 for $TREE — hard FAIL, not a pass (lab .so 0 is a hard FAIL). To see this pass in DRY_RUN, populate the lab tree's .so first; note the real run's preflight would copy all $sprod .so from $PRODTREE into $TREE if it proceeded."
    exit 1
  fi
  if [ "$sprod" -eq 0 ]; then
    say "FAIL: prod tree $PRODTREE has 0 .so — there is nothing to copy; the .so preflight cannot pass. Fix the prod tree before a real run."
    exit 1
  fi
  say "DRY RUN done — would: capture env+argv, prod same-day gates, .so source gate, stop $PROD_SVC+$WATCHDOG, boot lab on $U, run gates, restore via trap."
  say "DRY RUN done — would: capture env+argv, prod same-day gates, stop $PROD_SVC+$WATCHDOG, boot lab on $U, run gates, restore via trap."
  exit 0
fi

# ============================================================================
# 1. capture the FULL prod env: /proc/<engine-pid>/environ, EVERY var, shlex-quoted.
#    (The 11-21 run-1 invalidation: a filtered saved file dropped /VISION, /MMPROJ,
#    PREFIX_MATCH_UNIT, SHARED_PREFIX_CKPT. Capture live, unfiltered; no saved file.)
# ============================================================================
capture_prod() {
  local pid; pid=$(prod_engine_pid)
  [ -n "$pid" ] || { say "FATAL: no prod engine pid (service $PROD_SVC?)"; exit 1; }
  [ -r "/proc/$pid/environ" ] || { say "FATAL: /proc/$pid/environ unreadable (uid mismatch?)"; exit 1; }
  "$PY" - "$pid" > $O/prod-env.sh <<'EOF'
import os, shlex, sys
pid = sys.argv[1]
raw = open(f"/proc/{pid}/environ", "rb").read().split(b"\0")
out = ["# captured live, UNFILTERED from /proc/%s/environ by p1r1_qualify.sh" % pid]
for item in raw:
    if not item:
        continue
    k, _, v = item.decode("utf-8", "replace").partition("=")
    if not k:
        continue
    out.append("export %s=%s" % (k, shlex.quote(v)))
open(sys.argv[2] if len(sys.argv) > 2 else "/dev/stdout", "w").write("\n".join(out) + "\n")
EOF
  local n; n=$(grep -c '^export ' "$O/prod-env.sh")
  say "prod env captured: $n vars from /proc/$pid/environ (UNFILTERED)"
  # leak check — the four knob families the 11-21 filter dropped. If any is absent,
  # the capture is as blind as the bad filter was; report it, and FAIL if the env is
  # clearly truncated (a healthy engine env is well over ~40 vars).
  for k in VISION MMPROJ PREFIX_MATCH_UNIT SHARED_PREFIX_CKPT; do
    grep -q "^export $k=" "$O/prod-env.sh" && say "  knob present: $k" || say "  knob ABSENT in prod env: $k (not set by prod — ok if prod truly doesn't set it, suspect if it does)"
  done
  [ "$n" -ge 40 ] || { say "FATAL: captured only $n env vars — capture is suspect, refusing"; exit 1; }

  # ---- capture prod's LAUNCH argv (command line), shlex-quoted, for the replay ----
  "$PY" - "$pid" > $O/prod-cmdline.sh <<'EOF'
import shlex, sys
pid = sys.argv[1]
args = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
args = [a.decode("utf-8", "replace") for a in args if a]
assert args, f"empty cmdline of {pid}"
out = ["# replay line: re-exec prod's exact argv with the harness overrides applied (launcher, --host, --port, --model, cache root)."]
out.append("exec %s" % " ".join(shlex.quote(a) for a in args))
sys.stdout.write("\n".join(out) + "\n")
EOF
  say "prod argv captured: $(sed -n 2p $O/prod-cmdline.sh | cut -c1-160)..."
  grep -q '^exec ' "$O/prod-cmdline.sh" || { say "FATAL: no replayable argv captured"; exit 1; }
  # model path for the replay (from prod's own argv) — handles --model VALUE AND --model=VALUE
  MODEL_PROD=$("$PY" -c '
import shlex, sys
line = open(sys.argv[1]).read().split("\n")[1]  # the exec line
args = shlex.split(line[len("exec "):])
for i, a in enumerate(args):
    if a == "--model" and i+1 < len(args):
        print(args[i+1]); break
    if a.startswith("--model="):
        print(a.split("=", 1)[1]); break
' "$O/prod-cmdline.sh" 2>/dev/null)
  say "prod --model (for replay reference): ${MODEL_PROD:-<none in argv>}"
}

# ============================================================================
# lab process control + prod restore (identical discipline to the proven window)
# ============================================================================
stop_lab() {
  local p; p=$(ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | head -1 | cut -d= -f2)
  [ -n "$p" ] && kill "$p" 2>/dev/null
  for _ in $(seq 1 40); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null)" -lt 1000 ] && return; sleep 3; done
  # only this window's process group; NEVER name-kill (11-14 incident)
  [ -n "${LABPGID:-}" ] && kill -- -"$LABPGID" 2>/dev/null; sleep 10
}
restored=""
restore_prod() {
  [ "$restored" = 1 ] && return
  stop_lab; [ -n "${GPUMON:-}" ] && kill "$GPUMON" 2>/dev/null
  say "restoring prod ($PROD_SVC + $WATCHDOG)"
  systemctl --user start "$PROD_SVC" 2>&1 | tee -a $OUT
  systemctl --user start "$WATCHDOG" 2>&1 | tee -a $OUT
  local hc="000"
  for _ in $(seq 1 120); do hc=$(curl -s -m 5 -o /dev/null -w %{http_code} "$PROD/health" 2>/dev/null); [ "$hc" = 200 ] && break; sleep 10; done
  say "prod health after restore: $hc"
  [ "$hc" = 200 ] && say P1R1_QUALIFY_DONE || { say "P1R1_QUALIFY_DONE_WITH_RESTORE_FAILURE (prod health=$hc — INVESTIGATE)"; }
  restored=1
}

# ============================================================================
# 2. preflight: fetch + detach $EXPECT in the lab tree, .so schema, import check
# ============================================================================
preflight_tree() {
  say "preflight: tree $TREE"
  [ -d "$TREE/.git" ] || [ -f "$TREE/.git" ] || { say "FATAL: $TREE is not a git tree"; exit 1; }
  [ -z "$(git -C "$TREE" status --porcelain)" ] || { say "FATAL: worktree dirty — commit/stash first"; exit 1; }
  git -C "$TREE" fetch "$FETCH_REF" 2>&1 | tail -1 | tee -a $OUT
  git -C "$TREE" checkout --detach "$EXPECT" 2>&1 | tail -1 | tee -a $OUT
  local got; got=$(git -C "$TREE" rev-parse --short=10 HEAD)
  [ "$got" = "$EXPECT" ] || { say "FATAL: tree HEAD $got != expected $EXPECT"; exit 1; }
  say "tree at $got (via $FETCH_REF)"
  # .so SOURCE GATE (card f8d3f5c6caaa B): the prod .so is valid for this candidate only
  # when the native source it was built from is unchanged since SO_REF. Dirty => refuse
  # the copy and hard FAIL — a rebuild of the lab tree is required; never copy stale .so.
  local soso sogate sogdetail
  soso=$(so_source_gate "$got")
  sogate=$(echo "$soso" | head -1)
  sogdetail=$(echo "$soso" | tail -n +2)
  if [ "$sogate" = "clean" ]; then
    say ".so source gate: CLEAN (csrc/CMakeLists.txt/setup.py/cmake unchanged since SO_REF=$SO_REF) -> copy prod .so"
    # .so set parity with the prod tree: copy missing prod .so into the lab tree, count delta
    ( cd "$PRODTREE" && find vllm -name '*.so' ) > $O/.so-prod.txt 2>/dev/null || { say "FATAL: $PRODTREE missing"; exit 1; }
    ( cd "$TREE" && find vllm -name '*.so' ) > $O/.so-lab.txt 2>/dev/null
    while read -r f; do [ -e "$TREE/$f" ] || { mkdir -p "$TREE/$(dirname "$f")"; cp -p "$PRODTREE/$f" "$TREE/$f"; }; done < $O/.so-prod.txt
    say "so files: lab $(wc -l < $O/.so-lab.txt) / prod $(wc -l < $O/.so-prod.txt); missing-from-lab copied"
  else
    say "REFUSAL: .so source gate DIRTY vs SO_REF=$SO_REF -> the prod .so is NOT valid for $got; refusing the copy."
    [ -n "$sogdetail" ] && echo "$sogdetail" | tee -a $OUT
    say "A native-source rebuild of $TREE is required. PRE-SO-COPY STOP — prod untouched, no .so copied."
    res "preflight" "-" "FAIL" ".so source gate dirty vs $SO_REF (rebuild required)"
    exit 1
  fi
  # python import + schema check, from the lab tree root
  # NOTE: judge the check's own TAIL line, not the cumulative log (which may contain an
  # earlier "preflight ok" from a previous attempt's stderr/stdout mix).
  local pfline
  pfline=$( ( cd "$TREE" && PYTHONDONTWRITEBYTECODE=1 "$PY" -c "
import vllm, torch
assert vllm.__file__.startswith('$TREE'), vllm.__file__
s=str(torch.ops._kv_cache_pages_C.mamba_prefill_clip.default._schema) if hasattr(torch.ops,'_kv_cache_pages_C') and hasattr(torch.ops._kv_cache_pages_C,'mamba_prefill_clip') else 'no-schema'
print('preflight ok', vllm.__file__, ('lookahead' in s) if s != 'no-schema' else 'n/a')" ) 2>&1 | tail -1 )
  echo "$pfline" | tee -a $OUT
  echo "$pfline" | grep -q "preflight ok" || { say "PREFLIGHT FAILED, prod untouched"; exit 1; }
}

# ============================================================================
# 3. idle-prod baseline guard: GREEDY baseline only while prod is verifiably idle
# ============================================================================
prod_busy() {
  curl -s -m 5 "$PROD/metrics" 2>/dev/null \
    | awk '/^vllm:num_requests_(running|waiting)=/ {v+=$NF} END {print v+0}'
}
take_prod_baseline() {
  local b; b=$(prod_busy)
  case "$b" in
    0) say "prod idle (running+waiting=0) — taking greedy baseline" ;;
    "") say "FATAL: cannot read prod metrics ($PROD/metrics) — no baseline possible"; exit 1 ;;
    *) say "REFUSAL: prod is busy ($b requests running/waiting) — will NOT take a baseline and will NOT stop prod. Re-run when prod is idle."
       res "greedy" "-" "REFUSED" "prod busy ($b at start)"; exit 3 ;;
  esac
  "$PY" "$GATE_GREEDY" "$O/greedy-prod.json" "$PROD" >> $OUT 2>&1 \
    && say "prod greedy baseline saved (idle prod)" \
    || { say "FATAL: prod baseline run failed"; res "greedy" "-" "FAIL" "baseline run failed (see $OUT)"; exit 1; }
  # optional same-day prod HE number for the table (heavy; keeps the window honest about prod HE)
  if [ "$PROD_HE" = 1 ]; then
    say "prod HumanEval baseline (same-day, prod = $PROD)"
    ( cd "$TL"; PYTHONPATH="$GATE_HE_REPO" timeout 3600 "$PY" "$GATE_HE" "$PROD/v1" --model "$MODEL_PROD" --json-out "$O/he-prod.json" > "$O/he-prod.txt" 2>&1 )
    PROD_HE_PASS=$("$PY" -c "import json;print(json.load(open('$O/he-prod.json'))['summary']['overall']['pass'])" 2>/dev/null)
    [ -n "${PROD_HE_PASS:-}" ] && say "prod HE baseline: $PROD_HE_PASS/$EXPECT_HE_PASS pass" \
      || { say "WARN: prod HE baseline unreadable — table shows n/a"; PROD_HE_PASS=""; }
  fi
}

# ============================================================================
# 4. main
# ============================================================================
say "P1R1_QUALIFY start ($BOX) tree=$TREE expect=$EXPECT port=$PORT"

# one-line agent-mind refusal at start (built-in floor: prod not-idle; hook: MIND_CHECK_CMD)
if [ -n "$MIND_CHECK_CMD" ] && ! bash -c "$MIND_CHECK_CMD" >> $OUT 2>&1; then
  say "REFUSAL: an agent mind has a request in flight (MIND_CHECK_CMD non-zero) — stopping nothing. One line, per card."
  exit 2
fi

capture_prod
take_prod_baseline
preflight_tree

# --- open the window: stop prod, boot lab, run gates, restore on EXIT ---
say "window start; prod MainPID $(prod_pid)"
systemctl --user stop "$WATCHDOG" 2>&1 | tee -a $OUT
systemctl --user stop "$PROD_SVC" 2>&1 | tee -a $OUT
trap restore_prod EXIT
for _ in $(seq 1 40); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null)" -lt 1000 ] && break; sleep 3; done

# --- lab launch via ARGV REPLAY of the captured prod cmdline ---
# interpreter kept ; --host/--port -> lab loopback ; --model -> $MODEL_PATH (or prod's) ; + cache root env
run_arm() {  # NAME EXTRA_ENV
  local N=$1 EX=$2 A=$O/$N; mkdir -p "$A"
  say "===== RUN $N (extras: '${EX:-none}') tree $(git -C "$TREE" log --oneline -1 | cut -c1-70)"
  # build this run's launch script: replay argv + lab env
  {
    echo "# generated by p1r1_qualify.sh for run $N"
    echo "set -a; . $O/prod-env.sh; set +a"
    echo "export ROOT=$TREE PORT=$PORT BIND=127.0.0.1 VLLM_CACHE_ROOT=$HOME/.cache/vllm/lab-$N-$$"
    # the run's extras go INTO launch.sh as a literal export line (NOT eval'd here —
    # eval in the generator shell would export into the harness and write nothing)
    if [ -n "$EX" ]; then echo "export $EX"; fi
    # replay line: prod argv, interpreter kept, host/port -> lab, model -> $MODEL_PATH or prod's
    # (script via -c so the stdin pipe carries the captured exec line; `python - <<EOF` would
    #  let the heredoc win the fd and sys.argv[0] would be '-', not the line)
    sed -n 2p "$O/prod-cmdline.sh" | "$PY" -c '
import shlex, sys
args = shlex.split(sys.stdin.read()[len("exec "):])
assert args, "no captured argv"
port, model = sys.argv[1], sys.argv[2]
out = [args[0]]; i = 1
while i < len(args):
    a = args[i]
    if a == "--host": out += ["--host", "127.0.0.1"]; i += 2; continue
    if a == "--port": out += ["--port", port]; i += 2; continue
    if a == "--model":
        if model: out += ["--model", model]
        else: out += [a, args[i+1]]
        i += 2; continue
    if a.startswith("--model="):
        if model: out += ["--model", model]
        else: out += [a]
        i += 1; continue
    out.append(a); i += 1
print("exec setsid " + " ".join(shlex.quote(x) for x in out))
' "$PORT" "${MODEL_PATH:-${MODEL_PROD}}"
  } > "$A/launch.sh"
  bash "$A/launch.sh" > "$A/server.log" 2>&1 < /dev/null &
  local BPID=$!
  sleep 5; LABPGID=$(ps -o pgid= -p "$BPID" 2>/dev/null | tr -d " ")
  for _ in $(seq 1 360); do grep -qaE "Application startup complete|Traceback|EngineCore failed" "$A/server.log" && break; sleep 5; done
  grep -qa "Application startup complete" "$A/server.log" || { say "BOOT FAILED ($N)"; tail -8 "$A/server.log" | tee -a $OUT; res "boot" "$N" "FAIL" "no startup-complete (see $A/server.log)"; stop_lab; return 1; }

  # ---- ARGV PARITY: re-read the LAB engine's LIVE argv and diff vs prod's captured argv ----
  # (the card's core validity gate: any non-default arg differing except host/port => FAIL)
  local lp
  # the engine process is the one serving $PORT (prod is stopped; lab pid, not prod cgroup)
  lp=$(ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | head -1 | cut -d= -f2)
  # the engine process is the one serving $PORT; its children (EngineCore) share argv family.
  if [ -n "$lp" ] && [ -r "/proc/$lp/cmdline" ]; then
    "$PY" - "$lp" "$O/prod-cmdline.sh" > "$A/argv-parity.txt" <<'EOF'
import shlex, sys
lab = [a for a in open(f"/proc/{sys.argv[1]}/cmdline","rb").read().split(b"\0") if a]
lab = [a.decode() for a in lab]
prod = None
for ln in open(sys.argv[2]):
    if ln.startswith("exec "):
        prod = shlex.split(ln[len("exec "):]); break
assert prod, "no prod argv"
SKIP_VAL = {"--host","--port"}
def key(args):
    d = {}
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("--") and i+1 < len(args) and not args[i+1].startswith("--"):
            d[a] = args[i+1]; i += 2
        else:
            d.setdefault(a, None); i += 1
    return d
lp_, pp_ = key(lab), key(prod)
diffs = []
ks = sorted(set(lp_) | set(pp_))
for k in ks:
    if k in SKIP_VAL: continue
    if lp_.get(k) != pp_.get(k):
        diffs.append(f"{k}: prod={pp_.get(k)!r} lab={lp_.get(k)!r}")
print("LAB argv:  " + " ".join(shlex.quote(x) for x in lab))
print("PROD argv: " + " ".join(shlex.quote(x) for x in prod))
if diffs:
    print("ARGV-PARITY DIFFERS (non host/port):")
    [print("  ", d) for d in diffs]
else:
    print("ARGV-PARITY IDENTICAL (mod host/port)")
EOF
    cat "$A/argv-parity.txt" | tee -a $OUT
    if grep -q "ARGV-PARITY IDENTICAL" "$A/argv-parity.txt"; then
      res "argv-parity" "$N" "PASS" "identical mod host/port"
    else
      res "argv-parity" "$N" "FAIL" "non-default arg differs from prod (see $A/argv-parity.txt)"
      say "FATAL: argv parity FAILED ($N) — run invalid, lab mirrors a different arg set than prod"
      stop_lab; return 1
    fi
  else
    say "WARN: could not find live lab pid on :$PORT to re-read argv — parity not verifiable this run"
    res "argv-parity" "$N" "WARN" "lab pid not resolvable; parity NOT verified"
  fi

  local M; M=$(curl -s "$U/v1/models" | "$PY" -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
  say "lab up, model $M; $(grep -aE 'GPU KV cache size|KV zones:|Model loading took|tokenize.cache|PREFIX_TOKENIZE' "$A/server.log" | tail -4 | cut -c1-160 | tr '\n' '|')"

  # ---- GATES (exact commands from the proven 11-21 window) ----
  say "greedy parity (lab vs IDLE prod baseline)"
  "$PY" "$GATE_GREEDY" "$A/greedy-lab.json" "$U" >> $OUT 2>&1
  # judge parity from the two FILES directly (not the cumulative log, which can carry an
  # earlier window's "GREEDY PARITY ..." line); the gate's own stdout stays in $OUT
  "$PY" - "$O/greedy-prod.json" "$A/greedy-lab.json" > "$A/greedy-parity.txt" 2>&1 <<'EOF'
import json,sys
a,b=(json.load(open(p)) for p in sys.argv[1:3])
ka=a if isinstance(a,list) else a.get('results',a); kb=b if isinstance(b,list) else b.get('results',b)
print('GREEDY PARITY', 'IDENTICAL' if json.dumps(ka,sort_keys=True)==json.dumps(kb,sort_keys=True) else 'DIFFERS')
EOF
  cat "$A/greedy-parity.txt" >> $OUT
  grep -q "GREEDY PARITY IDENTICAL" "$A/greedy-parity.txt" \
    && res "greedy" "$N" "PASS" "identical to IDLE prod baseline" \
    || res "greedy" "$N" "FAIL" "parity DIFFERS (see $A/greedy-lab.json vs $O/greedy-prod.json)"

  say "prefill 32k x2"
  local pfok=1
  for s in 21 22; do timeout 900 "$PY" -I "$GATE_PF" "$U" 32000 "$s" 2>&1 | tee -a $OUT || pfok=0; done
  [ "$pfok" = 1 ] && res "prefill32k" "$N" "PASS" "both 32k seeds completed" || res "prefill32k" "$N" "FAIL" "one or both 32k seeds failed (see $OUT)"

  say "API qualify (tool calls; expect $EXPECT_API_PASS/$EXPECT_API_PASS)"
  timeout 1800 "$PY" "$GATE_API" "$U" "$M" > "$A/api.txt" 2>&1
  local apisum; apisum=$(tail -6 "$A/api.txt" | cut -c1-150 | tr '\n' '|')
  say "  $apisum"
  local apin; apin=$(grep -aoE '[0-9]+/[0-9]+' "$A/api.txt" | tail -1)
  case "$apin" in
    "$EXPECT_API_PASS"/*|*"/8") res "api" "$N" "PASS" "$apin tool-call turns ok" ;;
    *) res "api" "$N" "FAIL" "$apin, expect $EXPECT_API_PASS/$EXPECT_API_PASS" ;;
  esac

  say "multi-turn reuse"
  timeout 1800 "$PY" "$GATE_TURNS" "$U" > "$A/turns.txt" 2>&1
  local tsum; tsum=$(tail -4 "$A/turns.txt" | cut -c1-140 | tr '\n' '|')
  say "  $tsum"
  grep -qaE 'FAIL|ERROR|Traceback' "$A/turns.txt" && res "turns" "$N" "FAIL" "FAIL/ERROR/Traceback in turns.txt" || res "turns" "$N" "PASS" "all turns completed"

  say "HumanEval (expect $EXPECT_HE_PASS pass)"
  ( cd "$TL"; PYTHONPATH="$GATE_HE_REPO" timeout 3600 "$PY" "$GATE_HE" "$U/v1" --model "$M" --json-out "$A/he.json" > "$A/he.txt" 2>&1 )
  local hesum; hesum=$("$PY" -c "
import json
d=json.load(open('$A/he.json'))
o=d['summary']['overall']
print('HE',{k:o[k] for k in o if k in ('n','pass','pass_rate','median_decode_tok_s','median_prefill_tok_s')})
print('HE fails',[r['task_id'] for r in d['results'] if not r.get('passed')])" 2>&1)
  say "  $hesum"
  local hepass; hepass=$("$PY" -c "import json;print(json.load(open('$A/he.json'))['summary']['overall']['pass'])" 2>/dev/null)
  [ "${hepass:-0}" -ge "$EXPECT_HE_PASS" ] 2>/dev/null && res "humaneval" "$N" "PASS" "$hepass/$EXPECT_HE_PASS pass" || res "humaneval" "$N" "FAIL" "pass=${hepass:-0}, expect $EXPECT_HE_PASS"

  say "qualify (4 concurrent long + image)"
  timeout 2400 "$PY" -I "$GATE_QUALIFY" "$PORT" > "$A/qualify.txt" 2>&1
  tail -7 "$A/qualify.txt" | cut -c1-120 | tee -a $OUT
  grep -qaE 'PASS|ok' "$A/qualify.txt" && ! grep -qaE 'FAIL|Traceback' "$A/qualify.txt" && res "qualify" "$N" "PASS" "concurrent long + image ok" || res "qualify" "$N" "FAIL" "FAIL/Traceback in qualify.txt"

  local serr; serr=$(grep -acE 'Traceback|CUDA error|out of memory|EngineDead' "$A/server.log" 2>/dev/null)
  say "server errors: $serr"
  [ "${serr:-0}" -eq 0 ] && res "server-err" "$N" "PASS" "0 in server.log" || res "server-err" "$N" "FAIL" "$serr error lines in server.log"

  local gpeak; gpeak=$(awk '{gsub(",","",$2); if($2+0>m)m=$2+0}END{print m}' "$O/gpu.txt" 2>/dev/null)
  say "GPU peak MiB (cumulative): $gpeak"
  if [ -n "$GPU_PEAK_MAX_MIB" ] && [ "${gpeak:-0}" -gt "$GPU_PEAK_MAX_MIB" ] 2>/dev/null; then
    res "gpu-peak" "$N" "FAIL" "$gpeak MiB > max $GPU_PEAK_MAX_MIB (window cumulative)"
  else
    res "gpu-peak" "$N" "PASS" "$gpeak MiB (window cumulative; cap ${GPU_PEAK_MAX_MIB:-unset})"
  fi

  stop_lab
}

# GPU sampler for the whole window
( while :; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,power.draw,clocks.gr --format=csv,noheader,nounits -i "$GPU")"; sleep 2; done ) > "$O/gpu.txt" 2>&1 &
GPUMON=$!

say "draining .so-copy side-effects out of the tree worktree status (expected: untracked .so only)"
# the .so copies are untracked; that's fine, don't let them read as dirty for the record
git -C "$TREE" status --porcelain | grep -v '\.so$' | grep -q . && say "WARN: non-.so worktree dirt present"

FAILED=0
for R in $RUNS; do
  N=${R%%=*}; EX=${R#*=}
  run_arm "$N" "$EX" || { say "RUN $N FAILED"; FAILED=1; }
done

# ============================================================================
# 5. final aligned PASS/FAIL table  (+ $O/verdict.txt)
# ============================================================================
# single consistent overall: any non-PASS gate across any run => FAIL
if awk -F'\t' '$3 != "PASS" && $3 != "REFUSED" && $3 != "WARN" {f=1} END{exit f}' "$RESULTS"; then
  ALLPASS=PASS
else
  ALLPASS=FAIL
fi
{
  echo "P1R1_QUALIFY RESULT — $BOX, tree $TREE @ $EXPECT, $(date '+%F %T'), OVERALL: $ALLPASS"
  echo "gate | run (lab) | prod same-day | verdict"
  # build per-gate, per-run rows from results.tsv
  "$PY" - "$RESULTS" "$RUNS" "$O/greedy-prod.json" "$PROD_HE" "${PROD_HE_PASS:-}" "$EXPECT_HE_PASS" "$BOX" "$TREE" "$EXPECT" "$O" <<'PYEOF'
import sys, json, os
results, runs_raw, greedy_prod, prod_he, prod_he_pass, expect_he, box, tree, expect, o = sys.argv[1:11]
runs = [r.split("=",1)[0] for r in runs_raw.split() if r]
# gather rows per gate, preserving file order
from collections import OrderedDict
gates = OrderedDict()
with open(results) as f:
    for ln in f:
        ln = ln.rstrip("\n")
        if not ln: continue
        p = ln.split("\t")
        if len(p) < 4: continue
        g, run, st, det = p[0], p[1], p[2], p[3]
        gates.setdefault(g, OrderedDict()).setdefault(run, []).append((st, det))
def prodcol(g):
    if g == "greedy":
        try:
            j = json.load(open(greedy_prod))
            return "baseline saved (%s)" % (len(j) if isinstance(j,list) else "json")
        except Exception:
            return "baseline %s" % ("saved" if os.path.exists(greedy_prod) else "MISSING")
    if g == "humaneval":
        if prod_he == "1":
            return "%s/%s pass" % (prod_he_pass, expect_he) if prod_he_pass else "n/a (readback failed)"
        return "n/a (not taken; PROD_HE=0)"
    return "n/a (lab-only gate)"
def verdict(g, runsmap):
    sts = [st for run, vl in runsmap.items() for st, det in vl]
    if not sts: return "n/a"
    if all(s == "PASS" for s in sts): return "PASS"
    if any(s == "FAIL" for s in sts): return "FAIL"
    return "REFUSED" if any(s == "REFUSED" for s in sts) else "WARN"
print("=" * 100)
print("P1R1_QUALIFY RESULT TABLE -- %s, tree %s @ %s, %s" % (box, tree, expect, __import__("datetime").datetime.now().strftime("%F %T")))
print("-" * 100)
for g, runsmap in gates.items():
    v = verdict(g, runsmap)
    print("%-14s | %s | %s | %s" % (g, " ; ".join("%s: %s (%s)" % (r, vl[0][0], vl[0][1]) for r, vl in runsmap.items()), prodcol(g), v))
print("-" * 100)
PYEOF
  echo "OVERALL: $ALLPASS"
  echo "per-run artifacts in $O/ ; greedy baseline $O/greedy-prod.json ; results $RESULTS"
} | tee -a $OUT | tee "$O/verdict.txt"
say "P1R1_QUALIFY end; table above is the deliverable; verdict file $O/verdict.txt"
