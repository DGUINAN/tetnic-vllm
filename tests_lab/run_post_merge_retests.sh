#!/usr/bin/env bash
# Post-merge KV-core retests (tetnic).
#
# Four functional retests that must pass before a upstream->tetnic merge is
# pushed. Each maps to a carry-forward commit whose behaviour the C++ core
# could silently change:
#
#   1. hit-walk          80661aa9bb  tests_lab/test_kv_core_walks.py
#   2. 1-block host pool a6718e5fcd  simple_kv_offload scheduler test + direct
#   3. CPU GDN conv roll f3871c3cbf  tests/kernels/mamba/cpu/test_cpu_gdn_ops.py
#   4. G8 extract/insert 2336724a31  recipes/lfm2.5-24b-a2b-nuc/g8_roundtrip_test.py
#
# Usage:  ./tests_lab/run_post_merge_retests.sh [--with-e2e]
#           --with-e2e  also run retest 4 (needs a live engine on :8111 with the
#                       tetnic utility socket on tcp://127.0.0.1:8112)
#
# Retests 1-3 are CPU-only and do not touch the running engine. Retest 4 talks to
# a live engine but does not restart it. Do not run this while a build is in flight.
#
# Baseline note: the recorded baseline "717 passed, 14 classified skips, 0 failed"
# (80661aa9bb) was measured on a host with AVX-512/AMX. On a Zen 3 box (e.g. the
# 5900HX) ~48 of the C++ causal_conv1d cases skip for want of AVX-512BF16, so the
# pass count lands near 669 with ~67 skips. That gap is hardware, not a
# regression -- but it does mean retest 3 does NOT exercise the C++ conv path on
# such a box. Run retest 3 on an AVX-512BF16 host to actually cover it.
set -uo pipefail

R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$R/../venv-vulkan/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"
RUN_E2E=0
[ "${1:-}" = "--with-e2e" ] && RUN_E2E=1

cd "$R" || exit 1
export VLLM_KV_CORE=1 VLLM_KV_CORE_TABLES=1 VLLM_USE_V1=1
# RemoteOpenAIServer spawns `vllm serve` by name; without this it FileNotFoundErrors.
export PATH="$(dirname "$PY"):$PATH"

fails=0
run() { # run <label> <cmd...>
  local label=$1; shift
  printf '\n=== %s ===\n' "$label"
  if "$@"; then echo "PASS  $label"; else echo "FAIL  $label"; fails=$((fails + 1)); fi
}

echo "repo:  $R"
echo "head:  $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"
echo "python: $PY"

# 1. FA / Mamba / SWA hit walks vs the Python oracle (standalone script, not pytest).
run "hit-walk (80661aa9bb)" "$PY" -u tests_lab/test_kv_core_walks.py

# 2. A host tier that rounds down to only the null block must be legal and empty,
#    matching Python BlockPool.
run "1-block host pool (a6718e5fcd)" "$PY" -m pytest -q -p no:cacheprovider --no-header \
  "tests/v1/simple_kv_offload/test_scheduler.py::test_scheduler_uses_worker_aligned_num_cpu_blocks"
run "1-block BlockPoolCore parity" "$PY" -c '
from vllm._kv_core_C import BlockPoolCore
c = BlockPoolCore(1, False)
assert c.num_free == 0 and c.usage() == 0.0 and c.free_ids() == [], "1-block pool not empty"
try:
    BlockPoolCore(0, False)
except Exception:
    pass
else:
    raise AssertionError("0-block pool should raise")
print("1-block pool OK")'

# 3. CPU GDN conv roll.
run "CPU GDN conv roll (f3871c3cbf)" "$PY" -m pytest -q -p no:cacheprovider --no-header \
  tests/kernels/mamba/cpu/test_cpu_gdn_ops.py

# 4. G8 extract/insert byte-identical restore, against a live engine.
if [ "$RUN_E2E" = 1 ]; then
  run "G8 extract/insert (2336724a31)" \
    "$PY" recipes/lfm2.5-24b-a2b-nuc/g8_roundtrip_test.py
else
  echo; echo "SKIP  G8 extract/insert (pass --with-e2e with a live engine on :8111)"
fi

echo
if [ "$fails" = 0 ]; then echo "ALL RETESTS PASS"; else echo "$fails RETEST(S) FAILED"; fi
exit "$fails"
