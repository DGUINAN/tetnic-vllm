#!/usr/bin/env bash
# Maintainer alignment. Fetch-only.
#
# vLLM is the git ancestor of tetnic-vllm (remote `vllm`, push DISABLED).
# 1Cat is a separate clone for alignment, not a git parent. Do not merge it.
#
# Does not rebase tetnic-vllm tetnic. Does not touch intel 1Cat.
# Does not create DGUINAN/tetnic (product repo).
#
# Defaults are this lab's paths. Override with VLLM / ONECAT / GRAFT / PROD_SRC.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
VLLM=${VLLM:-/opt/src/vllm-main}
ONECAT=${ONECAT:-/opt/src/1cat-main}
GRAFT=${GRAFT:-$ROOT}
PROD_SRC=${PROD_SRC:-/opt/1cat-1.5.0/src}

die() { echo "ERROR: $*" >&2; exit 1; }

[[ -d $GRAFT/.git || -f $GRAFT/.git ]] || die "missing graft $GRAFT"
graft_up=$(git -C "$GRAFT" rev-parse --abbrev-ref --symbolic-full-name '@{upstream}' 2>/dev/null || true)
[[ "$graft_up" == "tetnic/tetnic" ]] \
  || die "graft should track tetnic/tetnic (got ${graft_up:-none})"

graft_before=$(git -C "$GRAFT" rev-parse --short HEAD)
echo "graft $(git -C "$GRAFT" rev-parse --abbrev-ref HEAD) $graft_before (will not move)"

if [[ -d $VLLM/.git || -f $VLLM/.git ]]; then
  [[ "$(git -C "$VLLM" rev-parse --abbrev-ref HEAD)" == "main" ]] \
    || die "vllm-main HEAD is not main"
  echo "=== vLLM (ancestor; fetch-only) ==="
  git -C "$VLLM" fetch vllm main
  git -C "$VLLM" update-ref refs/remotes/vllm/github-main refs/remotes/vllm/main
  git -C "$VLLM" merge --ff-only vllm/main
  git -C "$VLLM" log -1 --format='now %h %ci %s'
else
  echo "=== vLLM skipped (no checkout at $VLLM) ==="
  echo "    git -C $GRAFT fetch vllm   # if remote vllm is configured"
fi

if [[ -d $ONECAT/.git ]]; then
  [[ "$(git -C "$ONECAT" rev-parse --abbrev-ref HEAD)" == "main" ]] \
    || die "1cat-main HEAD is not main"
  echo "=== 1Cat (alignment clone; not a parent) ==="
  git -C "$ONECAT" fetch origin main
  git -C "$ONECAT" merge --ff-only origin/main
  git -C "$ONECAT" log -1 --format='now %h %ci %s'
else
  echo "=== 1Cat skipped (no alignment clone at $ONECAT) ==="
fi

if [[ -d $PROD_SRC/.git ]]; then
  [[ "$(git -C "$PROD_SRC" config --get remote.origin.fetch)" == "+refs/tags/v1.5.0:refs/tags/v1.5.0" ]] \
    || die "production 1.5.0 src fetchspec drifted — refuse to continue"
fi

graft_after=$(git -C "$GRAFT" rev-parse --short HEAD)
[[ "$graft_before" == "$graft_after" ]] || die "graft HEAD moved: $graft_before -> $graft_after"
echo "graft still $graft_after"
echo "production 1.5.0 src untouched"
echo "do not merge 1Cat; do not create DGUINAN/tetnic"
