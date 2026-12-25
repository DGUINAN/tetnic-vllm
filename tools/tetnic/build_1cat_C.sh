#!/usr/bin/env bash
# Build 1Cat-vLLM's compiled extensions (_C, _C_stable_libtorch, _moe_C,
# cumem_allocator, vllm_flash_attn/_vllm_fa2_C) from source for V100
# (tetnic release item 2, DECISIONS G1; 2026-09-27).
#
# tetnic still ships 1Cat's compiled library (TurboMind SM70 FP8 GEMMs,
# custom all-reduce, FA2 with the sm70 prefill kernels). Until it is vendored
# into csrc/, this script is the reproducible way to produce it. Provenance
# of the reference build: progress-reports/BUILD-C.md.
#
# Env (defaults are the reference box):
#   SRC     1Cat-vLLM checkout (https://github.com/1CatAI/1Cat-vLLM)
#   COMMIT  commit to build (reference: 949728e891aaeb43285e6730aa8b7abc8b986acc)
#   DST     scratch build dir (deleted and re-cloned from SRC)
#   PY      python of the venv whose torch the extensions link against
#   CUDA_HOME  CUDA 12.x (CUDA 13 dropped sm_70)
#   GXX14   host g++ <= 14 (CUDA 12 nvcc rejects GCC 15)
#   PATCHES dir of tetnic patches applied on top of COMMIT, in name order
#           (default: tools/tetnic/1cat-patches; PATCHES= to build pristine)
# Output: $DST/vllm/*.so; copy them into the tree's vllm/ (see BUILD-C.md).
set -euo pipefail
SRC=${SRC:-$HOME/src/1cat-main}
COMMIT=${COMMIT:-$(git -C "$SRC" rev-parse HEAD)}
DST=${DST:-$HOME/build/onecat-C}
PY=${PY:-$HOME/venvs/vllm-main-1cat/bin/python}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
GXX14=${GXX14:-$HOME/install/gcc14-bin/g++}
PATCHES=${PATCHES-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/1cat-patches}
LOG=${LOG:-$HOME/logs/build-1cat-C-$(date +%Y%m%d-%H%M%S).log}
mkdir -p "$(dirname "$DST")" "$(dirname "$LOG")"
rm -rf "$DST"
git clone -q --no-checkout "$SRC" "$DST"
git -C "$DST" checkout -q "$COMMIT"
if [[ -n "$PATCHES" ]]; then
  for p in "$PATCHES"/*.patch; do
    [[ -e "$p" ]] || continue
    git -C "$DST" apply --whitespace=nowarn "$p"
    echo "applied $(basename "$p")"
  done
fi
export CUDA_HOME PATH=$CUDA_HOME/bin:$PATH
export CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
export NVCC_PREPEND_FLAGS="-ccbin $GXX14"
export TORCH_CUDA_ARCH_LIST=7.0 VLLM_TARGET_DEVICE=cuda
export MAX_JOBS=${MAX_JOBS:-40} NVCC_THREADS=${NVCC_THREADS:-2}
export CUDA_VISIBLE_DEVICES=-1
echo "$(date -Is) build 1Cat _C from $COMMIT -> $DST (log $LOG)"
cd "$DST"
( time "$PY" setup.py build_ext --inplace ) >"$LOG" 2>&1 || { echo "BUILD FAILED, see $LOG"; tail -30 "$LOG"; exit 1; }
ls -la vllm/*.so vllm/vllm_flash_attn/*.so | tee -a "$LOG"
echo "$(date -Is) build done"
