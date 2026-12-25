#!/bin/bash
# forge 2026-11-11 (Claude): tetnic-vllm CPU build for an AVX-only host (no AVX2/FMA/F16C).
# Log: ~/t2v-avx/build.log, marker BUILD_DONE rc=<n>
set -x
fail(){ echo "BUILD_DONE rc=1 ($1)"; exit 1; }
export PATH=$HOME/.local/bin:$PATH
cd ~/t2v-avx/tetnic-vllm
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv || fail venv
. .venv/bin/activate
uv pip install --index-strategy unsafe-best-match --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple "torch==2.14.0+cpu" || fail torch
uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
  -r requirements/cpu.txt "cmake>=3.26" ninja "setuptools>=77" setuptools-scm "setuptools-rust>=1.9.0" wheel packaging jinja2 || fail requirements
python -c "import torch; print('torch', torch.__version__, torch.backends.cpu.get_cpu_capability())" || fail torch-import
export VLLM_TARGET_DEVICE=cpu MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4 SETUPTOOLS_SCM_PRETEND_VERSION=0.21.0+tetnic.ff1696d8.avx
uv pip install --no-build-isolation -e . -v
echo "BUILD_DONE rc=$?"
