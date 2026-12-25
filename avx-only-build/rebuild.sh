#!/bin/bash
# forge 2026-11-11 (Claude): incremental in-place rebuild of the CPU extensions (persistent build/ dir).
# Log: ~/t2v-avx/rebuild.log, marker REBUILD_DONE rc=<n>
cd ~/t2v-avx/tetnic-vllm && . .venv/bin/activate
export VLLM_TARGET_DEVICE=cpu MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4 SETUPTOOLS_SCM_PRETEND_VERSION=0.21.0+tetnic.ff1696d8.avx
python setup.py build_ext --inplace
rc=$?
python -X faulthandler -c "import torch, vllm._C; print('IMPORT_OK vllm._C on', torch.backends.cpu.get_cpu_capability())"
echo "import rc=$?"
echo "REBUILD_DONE rc=$rc"
