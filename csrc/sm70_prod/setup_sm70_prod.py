"""Build vllm._sm70_prod_C — the vendored 1Cat SM70 production kernel set.

Vendor of record: progress-reports/1CAT-VENDOR-PLAN-1214-bistromath.md and
the per-component TETNIC.md files under csrc/sm70_prod/.

Contents (see each TETNIC.md for origin/commit/license/changes):
  turbomind/  1Cat-vLLM 949728e891 csrc/sm70_turbomind (TurboMind SM70 FP8/FP16
              GEMM core) — registered into torch.ops._C via
              TORCH_LIBRARY_FRAGMENT(_C, ...) in sm70_prod_turbomind_bindings.cpp.
              Ops: fp8_sm70_prepare, fp8_gemm_sm70_out,
              fp8_gemm_sm70_prefill_dispatch_out, fp8_sm70_dequantize_out,
              sm70_f16_prepare, sm70_f16_gemm, sm70_f16_gemm_out.
  fa2_splitd/ zhinianqin/flash-attention-v100 c2eda5e6 + 1Cat patches
              (pipeline, splitkv3, k_pingpong; gqa_arch deliberately NOT
              vendor — decision 5, 2026-12-14) — the Split-D dense prefill
              kernel sm70_d256_splitd_n32_dense_fwd (plus paged/splitkv3/state),
              registered into torch.ops._vllm_fa2_C — a namespace THIS tree
              does not otherwise build (setup.py only adds it under the FA2
              CMake path, which is off for the V100 tree).
  allreduce/  NOT built here. V100-ONLY (AR scope fix, Claude BLOCKER
              review 2026-12-14): the CMake VLLM_1CAT_AR gate selects the
              vendored port csrc/sm70_prod/allreduce/custom_all_reduce_stable_abi.cu
              into the _C_custom_ar CMake target ONLY when the CUDA arch
              list is exactly 7.0; every other build compiles the tree's
              untouched upstream csrc/custom_all_reduce.cu (plan §3.2b,
              decision 4). The files are vendored as the source of those
              V100 impls and for the parity tests. Do not add them to this
              extension: a second CustomAllreduce registration would abort
              worker startup (the sm70_grouped_long double-registration
              precedent).

Build (from the tree root, on a V100-capable box with the pinned toolchain;
see TETNIC.md "Build" for the exact invocation used on xeon-ai-2):

    CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14 \
    CUDA_HOME=/usr/local/cuda-12.8 \
    TORCH_CUDA_ARCH_LIST=7.0 \
    NVCC_PREPEND_FLAGS="-ccbin $HOME/install/gcc14-bin/g++" \
    python csrc/sm70_prod/setup_sm70_prod.py build_ext --inplace

CUTLASS: header-only, not vendored (multi-GB). Provide it via the
SM70_PROD_CUTLASS_DIR environment variable (a cutlass checkout whose
include/ dir has cutlass/gemm/device/gemm_universal_adapter.h — v3.9 or
v4.4.2 both work for theFiles we take; 1Cat pins v4.4.2 at its
CMakeLists.txt:328). turbomind/ops/qwen38_prefill_cutlass.cu needs the
cutlass GEMM device headers; fa2_splitd needs cute/ + cutlass/numeric_types
from the same checkout.
"""

import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

here = Path(__file__).resolve().parent

_cublas_dir = os.environ.get("SM70_PROD_CUTLASS_DIR")
if not _cublas_dir:
    raise SystemExit(
        "SM70_PROD_CUTLASS_DIR must point at a CUTLASS checkout (header-only;"
        " see this file's docstring). 1Cat pins v4.4.2;"
        " the FA fork pins v3.9 (csrc/cutlass submodule @ 62750a2)."
    )
_cublas_dir = str(Path(_cublas_dir).resolve())
_cutlass_include = os.path.join(_cublas_dir, "include")

_turbomind = here / "turbomind"
_fa2 = here / "fa2_splitd"

# --- Component 1: TurboMind SM70 GEMM core -------------------------------
# Mirror of 1Cat CMakeLists.txt:374-391 (VLLM_SM70_TURBOMIND_SRCS) restricted
# to the production closure (plan §2.1). Paths are relative to this script.
_LMD = "turbomind/lmdeploy/src/turbomind"
turbomind_sources = [
    # core/
    f"{_LMD}/core/check.cc",
    f"{_LMD}/core/layout.cc",
    f"{_LMD}/core/context.cc",
    f"{_LMD}/core/allocator.cc",
    f"{_LMD}/core/buffer.cc",
    f"{_LMD}/core/stream.cc",
    # utils/
    f"{_LMD}/utils/logger.cc",
    f"{_LMD}/utils/parser.cc",
    # kernels/gemm/
    f"{_LMD}/kernels/gemm/gemm.cu",
    f"{_LMD}/kernels/gemm/kernel.cu",
    f"{_LMD}/kernels/gemm/dispatch_cache.cu",
    f"{_LMD}/kernels/gemm/context.cu",
    f"{_LMD}/kernels/gemm/convert_v3.cu",
    f"{_LMD}/kernels/gemm/cast.cu",
    f"{_LMD}/kernels/gemm/unpack.cu",
    f"{_LMD}/kernels/gemm/tuner/cache_utils.cu",
    f"{_LMD}/kernels/gemm/tuner/measurer.cu",
    f"{_LMD}/kernels/gemm/tuner/sampler.cu",
    f"{_LMD}/kernels/gemm/tuner/stopping_criterion.cc",
    f"{_LMD}/kernels/gemm/tuner/params.cc",
    # V100 tensor-core kernel instantiations (registered in tm_registry_sm70.cu)
    f"{_LMD}/kernels/gemm/kernel/sm70_884_4.cu",
    f"{_LMD}/kernels/gemm/kernel/sm70_884_8.cu",
    f"{_LMD}/kernels/gemm/kernel/sm70_884_16.cu",
    # 1Cat integration layer
    "turbomind/ops/tm_registry_sm70.cu",
    "turbomind/ops/qwen38_prefill_cutlass.cu",
    "turbomind/ops/awq_sm70_gemm.cu",
    # our registration fragment (the only file we authored in this component)
    "turbomind/ops/sm70_prod_turbomind_bindings.cpp",
]

# --- Component 3: FA2 sm_70 Split-D dense prefill -------------------------
fa2_sources = [
    "fa2_splitd/splitd_registration.cpp",
    "fa2_splitd/src/flash_fwd_d256_splitd_sm70.cu",
]

# CUDA 12.9/12.8 nvcc rejects GCC 15; the tree's other V100 extensions build
# with C++20 (commit 2336fadced; flash-attention-v100/setup.py uses -std=c++20
# with torch 2.14 headers). Keep nvcc at C++17 to match the 1Cat/FA flags.
# torch 2.14 headers (#error under ATen/ATen.h) require C++20 for the nvcc
# side too: fa2_splitd/src/flash_fwd_d256_splitd_sm70.cu includes
# ATen/cuda/CUDAContext.h. Same move as commit 2336fadced (tree's other V100
# extensions) and as csrc/attention_sm70/setup_prefill_attn_sm70.py.
_NVCC_FLAGS = [
    "-O3",
    "-std=c++20",
    "-gencode=arch=compute_70,code=sm_70",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--use_fast_math",
    "-lineinfo",
    # The FA fork's flash kernels rely on relaxed half ops (same set the
    # tree's own flash-attention-v100/setup.py and 1Cat's grouped-long target
    # use); lmdeploy/TurboMind code defines its own overloads and is unaffected.
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    # torch's cpp_extension prepends -D__CUDA_NO_BFLOAT16_CONVERSIONS__ to
    # the nvcc line (torch/utils/cpp_extension.py COMMON_NVCC_FLAGS); 1Cat's
    # lmdeploy cast.cu relies on the float->__nv_bfloat16 conversion
    # constructor ((T1)src[...] at cast.cu:236). Undef it like the HALF
    # macros above. Flag fix only -- no vendored source edited (the two
    # approved edits stay: awq dead-include drop, header location).
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
]

setup(
    name="vllm_sm70_prod",
    ext_modules=[
        CUDAExtension(
            name="vllm._sm70_prod_C",
            sources=[str(here / s) for s in turbomind_sources + fa2_sources],
            include_dirs=[
                # so "src/turbomind/..." includes in awq_sm70_gemm.cu resolve
                str(_turbomind / "lmdeploy"),
                # sm70_tile_runtime_signal.cuh by basename (epilogue.h's
                # relative include resolves to this dir; harmless duplicate)
                str(here),
                # so "flash_fwd_d256_splitd_sm70.cu" neighbors resolve
                str(_fa2 / "src"),
                _cutlass_include,
                os.path.join(_cublas_dir, "tools/util/include"),
            ],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": _NVCC_FLAGS,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    script_args=None,
)