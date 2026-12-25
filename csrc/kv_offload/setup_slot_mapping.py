#!/usr/bin/env python3
# Lab-only CUDA+host extension. Do not install into ~/1cat-1.5.0/venv.
# Invoke from the graft root:
#   python csrc/kv_offload/setup_slot_mapping.py build_ext --inplace
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

_here = Path(__file__).resolve().parent

setup(
    name="vllm_slot_mapping",
    ext_modules=[
        CUDAExtension(
            name="vllm._slot_mapping_C",
            sources=[
                str(_here / "slot_mapping_cpu.cpp"),
                str(_here / "slot_mapping_cuda.cu"),
            ],
            include_dirs=[str(_here)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": ["-O3", "-std=c++20"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
