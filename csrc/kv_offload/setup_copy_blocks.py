#!/usr/bin/env python3
# Lab-only host DMA assembler. Do not install into ~/1cat-1.5.0/venv.
# Invoke from the graft root:
#   python csrc/kv_offload/setup_copy_blocks.py build_ext --inplace
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

_here = Path(__file__).resolve().parent

setup(
    name="vllm_kv_offload_copy",
    ext_modules=[
        CUDAExtension(
            name="vllm._kv_offload_copy_C",
            sources=[str(_here / "copy_blocks.cpp")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": ["-O3", "-std=c++20"],
            },
            libraries=["cuda"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
