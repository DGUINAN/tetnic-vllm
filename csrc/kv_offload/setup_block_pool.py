#!/usr/bin/env python3
# Lab-only host extension. Do not install into ~/1cat-1.5.0/venv.
# Invoke from the graft root:
#   python csrc/kv_offload/setup_block_pool.py build_ext --inplace
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

_here = Path(__file__).resolve().parent

setup(
    name="vllm_block_pool",
    ext_modules=[
        CppExtension(
            name="vllm._block_pool_C",
            sources=[str(_here / "block_pool.cpp")],
            extra_compile_args=["-O3", "-std=c++20"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
