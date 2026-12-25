#!/usr/bin/env python3
# Lab-only host extension. Do not install into ~/1cat-1.5.0/venv.
# Invoke from the graft root:
#   python csrc/kv_offload/setup_prefix_cache.py build_ext --inplace
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

_here = Path(__file__).resolve().parent

setup(
    name="vllm_prefix_cache",
    ext_modules=[
        CppExtension(
            name="vllm._prefix_cache_C",
            sources=[str(_here / "prefix_cache.cpp")],
            include_dirs=[str(_here)],
            extra_compile_args=["-O3", "-std=c++20"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
