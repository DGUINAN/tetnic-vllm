#!/usr/bin/env python3
# Lab-only host extension. Do not install into ~/1cat-1.5.0/venv.
# Invoke from the graft root:
#   python csrc/kv_offload/setup_kv_cache_pages.py build_ext --inplace
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

_here = Path(__file__).resolve().parent

setup(
    name="vllm_kv_cache_pages",
    ext_modules=[
        CppExtension(
            name="vllm._kv_cache_pages_C",
            sources=[str(_here / "kv_cache_pages.cpp")],
            include_dirs=[str(_here)],
            extra_compile_args=["-O3", "-std=c++20"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
