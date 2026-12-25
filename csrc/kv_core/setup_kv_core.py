#!/usr/bin/env python3
# Lab-only host extension: tetnic C++ KV core (vllm._kv_core_C, nanobind).
# Design: progress-reports/2026-09-25-kv-core-cpp-design.md.
# Invoke from the graft root:
#   python csrc/kv_core/setup_kv_core.py build_ext --inplace
from pathlib import Path

import nanobind
from setuptools import Extension, setup

_here = Path(__file__).resolve().parent
_nb = Path(nanobind.__file__).resolve().parent


def _march_flags():
    """Optional CPU tuning, opt-in via KV_CORE_MARCH (e.g. KV_CORE_MARCH=znver3 on the
    amd5900 Ryzen 9 5900HX). The source has no intrinsics, so the flag only lets the
    compiler autovectorize. Default: no -march, so the build runs on every host
    (a znver3 build can fault on Xeon E5 v3/v4 and other non-Zen3 CPUs).
    """
    import os

    m = os.environ.get("KV_CORE_MARCH", "").strip()
    return [f"-march={m}"] if m else []


setup(
    name="vllm_kv_core",
    ext_modules=[
        Extension(
            name="vllm._kv_core_C",
            sources=[str(_here / "bindings.cpp"), str(_nb / "src" / "nb_combined.cpp")],
            include_dirs=[
                str(_here),
                str(_here.parent / "kv_offload"),  # page_math.h
                str(_nb / "include"),
                str(_nb / "ext" / "robin_map" / "include"),
            ],
            language="c++",
            extra_compile_args=[
                "-O3",
                "-std=c++17",
                "-fvisibility=hidden",
                "-fno-strict-aliasing",
                "-Wall",
                "-Wextra",
                *_march_flags(),
            ],
        )
    ],
)
