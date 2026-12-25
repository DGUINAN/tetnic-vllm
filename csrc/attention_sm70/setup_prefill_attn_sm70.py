"""Build vllm._prefill_attn_sm70_C (tetnic prefill attention, sm_70).

python csrc/attention_sm70/setup_prefill_attn_sm70.py build_ext --inplace --force
(from the graft root; gcc-14, CUDA 12.8, TORCH_CUDA_ARCH_LIST=7.0)
"""

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

here = os.path.dirname(os.path.abspath(__file__))
setup(
    name="vllm_prefill_attn_sm70",
    ext_modules=[
        CUDAExtension(
            name="vllm._prefill_attn_sm70_C",
            sources=[os.path.join(here, "prefill_attn.cu")],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "-gencode=arch=compute_70,code=sm_70",
                         "-lineinfo", "-Xptxas=-v"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    script_args=None,
)
