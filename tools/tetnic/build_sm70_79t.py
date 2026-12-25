import os, sys, time
from pathlib import Path
from torch.utils.cpp_extension import load
R = Path.home()/"src/wt-79t/csrc/sm70_79t"
FA = Path.home()/"build/fa-fork-1cat-4d57473/csrc"
defs = """PREFIX_TORCH_EXTENSION PREFIX_FULL_ENDPOINT PREFIX_TORCH_STABLE_ROWS PREFIX_PV_FP32_MMA_ACCUMULATE
PREFIX_QK_CUBLAS_FP32_ACCUM PREFIX_TORCH_PREFIX_FP32_OUTPUT PREFIX_TORCH_BLOCK_N=8192 PREFIX_QK_PRETRANSPOSE_INPUTS
PREFIX_TRANSPOSED_SCORE_WORKSPACE PREFIX_PV_COMPUTE_SUM PREFIX_PV_UNNORMALIZED PREFIX_PV_DIRECT_FP16_ACCUMULATE
PREFIX_QK_CUBLAS_RAW PREFIX_BATCHED_TRI_TAIL PREFIX_BATCHED_TAIL_TILE_TOKENS=320
PREFIX_BATCHED_TAIL_QK_ALGO=CUBLAS_GEMM_ALGO11_TENSOR_OP PREFIX_BATCHED_TRI_REVERSE_PV_TASKS PREFIX_TAIL_IDLE_SM_OVERLAP
PREFIX_TAIL_IDLE_SM_FINE_PV PREFIX_TAIL_FINE_PV_GROUP_TILES=4 PREFIX_TAIL_FINE_PV_DIRECT_ACCUMULATE
PREFIX_BATCHED_TRI_REPAIR_FIRST_TILE PREFIX_BATCHED_TRI_REPAIR_TOKENS=64 PREFIX_UPSTREAM_TRANSPOSED_QK
PREFIX_FIXED_STATE_NO_RESET PREFIX_PV_FUSED_PREFIX_SUM QK_TB_M=128 QK_TB_N=128 QK_WARP_M=32 QK_WARP_N=64 QK_STAGES=2
PV_TB_M=128 PV_TB_N=256 PV_TB_K=32 PV_WARP_M=64 PV_WARP_N=64 PV_WARP_K=32""".split()
gxx = str(Path.home()/"install/gcc14-bin/g++")
# per-file defines are target-wide here: v37 tail + split-D do not read PREFIX_*/QK_*/PV_* (1Cat strips them target-wide only for the old arch file)
flags = ["-O3","-gencode=arch=compute_70,code=sm_70","-ccbin",gxx,"-std=c++17","--use_fast_math",
         "--expt-relaxed-constexpr","--expt-extended-lambda","-U__CUDA_NO_HALF_OPERATORS__","-U__CUDA_NO_HALF_CONVERSIONS__","-U__CUDA_NO_HALF2_OPERATORS__","-U__CUDA_NO_BFLOAT16_CONVERSIONS__"] + ["-D"+d for d in defs]
srcs = [R/"prefill.cu", R/"prefill_q8192.cu", R/"prefill_q4096.cu", R/"register.cpp", R/"v37/tail.cu",
        R/"splitd_legacy.cu", R/"legacy_tail_adapter.cu"]
t=time.time()
ext = load(name="tetnic_sm70_79t", sources=[str(s) for s in srcs], build_directory=str(Path.home()/"src/wt-79t/build/sm70_79t"),
           extra_include_paths=[str(R), str(FA/"flash_attn/src"), str(FA/"flash_attn"), str(FA/"cutlass/include"), str(FA/"cutlass/examples/35_gemm_softmax"), str(FA/"cutlass/tools/util/include")],
           extra_cuda_cflags=flags, extra_cflags=["-O3","-std=c++17"], extra_ldflags=["-lcublas"], verbose=False, is_python_module=False)
print("BUILD_OK", round(time.time()-t), "s")
