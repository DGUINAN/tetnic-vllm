#!/bin/bash
# tetnic on nuc-ts (i5-1135G7, Iris Xe TGL GT2 via Mesa ANV, 30 GB shared RAM): LFM2.5-24B-A2B QAD-Q4_0 GGUF.
# Knobs copied from amd5900 ~/k1/run_live.sh (tetnic Vulkan path); sizes trimmed for 30 GB.
export VLLM_VULKAN_WEIGHT_FORMAT=gguf VLLM_VULKAN_RUST_MODEL=1 VLLM_GGUF_KEEP_RAW=1 VLLM_VULKAN_DISABLE_ATTN=${VLLM_VULKAN_DISABLE_ATTN:-1}
export VLLM_VULKAN_SPIN=${VLLM_VULKAN_SPIN:-1}
# Expert grouped-GEMM shader (10-21): f32_f16acc -> f16. Prefill 82.4/90.6/76.7 -> 97.3/100.1/84.8,
# reproduced 94.5/99.8/84.0 at 1k/4k/20k (+14.7 to +18.1%, past the ~6% noise floor). Output verified
# byte-identical to baseline across 4 long free-form prompts, so the speed is not bought with quality.
# The dense equivalent (LLM_MM) was a null across all five variants - the gain is expert-path specific.
export VLLM_VULKAN_LLM_MMID=${VLLM_VULKAN_LLM_MMID:-f32_f16acc} VLLM_VULKAN_LLM_MM=${VLLM_VULKAN_LLM_MM:-f32_f16acc}
export VLLM_VULKAN_ATTN_SPLIT_MIN=${VLLM_VULKAN_ATTN_SPLIT_MIN:-1} VLLM_VULKAN_ATTN_SPLIT_CHUNK=${VLLM_VULKAN_ATTN_SPLIT_CHUNK:-256}
# Iris Xe (measured 10-17, LFM decode chain): subgroup 16 + hybrid-reduction Q4_0 matvecs (dense and expert)
# Grouped-MoE token chunk (10-21): envs.py default 768 costs 3 grouped iterations per 2048-token prefill
# chunk (768/768/512), each paying 2 alloc_activation + bincount + 2 host tobytes + 2 dispatches. 2048 =
# one iteration. Measured pure prefill 84.4 -> 90.6 tok/s @4k and 70.7 -> 76.7 @20k, reproduced twice.
export VLLM_VULKAN_MOE_GROUP_TOKENS=${VLLM_VULKAN_MOE_GROUP_TOKENS:-2048}
export VLLM_VULKAN_SUBGROUP_SIZE=${VLLM_VULKAN_SUBGROUP_SIZE:-16}
export VLLM_VULKAN_Q4_0_MV=${VLLM_VULKAN_Q4_0_MV:-64x4} VLLM_VULKAN_Q4_0_IDMV=${VLLM_VULKAN_Q4_0_IDMV:-64x4}
export VLLM_CPU_KVCACHE_SPACE=${VLLM_CPU_KVCACHE_SPACE:-10}
export VLLM_CPU_OMP_THREADS_BIND=${VLLM_CPU_OMP_THREADS_BIND:-0-3}
# tetnic IPC door (msgpack/ZMQ, tetnic_ipc.py) + token-block API (dev mode). Default ON; set VLLM_TETNIC_IPC_PORT= (empty) to turn the door off.
export VLLM_SERVER_DEV_MODE=${VLLM_SERVER_DEV_MODE-1} VLLM_TETNIC_IPC_PORT=${VLLM_TETNIC_IPC_PORT-8112}
# usage.prompt_tokens_details.cached_tokens in responses (what DSH shows as cache rate); PROMPT_DETAILS_ARGS= (empty) turns it off.
# Reasoning parser (tetnic lfm2): the template opens <think>, so without a parser the answer comes back as "reasoning ... </think> answer"
# in content and breaks harnesses (HumanEval). lfm2 puts the reasoning in the reasoning field, the answer in content. RP= (empty) turns it off.
RP=${RP-lfm2}
M=$HOME/models/LiquidAI
exec $HOME/projects/venv-tetnic/bin/vllm serve $M/LFM2.5-24B-A2B-GGUF/LFM2.5-24B-A2B-QAD-Q4_0.gguf --load-format gguf \
  --tokenizer $M/LFM2.5-24B-A2B-hf --hf-config-path $M/LFM2.5-24B-A2B-hf --enforce-eager \
  --served-model-name ${SERVED:-LFM2.5-24B-A2B-Q4_0-tetnic} --max-model-len ${MAX_LEN:-131072} --max-num-seqs ${MAX_SEQS:-4} \
  --max-num-batched-tokens ${MAX_BATCHED:-2048} ${PREFIX_ARGS---enable-prefix-caching} --port ${PORT:-8111} \
  ${EXTRA_ARGS---enable-log-requests --max-log-len 400 --enable-auto-tool-choice --tool-call-parser lfm2 --enable-chunked-prefill} ${RP:+--reasoning-parser $RP} ${PROMPT_DETAILS_ARGS---enable-prompt-tokens-details}
