# LFM2.5-24B-A2B on nuc-ts (Iris Xe, Vulkan): launcher + chat template

- run_lfm.sh: the launcher (live copy: ~/projects/nuc-tetnic/run_lfm.sh). Exports VLLM_SERVER_DEV_MODE=1 and VLLM_TETNIC_IPC_PORT=8112
  by default (set VLLM_TETNIC_IPC_PORT= empty to turn the IPC door off). Restart with ~/projects/nuc-tetnic/try.sh NAME.
- chat_template.jinja: Liquid template + one change (live copy: ~/models/LiquidAI/LFM2.5-24B-A2B-hf/chat_template.jinja, the
  tokenizer dir the server and the IPC door both load). chat_template_kwargs {"enable_thinking": false} pre-closes the think
  block (prompt ends "<think>\n\n</think>\n\n"), so the model answers directly. Unset/true = stock behaviour (prompt ends "<think>").
  The model card calls it a pure reasoning model with no off switch; this is an empirical, off-label mode: 9-49 tokens for short
  questions vs 105-510 with thinking. Quality on hard tasks with thinking off is NOT evaluated.
- chat_template.orig-liquid.jinja: the unmodified original.

- Reasoning parser: run_lfm.sh now defaults RP=lfm2 (vllm/reasoning/lfm2_reasoning_parser.py). The template opens <think>, so the output is
  "reasoning </think> answer"; without a parser a HumanEval-style harness sees the markup in content. With lfm2: reasoning -> the
  reasoning field, answer -> content, in both enable_thinking modes, streaming and not. A generation cut off while reasoning returns
  content=null (raise max_tokens). RP= (empty) turns the parser off.
