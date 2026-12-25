# Qwen4-35B-A3B on a 96 GB Blackwell card

## What you get

A model with 35 billion parameters on one RTX PRO 6000 (96 GB), for conversations of up to a million tokens. With 64 conversations busy at the same time, each one got about 15 tokens per second, 771 together.

We rented this card by the hour. It was shared with other customers and reached through the provider's own software, so your speeds will differ. [Renting a GPU](renting-a-gpu.md) explains how to recognise that.

## What you need

| | We had |
|---|---|
| Card | RTX PRO 6000 Blackwell, 96 GB |
| Processor | 6 cores |
| Computer memory | 96 GB |
| Disk | 133 GB |
| System | Ubuntu 24.04, Python 3.12, driver 580.178.04, CUDA 13.1 |

## Get the model

| | Where | Size | Licence |
|---|---|---|---|
| Model | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 60 GB | Apache 2.0 |
| Drafter | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 0.8 GB | Apache 2.0 |

FP8 stores each number in 8 bits. The original with 16 bits is 114 GB and doesn't fit on this card.

The drafter is a small second model. It guesses the next tokens, and the big model checks every guess.

## Start it

Build the engine as the [README](../../../README.md) says, with `TORCH_CUDA_ARCH_LIST=12.0` for this card. Then:

```bash
vllm serve Qwen/Qwen4-35B-A3B-FP8 --host 127.0.0.1 --port 8000 \
  --max-model-len 1048576 \
  --max-num-seqs 64 \
  --speculative-config '{"method": "dflash", "model": "RadixArk/Qwen4-35B-A3B-Dflash2", "num_speculative_tokens": 7}'
```

We put this line together from our notes. The settings are the ones we used, but we did not run it in exactly this form.

- `--max-model-len 1048576`: the longest conversation. One that long needs about 21 GB for itself.
- `--max-num-seqs 64`: how many conversations run at the same time. More is not better, see the table.
- `num_speculative_tokens 7`: how many tokens the drafter guesses ahead.

## Is it right?

Ask: "Explain in your own words why the sky is blue." You should get a clear text about light being scattered in the air. Read the answer before you look at the speed. Broken text means that something is wrong with the build, the driver or the card. A bad drafter makes the engine slow, but not wrong.

## What we measured

14 December 2026. All conversations busy at once, each with a different text, 256 tokens written per answer, no random choice, thinking off.

| Conversations at once | 4,000 tokens long: together | each | 20,000 tokens long: together | interrupted |
|---|---|---|---|---|
| 16 | 640 tok/s | 42.8 tok/s | not measured | not measured |
| 32 | 731 tok/s | 23.7 tok/s | 257 tok/s | 2 |
| **64** | **771 tok/s** | **14.6 tok/s** | 228 tok/s | 9 |
| 128 | 144 tok/s | 1.6 tok/s | 80 tok/s | 21 |

"Interrupted" means that memory ran short: the engine put a conversation aside and had to compute it again later.

A single conversation with this drafter was not measured on its own. With another kind of drafting (`mtp`, 3 tokens ahead) one conversation reached 247 tok/s on 12 December.

With 64 conversations, the card had room for about 2.26 million tokens in total.

## If it goes wrong

- **It gets very slow with many conversations:** lower `--max-num-seqs`.
- **`cudaErrorUnsupportedPtxVersion`, or "CUDA compiler and CUDA toolkit headers are incompatible":** there are two CUDA versions on the machine, and the wrong one is used. [Renting a GPU](renting-a-gpu.md) has the fix.
- **Broken text, or a crash with "illegal memory access", on a rented card:** the card may not really be in your machine. Start with `VLLM_DISABLE_UVA=1` in front of the command.

## What didn't work

**128 conversations at once.** Everything becomes slow. We suspect that the fast prepared paths of the engine only cover about 32 conversations with this drafter, but we have not tested that.
