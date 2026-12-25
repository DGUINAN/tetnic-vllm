# tetnic-vllm on a graphics card we have not tried

We have no numbers for your card, so this guide promises none. It shows how to find out whether the card works, and how to get from the first answer to a good configuration.

Start with the [README](../../../README.md): it explains how to install and build.

## 1. Find the architecture number of your card

```bash
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
```

The number under `compute_cap` says which code the card can run. Some examples:

| Number | Cards |
|---|---|
| 7.0 | V100 |
| 7.5 | RTX 20 series, T4 |
| 8.0 | A100 |
| 8.6 | RTX 30 series |
| 8.9 | RTX 40 series |
| 9.0 | H100 |
| 12.0 | RTX 50 series, RTX PRO 6000 Blackwell |

## 2. Build for that number only

Set `TORCH_CUDA_ARCH_LIST` to your number before you build, for example:

```bash
export TORCH_CUDA_ARCH_LIST=8.9
```

Every further number makes the build longer and does nothing for your card.

A V100 needs the CUDA 12 toolkit, because CUDA 13 can't build for 7.0 any more. Build for 7.0 alone.

## 3. Start small and plain

```bash
vllm serve /path/to/model \
  --served-model-name my-model \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 \
  --max-num-seqs 1 \
  --enforce-eager
```

- `--max-model-len 4096` keeps conversations short, so they need little memory.
- `--max-num-seqs 1` answers one conversation at a time.
- `--enforce-eager` switches off a speed-up (CUDA graphs) that takes time and memory at the start. Remove it once everything works.

If a mixture-of-experts model stops with an error from its expert code, add `--moe-backend triton`. That is the general way to run experts. It is usually slower, but it doesn't need code written for your card.

## 4. Read the answers

Ask something you know the answer to, and read the whole reply:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "my-model", "temperature": 0, "messages": [{"role": "user", "content": "Explain in five sentences why the sky is blue."}]}'
```

Do this before you look at any speed. A card can write garbage very fast.

## 5. Then grow, one step at a time

Change one setting, start again, and read an answer again.

1. Remove `--enforce-eager`.
2. Raise `--max-model-len`.
3. Raise `--max-num-seqs`.
4. Raise `--gpu-memory-utilization` if the card has memory left.

While it starts, the engine writes a line that begins with `Maximum concurrency for`. It says how many conversations of full length fit into the card's memory.

## 6. Measure

```bash
vllm bench serve --model my-model --tokenizer /path/to/model \
  --host 127.0.0.1 --port 8000 \
  --dataset-name random --random-input-len 1000 --random-output-len 500 \
  --num-prompts 8 --max-concurrency 1
```

Run it again with a higher `--max-concurrency`. Watch the card meanwhile with `nvidia-smi`: a hot card, or one at its power limit, slows down.

## If something goes wrong

| What you see | What to try |
|---|---|
| `no kernel image is available` | The build doesn't contain your card's number. Build again with the number from step 1. |
| `CUDA out of memory` | A lower `--max-model-len`, then a lower `--max-num-seqs`, then a smaller model or a smaller file of the same model. |
| It only starts with `--enforce-eager` | Keep it, and tell us: that is a bug. |
| The model is not supported | That has nothing to do with the card. See [a model we have not tried](new-model.md). |

## It works, or it doesn't

Tell us either way, with [Share your setup](share-your-setup.md). Your card is then no longer one we have not tried.
