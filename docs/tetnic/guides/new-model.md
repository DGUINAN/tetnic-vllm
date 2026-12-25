# A model we have not tried with tetnic-vllm

Go in this order: is it supported, does it start, are the answers good, and only then, how fast is it.

If your graphics card is new to us too, first get a small, well-known model running with [the guide for a new card](new-card.md). Then you know that a problem comes from the model.

## 1. Is it supported?

Open the file `config.json` of the model and look for `architectures`. Then look for that name in the [list of supported models](../../models/supported_models.md).

If it isn't there, the engine can't run the model yet. Adding it is work on the code, and a good subject for a pull request.

## 2. Will it fit?

Add up the sizes of the model's files. The card needs that much memory, and more for the conversations. If it is too big, look for the same model in a smaller format, such as FP8 or AWQ.

Read the licence on the model's page too. It says what you may use the model for.

## 3. Start it

```bash
vllm serve /path/to/model \
  --served-model-name my-model \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --max-num-seqs 1
```

### GGUF files

GGUF support comes as an extra package and is still experimental:

```bash
uv pip install vllm-gguf-plugin
vllm serve /path/to/model.gguf --tokenizer maker/original-model
```

`--tokenizer` names the original model that the GGUF file was made from. A model that runs in another program as GGUF doesn't automatically run here.

## 4. Are the answers good?

Ask a few questions with `"temperature": 0` and read the replies completely. Try at least one long one. Watch for:

- text that repeats itself or drifts into another language
- answers that never end: often the wrong chat template
- `<think>` in the middle of an answer: the reasoning parser is missing

Many models need a parser for their thinking and for their tool calls. The model's page usually names them. For Qwen3 models it looks like this:

```bash
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

If you want to use tools, test one: the reply has to contain the tool's name and its arguments under `tool_calls`, not as text. Test it with exactly the model you will use. A smaller one from the same family can behave differently.

## 5. How fast is it?

Measure with `vllm bench serve`, as in step 6 of [the guide for a new card](new-card.md), first with one conversation and then with several.

Then try the speed-ups one by one, and read an answer after each. If a model has a matching drafter (a small model that guesses the next tokens), it often helps the most.

## It works, or it doesn't

Tell us either way, with [Share your setup](share-your-setup.md). The exact command and the exact model file are the most useful part.
