# tetnic-vllm

**The engine that runs the AI models in [tetnic](https://github.com/DGUINAN/tetnic).** It is [vLLM](https://github.com/vllm-project/vllm) with our changes. You can use it with a tetnic, or alone, like vLLM.

What we add:

- **NVIDIA V100 support**, a card vLLM no longer covers
- **Long conversations stay in the computer's memory**, so they don't have to be read again from the start
- **A page and cache core in C++** for many conversations at the same time
- **A door for tetnic**, so that a tetnic talks to the engine directly

Details, measurements and all settings are in **[TETNIC.md](TETNIC.md)**.

This repository is the source code. Ready-made packages for the most common cards are coming, so that nobody has to compile.

[How we work](#how-we-work) · [What you need](#what-you-need) · [Build](#build) · [Run it alone](#run-it-alone) · [Run it with a tetnic](#run-it-with-a-tetnic) · [If something goes wrong](#if-something-goes-wrong) · [Our notes](#our-notes-come-as-memories) · [New models and hardware](#bring-new-models-and-hardware) · [Credits](#credits)

## How we work

**We reimplement from intent.** We follow several projects closely, above all [vLLM](https://github.com/vllm-project/vllm) and [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM). When they have a good idea, we first ask what it is meant to achieve and why it was built that way. Then we write it so that it fits our engine. Sometimes we do take code over as it is. Either way we name where it came from, in [NOTICE](NOTICE) and in the folder itself.

**The core moves to C++.** vLLM does much of its bookkeeping in Python: which conversation owns which memory page, what can be reused, who comes next. We rewrite these parts, step by step, in a C++ core. The Python version stays beside it as a reference: tests run both and compare the results.

**That makes our merges complex.** When vLLM changes a part that is C++ here, taking over the lines is not enough. We have to understand the change and build its intent into our core. So a merge from vLLM takes us longer, and we can be some time behind. How we do it, step by step, is in [`cpp_recipes/`](cpp_recipes/HOW.md).

If you send us a change, please tell us the intent as well: what should be better afterwards, and how can we see it? That helps us more than the code alone.

## What you need

| | |
|---|---|
| System | Linux. We test the build on Ubuntu 24.04 |
| Graphics card | NVIDIA with its driver, version 580 or newer |
| NVIDIA toolkit | [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) 13.0 |
| Tools | [uv](https://docs.astral.sh/uv/) and [Rust](https://rustup.rs) |
| Packages | `git g++ cmake pkg-config libnuma-dev protobuf-compiler` |
| Room | about 40 GB of disk, and about 3 GB of memory for each compile job |

On Ubuntu:

```bash
sudo apt install git g++ cmake pkg-config libnuma-dev protobuf-compiler
```

**V100:** CUDA 13 no longer supports this card. It needs a CUDA 12 toolkit and a build for `7.0` alone, and it gets a package of its own.

## Build

```bash
git clone https://github.com/DGUINAN/tetnic-vllm
cd tetnic-vllm
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -r requirements/build/cuda.txt nanobind
uv pip install -r requirements/cuda.txt

export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
export VLLM_TARGET_DEVICE=cuda SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+tetnic
export TORCH_CUDA_ARCH_LIST=8.6    # your card: 7.5 = RTX 20, 8.6 = RTX 30, 8.9 = RTX 40, 12.0 = RTX 50
export MAX_JOBS=5 NVCC_THREADS=2   # fewer jobs if your memory runs short

uv pip install -e . --no-build-isolation --no-deps
python csrc/kv_core/setup_kv_core.py build_ext --inplace
```

This takes an hour or more, because every kernel is compiled for your card.

`uv pip install vllm` is something else: it gives you the original vLLM, without our changes.

## Run it alone

```bash
vllm serve Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000
```

The first start downloads the model. Then ask it something:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Hello!"}]}'
```

This small model is only for trying it out. Take any model that vLLM supports and that fits on your card.

`--host 127.0.0.1` matters: without it, everybody in your network can use the engine.

## Run it with a tetnic

This is the way we recommend. The engine and the tetnic run on the same computer, and the tetnic takes care of users, access keys, memories and the app on your phone.

> The tetnic program is not out yet; the first download comes after our security review. These steps are for then.

**1. Start the engine, with a door for the tetnic:**

```bash
export VLLM_TETNIC_IPC_PORT=8112
vllm serve <your model> --host 127.0.0.1 --port 8000
```

The log says `tetnic IPC endpoint listening` when the door is open. It listens on this computer only.

**2. Tell the tetnic where the door is.** In the folder of your tetnic, add this line to the file `.env`:

```
TETNIC_MODEL_DOOR=127.0.0.1:8112
```

**3. Restart the tetnic:**

```bash
./tetnic.sh up
```

Side by side it looks like this:

```
 your phone, browser, programs
              |
        tetnic (users, keys, memories)
              |  127.0.0.1:8112
        tetnic-vllm (the model, on your graphics card)
```

**Keep it safe:** let people in through the tetnic, never through the engine. Unless you set one up, the engine asks nobody for a key. So don't open its two ports, 8000 and 8112, to your network or the internet.

## If something goes wrong

| What you see | What helps |
|---|---|
| `cannot find the CUDA libraries` while building | The full CUDA toolkit is missing, or `CUDA_HOME` points to the wrong folder |
| The build is killed, or the computer freezes | Not enough memory: set `MAX_JOBS` to 2 |
| `no kernel image is available` | It was built for another card: check `TORCH_CUDA_ARCH_LIST` and build again |
| `out of memory` when a model starts | Take a smaller model, or add `--max-model-len 8192` |
| The tetnic doesn't show the model | Is the engine running, and is the number behind `TETNIC_MODEL_DOOR` the one in `VLLM_TETNIC_IPC_PORT`? |

Something else? Ask in the [Discussions](https://github.com/DGUINAN/tetnic-vllm/discussions), or open an [issue](https://github.com/DGUINAN/tetnic-vllm/issues) when something is broken. For a security problem, use "Report a vulnerability" under Security instead.

## Our notes come as memories

Getting a model to run well on a certain card takes many tries: which settings work, what is slow, what breaks, and why. We write this down while we work.

We will publish these notes as **memories**: short texts that an AI can read. A model that lives in a tetnic can look up what we learned about a model or a card, and help you set it up. You can read them too. They will cover:

- models we got running, with the settings we use
- cards and computers we tried, with the speeds we measured
- what did not work, so that you don't have to try it again

The first ones will come with tetnic.

## Bring new models and hardware

We only have a few kinds of cards here. You may have others, and we would love to see this engine run on them.

| You want to | Go to |
|---|---|
| Ask, tell, or show what you got running | [Discussions](https://github.com/DGUINAN/tetnic-vllm/discussions) |
| Suggest a model or a card | [Discussions](https://github.com/DGUINAN/tetnic-vllm/discussions) |
| Report something broken | [Issues](https://github.com/DGUINAN/tetnic-vllm/issues) |
| Add support or a fix yourself | [Pull requests](https://github.com/DGUINAN/tetnic-vllm/pulls). For something bigger, talk to us first in the Discussions |

When you share a result, these details help everybody: the model, the card and its memory, the processor, the exact start command, and the speed you measured. Results that went wrong are welcome too.

Good results can become part of the memories, with your name if you like.

## Licence

Apache 2.0, like vLLM. Parts from other projects keep their own licences, see [NOTICE](NOTICE).

## Credits

tetnic stands on the work of these projects; thank you.

- **[1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM)**: the V100 port this
  work grew out of. Its FlashAttention-V100 integration, DFlash2 speculative
  decoding for SM70, SM70 GDN (gated delta net) kernels, TurboMind FP8/W8A16
  GEMMs for Volta, FlashQLA SM70 TileLang prefill and many V100 fixes are the
  foundation of tetnic's V100 support. Parts are vendored or rewritten from
  intent here, with attribution in each directory and in [NOTICE](NOTICE).
- **[vLLM](https://github.com/vllm-project/vllm)**: the git ancestor of this
  repository.
- **FlashQLA** (Qwen team, Alibaba Group; MIT), carried by 1Cat:
  `vllm/third_party/flash_qla`.
- **[lmdeploy / TurboMind](https://github.com/InternLM/lmdeploy)** (Apache-2.0),
  via 1Cat: SM70 GEMM kernels.
- **FlashAttention-V100** (D. Skryabin; BSD-3): `flash-attention-v100/`.
- **Authors of this first codebase:** Daniel Guinan (founder), with Grok (xAI)
  and Claude Opus 5.5 (Anthropic) as co-authors.

---

# The original vLLM README

From here on, this is the page of the vLLM project.

<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Easy, fast, and cheap LLM serving for everyone
</h3>

<p align="center">
| <a href="https://docs.vllm.ai"><b>Documentation</b></a> | <a href="https://blog.vllm.ai/"><b>Blog</b></a> | <a href="https://arxiv.org/abs/2309.06180"><b>Paper</b></a> | <a href="https://x.com/vllm_project"><b>Twitter/X</b></a> | <a href="https://discuss.vllm.ai"><b>User Forum</b></a> | <a href="https://slack.vllm.ai"><b>Developer Slack</b></a> |
</p>

🔥 We have built a vLLM website to help you get started with vLLM. Please visit [vllm.ai](https://vllm.ai) to learn more.
For events, please visit [vllm.ai/events](https://vllm.ai/events) to join us.

---

## About

vLLM is a fast and easy-to-use library for LLM inference and serving.

Originally developed in the [Sky Computing Lab](https://sky.cs.berkeley.edu) at UC Berkeley, vLLM has grown into one of the most active open-source AI projects built and maintained by a diverse community of many dozens of academic institutions and companies from over 2000 contributors.

vLLM is fast with:

- State-of-the-art serving throughput
- Efficient management of attention key and value memory with [**PagedAttention**](https://blog.vllm.ai/2023/06/20/vllm.html)
- Continuous batching of incoming requests, chunked prefill, prefix caching
- Fast and flexible model execution with piecewise and full CUDA/HIP graphs
- Quantization: FP8, MXFP8/MXFP4, NVFP4, INT8, INT4, GPTQ/AWQ, GGUF, compressed-tensors, ModelOpt, TorchAO, and [more](https://docs.vllm.ai/en/latest/features/quantization/index.html)
- Optimized attention kernels including FlashAttention, FlashInfer, TRTLLM-GEN, FlashMLA, and Triton
- Optimized GEMM/MoE kernels for various precisions using CUTLASS, TRTLLM-GEN, CuTeDSL
- Speculative decoding including n-gram, suffix, EAGLE, DFlash
- Automatic kernel generation and graph-level transformations using torch.compile
- Disaggregated prefill, decode, and encode

vLLM is flexible and easy to use with:

- Seamless integration with popular Hugging Face models
- High-throughput serving with various decoding algorithms, including *parallel sampling*, *beam search*, and more
- Tensor, pipeline, data, expert, and context parallelism for distributed inference
- Streaming outputs
- Generation of structured outputs using xgrammar or guidance
- Tool calling and reasoning parsers
- OpenAI-compatible API server, plus Anthropic Messages API and gRPC support
- Efficient multi-LoRA support for dense and MoE layers
- Support for NVIDIA GPUs, AMD GPUs, Intel GPUs, and x86/ARM/PowerPC CPUs. Additionally, diverse hardware plugins such as Google TPUs, Intel Gaudi, IBM Spyre, Huawei Ascend, Rebellions NPU, Apple Silicon, MetaX GPU, Iluvatar CoreX GPU, and more.

vLLM seamlessly supports 200+ model architectures on Hugging Face, including:

- Decoder-only LLMs (e.g., Llama, Qwen, Gemma)
- Mixture-of-Expert LLMs (e.g., Mixtral, DeepSeek-V3, Qwen-MoE, GPT-OSS)
- Hybrid attention and state-space models (e.g., Mamba, Qwen3.5)
- Multi-modal models (e.g., LLaVA, Qwen-VL, Pixtral)
- Embedding and retrieval models (e.g., E5-Mistral, GTE, ColBERT)
- Reward and classification models (e.g., Qwen-Math)

Find the full list of supported models [here](https://docs.vllm.ai/en/latest/models/supported_models.html).

## Getting Started

How to build and run **tetnic-vllm** is at the [top of this page](#what-you-need).

For everything the two have in common, the vLLM documentation applies:

- [Installation](https://docs.vllm.ai/en/latest/getting_started/installation.html)
- [Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart.html)
- [List of Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)

## Contributing

We welcome and value any contributions and collaborations.
Please check out [Contributing to vLLM](https://docs.vllm.ai/en/latest/contributing/index.html) for how to get involved.

## Citation

If you use vLLM for your research, please cite our [paper](https://arxiv.org/abs/2309.06180):

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```

## Contact Us

<!-- --8<-- [start:contact-us] -->
- For technical questions and feature requests, please use GitHub [Issues](https://github.com/vllm-project/vllm/issues)
- For discussing with fellow users, please use the [vLLM Forum](https://discuss.vllm.ai)
- For coordinating contributions and development, please use [Slack](https://slack.vllm.ai)
- For security disclosures, please use GitHub's [Security Advisories](https://github.com/vllm-project/vllm/security/advisories) feature
- For collaborations and partnerships, please contact us at [collaboration@vllm.ai](mailto:collaboration@vllm.ai)
<!-- --8<-- [end:contact-us] -->

## Media Kit

- If you wish to use vLLM's logo, please refer to [our media kit repo](https://github.com/vllm-project/media-kit)
