# Prostetnic (tetnic)

**tetnic** is [vLLM](https://github.com/vllm-project/vllm) `main` with
first-class **NVIDIA V100 (SM70)** support and a KV-cache core rewritten in
C++. See **[TETNIC.md](TETNIC.md)** for what it adds, measured results and how
to run it.

### Credits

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

This is tetnic-vllm, and it is built from source. (`uv pip install vllm` gives you the original vLLM, without our changes.)

You need Linux, an NVIDIA card with its driver, the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) 13.0, [uv](https://docs.astral.sh/uv/), [Rust](https://rustup.rs), and from your distribution: `git g++ cmake pkg-config libnuma-dev protobuf-compiler`. On Ubuntu 24.04 these are the right versions.

```bash
git clone https://github.com/DGUINAN/tetnic-vllm
cd tetnic-vllm
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -r requirements/build/cuda.txt nanobind
uv pip install -r requirements/cuda.txt
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
export VLLM_TARGET_DEVICE=cuda SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+tetnic
export TORCH_CUDA_ARCH_LIST=8.6    # your card: 7.5 = RTX 20, 8.6 = RTX 30, 8.9 = RTX 40, 12.0 = RTX 50
export MAX_JOBS=5 NVCC_THREADS=2   # about 3 GB of memory for each job; use fewer if yours runs short
uv pip install -e . --no-build-isolation --no-deps
python csrc/kv_core/setup_kv_core.py build_ext --inplace
vllm serve <a model from Hugging Face>
```

The build takes an hour or more, because every kernel is compiled for your card. Ready-made packages for the most common cards are coming, so that nobody has to compile.

A V100 needs a CUDA 12 toolkit and a build for `7.0` alone, because CUDA 13 no longer supports that card. It gets a package of its own.

What we add to vLLM is in [TETNIC.md](TETNIC.md).

Visit our [documentation](https://docs.vllm.ai/en/latest/) to learn more.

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
