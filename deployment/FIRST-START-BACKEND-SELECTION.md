# How tetnic-vllm chooses how to run a model on first start

**Status:** design, agreed direction (Daniel, 2026-11-13). Written by Claude (Opus 5.5) from the 2026-11-12/13 session.
**Scope:** every tetnic-vllm install, and first of all the small **install-helper model** that guides new users
through setup. Not tuned for big datacenter deployments (out of scope for the first release).
**Goal:** one release that runs on whatever hardware people have, without compiling on their machine, and picks the
fastest path that actually works there.

---

## 1. The procedure: probe → rank → fit → verify → derive → remember

### 1. Probe the hardware
- **CPU:** vendor, instruction sets (SSE4, AVX, AVX2, FMA, F16C, AVX-512, AMX), physical cores, NUMA nodes, RAM.
- **NVIDIA GPUs** (NVML): architecture (sm_XX), VRAM, driver version.
- **Vulkan devices:** device type (discrete / integrated / CPU), VRAM or unified memory, fp16, integer dot product,
  cooperative matrix (matrix cores). **Always exclude CPU-type Vulkan devices** (Mesa llvmpipe / lavapipe): measured
  ~20x slower than native CPU code (§4).
- **Free disk** (model + KV + caches).

### 2. Rank the candidate backends
From a capability table, fastest first:
1. **CUDA**: supported architecture *and* driver.
2. **Vulkan, discrete GPU.**
3. **Vulkan, integrated GPU** (unified memory: AMD APUs incl. Strix Halo, Intel Iris Xe, older AMD Vega).
4. **CPU tier:** AMX (`_C`) > AVX-512 (`_C_AVX512`) > AVX2 (`_C_AVX2`) > x86-64 baseline (`_C_BASE`).

### 3. Fit check
Model weights + KV cache for the target context against the chosen device's memory (VRAM, the unified-memory share,
or RAM). The result sets context length and batch size, or drops to the next backend if it does not fit.

### 4. Verify with a short benchmark, in a separate process
Run ~16 generated tokens and a ~256-token prompt on the top one or two candidates (5–10 s total) and keep the faster.
**The probe must run in a subprocess.** A dependency can still kill the process on unusual hardware (2026-11-13 on
forge: Intel MKL inside PyTorch picked an AVX-512 kernel on an AVX-only CPU and died with SIGILL at model load).
Isolated, that becomes "try the next candidate" instead of a dead install.

**Minimum-performance gate (Daniel, 2026-11-13: "it makes sense not to waste time on something if it is not
needed").** If the best candidate is below the minimum, the local model does not run. We do not tune for hardware
that cannot reach a usable speed. Each threshold is a startup knob; starting values for the setup helper:

| Measure | Minimum | Why |
|---|---|---|
| Decode | ≥ 5 tok/s | about reading speed |
| Prefill | ≥ 30 tok/s | a 1,000-token question answered in ~30 s |
| First start (to healthy) | ≤ 2–3 min | the user is waiting |

Below the minimum: refuse with a clear message (what was measured, what is needed, what would fix it: a GPU or
iGPU driver, more RAM, a smaller model). An explicit override flag runs anyway. Every refusal is recorded in the
install report (step 6) so real-world data decides whether a hardware class deserves more work. Open (Daniel):
whether a refusal covers only the local model, with the helper served by another tetnic node instead.

### 5. Derive the settings
- **Threads = physical cores of one NUMA node, minus one.** vLLM's default keeps one physical core free for the API
  server and engine loop; taking it too made forge decode slower (4.9 → 4.25 tok/s, 2026-11-13: every matmul waits
  for the thread that shares its core with those processes, and decode is bandwidth-bound so the extra core adds
  little). Hyperthreads made decode slower on forge (llama.cpp 12.0 → 8.0 tok/s); spreading over two NUMA nodes made
  ai-2 slower (6.2 → 5.5 tok/s).
- **NUMA binding** (CPU and memory) on multi-node machines.
- **`MKL_ENABLE_INSTRUCTIONS=AVX` on AVX-only CPUs** (held for two clean starts on forge; the original crash was
  intermittent, so it stays a safety setting).
- **Eager mode by default** (`--enforce-eager`): 75 s to healthy on forge versus 40+ minutes with `torch.compile`.
  Compiling, if wanted, happens later in the background and is cached; a user never waits for it on first start.
- KV cache size and context from the fit check.

### 6. Remember the decision
Save the plan keyed by a **hardware fingerprint** (CPU model + flags, GPUs, driver versions) together with the measured
speeds. Later starts reuse it and skip the probe; a hardware or driver change re-runs it. The same record is what the
install helper later reports (opt-in, anonymous) into tetnic's own decentralized store, so real-world attempts and
failures decide which build targets come next.

---

## 2. Build targets for the first release (Daniel, 2026-11-13)

- **NVIDIA (CUDA), popular cards only:** sm_70 (V100; needs a CUDA 12 build, CUDA 13 dropped Volta), sm_86 (RTX 30xx,
  A10/A40), sm_89 (RTX 40xx, L4/L40), sm_120 (RTX 50xx), plus PTX of the newest for forward compatibility. Add
  sm_75 / sm_80 / sm_90 only when usage data shows demand.
- **AMD and Intel GPUs: Vulkan** (`vllm-vulkan` plugin). One build covers all of them: shaders ship as SPIR-V and the
  driver compiles them for its own chip. ROCm only on demand (large AMD datacenter cards).
- **CPU: the kernel tiers as fallback.** Rarely needed, but very good to have. Every tier compiled with explicit flags
  (never `-march=native`); a CI gate disassembles each tier and fails if it contains instructions its tier must not use
  (e.g. 0 AVX in `_C_BASE`); if a tier fails to load, fall back to the next lower one.
- **Release notes can say:** NVIDIA via CUDA (popular cards), AMD and Intel GPUs via Vulkan, any x86-64 CPU via the CPU
  tiers.

---

## 3. The helper model and the 4-bit plan

- **Model:** Qwen3.5-2B (Daniel: stay on it; a 4B model would be slower). Quality held at **38/40** on the
  exact-answer check on every machine; readable answers are good for setup guidance, with occasional factual slips.
- **Format: GGUF Q4_K_M only** (1.18 GiB, about a third of bf16). The file mixes Q6_K (43%, incl. the large
  embedding / output), Q4_K (41%) and Q5_K (16%).
- **CPU kernels to write (our own):** today the GGUF plugin expands Q4 to bf16 on CPU, so it runs at bf16 speed.
  1. **Prefill first** (the bigger gap): dequantize a weight tile into a small fp32 buffer, multiply with oneDNN/BLAS.
  2. **Decode:** dot products directly on the Q4_K/Q5_K/Q6_K blocks with activations quantized to int8 per block.
  3. Runtime instruction-set dispatch (SSE4 / AVX / AVX2+FMA / AVX-512) and fast substitutes where hardware is missing:
     mul+add for FMA, two SSE halves for 256-bit integer ops, software fp16/bf16 conversion.
  4. Correctness against the bit-exact CPU dequantizers already in the plugin (`dequant_cpu.py`).
  Estimate 2–3 days. ggml (llama.cpp, MIT) is the oracle; re-implement by intent, credit what is reused.
- **Scope after the minimum-performance gate (2026-11-13):** only the first version of the CPU kernels (step 1
  plus a simple fused-dequant decode, no hand-written SIMD). Expected on forge: prefill ~35–45 tok/s, decode
  ~6–8 tok/s (from 7.8 / 3.0), enough to pass the gate. The hand-tuned AVX GEMM and int8 decode (best case
  ~55–70 / 10–12, llama.cpp is 69 / 12) are DEFERRED until install reports show CPU-only users need them.
- **Test machines:** a nuc-class machine (Tiger Lake laptop CPU + Iris Xe via Vulkan, 19.8 tok/s decode) is the
  realistic supported bottom and the speed target. forge (2012 Xeon E5-2689, AVX only, no AVX2/FMA/F16C) stays as a
  nightly **correctness-only** check of the `_C_BASE` tier on a real old CPU (catches things like the MKL SIGILL that
  a forced tier on a newer CPU cannot).
- **Prototype (2026-11-13, forge `~/t2v-avx/gguf_cpu/`):** dequant bit-exact vs gguf-py on Q4_K/Q5_K/Q6_K/Q8_0;
  Q4 linear at 512 tokens = fp32 BLAS speed (~140 GFLOPS vs 23 for bf16); fused decode beats bf16 on every type.
- **Open question for the release session:** the bootstrap. If the helper runs *on* tetnic-vllm, the user must install
  tetnic-vllm (PyTorch alone ~700 MB) before the helper can help; consider a minimal runtime for the very first step.

---

## 4. Evidence (2026-11-13, Qwen3.5-2B, every GPU result verified 25/25 layers on the device)

| Machine / path | Prefill tok/s | Decode tok/s |
|---|---|---|
| hal: Strix Halo Radeon 8060S, Vulkan (llama.cpp, Q4_K_M) | 3996 | 128.7 |
| amd5900: Vega iGPU, Vulkan (llama.cpp, Q4_K_M) | 458 | 30.4 |
| nuc: Intel Iris Xe, Vulkan (llama.cpp, Q4_K_M) | 389 | 19.8 |
| ai-2: 2x Xeon E5-2696 v3, 8 cores 1 NUMA node, CPU (llama.cpp, Q4_K_M) | 164 | 20.1 |
| forge: Xeon E5-2689 AVX-only, CPU (llama.cpp, Q4_K_M) | 69 | 12.0 |
| ai-2, 8 cores: **tetnic-vllm** CPU `_C_AVX2`, bf16, eager | – | 6.2 |
| forge: **tetnic-vllm** CPU `_C_BASE`, bf16, eager | **7.7** | 3.0 |
| forge: Vulkan on CPU (lavapipe, llama.cpp) | 1.4 | 0.56 |

Startup to healthy (tetnic-vllm, eager): forge 75 s, ai-2 35 s. Compiled (`torch.compile`) on forge: 40+ min first
start, ~10 GB peak.

Not yet measured: our own `vllm-vulkan` plugin with this model (the Vulkan numbers above are llama.cpp's kernels).
