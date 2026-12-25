# allreduce/ — 1Cat tile-runtime custom all-reduce (vendored)

**Origin:** 1Cat-vLLM (https://github.com/1CatAI/1Cat-vLLM), commit
`949728e891aaeb43285e6730aa8b7abc8b986acc`, files `csrc/custom_all_reduce.cu`,
`csrc/custom_all_reduce.cuh`, `csrc/sm70_tile_runtime_signal.cuh`,
`csrc/custom_quickreduce.cu`, `csrc/cub_helpers.h`, `csrc/quickreduce/`.

**License:** Apache-2.0 (1Cat-vLLM root LICENSE).

**Why vendored:** the traced production kernel is 1Cat's rewrite —
`vllm::cross_device_reduce_1stage` with `vllm::sm70_tile_runtime::` signal
types (runtime trace 2026-09-28, inventory lines 44-51: 3.1 s GPU, all
phases). The op NAMES are upstream vLLM's; the kernel that runs is 1Cat's.

**Files:**

- `custom_all_reduce.cuh` — the rewrite: `sm70_tile_runtime::` FlagType /
  Signal / RankData / RankSignals (lines 338-341), the reduce and engine
  kernels (1282/1335), `CustomAllreduce` (1661). Note the frozen
  accumulation order (comment at lines 11-12) — the contract the parity
  test checks bitwise.
- `custom_all_reduce.cuh`'s includes: `cub_helpers.h` (byte-identical to
  the tree's own `csrc/cub_helpers.h` — verified with `diff`) and
  `sm70_tile_runtime_signal.cuh` (includes only `<cstdint>`).
- `custom_quickreduce.cu` + `quickreduce/` — the `qr_*` ops (default-off;
  kept so the tree's existing custom_ar binding surface stays complete).
- `cub_helpers.h` — copy kept here so this directory is self-contained;
  the tree's copy is unchanged and still used by the tree's own build.

**How it is wired (decision 4, Claude 2026-12-14 — shape (b), replace
impls; AMENDED by Claude's BLOCKER scope fix, same day):** these files are
NOT built into `vllm._sm70_prod_C` and are NOT registered here. The 1Cat
`CustomAllreduce` impls are ported behind the tree's existing
`_C_custom_ar` registration (the `torch_bindings.cpp` def block — the
superset: `stable::Tensor` graph APIs — is untouched; one registration,
zero Python changes), but **V100-ONLY**: the port lives in THIS directory
(`custom_all_reduce_stable_abi.cu`, `torch::stable::Tensor` surface) and
the CMake `VLLM_1CAT_AR` gate (CMakeLists.txt) swaps it into
`VLLM_STABLE_EXT_SRC` **only when the CUDA arch list is exactly `7.0`**.
Every other build (Blackwell, Ampere, ROCm, any TP>1 box) compiles the
tree's UNTOUCHED upstream `csrc/custom_all_reduce.cu` +
`csrc/custom_collective_common.cuh` (byte-identical to the merge base).
The port's `#include "custom_all_reduce.cuh"` resolves via the
`csrcAliases/sm70_ar/` trampoline dir (CMake `target_include_directories
BEFORE`, added only on the sm_70 build) to the vendored
`custom_all_reduce.cuh` here — which carries the two stable-ABI-boundary
reconciliations (the `vllm::sm70ar::` alias block and the ag/rs backend
declarations). The earlier in-place swap (f5e77f7bf4: the tree's general
AR files forward/replaced) was reverted by the scope fix.
`custom_quickreduce.cu` + `quickreduce/` stay vendored-but-unbuilt (ROCm
uses the tree's own `csrc/rocm/quickreduce/`).

**Divergence from 1Cat-vLLM 949728e891 (ODR isolation, Claude review
2026-12-14):** `custom_all_reduce.cuh`'s entire content lives in
`namespace vllm::sm70ar` (upstream 1Cat has it in `namespace vllm`), and
the port `.cu` qualifies every type accordingly (`vllm::sm70ar::
CustomAllreduce` / `Signal` / `kSm70*`). Reason: on the sm_70 build,
`_C_stable_libtorch` links BOTH this port AND the always-compiled
`csrc/custom_all_gather_reduce_scatter.cu`, whose upstream
`vllm::CustomAllreduce` has a DIFFERENT layout (Signal 4752 B vs the
tile-runtime 34816 B). Two definitions of the same class in one `.so`
would be an ODR violation even when the linker accepts them; separate
namespaces make collision impossible by construction. The vendored
`custom_all_reduce.cu` (the 1Cat original, `torch::Tensor` surface) is
NOT built on this tree — it would need the same qualification if ever
built; kept verbatim as the vendor-of-record reference.

**Proof obligation (ai-2 sm_70 parity-window build — hal has no CUDA):**
`nm -C` on the built `_C_stable_libtorch*.so` must show NO
`vllm::CustomAllreduce` symbol defined twice with different sizes (the
upstream one from custom_all_gather_reduce_scatter.cu, the 1Cat one as
`vllm::sm70ar::CustomAllreduce`), and the CPU import check must still
pass.

**Ops that change behavior with this replace:** `init_custom_ar`,
`all_reduce`, `register_buffer`, `dispose`, `meta_size`,
`get_graph_buffer_ipc_meta`, `register_graph_buffers`,
`allocate_shared_buffer_and_handle`, `open_mem_handle`,
`free_shared_buffer`. Ops that stay as the tree's (mnnvl/qr/TP4/TP8
extras): unchanged — 0 production references on V100/TP=2 (mnnvl paths are
no-op-fallback; qr default-off).

**Not taken:** `custom_all_reduce_test.cu`, `custom_all_gather_reduce_scatter*`
(tree has its own upstream-lineage copies), the 16 extra 1Cat all-reduce ops
(TP4/TP8 push, fused AR+RMSNorm, tile_runtime extras) — unused here; they
are the reference for a later TP=4 (inventory lines 49-51).