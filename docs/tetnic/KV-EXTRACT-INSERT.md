# KV extract / insert (tetnic token-block API, "G8") and Vulkan KV-mirror seeding

Status 2026-10-23: working and verified on nuc (LFM2.5-24B-A2B) and amd5900 (Qwen3.6-35B-A3B). Written by Claude (Sonnet 5.5) for Daniel.

## What it is

Take the KV cache for a token prefix out of one running server and put it into another (or the same one after a cache wipe), so a request
with that prefix starts from the restored state instead of prefilling. It works for hybrid models: full-attention KV *and* the recurrent
(mamba / short-conv / GDN) state. The two engines must have the same model and the same cache layout, nothing else is promised.

Door: the tetnic IPC endpoint (`vllm/entrypoints/tetnic_ipc.py`, msgpack over ZMQ, `VLLM_TETNIC_IPC_PORT`, default 8112 on both boxes; needs
`VLLM_SERVER_DEV_MODE=1`). Allowed utility calls: `tetnic_list_blocks`, `tetnic_extract_blocks`, `tetnic_insert_blocks`.

| call | arguments | returns |
|---|---|---|
| `tetnic_list_blocks` | `token_ids` | per block: hash, parent, block id held in each KV group; `cached_prefix_blocks` (what a request with this prefix would hit); for hybrid models also `hybrid`, `group_kinds`, `cached_prefix_blocks_by_group`, `state_blocks` |
| `tetnic_extract_blocks` | `token_ids` | `{format:2, block_size, num_blocks, blocks, group_kinds, layers:{signature,groups,tensors}, payload}`; error `no cached prefix for these tokens` if nothing is cached |
| `tetnic_insert_blocks` | `token_ids, num_blocks, layers, payload` (exactly as extract returned them) | `{inserted_blocks, kept_blocks, bytes_written, cached_prefix_blocks}` |

Prefix caching must be on (the block hashes come from the block hasher). Test client: `recipes/lfm2.5-24b-a2b-nuc/g8_roundtrip_test.py`
(env `MODEL`, `NFACT` = prompt size, arg = max tokens; `NOOTHER=1` skips the stale-mirror setup).

## Payload format 2 (`vllm/v1/worker/tetnic_kv_pages.py`)

* The KV cache config places layer `l`'s page for block `b` at `offset + l*layer_stride + b*block_stride` inside a `KVCacheTensor`. A page is copied
  as raw bytes, so one code path serves attention K/V and recurrent state on either model runner.
* Which pages: an attention group contributes blocks 0..L-1 of the cached prefix; a recurrent group contributes **one** block, its state at block L-1
  (the only block that holds state). L = `cached_prefix_blocks`.
* Order: for each KVCacheTensor, for each layer in it, for each block id of its group.
* `signature` = sha1 of group types + tensor layout. Insert refuses (nothing written) when the signature or payload size differs. This is the rule
  that makes it **same-architecture only**: same model, same block size, same dtype, same CPU kernel layout.
* Insert allocates only the pages the engine does not already cache, writes them, registers the prefix hashes per group (attention blocks under
  their own hash, the state under block L-1's hash), then frees them so they sit in the prefix cache as evictable blocks. Existing pages are kept,
  not rewritten (second insert returns `inserted_blocks 0, kept_blocks N`).
* Old single-group payloads (`layers` is a list) still go through `_tetnic_extract_legacy` / `_tetnic_insert_legacy` where a runner has the older
  per-layer calls.

Code: `vllm/v1/engine/core.py` (extract/insert/list), `vllm/v1/worker/gpu_worker.py` (`tetnic_kv_caps`, `tetnic_read/write_pages`), both model runners
(`gpu_model_runner.py` v1 - the one the Vulkan/CPU plugin wraps - and `gpu/model_runner.py` v2).

## The mirror problem and its fix (plugin repo `vllm-vulkan`)

On the Vulkan boxes the CPU KV cache is authoritative, but decode attention runs on the GPU from a per-request **mirror** (fp8 by default,
`VLLM_VULKAN_KV_MIRROR`), built while the request prefills from position 0. A request that starts from restored KV (or a prefix hit, or after
preemption) never computed those rows, so it had no mirror and decoded on the slower CPU attention path - slower (nuc: 13.5 s vs 7.4 s) and
rounded differently (text differed from a cold run).

Fix (`decode_engine.py`, `AttnLayerEngine.capture`, plugin commit 711a249 on `claude-nuc`, merged into `plugin-5900-seed-1023`): when a request
has `start > 0` and no (or a lagging) mirror, rebuild the mirror from the CPU attention cache pages (`_cache_rows` + `_seed_ops`). Result on nuc:
cold, natural prefix hit and restored-KV decodes are byte-identical, restored hit 7.4 s = natural hit.

**Layout decoder = per CPU attention kernel.** `_cache_rows` decodes only the CPU attention cache of the `vec` ISA:
`[num_blocks, KV, block_size, 2*D]`, per (block, head) K column-major (token t, dim i at `i*block_size + t`) then V row-major (`t*D + i`)
(`csrc/cpu/cpu_attn_vec.hpp`, reshape_and_cache). AMX / vec16 / other caches use different layouts.

**Self-check.** The first time a layer prefills a request from position 0 (it then has the K/V it computed *and* the cache rows vLLM wrote),
`_verify_seed` decodes the cache rows and compares with `torch.equal`. Match -> seeding enabled for that layer. Mismatch, other ISA, or any
exception -> seeding disabled for that layer and a warning `KV mirror seeding disabled ...` is logged; those requests keep the old CPU path. A
wrong layout is never trusted silently. To support another kernel, add a decoder for its layout; the same self-check validates it.

Shared first block: the mirror key is a request's first block, which prefix caching lets several live requests share. A contended key gets no
mirror (rows take the CPU path), see plugin commit a24762a; seeding respects that.

`LfmLayerEngine` (nuc) is not a subclass of `AttnLayerEngine`; it borrows `capture`, `seed_ok`, `_cache_rows`, `_seed_ops`, `_verify_seed` explicitly
(missing `seed_ok` crashed the engine on 10-23 until that was added).

## Verified results

| machine / model | prompt | payload | extract / insert | result |
|---|---|---|---|---|
| nuc, LFM2.5-24B-A2B Q4_0 | 1455 tok | 45 blocks + 3 states, 31.5 MB | 0.11 s / 0.09 s | inserted == cold byte-identical, cached 1440, hit 7.4 s (cold 24.7 s); also on the merged vLLM-main tree |
| amd5900, Qwen3.6-35B-A3B denseQ5K | 8286 tok | 7 blocks + 3 states, 216 MB | 0.65 s / 0.76 s | inserted == cold byte-identical, cached 7392, hit 15.5 s (cold 105 s) |

Wrong-signature insert refused; second insert keeps all pages. amd5900 note: decode on a prefix hit measured 15.3 tok/s vs 15.2 cold *without*
seeding (baseline run), so on that box the mirror gap did not show as a speed loss at 4-8k context; seeding is installed there and the self-check
logged no "seeding disabled" line, but I did not prove it is active (no counter exists). Add a log line or counter if that matters.

## Operating notes

* nuc: `~/projects/nuc-tetnic/run_lfm.sh` has the IPC door default ON. amd5900: `~/k1/run_live.sh` now also (backup `run_live.sh.bak-20261023-ipc`).
* Plugin is a non-editable wheel copy in each venv's site-packages: editing the plugin repo does nothing until the .py files are copied/rebuilt
  (backups `*.bak-20261023-preseed` there).
* Rollback of the amd5900 deploy: see `~/k1/DEPLOY-LOG.txt` (2026-10-23 entry).
* Not covered: AMX / vec16 / fp8-cache CPU layouts (decoder missing -> old path), non-Vulkan GPU runners (use `tetnic_read_pages` directly, no mirror),
  moving payloads between different architectures (refused by signature).
