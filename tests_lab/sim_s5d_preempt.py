"""S5d sim: real Scheduler + SimpleCPUOffloadConnector (scheduler side) on CPU,
hybrid FA x G + Mamba align. The worker is simulated: stores and loads
dispatched in step k complete at step k+LAT. Reports, per resume of a
preempted request, where it landed (local + external hit) vs where it stopped.

Env: SIM_TREE (graft checkout), SIM_N, SIM_PROMPT, SIM_OUT, SIM_BLOCKS,
SIM_CHUNK, SIM_FA_GROUPS, SIM_RETENTION (-1 = None/dense, 0, or tokens),
SIM_CPU_BLOCKS, SIM_LAT (steps until a transfer completes).

Modes: VLLM_KV_HOST_PREEMPT_SNAPSHOT=off|async|sync. Parity: add
VLLM_KV_CORE=1 VLLM_KV_CORE_TABLES=1 VLLM_KV_CORE_TABLES_CHECK=1
VLLM_KV_CORE_TABLES_CHECK_EVERY=1 (any KvCoreDesync fails the run).
CPU only (CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1). Design S5d in
progress-reports/2026-09-25-kv-core-cpp-design.md.
"""
import json, os, sys
sys.path.insert(0, os.path.expanduser(os.environ.get(
    "SIM_TREE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import torch
from tests.v1.core.utils import create_requests
from vllm.config import CacheConfig, KVTransferConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec,
                                        KVCacheTensor, MambaSpec, SlidingWindowSpec)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata
from vllm.v1.structured_output import StructuredOutputManager
try:
    from vllm.v1.kv_cache_interface import register_all_kvcache_specs
except ImportError:
    from tests.v1.core.test_scheduler import register_all_kvcache_specs

E = lambda k, d: int(os.environ.get(k, d))
N, PROMPT, OUT, BLOCKS, CHUNK, G = (E("SIM_N", 8), E("SIM_PROMPT", 80), E("SIM_OUT", 40),
                                    E("SIM_BLOCKS", 120), E("SIM_CHUNK", 32), E("SIM_FA_GROUPS", 3))
RET, CPU_BLOCKS, LAT = E("SIM_RETENTION", 16), E("SIM_CPU_BLOCKS", 4000), E("SIM_LAT", 1)
BS = 16
mc = ModelConfig(model="facebook/opt-125m", trust_remote_code=True, dtype="float16", seed=42,
                 skip_tokenizer_init=True)
fa = FullAttentionSpec(block_size=BS, num_kv_heads=1, head_size=16, dtype=torch.float16)
mamba = MambaSpec(block_size=BS, shapes=((fa.page_size_bytes // 4,),), dtypes=(torch.float32,),
                  mamba_cache_mode="align")
assert mamba.page_size_bytes == fa.page_size_bytes, (mamba.page_size_bytes, fa.page_size_bytes)
page = fa.page_size_bytes
nb = BLOCKS + 1
vc = VllmConfig(
    scheduler_config=SchedulerConfig(max_num_seqs=N, max_num_batched_tokens=256,
        max_model_len=E("SIM_MAXLEN", 256), enable_chunked_prefill=True,
        is_encoder_decoder=False, watermark=0.0, long_prefill_token_threshold=CHUNK),
    model_config=mc,
    cache_config=CacheConfig(block_size=BS, enable_prefix_caching=True, mamba_cache_mode="align"),
    kv_transfer_config=KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": page * CPU_BLOCKS}))
vc.cache_config.num_gpu_blocks = nb
names = [f"fa{g}" for g in range(G)] + ["mamba"]
groups = [KVCacheGroupSpec([n], fa) for n in names[:-1]] + [KVCacheGroupSpec(["mamba"], mamba)]
# One shared tensor per layer slot, as the hybrid allocator lays it out.
tensors = [KVCacheTensor(size=page * nb, layers=[n], layer_stride=page * nb, block_stride=page)
           for n in names]
# SIM_DRAFT_BACKING=1: prod's page-class layout (backings [0,0,0,0,1]): a draft
# attention group with a smaller page on its own independent backing 1
# (SIM_DRAFT_BLOCKS blocks), as VLLM_KV_HOST_DRAFT=1 transfers it.
DRAFT = E("SIM_DRAFT_BACKING", 0)
if DRAFT:
    # SIM_DRAFT_SW=<tokens>: the draft group is sliding-window, as prod's DFlash2
    # (window 2048 over 1648-token blocks ~ 1.24 blocks -> 20 tokens at BS 16).
    SW = E("SIM_DRAFT_SW", 0)
    dspec = (SlidingWindowSpec(block_size=BS, num_kv_heads=1, head_size=8, dtype=torch.float16,
                               sliding_window=SW) if SW else
             FullAttentionSpec(block_size=BS, num_kv_heads=1, head_size=8, dtype=torch.float16))
    nbd = E("SIM_DRAFT_BLOCKS", nb)
    groups.append(KVCacheGroupSpec(["draft"], dspec))
    tensors.append(KVCacheTensor(size=dspec.page_size_bytes * nbd, layers=["draft"],
                                 layer_stride=dspec.page_size_bytes * nbd,
                                 block_stride=dspec.page_size_bytes, backing_id=1, num_blocks=nbd))
    for t in tensors[:-1]:
        t.num_blocks = nb
NG = len(groups)
kcc = KVCacheConfig(num_blocks=nb, kv_cache_groups=groups, kv_cache_tensors=tensors)
kcc.prefix_cache_retention_interval = None if RET < 0 else RET
register_all_kvcache_specs(vc)
s = Scheduler(vllm_config=vc, kv_cache_config=kcc, structured_output_manager=StructuredOutputManager(vc),
              block_size=BS, hash_block_size=BS, log_stats=True)
reqs = create_requests(N, num_tokens=PROMPT, max_tokens=OUT, ignore_eos=True, block_size=BS,
                       req_ids=[f"r{i}" for i in range(N)])
for r in reqs:
    s.add_request(r)
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
def host_map(r):
    m = s.connector.scheduler_manager
    rows = []
    for g in range(NG):
        pool = m.cpu_pools.pool_of_group(g)
        rows.append("".join("H" if pool.cached_block_hash_to_block.get_one_block(
            make_block_hash_with_group_id(h, g)) else "." for h in r.block_hashes))
    gp = s.kv_cache_manager.block_pool
    rows.append("".join("G" if gp.cached_block_hash_to_block.get_one_block(
            make_block_hash_with_group_id(h, G)) else "." for h in r.block_hashes))
    return " ".join(rows)
_orig_preempt = s._preempt_request
def _rec_preempt(request, *a, **k):
    stopped_at[request.request_id] = request.num_computed_tokens
    if os.environ.get("SIM_TRACE"):
        print("PREEMPT", request.request_id, request.num_computed_tokens, host_map(request))
    return _orig_preempt(request, *a, **k)
s._preempt_request = _rec_preempt

pending_stores: list[tuple[int, int]] = []   # (due_step, event)
pending_loads: list[tuple[int, set]] = []    # (due_step, req ids)
stopped_at: dict[str, int] = {}              # req -> num_computed at preemption
resumes: list[dict] = []
done = {}
sched_tokens = 0
step_tokens = []
for step in range(E("SIM_MAXSTEPS", 3000)):
    out = s.schedule()
    meta = out.kv_connector_metadata
    if meta is not None:
        if meta.store_event >= 0:
            pending_stores.append((step + LAT, meta.store_event))
        if getattr(meta, "snapshot_event", -1) >= 0:
            # Copied before this step's forward: done by its output.
            pending_stores.append((step, meta.snapshot_event))
        if meta.load_event >= 0:
            pending_loads.append((step + LAT, set(meta.load_event_to_reqs.get(meta.load_event, ()))))
    if os.environ.get("SIM_TRACE"):
        print("step", step, "sched", dict(out.num_scheduled_tokens), "preempted", sorted(out.preempted_req_ids or ()),
              "store", getattr(meta, "store_gpu_blocks", None), "load", getattr(meta, "load_gpu_blocks", None),
              "handoffs", {k: v for k, v in (out.kv_connector_block_state.boundary_state_offloads.items() if out.kv_connector_block_state else ())})
    for nr in out.scheduled_new_reqs:
        r = s.requests[nr.req_id]
        if r.num_preemptions and nr.req_id in stopped_at:
            if os.environ.get("SIM_TRACE"):
                print("RESUME", nr.req_id, nr.num_computed_tokens, host_map(r))
            resumes.append({"req": nr.req_id, "stopped": stopped_at.pop(nr.req_id),
                            "resumed": nr.num_computed_tokens})
    for rid in out.scheduled_cached_reqs.resumed_req_ids:
        if rid in stopped_at:
            i = out.scheduled_cached_reqs.req_ids.index(rid)
            resumes.append({"req": rid, "stopped": stopped_at.pop(rid),
                            "resumed": out.scheduled_cached_reqs.num_computed_tokens[i]})
    ids = list(out.num_scheduled_tokens)
    sched_tokens += out.total_num_scheduled_tokens
    step_tokens.append(out.total_num_scheduled_tokens)
    sampled = [[0] if s.requests[i].num_computed_tokens >= s.requests[i].num_tokens else []
               for i in ids]
    done_st = [ev for due, ev in pending_stores if due <= step]
    pending_stores = [(d, e) for d, e in pending_stores if d > step]
    done_ld = set().union(*[r for due, r in pending_loads if due <= step]) if pending_loads else set()
    pending_loads = [(d, r) for d, r in pending_loads if d > step]
    kco = KVConnectorOutput(
        finished_recving=done_ld or None,
        kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
            completed_store_events={e: 1 for e in done_st}) if done_st else None)
    # Requests preempted this step: record where they stopped (before reset).
    s.update_from_output(out, ModelRunnerOutput(req_ids=ids,
        req_id_to_index={r: k for k, r in enumerate(ids)}, sampled_token_ids=sampled,
        logprobs=None, prompt_logprobs_dict={}, pooler_output=[], kv_connector_output=kco))
    for r in reqs:
        if r.request_id not in done and r.is_finished():
            done[r.request_id] = step
    if len(done) == N:
        break

print(json.dumps({"ret": RET, "blocks": BLOCKS, "lat": LAT,
    "snap": os.environ.get("VLLM_KV_HOST_PREEMPT_SNAPSHOT", "-"),
    "steps": step + 1, "sched_tokens": sched_tokens,
    # modeled time: per-step overhead 1 + prefill cost tokens/CHUNK
    "model_time": round(sum(1 + t / CHUNK for t in step_tokens), 1), "finished": len(done), "preempts": sum(r.num_preemptions for r in reqs),
    "resumes": len(resumes), "resumed_from_0": sum(1 for x in resumes if x["resumed"] == 0),
    "lost_tokens": sum(x["stopped"] - x["resumed"] for x in resumes),
    "stopped_tokens": sum(x["stopped"] for x in resumes)}))
if os.environ.get("SIM_VERBOSE"):
    import dataclasses
    m = s.connector.scheduler_manager
    print("boundary", dataclasses.asdict(m.boundary_store_stats))
    for x in resumes:
        print(x)
