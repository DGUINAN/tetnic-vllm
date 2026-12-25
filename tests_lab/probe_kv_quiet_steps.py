"""S6 probe: how many (request, decode step) pairs change no KV state at all."""
import collections, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_kv_core_hybrid as B
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash

def fp(manager, rid):
    out = []
    for m in manager.coordinator.single_type_managers:
        blocks = m.req_to_blocks.get(rid) or []
        part = getattr(m, "_partial_tail", None)
        out.append((len(blocks), tuple(b.block_id for b in blocks[-2:]),
                    m.num_cached_block.get(rid, 0),
                    len(getattr(m, "cached_blocks_this_step", ())),
                    len(getattr(m, "_pending_boundary_state_offloads", ())),
                    m.block_pool.get_num_free_blocks()))
    return out

def main():
    init_none_hash(sha256)
    core = os.environ.get("VLLM_KV_CORE", "1") == "1"
    manager = B.build(core)
    reqs = B.make_reqs()
    B.admit(manager, reqs)
    why = collections.Counter(); total = noop = 0
    for step in range(int(os.environ.get("STEPS", "1024"))):
        for req in reqs:
            before = fp(manager, req.request_id)
            manager.remove_skipped_blocks(req.request_id, req.num_computed_tokens)
            for k in range(1 + B.SPEC):
                req.append_output_token_ids(7 + (step * 5 + k) % 1000)
            new = manager.allocate_slots(req, 1 + B.SPEC, num_lookahead_tokens=B.SPEC)
            req.num_computed_tokens += 1 + B.SPEC
            after = fp(manager, req.request_id)
            total += 1
            changed = [g for g, (a, b) in enumerate(zip(before, after)) if a != b]
            newn = sum(len(x) for x in new.blocks)
            if not changed and newn == 0:
                noop += 1
            else:
                for g in changed:
                    fields = [n for n, (x, y) in enumerate(zip(before[g], after[g])) if x != y]
                    why[(g, tuple(fields))] += 1
    print(f"core={core} retention={B.RETENTION} seqs={B.SEQS} request-steps={total} noop={noop} ({100*noop/total:.1f}%)")
    for k, v in why.most_common(12):
        print("  group", k[0], "fields", k[1], v)
main()
