// tetnic (not vendored): the routed-expert plan of a decode/verify window built on the device, so a whole window
// replays as CUDA graphs with no host round trip per layer. Feeds native_expert_grouped.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// ids [n] (n = n_tok * k, 1..128): the window's routing. slot_addr [n_expert]: the VRAM address of a resident
/// expert's blob, or -1. host_base: the layer's pinned host arena (expert e at host_base + e * blob, read by the
/// device through UVA). A non-resident expert gets the staging slot stage + s * blob (s < stage_cap) and a gather
/// entry (host blob -> slot), unless skip_rank > 0 and every one of its entries has rank (index % k) >= skip_rank:
/// then it is dropped and its entries' output rows are left as they are (zero), without renormalising.
/// Outputs as moe_group_resident (groups in first-appearance order; counts[0] groups, counts[1] entries, counts[2]
/// gathered experts, counts[3] dropped experts) plus gather_src / gather_dst [cap]; n_gather[0] = counts[2].
void tetnic_moe_devplan(const int32_t* ids, int n, int k, const long long* slot_addr, const uint8_t* host_base,
                        int64_t blob, uint8_t* stage, int stage_cap, int skip_rank, unsigned long long* grp_ptr,
                        int32_t* grp_start, int32_t* counts, int32_t* ent_dst, int32_t* ent_tok,
                        unsigned long long* gather_src, unsigned long long* gather_dst, void* stream);

/// Copies counts[2] blobs of `blob` bytes gather_src[g] -> gather_dst[g]; the grid covers cap blobs and the live
/// count is read on the device (graph-capturable). Sources are pinned host memory (UVA).
void tetnic_expert_gather(const unsigned long long* gather_src, const unsigned long long* gather_dst,
                          const int32_t* counts, int64_t blob, int cap, void* stream);

}  // namespace strata::kernels
