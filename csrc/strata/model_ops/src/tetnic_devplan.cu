// tetnic (not vendored): device-built routed-expert plan + miss gather for the all-GPU decode window.
// See include/strata/kernels/tetnic_devplan.hpp and progress-reports/STRATA-INTEGRATION.md (V100 section).
#include "strata/kernels/tetnic_devplan.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kMaxEntries = 128;
constexpr int kGatherChunks = 32;  // blocks per blob: 12.2 GB/s on V100 PCIe Gen3 (lab gather_bench)

void check(const char* what, void* stream) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
    (void) stream;
}

__global__ void devplan_kernel(const int32_t* __restrict__ ids, int n, int k, const long long* __restrict__ slot_addr,
                               const uint8_t* host_base, long long blob, uint8_t* stage, int stage_cap, int skip_rank,
                               unsigned long long* __restrict__ grp_ptr, int32_t* __restrict__ grp_start,
                               int32_t* __restrict__ counts, int32_t* __restrict__ ent_dst,
                               int32_t* __restrict__ ent_tok, unsigned long long* __restrict__ gather_src,
                               unsigned long long* __restrict__ gather_dst) {
    __shared__ int e_s[kMaxEntries], first_s[kMaxEntries], size_s[kMaxEntries], gidx_s[kMaxEntries];
    __shared__ int gstart_s[kMaxEntries + 1];
    __shared__ bool keep_s[kMaxEntries];
    const int i = threadIdx.x;
    const int e = i < n ? ids[i] : -1;
    e_s[i] = e;
    __syncthreads();
    int first = i, rank = 0, size = 0, min_rank = k;
    if (i < n) {
        for (int j = 0; j < i; ++j)
            if (e_s[j] == e) { if (first == i) first = j; ++rank; }
        if (first == i)
            for (int j = i; j < n; ++j)
                if (e_s[j] == e) { ++size; min_rank = min(min_rank, j % k); }
    }
    first_s[i] = first;
    size_s[i] = (i < n && first == i) ? size : 0;
    keep_s[i] = i < n && first == i && (slot_addr[e] >= 0 || skip_rank <= 0 || min_rank < skip_rank);
    __syncthreads();
    if (i == 0) {
        int gi = 0, acc = 0, ns = 0, dropped = 0;
        for (int j = 0; j < n; ++j) {
            if (first_s[j] != j) continue;
            if (!keep_s[j]) { ++dropped; continue; }
            const long long addr = slot_addr[e_s[j]];
            unsigned long long ptr;
            if (addr >= 0) {
                ptr = (unsigned long long) addr;
            } else if (ns < stage_cap) {
                ptr = (unsigned long long) (stage + (size_t) ns * (size_t) blob);
                gather_src[ns] = (unsigned long long) (host_base + (size_t) e_s[j] * (size_t) blob);
                gather_dst[ns] = ptr;
                ++ns;
            } else {  // staging full: cannot happen with stage_cap >= n (the store sizes it so)
                keep_s[j] = false;
                ++dropped;
                continue;
            }
            gidx_s[j] = gi;
            gstart_s[gi] = acc;
            grp_ptr[gi] = ptr;
            grp_start[gi] = acc;
            acc += size_s[j];
            ++gi;
        }
        grp_start[gi] = acc;
        counts[0] = gi;
        counts[1] = acc;
        counts[2] = ns;
        counts[3] = dropped;
    }
    __syncthreads();
    if (i < n && keep_s[first]) {
        const int at = gstart_s[gidx_s[first]] + rank;
        ent_dst[at] = i;
        ent_tok[at] = i / k;
    }
}

// grid (kGatherChunks, cap): block (c, g) copies chunk c of blob g when g < counts[2]
__global__ void gather_kernel(const unsigned long long* __restrict__ src, const unsigned long long* __restrict__ dst,
                              const int32_t* __restrict__ counts, long long blob) {
    const int g = blockIdx.y;
    if (g >= counts[2]) return;
    const long long per = (blob + kGatherChunks - 1) / kGatherChunks;
    const long long lo = blockIdx.x * per, hi = min(blob, lo + per);
    const uint8_t* s = (const uint8_t*) src[g];
    uint8_t* d = (uint8_t*) dst[g];
    if ((blob & 15) == 0 && (per & 15) == 0) {
        const uint4* s4 = (const uint4*) (s + lo);
        uint4* d4 = (uint4*) (d + lo);
        for (long long v = threadIdx.x; v < (hi - lo) / 16; v += blockDim.x) d4[v] = s4[v];
    } else {
        for (long long b = lo + threadIdx.x; b < hi; b += blockDim.x) d[b] = s[b];
    }
}

}  // namespace

void tetnic_moe_devplan(const int32_t* ids, int n, int k, const long long* slot_addr, const uint8_t* host_base,
                        int64_t blob, uint8_t* stage, int stage_cap, int skip_rank, unsigned long long* grp_ptr,
                        int32_t* grp_start, int32_t* counts, int32_t* ent_dst, int32_t* ent_tok,
                        unsigned long long* gather_src, unsigned long long* gather_dst, void* stream) {
    if (n < 1 || n > kMaxEntries || k < 1) {
        std::fprintf(stderr, "tetnic_moe_devplan: n must be 1..%d (got %d, k %d)\n", kMaxEntries, n, k);
        std::exit(1);
    }
    devplan_kernel<<<1, kMaxEntries, 0, (cudaStream_t) stream>>>(ids, n, k, slot_addr, host_base, (long long) blob,
                                                                  stage, stage_cap, skip_rank, grp_ptr, grp_start,
                                                                  counts, ent_dst, ent_tok, gather_src, gather_dst);
    check("tetnic_moe_devplan", stream);
}

void tetnic_expert_gather(const unsigned long long* gather_src, const unsigned long long* gather_dst,
                          const int32_t* counts, int64_t blob, int cap, void* stream) {
    if (cap <= 0) return;
    gather_kernel<<<dim3(kGatherChunks, (unsigned) cap), 256, 0, (cudaStream_t) stream>>>(gather_src, gather_dst,
                                                                                          counts, (long long) blob);
    check("tetnic_expert_gather", stream);
}

}  // namespace strata::kernels
