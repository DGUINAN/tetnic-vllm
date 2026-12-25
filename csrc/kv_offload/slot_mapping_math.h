// slot = physical_block * kernel_page + offset
// unused / non-local / OOB column → -1 (never treat OOB as physical 0)
//
// DCP: tokens are interleaved across ranks inside a virtual block of
// kv_page * world_size. Only the local rank gets a real slot.
// Hybrid: table stores kernel-block ids; kv_page == kernel_page * bpk.

#pragma once

#include <cstdint>

#ifndef __CUDACC__
#define SLOT_HD inline
#else
#define SLOT_HD inline __host__ __device__
#endif

namespace slotmap {

constexpr int64_t kPadSlotId = -1;

// Identity when both idx pointers are null. Out-of-range idx → -1
// (caller writes PAD for that request; never index table[0]).
SLOT_HD int64_t table_row_index(int64_t req, const int32_t* idx32,
                                const int64_t* idx64, int64_t table_rows) {
  int64_t row = req;
  if (idx32 != nullptr) {
    row = static_cast<int64_t>(idx32[req]);
  } else if (idx64 != nullptr) {
    row = idx64[req];
  }
  if (row < 0 || row >= table_rows) {
    return kPadSlotId;
  }
  return row;
}

SLOT_HD int64_t slot_for_position(int64_t pos, const int32_t* row,
                                  int64_t table_cols, int64_t kernel_page,
                                  int64_t kv_page, int64_t blocks_per_kv,
                                  int64_t cp_world, int64_t cp_rank,
                                  int64_t cp_interleave) {
  if (pos < 0) {
    return kPadSlotId;
  }
  const int64_t virtual_block = kv_page * cp_world;
  const int64_t virt_idx = pos / virtual_block;
  const int64_t virt_off = pos - virt_idx * virtual_block;
  const bool is_local =
      ((virt_off / cp_interleave) % cp_world) == cp_rank;
  if (!is_local) {
    return kPadSlotId;
  }
  const int64_t local_off =
      (virt_off / (cp_world * cp_interleave)) * cp_interleave +
      (virt_off % cp_interleave);
  const int64_t col = virt_idx * blocks_per_kv + local_off / kernel_page;
  if (col < 0 || col >= table_cols) {
    return kPadSlotId;
  }
  const int64_t phys = static_cast<int64_t>(row[col]);
  return phys * kernel_page + (local_off % kernel_page);
}

}  // namespace slotmap
