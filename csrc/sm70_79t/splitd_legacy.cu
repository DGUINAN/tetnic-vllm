// The FA fork's split-D kernel, exported under the legacy name that
// legacy_tail_adapter.cu falls back to (1Cat applies this rename to this one
// translation unit only).
#define onecat_sm70_d256_dense_state_raw onecat_sm70_d256_dense_state_legacy_raw
#include "flash_fwd_d256_splitd_sm70.cu"
