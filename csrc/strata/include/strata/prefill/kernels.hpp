// include/strata/prefill/kernels.hpp - plan v0.3 P5: the element-wise and stateful kernels of a prompt chunk.
//
// T tokens at a time, all row-major with the token as the slow index.  The arithmetic mirrors the per-token native
// kernels (the decode path), batched; where a step is a recurrence in time (the GDN conv and state, the PLE conv)
// the kernel walks the chunk's tokens in order inside one launch.
#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>

namespace strata::prefill {
#include "strata/prefill/kernels_decl.inc"

/// tetnic 2026-12-09: the model shape of the chunk kernels.  Each row of shapes.def is a build of kernels.cu in its own
/// namespace; the functions above forward to the selected one (Flash-Next until select_shape is called).
struct Shape {
    int id;
    const char* ns;
    int n_embd, hc_lr, ssm_hv, n_head, n_ff, top_k;
};
/// The row matching these dimensions becomes the process's shape: its id, or -1 (nothing changed) if none matches.
int select_shape(int n_embd, int hc_lr, int ssm_hv, int n_head, int n_ff, int top_k);
const Shape& shape();
}  // namespace strata::prefill

// The per-shape builds (one block per row of shapes.def).
namespace strata::prefill::sh_fn {
#include "strata/prefill/kernels_decl.inc"
}
namespace strata::prefill::sh_q4 {
#include "strata/prefill/kernels_decl.inc"
}
