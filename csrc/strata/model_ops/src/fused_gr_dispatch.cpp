// tetnic 2026-12-09: the hyper-connection read's public API (strata/kernels/fused_gr.hpp) over its per-shape builds
// (fused_gr.cu once per row of strata/prefill/shapes.def, namespace strata::kernels::gr_<ns>). The build is picked by
// FusedGrArgs::n_embd (0 = Flash-Next's 2560, every caller from before the field); the check runs every build.
#include "strata/kernels/fused_gr.hpp"

#include <cstdio>
#include <cstdlib>

#define STRATA_PF_SHAPE(ns, n_, lr_, ...)                                                                    \
    namespace strata::kernels::gr_##ns {                                                                     \
    bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr);                                     \
    void fused_gr_read(const FusedGrArgs& a, void* stream);                                                  \
    bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,              \
                             unsigned long long* stamp_buf, int stamp_i0);                                   \
    void fused_gr_set_fast(int on);                                                                          \
    void fused_gr_check();                                                                                   \
    int fused_gr_variant();                                                                                  \
    }
#include "strata/prefill/shapes.def"
#undef STRATA_PF_SHAPE

namespace strata::kernels {
namespace {
[[noreturn]] void no_build(const char* what, int n) {
    std::fprintf(stderr, "%s: no fused hyper-connection build for n_embd %d (strata/prefill/shapes.def)\n", what, n);
    std::abort();
}
int shape_n(const FusedGrArgs& a) { return a.n_embd ? a.n_embd : 2560; }
}  // namespace

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
#define STRATA_PF_SHAPE(ns, n_, lr_, ...) \
    if (n_embd == (n_) && hc_lr == (lr_)) return gr_##ns::fused_gr_supported(n_embd, hc, hc_lr);
#include "strata/prefill/shapes.def"
#undef STRATA_PF_SHAPE
    return false;
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    const int n = shape_n(a);
#define STRATA_PF_SHAPE(ns, n_, lr_, ...) \
    if (n == (n_)) return gr_##ns::fused_gr_read(a, stream);
#include "strata/prefill/shapes.def"
#undef STRATA_PF_SHAPE
    no_build("fused_gr_read", n);
}

bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                         unsigned long long* stamp_buf, int stamp_i0) {
    const int n = shape_n(a[0]);
#define STRATA_PF_SHAPE(ns, n_, lr_, ...) \
    if (n == (n_)) return gr_##ns::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
#include "strata/prefill/shapes.def"
#undef STRATA_PF_SHAPE
    no_build("fused_gr_read_multi", n);
}

void fused_gr_set_fast(int on) {
#define STRATA_PF_SHAPE(ns, ...) gr_##ns::fused_gr_set_fast(on);
#include "strata/prefill/shapes.def"
#undef STRATA_PF_SHAPE
}

void fused_gr_check() {
#define STRATA_PF_SHAPE(ns, ...) gr_##ns::fused_gr_check();
#include "strata/prefill/shapes.def"
#undef STRATA_PF_SHAPE
}

// the first row's (Flash-Next's) variant, as before; every build picked its own in fused_gr_check
int fused_gr_variant() {
#define STRATA_PF_SHAPE(ns, ...) return gr_##ns::fused_gr_variant();
#include "strata/prefill/shapes.def"
#undef STRATA_PF_SHAPE
}

}  // namespace strata::kernels
