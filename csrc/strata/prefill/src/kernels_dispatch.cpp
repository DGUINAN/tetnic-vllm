// prefill/src/kernels_dispatch.cpp - tetnic 2026-12-09: strata::prefill::* forwarded to the selected shape's build of
// kernels.cu (shapes.def).  The forwarders are generated from kernels_decl.inc (one per declaration); set_act_f16 is
// per device state and goes to every build.
#include "strata/prefill/kernels.hpp"

#include <cstdio>

namespace strata::prefill {
namespace {
const Shape kShapes[] = {
#define STRATA_PF_SHAPE(ns, n_embd, hc_lr, ssm_hv, n_head, n_ff, top_k) {0, #ns, n_embd, hc_lr, ssm_hv, n_head, n_ff, top_k},
#include "strata/prefill/shapes.def"
#undef STRATA_PF_SHAPE
};
constexpr int kNumShapes = (int) (sizeof(kShapes) / sizeof(kShapes[0]));
static_assert(kNumShapes == 2, "a new shapes.def row needs its case in the forwarders (regenerate this file)");
int g_shape = 0;
}  // namespace

int select_shape(int n_embd, int hc_lr, int ssm_hv, int n_head, int n_ff, int top_k) {
    for (int i = 0; i < kNumShapes; ++i) {
        const Shape& s = kShapes[i];
        if (s.n_embd == n_embd && s.hc_lr == hc_lr && s.ssm_hv == ssm_hv && s.n_head == n_head && s.n_ff == n_ff &&
            s.top_k == top_k) {
            g_shape = i;
            return i;
        }
    }
    return -1;
}
const Shape& shape() {
    static Shape cur;
    cur = kShapes[g_shape];
    cur.id = g_shape;
    return cur;
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    switch (g_shape) {
        case 1: sh_q4::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo); return;
        default: sh_fn::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo); return;
    }
}

void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx) {
    switch (g_shape) {
        case 1: sh_q4::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo, ldx); return;
        default: sh_fn::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo, ldx); return;
    }
}

void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (g_shape) {
        case 1: sh_q4::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); return;
        default: sh_fn::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); return;
    }
}

bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    switch (g_shape) {
        case 1: return sh_q4::gr_upmix(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream);
        default: return sh_fn::gr_upmix(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream);
    }
}

void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx) {
    switch (g_shape) {
        case 1: sh_q4::gr_write_norm_rs(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, T, stream, xn16_lo, ldx); return;
        default: sh_fn::gr_write_norm_rs(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, T, stream, xn16_lo, ldx); return;
    }
}

void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l, const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx) {
    switch (g_shape) {
        case 1: sh_q4::gr_write_cvec_norm_rs(R, bo, inj, inj_ld, v_l, s_l, on, mode, w_norm_next, eps, rs, xn16, T, stream, xn16_lo, ldx); return;
        default: sh_fn::gr_write_cvec_norm_rs(R, bo, inj, inj_ld, v_l, s_l, on, mode, w_norm_next, eps, rs, xn16, T, stream, xn16_lo, ldx); return;
    }
}

void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    switch (g_shape) {
        case 1: sh_q4::gr_silu(lo, lo16, T, stream, lo16_lo); return;
        default: sh_fn::gr_silu(lo, lo16, T, stream, lo16_lo); return;
    }
}

void set_act_f16(bool on) {
    sh_fn::set_act_f16(on);
    sh_q4::set_act_f16(on);
}

void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (g_shape) {
        case 1: sh_q4::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); return;
        default: sh_fn::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); return;
    }
}

void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::gr_write(R, bo, inj, inj_ld, T, stream); return;
        default: sh_fn::gr_write(R, bo, inj, inj_ld, T, stream); return;
    }
}

void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::gr_broadcast(e, R, T, stream); return;
        default: sh_fn::gr_broadcast(e, R, T, stream); return;
    }
}

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::gdn_gates(ab, dt, ssm_a, gate, beta, T, stream); return;
        default: sh_fn::gdn_gates(ab, dt, ssm_a, gate, beta, T, stream); return;
    }
}

void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::gdn_conv(history, qkv, conv_w, h, T, eps, stream); return;
        default: sh_fn::gdn_conv(history, qkv, conv_w, h, T, eps, stream); return;
    }
}

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    switch (g_shape) {
        case 1: sh_q4::gdn_recurrence(state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16); return;
        default: sh_fn::gdn_recurrence(state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16); return;
    }
}

void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    switch (g_shape) {
        case 1: sh_q4::gdn_recurrence_variant(variant, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16); return;
        default: sh_fn::gdn_recurrence_variant(variant, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16); return;
    }
}

void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::route(logits, ids, weights, T, n_expert, stream); return;
        default: sh_fn::route(logits, ids, weights, T, n_expert, stream); return;
    }
}

void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::blob_dequant(blob, gu16, down16, stream); return;
        default: sh_fn::blob_dequant(blob, gu16, down16, stream); return;
    }
}

void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::swiglu_interleaved(gu, h16, n, stream); return;
        default: sh_fn::swiglu_interleaved(gu, h16, n, stream); return;
    }
}

void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::swiglu_pair(g, u, h16, n, stream); return;
        default: sh_fn::swiglu_pair(g, u, h16, n, stream); return;
    }
}

void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::copy_i32(dst, src, n, stream); return;
        default: sh_fn::copy_i32(dst, src, n, stream); return;
    }
}

void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::copy_f32_wide(dst, src, n, stream); return;
        default: sh_fn::copy_f32_wide(dst, src, n, stream); return;
    }
}

void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::gather_rows16(x16, src, dst16, n, width, stream); return;
        default: sh_fn::gather_rows16(x16, src, dst16, n, width, stream); return;
    }
}

void moe_combine(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo, int64_t T, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::moe_combine(D, slot, w, shared, sg, bo, T, stream); return;
        default: sh_fn::moe_combine(D, slot, w, shared, sg, bo, T, stream); return;
    }
}

void moe_combine_peer(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg, const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::moe_combine_peer(D, slot, w, shared, sg, peer, rows_local, bo, T, stream); return;
        default: sh_fn::moe_combine_peer(D, slot, w, shared, sg, peer, rows_local, bo, T, stream); return;
    }
}

void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::peer_scatter_add(sum, rows, wk, pair, n, stream); return;
        default: sh_fn::peer_scatter_add(sum, rows, wk, pair, n, stream); return;
    }
}

void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok, const int32_t* start, const int32_t* list, int64_t n_tok, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::peer_gather_add(sum, rows, r0, wk, pair, tok, start, list, n_tok, stream); return;
        default: sh_fn::peer_gather_add(sum, rows, r0, wk, pair, tok, start, list, n_tok, stream); return;
    }
}

void moe_combine_peer16(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg, const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::moe_combine_peer16(D, slot, w, shared, sg, peer16, rows_local, bo, T, stream); return;
        default: sh_fn::moe_combine_peer16(D, slot, w, shared, sg, peer16, rows_local, bo, T, stream); return;
    }
}

void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::sums_to_f16(x, y, n, stream); return;
        default: sh_fn::sums_to_f16(x, y, n, stream); return;
    }
}

void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::f16_to_f32_wide(dst, src, n, stream); return;
        default: sh_fn::f16_to_f32_wide(dst, src, n, stream); return;
    }
}

void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::rms_rows(x, w, rows, cols, ld, eps, stream); return;
        default: sh_fn::rms_rows(x, w, rows, cols, ld, eps, stream); return;
    }
}

void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, const strata::kernels::RopeScaling& scaling, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::rope(x, T, heads, dim, ld, pos0, scaling, stream); return;
        default: sh_fn::rope(x, T, heads, dim, ld, pos0, scaling, stream); return;
    }
}

void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::split_q(q_full, q, T, stream); return;
        default: sh_fn::split_q(q_full, q, T, stream); return;
    }
}

void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16) {
    switch (g_shape) {
        case 1: sh_q4::gate_attn(attn, q_full, out16, T, stream, ld16); return;
        default: sh_fn::gate_attn(attn, q_full, out16, T, stream, ld16); return;
    }
}

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage) {
    switch (g_shape) {
        case 1: sh_q4::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage); return;
        default: sh_fn::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage); return;
    }
}

void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::to_f16(x, y, n, stream); return;
        default: sh_fn::to_f16(x, y, n, stream); return;
    }
}

void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    switch (g_shape) {
        case 1: sh_q4::to_bf16(x, y, n, stream, ylo); return;
        default: sh_fn::to_bf16(x, y, n, stream, ylo); return;
    }
}

void round_f16(const float* x, float* y, int64_t n, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::round_f16(x, y, n, stream); return;
        default: sh_fn::round_f16(x, y, n, stream); return;
    }
}

void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    switch (g_shape) {
        case 1: sh_q4::blob_dequant_f16(blob, gu16, down16, stream); return;
        default: sh_fn::blob_dequant_f16(blob, gu16, down16, stream); return;
    }
}

}  // namespace strata::prefill
