// S4 — Dispatch. Pushes canonical signed bytes to the consensus queue and KV
// envelopes to per-peer telepathy queues. The vogon's networking layer drains these.
#include "oc_internal.h"
#include <cstring>

extern "C" {

int32_t oc_dispatch_signed(OcContext* ctx, const uint8_t* canonical_bytes, size_t len) {
    if (!ctx) return OC_ERR_NULL;
    if (!canonical_bytes || len == 0) return OC_ERR_LEN;
    ctx->signed_queue.emplace_back(canonical_bytes, canonical_bytes + len);
    return OC_OK;
}

int32_t oc_dispatch_kv(OcContext* ctx, const uint8_t* envelope, size_t len, const char* peer_id) {
    if (!ctx || !peer_id) return OC_ERR_NULL;
    if (!envelope || len == 0) return OC_ERR_LEN;
    ctx->kv_queues[peer_id].emplace_back(envelope, envelope + len);
    return OC_OK;
}

int64_t oc_signed_queue_count(OcContext* ctx) {
    return ctx ? (int64_t)ctx->signed_queue.size() : (int64_t)OC_ERR_NULL;
}

int32_t oc_signed_queue_peek(OcContext* ctx, size_t i, const uint8_t** out, size_t* len) {
    if (!ctx || !out || !len) return OC_ERR_NULL;
    if (i >= ctx->signed_queue.size()) return OC_ERR_STATE;
    *out = ctx->signed_queue[i].data();
    *len = ctx->signed_queue[i].size();
    return OC_OK;
}

int64_t oc_kv_queue_count(OcContext* ctx, const char* peer_id) {
    if (!ctx || !peer_id) return OC_ERR_NULL;
    auto it = ctx->kv_queues.find(peer_id);
    return it == ctx->kv_queues.end() ? 0 : (int64_t)it->second.size();
}

int32_t oc_kv_queue_peek(OcContext* ctx, const char* peer_id, size_t i, const uint8_t** out, size_t* len) {
    if (!ctx || !peer_id || !out || !len) return OC_ERR_NULL;
    auto it = ctx->kv_queues.find(peer_id);
    if (it == ctx->kv_queues.end() || i >= it->second.size()) return OC_ERR_STATE;
    *out = it->second[i].data();
    *len = it->second[i].size();
    return OC_OK;
}

} /* extern "C" */
