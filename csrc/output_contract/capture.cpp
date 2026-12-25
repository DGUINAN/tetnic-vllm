// S1 — Output tap + output-record store.
// Captures the emerged output + KV handles at the scheduler stopped-branch,
// keyed by req_id, so the vogon can read+sign and a peer can fetch for telepathy.
#include "oc_internal.h"
#include <cstring>

extern "C" {

OcContext* oc_context_create(void) {
    return new (std::nothrow) OcContext();
}

void oc_context_destroy(OcContext* ctx) {
    delete ctx;
}

int64_t oc_capture_output(OcContext* ctx,
                          const char*    req_id,
                          const int32_t* token_ids,      size_t  n_tokens,
                          const int32_t* logprob_ids,    size_t  n_logprobs,
                          const uint8_t* reasoning,      size_t  reasoning_len,
                          const int64_t* kv_gpu_gids,    size_t  n_gpu,
                          const int64_t* kv_host_gids,   size_t  n_host,
                          const uint8_t* kv_hashes_join, size_t  hashes_len, int64_t hlen,
                          const uint8_t* model_class,    size_t  model_class_len) {
    if (!ctx || !req_id) return OC_ERR_NULL;
    // hlen must divide the joined hash buffer evenly (each digest is hlen bytes).
    if (hlen < 0) return OC_ERR_LEN;
    if (hlen > 0 && (hashes_len % (size_t)hlen) != 0) return OC_ERR_LEN;

    OutputRecord rec;
    if (token_ids      && n_tokens)      rec.token_ids.assign(token_ids, token_ids + n_tokens);
    if (logprob_ids    && n_logprobs)   rec.logprob_ids.assign(logprob_ids, logprob_ids + n_logprobs);
    if (reasoning      && reasoning_len) rec.reasoning.assign(reasoning, reasoning + reasoning_len);
    if (kv_gpu_gids    && n_gpu)       rec.kv_gpu_gids.assign(kv_gpu_gids, kv_gpu_gids + n_gpu);
    if (kv_host_gids   && n_host)      rec.kv_host_gids.assign(kv_host_gids, kv_host_gids + n_host);
    if (kv_hashes_join && hashes_len)  rec.kv_hashes_join.assign(kv_hashes_join, kv_hashes_join + hashes_len);
    rec.hlen = hlen;
    if (model_class    && model_class_len) rec.model_class.assign(model_class, model_class + model_class_len);

    int64_t h = ctx->next_handle++;
    ctx->records.emplace(h, std::move(rec));
    ctx->by_req[req_id] = h;
    return h;
}

int32_t oc_record_get_tokens(OcContext* ctx, int64_t handle, const int32_t** out, size_t* n) {
    if (!ctx || !out || !n) return OC_ERR_NULL;
    auto it = ctx->records.find(handle);
    if (it == ctx->records.end()) return OC_ERR_STATE;
    *out = it->second.token_ids.data();
    *n   = it->second.token_ids.size();
    return OC_OK;
}

int32_t oc_record_get_model_class(OcContext* ctx, int64_t handle, const uint8_t** out, size_t* n) {
    if (!ctx || !out || !n) return OC_ERR_NULL;
    auto it = ctx->records.find(handle);
    if (it == ctx->records.end()) return OC_ERR_STATE;
    *out = it->second.model_class.data();
    *n   = it->second.model_class.size();
    return OC_OK;
}

int32_t oc_record_get_kv_hashes(OcContext* ctx, int64_t handle, const uint8_t** out, size_t* n, int64_t* hlen) {
    if (!ctx || !out || !n || !hlen) return OC_ERR_NULL;
    auto it = ctx->records.find(handle);
    if (it == ctx->records.end()) return OC_ERR_STATE;
    *out  = it->second.kv_hashes_join.data();
    *n    = it->second.kv_hashes_join.size();
    *hlen = it->second.hlen;
    return OC_OK;
}

int64_t oc_record_count(OcContext* ctx) {
    return ctx ? (int64_t)ctx->records.size() : (int64_t)OC_ERR_NULL;
}

int64_t oc_lookup_by_req(OcContext* ctx, const char* req_id) {
    if (!ctx || !req_id) return OC_ERR_NULL;
    auto it = ctx->by_req.find(req_id);
    return it == ctx->by_req.end() ? (int64_t)OC_ERR_STATE : it->second;
}

} /* extern "C" */
