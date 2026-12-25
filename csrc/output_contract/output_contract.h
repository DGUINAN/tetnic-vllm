// Output Contract — the owned C ABI boundary for canonical signing material + KV telepathy.
// Design: magrathea/memory/design-output-contract-and-telepathy.md (Appendix A).
//
// This `extern "C"` surface is THE contract. nanobind (Python/GraalPy) and JNI (Java vogon)
// are thin wrappers over it. Only raw types cross the boundary: int64 gids, bytes digests,
// string req keys. NO key material ever crosses here — BFT secrets stay in the vogon.
#ifndef OUTPUT_CONTRACT_H
#define OUTPUT_CONTRACT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Wire-format constants ---- */
#define OC_DECISION_MAGIC "OCS1"   /* canonical decision bytes */
#define OC_TELEPATHY_MAGIC "OCTP"  /* telepathy envelope       */
#define OC_VERSION 1u

/* ---- Status codes ---- */
#define OC_OK          0
#define OC_ERR_NULL   (-1)
#define OC_ERR_LEN    (-2)
#define OC_ERR_ALLOC  (-3)
#define OC_ERR_STATE  (-4)

/* Opaque context (holds the output-record store, dispatch queues, etc.). */
typedef struct OcContext OcContext;

/* Context lifecycle. The context owns all captured output records. */
OcContext* oc_context_create(void);
void       oc_context_destroy(OcContext* ctx);

/*
 * S1 — Output tap. Called at the scheduler stopped-branch (before _free_request),
 * capturing the emerged output + the request's KV handles. Returns an output-record
 * handle (>= 0) or a negative status.
 *
 * All pointer args may be NULL when the corresponding count is 0.
 *  - kv_hashes_join: block prefix-hash digests joined into one buffer, each of length hlen.
 *  - model_class: opaque compat tag (model + quant + page-layout class).
 */
int64_t oc_capture_output(OcContext* ctx,
                          const char*    req_id,
                          const int32_t* token_ids,      size_t  n_tokens,
                          const int32_t* logprob_ids,    size_t  n_logprobs,   /* optional */
                          const uint8_t* reasoning,      size_t  reasoning_len,/* optional */
                          const int64_t* kv_gpu_gids,    size_t  n_gpu,
                          const int64_t* kv_host_gids,   size_t  n_host,
                          const uint8_t* kv_hashes_join, size_t  hashes_len, int64_t hlen,
                          const uint8_t* model_class,    size_t  model_class_len);

/*
 * S1 getters — read a captured record back out for signing / telepathy.
 * Returned pointers are owned by the context and valid until oc_context_destroy.
 * The vogon reads the decision + meta, canonicalizes with S2, signs; a peer
 * fetch reads the KV handles.
 */
int32_t oc_record_get_tokens(OcContext* ctx, int64_t handle,
                            const int32_t** out, size_t* n);
int32_t oc_record_get_model_class(OcContext* ctx, int64_t handle,
                                 const uint8_t** out, size_t* n);
int32_t oc_record_get_kv_hashes(OcContext* ctx, int64_t handle,
                               const uint8_t** out, size_t* n, int64_t* hlen);
int64_t oc_record_count(OcContext* ctx);
int64_t oc_lookup_by_req(OcContext* ctx, const char* req_id);

/*
 * S2 — Canonical serializer (the byte-identity chokepoint).
 * Input is an ABSTRACT decision (token_ids + optional canonical meta) so the
 * representation is swappable. Same input => byte-identical output across every
 * caller (C++/Python/Java) and architecture (x86/ARM). out_bytes is callee-allocated;
 * release with oc_free.
 *
 * Wire format (fixed, reproducible, little-endian, no padding/timestamps/pointers):
 *   [ magic:4 = "OCS1" ][ version:u16 ][ field_count:u16 ]
 *   [ token_count:i64 ][ token_ids: i32 * token_count (LE) ]
 *   [ meta_len:i64    ][ meta bytes ]
 */
int32_t oc_canonicalize_decision(OcContext* ctx,
                                 const int32_t* token_ids, size_t n_tokens,
                                 const uint8_t* meta,      size_t meta_len,
                                 uint8_t** out_bytes, size_t* out_len);

/* S4 — Dispatch. */
int32_t oc_dispatch_signed(OcContext* ctx, const uint8_t* canonical_bytes, size_t len);
int32_t oc_dispatch_kv(OcContext* ctx, const uint8_t* envelope, size_t len, const char* peer_id);

/* S4 dispatch-queue inspection (drained by the vogon's networking layer). */
int64_t oc_signed_queue_count(OcContext* ctx);
int32_t oc_signed_queue_peek(OcContext* ctx, size_t i, const uint8_t** out, size_t* len);
int64_t oc_kv_queue_count(OcContext* ctx, const char* peer_id);
int32_t oc_kv_queue_peek(OcContext* ctx, const char* peer_id, size_t i, const uint8_t** out, size_t* len);

/* Release a callee-allocated buffer (from oc_canonicalize_decision, etc.). */
int32_t oc_free(void* p);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OUTPUT_CONTRACT_H */
