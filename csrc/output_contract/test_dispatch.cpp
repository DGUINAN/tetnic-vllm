// S4 test + FULL end-to-end flow: S1 capture -> S2 canonicalize -> S4 dispatch.
#include "output_contract.h"
#include <cassert>
#include <cstdio>
#include <cstring>

int main() {
    OcContext* ctx = oc_context_create();
    assert(ctx);

    // --- S1: capture an output ---
    int32_t tokens[] = {101, 202, 303, 404, -7, 0, 2147483647, -2147483648};
    uint8_t mclass[] = {'m','o','d','e','l','X'};
    int64_t h = oc_capture_output(ctx, "req-1", tokens, 8, NULL,0, NULL,0, NULL,0, NULL,0, NULL,0,0, mclass, 6);
    assert(h >= 0);

    // --- S2: read the captured decision, canonicalize it ---
    const int32_t* rt; size_t rn;
    assert(oc_record_get_tokens(ctx, h, &rt, &rn) == OC_OK);
    const uint8_t* mc; size_t mcn;
    assert(oc_record_get_model_class(ctx, h, &mc, &mcn) == OC_OK);
    uint8_t* canonical; size_t clen;
    assert(oc_canonicalize_decision(ctx, rt, rn, mc, mcn, &canonical, &clen) == OC_OK);
    assert(clen > 0 && memcmp(canonical, "OCS1", 4) == 0);

    // --- S4: dispatch the canonical bytes to consensus ---
    assert(oc_signed_queue_count(ctx) == 0);
    assert(oc_dispatch_signed(ctx, canonical, clen) == OC_OK);
    assert(oc_signed_queue_count(ctx) == 1);
    const uint8_t* dq; size_t dlen;
    assert(oc_signed_queue_peek(ctx, 0, &dq, &dlen) == OC_OK);
    assert(dlen == clen && memcmp(dq, canonical, clen) == 0);  // dispatched == canonical
    oc_free(canonical);

    // --- S4: dispatch a KV envelope to a peer (telepathy) ---
    uint8_t env[] = {'O','C','T','P', 1,2,3,4,5,6,7,8};  // OCTP magic + payload
    assert(oc_kv_queue_count(ctx, "peer-A") == 0);
    assert(oc_dispatch_kv(ctx, env, sizeof(env), "peer-A") == OC_OK);
    assert(oc_dispatch_kv(ctx, env, sizeof(env), "peer-B") == OC_OK);
    assert(oc_kv_queue_count(ctx, "peer-A") == 1);
    assert(oc_kv_queue_count(ctx, "peer-B") == 1);
    assert(oc_kv_queue_count(ctx, "peer-C") == 0);
    const uint8_t* eq; size_t elen;
    assert(oc_kv_queue_peek(ctx, "peer-A", 0, &eq, &elen) == OC_OK);
    assert(elen == sizeof(env) && memcmp(eq, env, sizeof(env)) == 0);

    // --- error paths ---
    assert(oc_dispatch_signed(ctx, NULL, 0) == OC_ERR_LEN);
    assert(oc_dispatch_kv(ctx, env, sizeof(env), NULL) == OC_ERR_NULL);
    assert(oc_signed_queue_peek(ctx, 99, &dq, &dlen) == OC_ERR_STATE);
    assert(oc_kv_queue_peek(ctx, "peer-A", 5, &eq, &elen) == OC_ERR_STATE);

    // --- multiple dispatches accumulate in order ---
    uint8_t second[] = {'s','e','c','o','n','d'};
    assert(oc_dispatch_signed(ctx, second, 6) == OC_OK);
    assert(oc_signed_queue_count(ctx) == 2);
    const uint8_t* dq2; size_t dlen2;
    assert(oc_signed_queue_peek(ctx, 1, &dq2, &dlen2) == OC_OK);
    assert(dlen2 == 6 && memcmp(dq2, "second", 6) == 0);

    oc_context_destroy(ctx);
    printf("PASS: S4 dispatch + FULL flow S1->S2->S4 (capture->canonicalize->dispatch)\n");
    return 0;
}
