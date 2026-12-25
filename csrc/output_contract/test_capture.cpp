// S1 test: capture_output + record store + getters + canonicalize round-trip.
#include "output_contract.h"
#include <cassert>
#include <cstdio>
#include <cstring>

int main() {
    OcContext* ctx = oc_context_create();
    assert(ctx);

    int32_t tokens[]   = {101, 202, 303, 404, -7, 0, 2147483647, -2147483648};
    int32_t logprobs[] = {10, 20, 30};
    uint8_t reasoning[]= {'t','h','i','n','k'};
    int64_t gpu[]      = {1000, 1001, 1002};
    int64_t host[]     = {5000, 5001};
    uint8_t hashes[]   = {0xaa,0xbb,0xcc, 0xdd,0xee,0xff};  // 2 digests, hlen=3
    uint8_t mclass[]   = {'m','o','d','e','l','X'};

    int64_t h = oc_capture_output(ctx, "req-1",
        tokens, 8, logprobs, 3, reasoning, 5, gpu, 3, host, 2, hashes, 6, 3, mclass, 6);
    assert(h >= 0);
    assert(oc_record_count(ctx) == 1);
    assert(oc_lookup_by_req(ctx, "req-1") == h);

    // read back tokens
    const int32_t* rt; size_t rn;
    assert(oc_record_get_tokens(ctx, h, &rt, &rn) == OC_OK);
    assert(rn == 8);
    for (int i = 0; i < 8; ++i) assert(rt[i] == tokens[i]);

    // model class
    const uint8_t* mc; size_t mcn;
    assert(oc_record_get_model_class(ctx, h, &mc, &mcn) == OC_OK);
    assert(mcn == 6 && memcmp(mc, mclass, 6) == 0);

    // kv hashes + hlen
    const uint8_t* kh; size_t khn; int64_t hl;
    assert(oc_record_get_kv_hashes(ctx, h, &kh, &khn, &hl) == OC_OK);
    assert(khn == 6 && hl == 3 && memcmp(kh, hashes, 6) == 0);

    // canonicalize the CAPTURED decision (tokens + model_class as meta) -> valid + deterministic
    uint8_t* cb; size_t cbl;
    assert(oc_canonicalize_decision(ctx, rt, rn, mc, mcn, &cb, &cbl) == OC_OK);
    assert(cbl > 0 && memcmp(cb, "OCS1", 4) == 0);
    uint8_t* cb2; size_t cbl2;
    assert(oc_canonicalize_decision(ctx, rt, rn, mc, mcn, &cb2, &cbl2) == OC_OK);
    assert(cbl == cbl2 && memcmp(cb, cb2, cbl) == 0);
    oc_free(cb); oc_free(cb2);

    // second capture: distinct handle, count grows, lookup works
    int64_t h2 = oc_capture_output(ctx, "req-2", tokens, 8, NULL,0, NULL,0, NULL,0, NULL,0, NULL,0,0, NULL,0);
    assert(h2 >= 0 && h2 != h);
    assert(oc_record_count(ctx) == 2);
    assert(oc_lookup_by_req(ctx, "req-2") == h2);

    // error paths
    assert(oc_record_get_tokens(ctx, 9999, &rt, &rn) == OC_ERR_STATE);
    assert(oc_lookup_by_req(ctx, "nope") == OC_ERR_STATE);
    // hlen not dividing hashes_len -> OC_ERR_LEN
    assert(oc_capture_output(ctx, "bad", tokens, 8, NULL,0,NULL,0,NULL,0,NULL,0, hashes, 6, 4, NULL,0) == OC_ERR_LEN);

    oc_context_destroy(ctx);
    printf("PASS: S1 capture_output + record store + getters + canonicalize round-trip\n");
    return 0;
}
