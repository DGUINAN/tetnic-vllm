// Standalone byte-identity test for the canonical serializer (S2).
// Build: g++ -O2 -std=c++17 canonical.cpp test_canonical.cpp -o test_canonical
#include "output_contract.h"

#include <cstdio>
#include <cstring>

static bool bytes_eq(const uint8_t* a, size_t la, const uint8_t* b, size_t lb) {
    return la == lb && (la == 0 || std::memcmp(a, b, la) == 0);
}

int main() {
    int fails = 0;

    // 1. Determinism: same input -> identical bytes, many times.
    int32_t tokens[] = {101, 202, 303, 404, -7, 0, 2147483647, -2147483648};
    uint8_t meta[] = {'m', 'e', 't', 'a', 0x00, 0xFF};
    uint8_t* ref = nullptr; size_t ref_len = 0;
    if (oc_canonicalize_decision(nullptr, tokens, 8, meta, 6, &ref, &ref_len) != OC_OK) {
        std::printf("FAIL: initial call errored\n"); return 1;
    }
    if (std::memcmp(ref, "OCS1", 4) != 0) { std::printf("FAIL: magic\n"); ++fails; }
    for (int i = 0; i < 10000; ++i) {
        uint8_t* b = nullptr; size_t l = 0;
        oc_canonicalize_decision(nullptr, tokens, 8, meta, 6, &b, &l);
        if (!bytes_eq(b, l, ref, ref_len)) { std::printf("FAIL: drift at %d\n", i); ++fails; break; }
        oc_free(b);
    }

    // 2. Expected length: 8(hdr) + 8 + 8*4 + 8 + 6 = 62
    if (ref_len != 62) { std::printf("FAIL: len %zu != 62\n", ref_len); ++fails; }

    // 3. Empty decision: 8 + 8 + 0 + 8 + 0 = 24
    uint8_t* be = nullptr; size_t le = 0;
    oc_canonicalize_decision(nullptr, nullptr, 0, nullptr, 0, &be, &le);
    if (le != 24) { std::printf("FAIL: empty len %zu != 24\n", le); ++fails; }
    oc_free(be);

    // 4. Different meta -> different bytes (no collision on the fixed part).
    uint8_t meta2[] = {'m', 'e', 't', 'a', 0x00, 0xFE};
    uint8_t* b2 = nullptr; size_t l2 = 0;
    oc_canonicalize_decision(nullptr, tokens, 8, meta2, 6, &b2, &l2);
    if (bytes_eq(b2, l2, ref, ref_len)) { std::printf("FAIL: meta change not reflected\n"); ++fails; }
    oc_free(b2);

    // 5. Different tokens -> different bytes.
    int32_t tokens2[] = {101, 202, 303, 404, -7, 0, 2147483647, -2147483647};
    uint8_t* b3 = nullptr; size_t l3 = 0;
    oc_canonicalize_decision(nullptr, tokens2, 8, meta, 6, &b3, &l3);
    if (bytes_eq(b3, l3, ref, ref_len)) { std::printf("FAIL: token change not reflected\n"); ++fails; }
    oc_free(b3);

    // 6. NULL out params -> OC_ERR_NULL
    if (oc_canonicalize_decision(nullptr, tokens, 8, meta, 6, nullptr, &ref_len) != OC_ERR_NULL) {
        std::printf("FAIL: null out_bytes not caught\n"); ++fails;
    }

    if (fails == 0) {
        std::printf("PASS: byte-identity holds (ref_len=%zu)\n", ref_len);
    } else {
        std::printf("FAILED: %d checks\n", fails);
    }
    oc_free(ref);
    return fails == 0 ? 0 : 1;
}
