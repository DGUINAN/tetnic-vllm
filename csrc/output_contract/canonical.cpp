// Output Contract — S2 canonical serializer (the byte-identity chokepoint).
// Pure C++: no engine, no Python, no torch. This is the property the whole signing
// path rests on: same (token_ids, meta) => byte-identical output everywhere.
//
// Explicit little-endian encoding — never relies on host byte order, so x86 and ARM
// produce identical bytes. No padding, no timestamps, no pointers.
#include "output_contract.h"

#include <cstring>
#include <cstdlib>

namespace {

inline void put_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}
inline void put_i32(uint8_t* p, int32_t v) {
    uint32_t u = static_cast<uint32_t>(v);
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((u >> (8 * i)) & 0xFF);
}
inline void put_i64(uint8_t* p, int64_t v) {
    uint64_t u = static_cast<uint64_t>(v);
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((u >> (8 * i)) & 0xFF);
}

}  // namespace

int32_t oc_canonicalize_decision(OcContext* /*ctx*/,
                                const int32_t* token_ids, size_t n_tokens,
                                const uint8_t* meta, size_t meta_len,
                                uint8_t** out_bytes, size_t* out_len) {
    if (out_bytes == nullptr || out_len == nullptr) return OC_ERR_NULL;
    if (n_tokens > 0 && token_ids == nullptr) return OC_ERR_NULL;
    if (meta_len > 0 && meta == nullptr) return OC_ERR_NULL;
    *out_bytes = nullptr;
    *out_len = 0;

    // header: magic(4) + version(2) + field_count(2) = 8
    // body:   token_count(8) + tokens(4*n) + meta_len(8) + meta(meta_len)
    const size_t kHeader = 4 + 2 + 2;
    const size_t kFieldCount = 2;  // token_ids, meta
    const size_t total = kHeader + 8 + (n_tokens * 4) + 8 + meta_len;

    uint8_t* buf = static_cast<uint8_t*>(std::malloc(total));
    if (buf == nullptr) return OC_ERR_ALLOC;

    uint8_t* p = buf;
    std::memcpy(p, OC_DECISION_MAGIC, 4); p += 4;
    put_u16(p, static_cast<uint16_t>(OC_VERSION)); p += 2;
    put_u16(p, static_cast<uint16_t>(kFieldCount)); p += 2;

    put_i64(p, static_cast<int64_t>(n_tokens)); p += 8;
    for (size_t i = 0; i < n_tokens; ++i) { put_i32(p, token_ids[i]); p += 4; }

    put_i64(p, static_cast<int64_t>(meta_len)); p += 8;
    if (meta_len > 0) { std::memcpy(p, meta, meta_len); p += meta_len; }

    *out_bytes = buf;
    *out_len = total;
    return OC_OK;
}

int32_t oc_free(void* p) {
    std::free(p);
    return OC_OK;
}
