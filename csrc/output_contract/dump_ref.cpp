// Dumps the canonical bytes for the test vector as hex, for cross-checking GraalPy.
#include "output_contract.h"
#include <cstdio>
int main() {
    int32_t t[] = {101, 202, 303, 404, -7, 0, 2147483647, -2147483648};
    uint8_t m[] = {'m', 'e', 't', 'a', 0, 0xFF};
    uint8_t* b = nullptr; size_t l = 0;
    if (oc_canonicalize_decision(nullptr, t, 8, m, 6, &b, &l) != OC_OK) return 1;
    for (size_t i = 0; i < l; ++i) std::printf("%02x", b[i]);
    std::printf("\n");
    oc_free(b);
    return 0;
}
