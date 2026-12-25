// C++ native baseline: canonical serializer throughput (the floor).
#include "output_contract.h"
#include <chrono>
#include <cstdio>
int main() {
    int32_t t[] = {101, 202, 303, 404, -7, 0, 2147483647, -2147483648};
    uint8_t m[] = {'m', 'e', 't', 'a', 0, 0xFF};
    const long N = 20000000;
    for (long i = 0; i < 200000; ++i) { uint8_t* b; size_t l; oc_canonicalize_decision(nullptr, t, 8, m, 6, &b, &l); oc_free(b); }
    volatile size_t sink = 0;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (long i = 0; i < N; ++i) { uint8_t* b; size_t l; oc_canonicalize_decision(nullptr, t, 8, m, 6, &b, &l); sink += l; oc_free(b); }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / (double)N;
    std::printf("C++ native:      %ld calls, %.1f ns/call  (%.1f M calls/s)\n", N, ns, 1000.0 / ns);
    (void)sink;
    return 0;
}
