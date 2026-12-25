/* C interface to the decide library (shared-library ABI). See DESIGN.md. */
#ifndef DECIDE_H
#define DECIDE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct decide_ctx decide_ctx;
typedef struct { double value, confidence; uint64_t age; uint32_t generation; uint8_t source; } decide_answer;

decide_ctx* decide_ctx_new(uint64_t subject);
void decide_ctx_free(decide_ctx*);
void decide_ctx_note(decide_ctx*, int feature, double value);
void decide_ctx_set(decide_ctx*, int field, double value, double confidence, int source, uint64_t now);
/* 1 = a fresh answer was written to *out; 0 = none, use your hand rule */
int decide_ctx_get(const decide_ctx*, int field, uint64_t now, uint64_t max_age, double min_confidence, decide_answer* out);
void decide_ctx_outcome(decide_ctx*, int field, double observed);
void decide_ctx_bump_generation(decide_ctx*);

#ifdef __cplusplus
}
#endif
#endif
