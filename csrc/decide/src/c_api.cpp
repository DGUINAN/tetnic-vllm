#include "decide/decide.h"

#include "decide/decide.hpp"

struct decide_ctx {
  decide::DecisionContext c;
  explicit decide_ctx(uint64_t s) : c(s) {}
};

extern "C" {
decide_ctx* decide_ctx_new(uint64_t subject) { return new decide_ctx(subject); }
void decide_ctx_free(decide_ctx* c) { delete c; }
void decide_ctx_note(decide_ctx* c, int feature, double value) { c->c.note(static_cast<decide::Feature>(feature), value); }
void decide_ctx_set(decide_ctx* c, int field, double value, double confidence, int source, uint64_t now) {
  c->c.set(static_cast<decide::Field>(field), value, confidence, static_cast<decide::Source>(source), now);
}
int decide_ctx_get(const decide_ctx* c, int field, uint64_t now, uint64_t max_age, double min_confidence, decide_answer* out) {
  auto a = c->c.get(static_cast<decide::Field>(field), now, max_age, min_confidence);
  if (!a) return 0;
  out->value = a->value; out->confidence = a->confidence; out->age = a->age; out->generation = a->generation;
  out->source = static_cast<uint8_t>(a->source);
  return 1;
}
void decide_ctx_outcome(decide_ctx* c, int field, double observed) { c->c.outcome(static_cast<decide::Field>(field), observed); }
void decide_ctx_bump_generation(decide_ctx* c) { c->c.bump_generation(); }
}
