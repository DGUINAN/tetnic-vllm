// DecisionContext semantics: absent/stale/low-confidence answers, generation bumps, outcomes, calibration, the C ABI.
#include <cstdio>
#include <cstdlib>

#include "decide/decide.h"
#include "decide/decide.hpp"

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

int main() {
  using namespace decide;
  DecisionContext c(42);
  CHECK(c.subject() == 42);
  CHECK(!c.get(Field::PageoutOk, 10));                       // nothing written: hand rule
  c.set(Field::PageoutOk, 1.0, 0.9, Source::Classic, 100);
  auto a = c.get(Field::PageoutOk, 130);
  CHECK(a && a->value == 1.0 && a->age == 30 && a->source == Source::Classic);
  CHECK(!c.get(Field::PageoutOk, 130, /*max_age=*/20));      // too old
  CHECK(c.get(Field::PageoutOk, 130, 30));                   // exactly at the limit
  CHECK(!c.get(Field::PageoutOk, 130, kAnyAge, 0.95));       // not confident enough
  CHECK(c.get(Field::PageoutOk, 130, kAnyAge, 0.9));
  c.bump_generation();                                        // regime change
  CHECK(!c.get(Field::PageoutOk, 130));
  c.set(Field::PageoutOk, 0.0, 1.0, Source::Llm, 140);        // a fresh answer after the bump is valid again
  CHECK(c.get(Field::PageoutOk, 141) && c.get(Field::PageoutOk, 141)->value == 0.0);
  CHECK(!c.last_outcome(Field::PageoutOk));
  c.outcome(Field::PageoutOk, 1.0);
  CHECK(c.last_outcome(Field::PageoutOk) && *c.last_outcome(Field::PageoutOk) == 1.0);
  c.note(Feature::PromptTokens, 1234);
  CHECK(c.feature(Feature::PromptTokens) && *c.feature(Feature::PromptTokens) == 1234);
  CHECK(!c.feature(Feature::Seat));

  const int32_t prompt[] = {5, 5, 5, 9, 9, 7, 3, 3};            // token profile: most frequent first, ties by lower id
  CHECK(!c.tokens());
  c.set_tokens(prompt, 8, 3);
  CHECK(c.tokens() && c.tokens()->total == 8 && c.tokens()->top.size() == 3);
  CHECK(c.tokens()->top[0] == std::make_pair(5u, 3u) && c.tokens()->top[1] == std::make_pair(3u, 2u) &&
        c.tokens()->top[2] == std::make_pair(9u, 2u));
  c.set_tokens(prompt, 8, 10);                                   // k larger than the vocabulary seen
  CHECK(c.tokens()->top.size() == 4 && c.tokens()->top[3] == std::make_pair(7u, 1u));

  Calibration cal;                                            // perfectly calibrated coin: ECE near 0
  std::srand(1);
  for (int i = 0; i < 200000; ++i) {
    double p = (std::rand() % 1000) / 1000.0;
    cal.add(p, (std::rand() % 1000) / 1000.0 < p);
  }
  CHECK(cal.ece() < 0.01);
  Calibration bad;                                            // always says 0.9, happens 10%: ECE ~0.8
  for (int i = 0; i < 1000; ++i) bad.add(0.9, i % 10 == 0);
  CHECK(bad.ece() > 0.7);

  decide_ctx* h = decide_ctx_new(7);                          // C ABI
  decide_answer out;
  CHECK(decide_ctx_get(h, static_cast<int>(Field::ReuseP), 5, ~0ull, 0.0, &out) == 0);
  decide_ctx_set(h, static_cast<int>(Field::ReuseP), 0.25, 0.8, static_cast<int>(Source::Classic), 5);
  CHECK(decide_ctx_get(h, static_cast<int>(Field::ReuseP), 9, ~0ull, 0.0, &out) == 1 && out.value == 0.25 && out.age == 4);
  decide_ctx_bump_generation(h);
  CHECK(decide_ctx_get(h, static_cast<int>(Field::ReuseP), 9, ~0ull, 0.0, &out) == 0);
  decide_ctx_free(h);

  std::printf(failures ? "context_test: %d failures\n" : "context_test: PASS\n", failures);
  return failures ? 1 : 0;
}
