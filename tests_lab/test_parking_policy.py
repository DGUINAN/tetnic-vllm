# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for the conversation parking policy (stdlib only).

Run with plain python3 (no torch needed):

    python3 tests_lab/test_parking_policy.py
"""

import importlib.util
import os
import sys

# vllm/v1/parking.py is stdlib-only; load it by path so these tests need
# no torch / vllm package import and run on any host.
_spec = importlib.util.spec_from_file_location(
    "parking_policy",
    os.path.join(os.path.dirname(__file__), "..", "vllm", "v1", "parking.py"),
)
_parking = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _parking
assert _spec.loader is not None
_spec.loader.exec_module(_parking)
ParkKey = _parking.ParkKey
ParkingPolicy = _parking.ParkingPolicy

PASS = 0


def check(name: str, cond: bool) -> None:
    global PASS
    assert cond, f"FAIL {name}"
    PASS += 1


def key(access="ak-1", session="s-1", model="glimmer", layout="lg-1"):
    return ParkKey(access, session, model, layout)


def main() -> int:
    global PASS
    # --- eligibility: both identities + a real end hash required ---
    check("eligible full", ParkingPolicy.eligible(session_id="s", access_key_id="a", end_block_hash="h"))
    check("no session", not ParkingPolicy.eligible(session_id=None, access_key_id="a", end_block_hash="h"))
    check("no access key", not ParkingPolicy.eligible(session_id="s", access_key_id=None, end_block_hash="h"))
    check("empty access key", not ParkingPolicy.eligible(session_id="s", access_key_id="", end_block_hash="h"))
    check("no end hash", not ParkingPolicy.eligible(session_id="s", access_key_id="a", end_block_hash=None))
    check("blank end hash", not ParkingPolicy.eligible(session_id="s", access_key_id="a", end_block_hash="  "))

    # --- disabled by default (budget 0) ---
    p = ParkingPolicy(0)
    check("disabled", not p.enabled)
    check("disabled admits nothing", p.admit(key(), "hash-1", 100) == [])
    check("disabled refusal counted", p.stats().refusals == 1)
    check("disabled no entries", p.stats().conversations == 0)

    # --- negative budget rejected ---
    try:
        ParkingPolicy(-1)
        raise AssertionError("negative budget accepted")
    except ValueError:
        PASS += 1

    # --- basic admit / lookup / stats ---
    p = ParkingPolicy(1000)
    check("enabled", p.enabled)
    p.admit(key(), "hash-1", 300)
    check("used reflects admit", p.stats().used_bytes == 300)
    check("lookup hit returns end hash", p.lookup(key()) == "hash-1")
    check("lookup miss other session", p.lookup(key(session="s-2")) is None)
    check("lookup miss other access key", p.lookup(key(access="ak-2")) is None)
    check("lookup miss other model", p.lookup(key(model="other")) is None)
    check("lookup miss other layout", p.lookup(key(layout="lg-2")) is None)

    # --- whole-conversation LRU eviction ---
    p = ParkingPolicy(1000)
    k1, k2, k3 = key(session="s-1"), key(session="s-2"), key(session="s-3")
    p.admit(k1, "h1", 400, now=1.0)
    p.admit(k2, "h2", 400, now=2.0)
    evicted = p.admit(k3, "h3", 400, now=3.0)  # 1200 > 1000 -> evict oldest k1 only
    check("evicts oldest only", evicted == [k1])
    check("k1 gone", p.lookup(k1) is None)
    check("k2 survives", p.lookup(k2) == "h2")
    check("k3 present", p.lookup(k3) == "h3")
    check("used after eviction", p.stats().used_bytes == 800)
    check("eviction counted", p.stats().evictions == 1)

    # --- touch refreshes LRU order ---
    p = ParkingPolicy(1000)
    k1, k2, k3 = key(session="s-1"), key(session="s-2"), key(session="s-3")
    p.admit(k1, "h1", 400, now=1.0)
    p.admit(k2, "h2", 400, now=2.0)
    p.lookup(k1)  # k1 now most-recently-used
    evicted = p.admit(k3, "h3", 400, now=3.0)
    check("touched survives, untouched evicted", evicted == [k2])

    # --- oversized single conversation refused, no partial parking ---
    p = ParkingPolicy(100)
    check("oversized refused", p.admit(key(), "h", 101) == [])
    check("oversized not stored", p.stats().conversations == 0)
    check("oversized counted as refusal", p.stats().refusals == 1)
    check(
        "exact-fit admitted",
        p.admit(key(), "h", 100) == [] and p.stats().used_bytes == 100,
    )

    # --- zero/negative byte cost refused ---
    p = ParkingPolicy(100)
    check("zero cost refused", p.admit(key(), "h", 0) == [])
    check("negative cost refused", p.admit(key(), "h", -5) == [])

    # --- re-admitting the same key replaces without double-counting ---
    p = ParkingPolicy(1000)
    p.admit(key(), "h1", 200, now=1.0)
    p.admit(key(), "h2", 350, now=2.0)
    check("re-admit replaces cost", p.stats().used_bytes == 350)
    check("re-admit keeps one conversation", p.stats().conversations == 1)
    check("re-admit counts both admissions", p.stats().admissions == 2)
    check("re-admit replaces end hash", p.lookup(key()) == "h2")

    # --- three turns of one chat = one entry holding the latest end hash ---
    p = ParkingPolicy(1000)
    p.admit(key(), "turn-1", 200, now=1.0)
    p.admit(key(), "turn-2", 300, now=2.0)
    p.admit(key(), "turn-3", 450, now=3.0)
    check("three turns one entry", p.stats().conversations == 1)
    check("cost is last turn's", p.stats().used_bytes == 450)
    check("end hash is last turn's", p.lookup(key()) == "turn-3")

    # --- absent access key: two requests without one never share a park entry ---
    # The front may not have set access_key_id yet; a missing key must refuse
    # here in admit() itself, not only be gated by eligible() at the caller.
    p = ParkingPolicy(1000)
    no_key_a = ParkKey(None, "s-1", "glimmer", "lg-1")  # type: ignore[arg-type]
    no_key_b = ParkKey(None, "s-1", "glimmer", "lg-1")  # type: ignore[arg-type]
    check("absent access key refused by admit", p.admit(no_key_a, "h1", 100) == [])
    check("second absent-key admit refused", p.admit(no_key_b, "h2", 100) == [])
    check("absent-key attempts stored nothing", p.stats().conversations == 0)
    check("absent-key attempts counted as refusals", p.stats().refusals == 2)
    check("absent-key lookup misses", p.lookup(no_key_a) is None)
    check("empty access key refused by admit", p.admit(ParkKey("", "s-1", "glimmer", "lg-1"), "h", 100) == [])
    check("absent session refused by admit", p.admit(ParkKey("ak-1", "", "glimmer", "lg-1"), "h", 100) == [])

    # --- explicit evict ---
    p = ParkingPolicy(1000)
    p.admit(key(), "h", 100)
    check("evict hit", p.evict(key()))
    check("evict miss", not p.evict(key()))
    check("used zero after evict", p.stats().used_bytes == 0)

    print(f"parking policy tests: {PASS} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
