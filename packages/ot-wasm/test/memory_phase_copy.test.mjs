// crates/memory-phase is a copy of @topolab/tda's rust/memory-phase
// (scripts/sync-memory-phase.mjs): fail when a copy differs from the SHA-256
// recorded in crates/memory-phase/UPSTREAM.json, as musl_math_copy.test.mjs
// does for crates/musl-math.
import { test } from "node:test";
import assert from "node:assert/strict";
import { check } from "../../../scripts/sync-memory-phase.mjs";

test("crates/memory-phase matches the tda files recorded in UPSTREAM.json", () => {
  assert.deepEqual(check(), []);
});
