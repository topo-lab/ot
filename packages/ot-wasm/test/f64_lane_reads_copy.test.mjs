// scripts/f64_lane_reads.mjs and test/fixtures/rosetta_probe.mjs are copies of
// @topolab/tda-wasm's (scripts/sync-f64-lane-reads.mjs): fail when a copy
// differs from the SHA-256 recorded in scripts/f64_lane_reads.UPSTREAM.json,
// as musl_math_copy.test.mjs does for crates/musl-math.
import { test } from "node:test";
import assert from "node:assert/strict";
import { check } from "../../../scripts/sync-f64-lane-reads.mjs";

test("the lane-read rewriter and its probe match the tda-wasm files recorded in f64_lane_reads.UPSTREAM.json", () => {
  assert.deepEqual(check(), []);
});
