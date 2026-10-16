// crates/musl-math and the oracle's check are copies of @topolab/tda-wasm's
// (scripts/sync-musl-math.mjs): fail when a copy differs from the SHA-256
// recorded in crates/musl-math/UPSTREAM.json, as tda-wasm's npm test does for
// its copy of ot-core's persistence code (sync-ot-diagram.mjs --check).
import { test } from "node:test";
import assert from "node:assert/strict";
import { check } from "../../../scripts/sync-musl-math.mjs";

test("crates/musl-math* match the tda-wasm files recorded in UPSTREAM.json", () => {
  assert.deepEqual(check(), []);
});
