// A length that is a product of sizes (n · m, n · n, n · d) is checked in
// 64 bits: on wasm32, 65536 · 65536 = 2³² wraps to 0 in a 32-bit usize, so an
// empty matrix used to pass the check and the module trapped. Each call is
// refused with a RangeError stating the true length, before any index, and
// the module keeps working.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as ot from "../dist/src/index.js";

await ot.load(readFileSync(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));

const n = 65536;
const w = new Float64Array(n).fill(1 / n);
const empty = new Float64Array(0);
const length = (name) => ({ name: "RangeError", message: `${name}: expected length 4294967296, got 0` });

test("an n · m of 2³² is the true length in every size check", () => {
  assert.throws(() => ot.emd(w, w, empty), length("M"));
  assert.throws(() => ot.sinkhorn(w, w, empty, { reg: 1, maxIter: 1, epsilonScaling: 0 }), length("M"));
  assert.throws(() => ot.sinkhornUnbalanced(w, w, empty, { reg: 1, regM: 1, maxIter: 1 }), length("M"));
  assert.throws(() => ot.sinkhornDivergence(w, w, empty, empty, empty, { reg: 1, maxIter: 1 }), length("MXY"));
  assert.throws(() => ot.sinkhornPlan(w, w, empty, w, w, 1), length("M"));
  assert.throws(() => ot.entropicGromovWasserstein(empty, empty, w, w, { reg: 1, maxIter: 1, innerMaxIter: 1 }), length("C1"));
  assert.throws(() => ot.barycenter(w, n, empty, [1], { reg: 1 }), length("M"));
  assert.throws(() => ot.emdVerify(w, w, empty, { plan: [], cost: 0, u: w, v: w }), {
    name: "RangeError",
    message: "M must have length a.length · b.length (4294967296), got length 0",
  });
  // the module is intact
  assert.equal(ot.emd([0.5, 0.5], [0.5, 0.5], [0, 1, 1, 0]).cost, 0);
  assert.deepEqual(Array.from(ot.pairwiseCost(ot.pointCloud([[0, 0]]), ot.pointCloud([[3, 4]]))), [25]);
});

test("diagramWasserstein reports the true number of cost entries above its limit", () => {
  // 65535 finite points per diagram: (65535 + 1)² = 2³² entries, which a 32-bit count capped at 2³² − 1
  const D = new Float64Array(2 * 65535);
  for (let i = 0; i < 65535; i++) { D[2 * i] = i; D[2 * i + 1] = i + 1; }
  assert.throws(() => ot.diagramWasserstein(D, D, { order: 1 }), {
    name: "RangeError",
    message: "diagramWasserstein needs 4294967296 cost entries, above the limit of 16777216 (about 4096 finite points per side); use fewer points or diagramBottleneck",
  });
});
