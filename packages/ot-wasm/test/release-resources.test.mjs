// Failure cases first: large refused solves must release scratch; oversized
// diagram matching must throw without poisoning the instance; packed plan
// transfers must preserve every value and never return a view of scratch.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import * as api from "../dist/src/index.js";
import * as raw from "../pkg/ot_wasm.js";

await api.load(await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));

test("a refused large EMD releases scratch and the next solve succeeds", () => {
  const n = 257;
  assert.throws(() => api.emd(new Float64Array(n).fill(1), new Float64Array(n).fill(2), new Float64Array(n * n)), RangeError);
  assert.equal(raw.emd_run(1, 1, 1, 0), -2);
  assert.match(raw.emd_error(), /holds 0 values/);
  const r = api.emd([0.5, 0.5], [0.5, 0.5], [0, 1, 1, 0]);
  assert.equal(r.cost, 0);
  assert.equal(api.emdVerify([0.5, 0.5], [0.5, 0.5], [0, 1, 1, 0], r).ok, true);
});

test("oversized finite diagrams throw RangeError and leave WASM usable", () => {
  const d = new Float64Array(2 * 12000);
  for (let i = 0; i < 12000; i++) { d[2 * i] = i; d[2 * i + 1] = i + 1; }
  assert.throws(() => api.diagramWasserstein(d, d, { order: 2 }), { name: "RangeError", message: /^diagramWasserstein needs [0-9]+ cost entries, above the limit of 16777216 / });
  assert.equal(api.diagramWasserstein([0, 1], [0, 1], { order: 2 }).distance, 0);
  // Essential-only and one-sided diagrams need no dense cost matrix.
  const essential = new Float64Array(2 * 12000);
  for (let i = 0; i < 12000; i++) { essential[2 * i] = i; essential[2 * i + 1] = Infinity; }
  assert.equal(api.diagramWasserstein(essential, essential, { order: 2 }).distance, 0);
  assert.ok(Number.isFinite(api.diagramWasserstein(d, [], { order: 2 }).distance));
});

test("small packed Sinkhorn plans equal the existing WASM plan bit for bit", () => {
  for (const [n, m] of [[1, 1], [2, 3], [8, 8], [16, 16], [17, 16]]) {
    const a = new Float64Array(n).fill(1 / n), b = new Float64Array(m).fill(1 / m);
    const M = Float64Array.from({ length: n * m }, (_, i) => (i % 13) / 13);
    const r = api.sinkhorn(a, b, M, { reg: 0.1 });
    const plan = api.sinkhornPlan(a, b, M, r.f, r.g, 0.1);
    assert.deepEqual(plan, raw.sinkhorn_plan(a, b, M, r.f, r.g, 0.1));
    const copy = plan.slice();
    api.sinkhornPlan(a, b, M, new Float64Array(n), new Float64Array(m), 0.1);
    assert.deepEqual(plan, copy);
  }
  assert.throws(() => api.sinkhornPlan([1], [1], [0], [], [0], 1), /f: expected length/);
  assert.throws(() => api.sinkhornPlan([1], [1], [0], [0], [0], 0), RangeError);
  assert.throws(() => raw.sinkhorn_plan_packed(new Float64Array(0), 1, 1, 1), RangeError);
  assert.throws(() => raw.sinkhorn_plan_packed(new Float64Array(0), 0, 0, 1), RangeError);
  assert.throws(() => raw.sinkhorn_plan_packed(new Float64Array(0), 0xffffffff, 0xffffffff, 1), RangeError);
});
