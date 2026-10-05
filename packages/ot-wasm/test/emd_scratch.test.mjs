// emd's calling convention: inputs written into a scratch region of wasm
// memory that the module keeps, one copy of the output, the result's arrays
// views of it or built from it on first read.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import * as api from "../dist/src/index.js";

const wasm = await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
await api.initOt(wasm);

/** Squared distances between n random points of the unit square and n others (deterministic). */
function points(n, seed) {
  let s = seed >>> 0 || 1;
  const r = () => ((s = Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) ^ (s + 0x9e3779b9)) >>> 0) / 2 ** 32;
  const x = Array.from({ length: 2 * n }, r), y = Array.from({ length: 2 * n }, r);
  return api.pairwiseCost(Float64Array.from(x), Float64Array.from(y), 2);
}

test("emd result: support, mass, duals and the dense plan agree", () => {
  // outputs of up to 192 values are copied into a plain array, longer ones into a Float64Array
  for (const [n, m, uniform] of [[8, 8, true], [5, 7, false], [33, 33, true], [60, 60, true]]) {
    const a = uniform ? new Float64Array(n).fill(1 / n) : Float64Array.from({ length: n }, (_, i) => (i + 1) / ((n * (n + 1)) / 2));
    const b = new Float64Array(m).fill(1 / m);
    const C = n === m ? points(n, n) : new Float64Array(n * m).map((_, e) => ((e * 7919) % 101) / 101);
    const r = api.emd(a, b, C);
    assert.equal(r.support.length, r.mass.length);
    assert.ok(r.support.length <= n + m - 1);
    assert.ok(r.support.every((e, t) => t === 0 || e > r.support[t - 1]), "increasing");
    const P = r.plan;
    assert.equal(P.length, n * m);
    assert.equal(P.filter((p) => p !== 0).length, r.support.length);
    r.support.forEach((e, t) => assert.equal(P[e], r.mass[t]));
    let cost = 0;
    r.support.forEach((e, t) => { cost += r.mass[t] * C[e]; });
    assert.ok(Math.abs(cost - r.cost) <= 1e-14 * Math.max(1, Math.abs(cost)));
    assert.equal(r.u.length, n);
    assert.equal(r.v.length, m);
    assert.ok(r.plan === P && r.u === r.u && r.support === r.support, "built once");
    assert.equal(api.emdVerify(a, b, C, r, 1e-12), "");
    assert.equal(r.pivots === 0, uniform, "the assignment path for equal masses");
  }
  // costs k/101 tie everywhere and their differences round: the assignment
  // path declines and the simplex answers, exactly
  const n = 16, a = new Float64Array(n).fill(1 / n), C = new Float64Array(n * n).map((_, e) => ((e * 7919) % 101) / 101);
  const r = api.emd(a, a, C);
  assert.ok(r.pivots > 0);
  assert.equal(api.emdVerify(a, a, C, r, 1e-12), "");
});

test("emd keeps working when wasm memory grows between calls", () => {
  const n = 8, a = new Float64Array(n).fill(1 / n), C = points(n, 1);
  const first = api.emd(a, a, C);
  // a large problem grows the memory (and releases its scratch afterwards);
  // the cached view of the old buffer is detached and must be rebuilt
  const N = 700, A = new Float64Array(N).fill(1 / N), big = api.emd(A, A, points(N, 2));
  assert.equal(api.emdVerify(A, A, points(N, 2), big, 1e-12), "");
  const again = api.emd(a, a, C);
  assert.deepEqual([again.cost, Array.from(again.support), Array.from(again.u)], [first.cost, Array.from(first.support), Array.from(first.u)]);
  // the earlier results are copies, untouched by later calls
  assert.equal(api.emdVerify(a, a, C, first, 1e-12), "");
});

test("emd takes plain arrays and reports errors as JS Errors", () => {
  const r = api.emd([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1]);
  assert.ok(Math.abs(r.cost - 1.1) < 1e-12);
  assert.throws(() => api.emd([1], [0.5], [1]), /equal mass/);
  assert.throws(() => api.emd([0.5, 0.5], [0.5, 0.5], [0, 1, 1]), /cost: expected length 4/);
  assert.throws(() => api.emd([0.5, 0.5], [0.5, 0.5], [0, NaN, 1, 0]), /cost matrix must be finite/);
  assert.throws(() => api.emd([], [], []), /empty/);
  // the scratch still works after errors
  assert.ok(Math.abs(api.emd([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1]).cost - 1.1) < 1e-12);
});
