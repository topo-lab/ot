// emd's calling convention: inputs written into a scratch region of wasm
// memory that the module keeps, one copy of the output, and a result of plain
// data (views of one buffer).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import * as api from "../dist/src/index.js";

const wasm = await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
await api.load(wasm);

/** Squared distances between n random points of the unit square and n others (deterministic). */
function points(n, seed) {
  let s = seed >>> 0 || 1;
  const r = () => ((s = Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) ^ (s + 0x9e3779b9)) >>> 0) / 2 ** 32;
  const x = Float64Array.from({ length: 2 * n }, r), y = Float64Array.from({ length: 2 * n }, r);
  return api.pairwiseCost({ coords: x, d: 2 }, { coords: y, d: 2 });
}

test("emd result: support, mass, duals and the dense plan agree", () => {
  for (const [n, m, uniform] of [[8, 8, true], [5, 7, false], [33, 33, true], [60, 60, true]]) {
    const a = uniform ? new Float64Array(n).fill(1 / n) : Float64Array.from({ length: n }, (_, i) => (i + 1) / ((n * (n + 1)) / 2));
    const b = new Float64Array(m).fill(1 / m);
    const C = n === m ? points(n, n) : new Float64Array(n * m).map((_, e) => ((e * 7919) % 101) / 101);
    const r = api.emd(a, b, C);
    assert.ok(r.support instanceof Uint32Array && r.mass instanceof Float64Array && r.plan instanceof Float64Array);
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
    assert.deepEqual(api.emdVerify(a, b, C, r, { tol: 1e-12 }), { ok: true, reason: "" });
    assert.equal(r.pivots === 0, uniform, "the assignment path for equal masses");
  }
  // costs k/101 tie everywhere and their differences round: the assignment
  // path declines and the simplex answers, exactly
  const n = 16, a = new Float64Array(n).fill(1 / n), C = new Float64Array(n * n).map((_, e) => ((e * 7919) % 101) / 101);
  const r = api.emd(a, a, C);
  assert.ok(r.pivots > 0);
  assert.equal(api.emdVerify(a, a, C, r, { tol: 1e-12 }).ok, true);
});

test("emd keeps working when wasm memory grows between calls", () => {
  const n = 8, a = new Float64Array(n).fill(1 / n), C = points(n, 1);
  const first = api.emd(a, a, C);
  // a large problem grows the memory (and releases its scratch afterwards);
  // the cached view of the old buffer is detached and must be rebuilt
  const N = 700, A = new Float64Array(N).fill(1 / N), big = api.emd(A, A, points(N, 2));
  assert.equal(api.emdVerify(A, A, points(N, 2), big, { tol: 1e-12 }).ok, true);
  const again = api.emd(a, a, C);
  assert.deepEqual([again.cost, Array.from(again.support), Array.from(again.u)], [first.cost, Array.from(first.support), Array.from(first.u)]);
  // the earlier results are copies, untouched by later calls
  assert.equal(api.emdVerify(a, a, C, first, { tol: 1e-12 }).ok, true);
});

test("emd takes plain arrays; arguments out of range are RangeErrors, the pivot guard an Error", () => {
  const r = api.emd([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1]);
  assert.ok(Math.abs(r.cost - 1.1) < 1e-12);
  assert.throws(() => api.emd([1], [0.5], [1]), { name: "RangeError", message: /equal mass/ });
  assert.throws(() => api.emd([0.5, 0.5], [0.5, 0.5], [0, 1, 1]), { name: "RangeError", message: "M: expected length 4, got 3" });
  assert.throws(() => api.emd([0.5, 0.5], [0.5, 0.5], [0, NaN, 1, 0]), { name: "RangeError", message: "M: cost matrix must be finite" });
  assert.throws(() => api.emd([], [], []), { name: "RangeError", message: "a is empty" });
  const w4 = [0.1, 0.2, 0.3, 0.4], c44 = Array.from({ length: 16 }, (_, e) => (e * 7) % 11);
  assert.ok(api.emd(w4, w4, c44).pivots > 1);
  assert.throws(() => api.emd(w4, w4, c44, { maxPivots: 1 }), (e) => e.constructor === Error && e.message === "the pivot limit (maxPivots 1) was reached before optimality");
  assert.throws(() => api.emd("ab", [1], [1]), { name: "TypeError", message: "a must be a Float64Array or an array of numbers, got string ab" });
  assert.throws(() => api.emd([1], [1], [1], 5), { name: "TypeError", message: "opts must be an object, got number 5" });
  for (const bad of [-1, 0.5, NaN, Infinity, 2 ** 32]) assert.throws(() => api.emd([1], [1], [0], { maxPivots: bad }), { name: "RangeError", message: new RegExp(`^maxPivots must be an integer from 0 to 4294967295, got ${bad}`) });
  // the scratch still works after errors
  assert.ok(Math.abs(api.emd([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1]).cost - 1.1) < 1e-12);
});

test("emd certifies extreme costs on both paths and reports overflow", () => {
  for (const s of [8e307, 1e308, 1.7e308, 1e-308]) {
    for (const w of [0.25, 0.5]) {
      const a = [w, 1 - w], b = [1 - w, w], c = [s, s, s / 2, s];
      const r = api.emd(a, b, c, { maxPivots: 1 });
      assert.deepEqual([...r.plan], [0, w, 1 - w, 0]);
      assert.ok(Math.abs(r.cost / s - (1 + w) / 2) < 1e-14);
      assert.equal(api.emdVerify(a, b, c, r).ok, true);
    }
  }
  assert.throws(() => api.emd([2], [2], [1e308]), {
    name: "RangeError", message: "exact transport exceeds floating-point range. Rescale the costs or weights.",
  });
});
