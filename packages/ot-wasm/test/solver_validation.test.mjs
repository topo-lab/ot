import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { load, sinkhorn, sinkhornDivergence, sinkhornUnbalanced, emd, slicedWasserstein, randomDirections, barycenter, gromovWasserstein } from "../dist/src/index.js";
await load(readFileSync(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));
const H = [0.5, 0.5], C = [0, 1, 1, 0];
const line = (...v) => ({ coords: Float64Array.from(v), d: 1 });

test("divergence reports whether all three transport solves converged", () => {
  const result = sinkhornDivergence(H, H, C, C, C, { reg: 0.5, tol: 1e-12 });
  assert.equal(result.converged, true);
  assert.ok(result.marginalError <= 1e-12 && result.iterations > 0);
  assert.ok(Math.abs(result.divergence) < 1e-12);
  const starved = sinkhornDivergence(H, H, C, C, C, { reg: 0.5, maxIter: 0, epsilonScaling: 0 });
  assert.equal(starved.converged, false);
  assert.equal(starved.iterations, 0);
});

test("Sinkhorn and divergence certify the reported residual, including zero tolerance", () => {
  const a = [0.3, 0.7], b = [0.6, 0.4], M = [0, 0.2, 0.8, 0.1];
  for (const tol of [0, Number.EPSILON / 4, Number.EPSILON, 1e-12, 1e-6]) {
    for (const method of ["log", "dense"]) for (const overrelaxation of [false, true]) {
      const r = sinkhorn(a, b, M, {reg: 0.05, tol, method, overrelaxation, maxIter: 1000, epsilonScaling: 0});
      assert.equal(r.converged, Number.isFinite(r.marginalError) && r.marginalError <= tol);
      if (!r.converged) assert.equal(r.iterations, 1000, "failed certification must use the remaining budget");
      const symmetric = sinkhorn(a, a, C, {reg: 0.2, tol, method, maxIter: 1000, epsilonScaling: 0});
      assert.equal(symmetric.converged, Number.isFinite(symmetric.marginalError) && symmetric.marginalError <= tol);
    }
    const r = sinkhornDivergence(a, b, M, C, C, {reg: 0.05, tol, maxIter: 1000, epsilonScaling: 0});
    assert.equal(r.converged, Number.isFinite(r.marginalError) && r.marginalError <= tol);
  }
  const exact = sinkhorn(H, [0.25, 0.75], [0, 0, 0, 0], {reg: 1, tol: 0, maxIter: 0, epsilonScaling: 0});
  assert.equal(exact.marginalError, 0);
  assert.equal(exact.converged, true, "an initially feasible plan needs no sweeps");
  // A zero-weight point far from the others at small ε: the symmetric solve's
  // residual is NaN. It is not converged, and the divergence reports the NaN.
  const z = [0.5, 0, 0.5], Mzz = [0, 1, 0.01, 1, 0, 0.81, 0.01, 0.81, 0];
  const nan = sinkhorn(z, z, Mzz, {reg: 0.001, tol: 1e-9, maxIter: 50, epsilonScaling: 0});
  assert.ok(Number.isNaN(nan.marginalError));
  assert.equal(nan.converged, false);
  const d = sinkhornDivergence(z, H, [0, 1, 1, 0, 0.01, 0.81], Mzz, C, {reg: 0.001, tol: 1e-9, maxIter: 50, epsilonScaling: 0});
  assert.ok(Number.isNaN(d.marginalError));
  assert.equal(d.converged, false);
});

test("integer controls reject truncation or wraparound at the wasm boundary, as RangeErrors naming them", () => {
  const range = (f, name) => assert.throws(f, (e) => e instanceof RangeError && e.message.startsWith(`${name} must be an integer`), name);
  for (const bad of [-1, 0.5, NaN, Infinity, 2 ** 32]) {
    range(() => sinkhornDivergence(H, H, C, C, C, { reg: 0.5, maxIter: bad }), "maxIter");
    range(() => sinkhorn(H, H, C, { reg: 0.5, maxIter: bad }), "maxIter");
    range(() => sinkhornUnbalanced(H, H, C, { reg: 0.5, regM: 1, maxIter: bad }), "maxIter");
    range(() => emd(H, H, C, { maxPivots: bad }), "maxPivots");
    range(() => slicedWasserstein({ coords: Float64Array.of(0), d: bad }, line(1), { projections: [1] }), "x.d");
    range(() => randomDirections(bad, 2), "count");
  }
  assert.throws(() => sinkhorn(H, H, C, { reg: 0.5, method: "unknown" }), { name: "RangeError", message: 'method must be "log" or "dense", got "unknown"' });
  assert.throws(() => sinkhorn(H, H, C, { reg: 0.5, overrelaxation: "no" }), { name: "TypeError", message: "overrelaxation must be a boolean, got string no" });
  assert.throws(() => sinkhorn(H, H, C, { reg: 0.5, maxIter: "10" }), { name: "TypeError", message: "maxIter must be a number, got string 10" });
  range(() => randomDirections(1, 0), "d");
  assert.throws(() => randomDirections(1, 1, { seed: 0.5 }), { name: "RangeError", message: "seed must be a safe integer, got 0.5" });
  assert.throws(() => randomDirections(2 ** 30, 3), { name: "RangeError", message: /^count · d must be at most 2147483647/ });
});

test("required options are TypeErrors when missing", () => {
  assert.throws(() => sinkhorn(H, H, C), { name: "TypeError", message: "reg must be a number, got undefined" });
  assert.throws(() => sinkhornUnbalanced(H, H, C, { reg: 1 }), { name: "TypeError", message: "regM must be a number, got undefined" });
  assert.throws(() => barycenter(H, 2, C, [1]), { name: "TypeError", message: "reg must be a number, got undefined" });
  assert.throws(() => gromovWasserstein(C, C, H, H), { name: "TypeError", message: "reg must be a number, got undefined" });
  assert.throws(() => slicedWasserstein(line(0), line(1)), { name: "TypeError", message: "projections must be a Float64Array or an array of numbers, got undefined" });
});

test("derived numerical overflow is rejected by experimental solvers", () => {
  assert.throws(() => barycenter(H, 2, [1e308, 1e308, 1e308, 1e308], [1], { reg: 1e-308 }), { name: "RangeError", message: /^invalid parameter reg \(M\/reg overflows\)=/ });
  assert.throws(() => gromovWasserstein([0, 1e308, 1e308, 0], C, H, H, { reg: 0.5 }), { name: "RangeError", message: "cost matrix must be finite" });
});

test("CPU wasm rejects unbounded scaling schedules, invalid ratios and nonfinite stopping tolerances", () => {
  for (const a of [H, [0.4, 0.6]]) assert.throws(() => sinkhorn(a, H, C, { reg: 0.1, epsilonScaling: 1 - 1e-12 }), { name: "RangeError", message: /^invalid parameter epsilonScaling \(ε schedule over 1024 levels\)=/ });
  assert.throws(() => sinkhornUnbalanced(H, H, C, { reg: 0.1, regM: 1, epsilonScaling: 1 - 1e-12 }), { name: "RangeError", message: /1024/ });
  // a ratio of 1 or more, or a negative or NaN one, was silently "no scaling" before 0.2.0
  for (const epsilonScaling of [-0.5, 1, 2, NaN, Infinity]) {
    assert.throws(() => sinkhorn(H, H, C, { reg: 0.1, epsilonScaling }), { name: "RangeError", message: `epsilonScaling must be 0 or in (0, 1), got ${epsilonScaling}` });
    assert.throws(() => sinkhornDivergence(H, H, C, C, C, { reg: 0.1, epsilonScaling }), { name: "RangeError", message: /^epsilonScaling/ });
    assert.throws(() => sinkhornUnbalanced(H, H, C, { reg: 0.1, regM: 1, epsilonScaling }), { name: "RangeError", message: /^epsilonScaling/ });
  }
  for (const tol of [NaN, Infinity, -1]) {
    assert.throws(() => sinkhorn(H, H, C, { reg: 0.1, tol }), { name: "RangeError", message: `invalid parameter tol=${tol}` });
    assert.throws(() => sinkhornUnbalanced(H, H, C, { reg: 0.1, regM: 1, tol }), { name: "RangeError", message: /tol/ });
  }
});

test("CPU wasm rejects overflowing histogram mass and infinite unbalanced penalties", () => {
  assert.throws(() => emd([1e308, 1e308], [1e308, 1e308], C), { name: "RangeError", message: /weights/ });
  assert.throws(() => sinkhorn(H, H, C, { reg: Infinity }), { name: "RangeError", message: /reg/ });
  // regM = Infinity is balanced OT (it produced NaN before the 2026-10-04
  // performance work, which the audit rejected): balanced Sinkhorn for equal
  // masses, refused for unequal ones, which have no balanced coupling.
  const b = [0.3, 0.7];
  const inf = sinkhornUnbalanced(H, b, C, { reg: 0.1, regM: Infinity, tol: 1e-12 });
  const bal = sinkhorn(H, b, C, { reg: 0.1, tol: 1e-12 });
  assert.ok(inf.converged && [...inf.f, ...inf.g].every(Number.isFinite));
  assert.ok(Math.abs(inf.mass - 1) < 1e-12 && Math.abs(inf.cost - bal.cost) < 1e-12);
  assert.throws(() => sinkhornUnbalanced(H, [0.5, 1], C, { reg: 0.1, regM: Infinity }), { name: "RangeError", message: /equal mass/ });
});
