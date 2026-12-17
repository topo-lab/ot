import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { load, sinkhorn, sinkhornDivergence, sinkhornPlan, sinkhornUnbalanced, emd, slicedWasserstein, randomDirections, barycenter, entropicGromovWasserstein, wasserstein1d, diagramBottleneck, pairwiseCost, pointCloud } from "../dist/src/index.js";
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
    for (const method of ["sinkhornStabilized", "sinkhornKnopp"]) for (const overrelaxation of [false, true]) {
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
  // Weights near Number.MAX_VALUE overflow the plan's row sums: the residual
  // is ∞ − ∞ = NaN. It is not converged, and the divergence reports the NaN.
  const big = [Number.MAX_VALUE / 2, Number.MAX_VALUE / 2];
  const nan = sinkhorn(big, big, C, {reg: 0.5, tol: 1e-9, maxIter: 50, epsilonScaling: 0});
  assert.ok(Number.isNaN(nan.marginalError));
  assert.equal(nan.converged, false);
  const d = sinkhornDivergence(big, big, C, C, C, {reg: 0.5, tol: 1e-9, maxIter: 50, epsilonScaling: 0});
  assert.ok(Number.isNaN(d.marginalError));
  assert.equal(d.converged, false);
});

test("a zero-weight point whose kernel entry overflows gives finite results", () => {
  // Point 1 has no mass and lies far from the others, so at reg 0.001 its
  // kernel diagonal exp(2 f_1 / reg) overflows; it only multiplies zero mass.
  const z = [0.5, 0, 0.5], Mzz = [0, 1, 0.01, 1, 0, 0.81, 0.01, 0.81, 0];
  const two = sinkhorn(H, H, [0, 0.01, 0.01, 0], {reg: 0.001, tol: 1e-9, maxIter: 50, epsilonScaling: 0});
  for (const epsilonScaling of [0, 0.5]) {
    const opts = {reg: 0.001, tol: 1e-9, maxIter: 1000, epsilonScaling};
    const r = sinkhorn(z, z, Mzz, opts);
    assert.equal(r.converged, true, `epsilonScaling ${epsilonScaling}: marginalError ${r.marginalError}`);
    assert.ok(r.marginalError <= 1e-9);
    assert.ok(Math.abs(r.transportCost - two.transportCost) <= 1e-12 * two.transportCost, `cost ${r.transportCost} vs ${two.transportCost}`);
    assert.ok([...r.f].every(Number.isFinite));
    const plan = sinkhornPlan(z, z, Mzz, r.f, r.g, 0.001);
    assert.ok(plan.every(Number.isFinite));
    assert.deepEqual([...plan.subarray(3, 6)], [0, 0, 0]);
    const unequal = sinkhorn(z, [0.4, 0, 0.6], Mzz, opts);
    assert.ok(unequal.converged && Number.isFinite(unequal.transportCost), `marginalError ${unequal.marginalError}`);
    const d = sinkhornDivergence(z, z, Mzz, Mzz, Mzz, opts);
    assert.equal(d.converged, true);
    assert.equal(d.divergence, 0);
    assert.ok(Number.isFinite(d.costXX));
  }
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
  assert.throws(() => sinkhorn(H, H, C, { reg: 0.5, method: "unknown" }), { name: "RangeError", message: 'method must be "sinkhornStabilized" or "sinkhornKnopp", got "unknown"' });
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
  assert.throws(() => entropicGromovWasserstein(C, C, H, H), { name: "TypeError", message: "reg must be a number, got undefined" });
  assert.throws(() => slicedWasserstein(line(0), line(1)), { name: "TypeError", message: "projections must be a Float64Array or an array of numbers, got undefined" });
});

test("a relaxed cold start that stalls restarts on the ε schedule: the README's three points converge at small reg", () => {
  // before: 10,000 sweeps, marginal error 4.4e-5, converged false, for reg 0.05, 0.02 and 0.01
  const M = pairwiseCost(pointCloud([[0, 0], [1, 0], [0, 1]]), pointCloud([[1, 1], [2, 0], [0, 2]]));
  const w = [1 / 3, 1 / 3, 1 / 3];
  for (const reg of [0.05, 0.02, 0.01]) {
    const r = sinkhorn(w, w, M, { reg });
    assert.ok(r.converged && r.marginalError <= 1e-9 && r.iterations < 300, `reg ${reg}: ${r.iterations} sweeps, ${r.marginalError}`);
    assert.equal(r.transportCost.toFixed(6), "1.333333");
  }
  // without ε-scaling there is nothing to restart on: the run says it did not converge
  assert.equal(sinkhorn(w, w, M, { reg: 0.05, epsilonScaling: 0 }).converged, false);
});

test("a Vec is a Float64Array or an array of numbers: other typed arrays are TypeErrors, as the type says", () => {
  // test/consumer/src/misuse.ts holds the matching @ts-expect-error lines
  for (const T of [Float32Array, Int32Array, Uint8Array]) {
    const v = new T([1, 1]);
    const message = `a must be a Float64Array or an array of numbers, got a ${T.name}`;
    assert.throws(() => emd(v, H, C), { name: "TypeError", message });
    assert.throws(() => sinkhorn(v, H, C, { reg: 0.1 }), { name: "TypeError", message });
    assert.throws(() => sinkhornUnbalanced(v, H, C, { reg: 0.1, regM: 1 }), { name: "TypeError", message });
    assert.throws(() => emd(H, H, new T(4)), { name: "TypeError", message: `M must be a Float64Array or an array of numbers, got a ${T.name}` });
    assert.throws(() => wasserstein1d(v, H), { name: "TypeError", message: `x must be a Float64Array or an array of numbers, got a ${T.name}` });
    assert.throws(() => diagramBottleneck(v, H), { name: "TypeError", message: `D must be a Float64Array or an array of numbers, got a ${T.name}` });
    assert.throws(() => slicedWasserstein(line(0), line(1), { projections: new T([1]) }), { name: "TypeError", message: `projections must be a Float64Array or an array of numbers, got a ${T.name}` });
  }
  // converted, it is accepted
  assert.equal(emd(Float64Array.from(new Float32Array([0.5, 0.5])), H, C).cost, 0);
});

test("derived numerical overflow is rejected by experimental solvers", () => {
  assert.throws(() => barycenter(H, 2, [1e308, 1e308, 1e308, 1e308], [1], { reg: 1e-308 }), { name: "RangeError", message: /^reg must be large enough that the largest cost \(at least 1\) over reg is finite, got / });
  assert.throws(() => entropicGromovWasserstein([0, 1e308, 1e308, 0], C, H, H, { reg: 0.5 }), { name: "RangeError", message: "the gradient of the objective overflows: rescale the structure matrices" });
});

test("CPU wasm rejects unbounded scaling schedules, invalid ratios and nonfinite stopping tolerances", () => {
  for (const a of [H, [0.4, 0.6]]) assert.throws(() => sinkhorn(a, H, C, { reg: 0.1, epsilonScaling: 1 - 1e-12 }), { name: "RangeError", message: /^epsilonScaling must be a ratio that reaches reg from the largest cost in at most 1024 ε levels \(use a smaller ratio, a larger reg, or no ε-scaling\), got / });
  assert.throws(() => sinkhornUnbalanced(H, H, C, { reg: 0.1, regM: 1, epsilonScaling: 1 - 1e-12 }), { name: "RangeError", message: /1024/ });
  // a ratio of 1 or more, or a negative or NaN one, was silently "no scaling" before 0.2.0
  for (const epsilonScaling of [-0.5, 1, 2, NaN, Infinity]) {
    assert.throws(() => sinkhorn(H, H, C, { reg: 0.1, epsilonScaling }), { name: "RangeError", message: `epsilonScaling must be 0 or in (0, 1), got ${epsilonScaling}` });
    assert.throws(() => sinkhornDivergence(H, H, C, C, C, { reg: 0.1, epsilonScaling }), { name: "RangeError", message: /^epsilonScaling/ });
    assert.throws(() => sinkhornUnbalanced(H, H, C, { reg: 0.1, regM: 1, epsilonScaling }), { name: "RangeError", message: /^epsilonScaling/ });
  }
  for (const tol of [NaN, Infinity, -1]) {
    assert.throws(() => sinkhorn(H, H, C, { reg: 0.1, tol }), { name: "RangeError", message: `tol must be finite and non-negative, got ${tol}` });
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
  assert.ok(Math.abs(inf.mass - 1) < 1e-12 && Math.abs(inf.transportCost - bal.transportCost) < 1e-12);
  assert.throws(() => sinkhornUnbalanced(H, [0.5, 1], C, { reg: 0.1, regM: Infinity }), { name: "RangeError", message: /equal mass/ });
});
