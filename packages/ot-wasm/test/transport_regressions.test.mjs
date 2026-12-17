import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { load, wasserstein1d, slicedWasserstein, emd, emdVerify, pointCloud, pairwiseCost, sinkhorn, sinkhornDivergence, sinkhornUnbalanced, barycenter, diagramWasserstein, diagramBottleneck } from "../dist/src/index.js";

await load(readFileSync(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));

const line = (...v) => ({ coords: Float64Array.from(v), d: 1 });

test("real wasm preserves transport cost of small residual masses", () => {
  const gap = 2 ** 20;
  for (const exponent of [30, 36, 42, 50]) {
    const delta = 2 ** -exponent;
    const a = [0.5, 0.5], b = [0.5 - delta, 0.5 + delta];
    for (const p of [1, 2, 3]) {
      // Independent two-atom monotone-coupling formula, not a solver fixture.
      const expected = delta * gap ** p;
      assert.equal(wasserstein1d([0, gap], [0, gap], { a, b, p }), expected);
      assert.equal(wasserstein1d([0, gap], [0, gap], { a: b, b: a, p }), expected);
      assert.equal(wasserstein1d([gap, -gap, 0], [gap, 0], { a: [1, 0, 1], b: [2 * b[1], 2 * b[0]], p }), expected);
    }
    assert.equal(slicedWasserstein(line(0, gap), line(0, gap), { a, b, projections: [1] }), Math.sqrt(delta * gap ** 2));
  }
});

test("EMD certificate enforces the solver mass contract before target correction", () => {
  const r = { plan: new Float64Array([1]), cost: 0, u: new Float64Array([0]), v: new Float64Array([0]) };
  for (const target of [2, 1e-100]) {
    for (const tol of [1e-9, 10]) assert.throws(() => emdVerify([1], [target], [0], r, { tol }), { name: "RangeError", message: /^balanced OT needs equal mass/ });
    assert.throws(() => emd([1], [target], [0]), { name: "RangeError", message: /mass/ });
  }
  assert.deepEqual(emdVerify([1], [1 + 1e-12], [0], r), { ok: true, reason: "" });
  const overflowing = { plan: new Float64Array([1e308, 0, 0, 1e308]), cost: 0, u: new Float64Array([0, 0]), v: new Float64Array([0, 0]) };
  assert.throws(() => emdVerify([1e308, 1e308], [1e308, 1e308], [0, 0, 0, 0], overflowing), { name: "RangeError", message: /^a: weights/ });
  assert.throws(() => emdVerify([1, 1], [1e308, 1e308], [0, 0, 0, 0], overflowing), { name: "RangeError", message: /^b: weights/ });
});

test("real wasm rejects unsupported exponents and overflowing 1-D costs", () => {
  for (const p of [NaN, Infinity, -Infinity]) {
    assert.throws(() => wasserstein1d([0], [2], { p }), { name: "RangeError", message: /^p must be finite and ≥ 1, got / });
    assert.throws(() => slicedWasserstein(line(0), line(2), { projections: [1], p }), { name: "RangeError", message: /^p must be finite and ≥ 1, got / });
  }
  const overflow = { name: "RangeError", message: "a cost |x − y|^p overflows: rescale the points or lower p" };
  assert.throws(() => wasserstein1d([0], [1e308], { p: 2 }), overflow);
  assert.throws(() => slicedWasserstein(line(0), line(1e308), { projections: [1] }), overflow);
  assert.throws(() => slicedWasserstein({ coords: Float64Array.of(1e308, 1e308), d: 2 }, { coords: Float64Array.of(0, 0), d: 2 }, { projections: [1, 1] }), {
    name: "RangeError",
    message: "a projection of the points overflows: rescale the points or the projections",
  });
  assert.equal(slicedWasserstein(line(0), line(1e154), { projections: [1, 1] }), 1e154);
});

test("sinkhorn converges on the docs quick-start problem with both methods", () => {
  const x = pointCloud([[0, 0], [1, 0], [0, 1]]);
  const y = { coords: Float64Array.of(2, 2, 3, 2, 2, 3), d: 2 };
  const a = new Float64Array([1 / 3, 1 / 3, 1 / 3]);
  const M = pairwiseCost(x, y);
  // ⟨P_ε, M⟩ from Newton's method on the marginal equations at 50 digits
  // (mpmath); POT 0.9.6 sinkhorn2(method="sinkhorn_log") agrees to 4e-16.
  for (const [reg, reference] of [[0.1, 8.000060531865659], [0.05, 8.000000002748205]]) {
    for (const method of ["sinkhornStabilized", "sinkhornKnopp"]) {
      const r = sinkhorn(a, a, M, { reg, method });
      assert.ok(r.converged && r.iterations < 10000, `ε ${reg} ${method}: error ${r.marginalError} after ${r.iterations} sweeps`);
      assert.ok(Math.abs(r.transportCost - reference) / reference <= 1e-6, `ε ${reg} ${method}: cost ${r.transportCost}`);
    }
  }
});

test("real wasm diagram distances return a value only when its powers are representable", () => {
  // One point against the diagonal: the distance is half its persistence at every order.
  assert.equal(diagramWasserstein([0, 0.01], [], { order: 1 }).distance, 0.005);
  assert.equal(diagramWasserstein([0, 0.01], [], { order: 2 }).distance, 0.005);
  // 0.005^200 and (5e-201)^2 underflow: refused, not 0, with what to do.
  const underflow = { name: "RangeError", message: "the distances to the power order underflow: scale the diagrams up or lower order" };
  assert.throws(() => diagramWasserstein([0, 0.01], [], { order: 200 }), underflow);
  assert.throws(() => diagramWasserstein([0, 1e-200], [], { order: 2 }), underflow);
  assert.equal(diagramWasserstein([0, 1e-200], [], { order: 1 }).distance, 5e-201);
  // Two points whose squares are finite and whose sum is not: refused, not Infinity.
  const overflow = { name: "RangeError", message: "a distance to the power order overflows: scale the diagrams down or lower order" };
  assert.throws(() => diagramWasserstein([0, 2.4e154, 0, 2.4e154], [], { order: 2 }), overflow);
  assert.throws(() => diagramWasserstein([-1e308, 1e308], [], { order: 1, internalP: 1 }), { name: "RangeError", message: "a distance overflows: scale the diagrams down" });
  // Equal diagrams are at distance 0 whatever their scale.
  assert.equal(diagramWasserstein([0, 1e-200], [0, 1e-200], { order: 2 }).distance, 0);
  // The bottleneck distance of a point whose death − birth overflows.
  assert.equal(diagramBottleneck([-1e308, 1e308], []).distance, 1e308);
  // Matched essential points 2e308 apart: refused as in W_1, not the Infinity of unmatched essential parts.
  const far = { name: "RangeError", message: "a distance overflows: scale the diagrams down" };
  assert.throws(() => diagramBottleneck([-1e308, Infinity], [1e308, Infinity]), far);
  assert.throws(() => diagramBottleneck([-Infinity, -1e308], [-Infinity, 1e308]), far);
  assert.throws(() => diagramWasserstein([-1e308, Infinity], [1e308, Infinity], { order: 1 }), far);
  const unmatched = diagramBottleneck([0, Infinity], []);
  assert.equal(unmatched.distance, Infinity);
  assert.equal(unmatched.matching.length, 0);
  // The same point in W_1: its distance to the diagonal is scaled, not refused.
  assert.equal(diagramWasserstein([-1e308, 1e308], [], { order: 1 }).distance, 1e308);
});

test("diagram ground distances whose squares overflow or underflow keep the direct match", () => {
  // L_2 between (0, 2s) and (s, 3s) is √2 s, half the route through the diagonal, at every scale
  const close = (x, y) => Math.abs(x / y - 1) < 1e-15;
  for (const s of [1, 1e200, 1e-170]) {
    const r = diagramWasserstein([0, 2 * s], [s, 3 * s], { order: 1, internalP: 2 });
    assert.ok(close(r.distance, Math.SQRT2 * s), `scale ${s}: ${r.distance}`);
    assert.deepEqual(Array.from(r.matching), [0, 0]);
  }
  // L_3 likewise
  for (const s of [1, 1e200, 1e-120]) {
    const r = diagramWasserstein([0, 2 * s], [s, 3 * s], { order: 1, internalP: 3 });
    assert.ok(close(r.distance, Math.cbrt(2) * s), `scale ${s}: ${r.distance}`);
  }
});

test("sinkhornUnbalanced: a zero weight against a weight above 1 keeps cost and mass finite", () => {
  // the saturated kernel entry of the zero-weight point times 2 · v overflowed, and 0 · ∞ = NaN
  const r = sinkhornUnbalanced([1, 0], [0, 2], [0, 5000, 5000, 0], { reg: 1, regM: 1 });
  assert.equal(r.converged, true);
  assert.deepEqual([r.transportCost, r.mass], [0, 0]);
  const m = sinkhornUnbalanced([0, 3], [4, 8], [61087, 0.1123, 0.0102, 8.67], { reg: 3e-4, regM: 2e-3 });
  assert.ok(Number.isFinite(m.transportCost) && Number.isFinite(m.mass) && m.mass > 0);
});

test("barycenter: zero or tiny histogram weights and zero-mass bins converge", () => {
  // a subnormal column sum of the zero-weight coupling made v = p / t overflow
  const x = pointCloud([[0], [26.6], [-1]]);
  const C = pairwiseCost(x, x);
  const H = Float64Array.from([0.01, 0, 0.99, 1 / 3, 1 / 3, 1 / 3]);
  for (const w of [[0, 1], [1e-3, 1]]) {
    const r = barycenter(H, 3, C, w, { reg: 1 });
    assert.ok(r.converged && r.residual <= 1e-10, `${w}: ${JSON.stringify(r)}`);
  }
  const z = barycenter([1, 0], 2, [0, 0, -1000, -1000], [1], { reg: 1, maxIter: 100 });
  assert.equal(z.converged, true);
  assert.equal(z.residual, 0);
});

test("sinkhornUnbalanced: a scaling that would overflow takes the log-domain step instead of returning NaN", () => {
  const call = (maxIter) => sinkhornUnbalanced([11.78390195703716], [1], [180669.9694134295], { reg: 0.3816444656644538, regM: 236.34854730396515, epsilonScaling: 0, maxIter });
  for (const maxIter of [22, 30]) {
    const r = call(maxIter);
    assert.ok([r.transportCost, r.mass, r.f[0], r.g[0]].every(Number.isFinite), `maxIter ${maxIter}: ${JSON.stringify(r)}`);
    assert.equal(r.converged, false);
  }
  const r = call(10000);
  assert.ok(r.converged && r.mass > 0 && r.mass < 1e-160);
  // a column scaling that overflows: NaN with converged true after 30 sweeps before
  const a = [0.012862394905986308, 0.01822006723462438], b = [0.7153435761277063, 1.866537923749373, 2.912240369353688];
  const M = [233.00969088450074, 691.7874964419752, 818.583051674068, 190.15575083903968, 237.23332537338138, 36.98510047979653];
  const full = sinkhornUnbalanced(a, b, M, { reg: 0.0009481810182334414, regM: 0.5599520788906398, epsilonScaling: 0 });
  assert.ok(full.converged && [full.transportCost, full.mass, ...full.f, ...full.g].every(Number.isFinite), JSON.stringify(full));
});

test("barycenter: a histogram of weight zero changes nothing, bit for bit", () => {
  const n = 12, pts = pointCloud(Array.from({ length: n }, (_, i) => [i / (n - 1)])), C = pairwiseCost(pts, pts);
  const bump = (c, w) => { const h = Array.from({ length: n }, (_, i) => Math.exp(-(((i / (n - 1)) - c) ** 2) / w) + 1e-3); const s = h.reduce((x, y) => x + y); return h.map((x) => x / s); };
  const h1 = bump(0.4, 0.01), h2 = bump(0.6, 0.01);
  for (const [c0, w0] of [[0.05, 0.001], [0.95, 0.002]]) for (const reg of [0.003, 0.03]) for (const debiased of [false, true]) {
    const a = barycenter([...bump(c0, w0), ...h1, ...h2], n, C, [0, 0.5, 0.5], { reg, debiased });
    const b = barycenter([...h1, ...h2], n, C, [0.5, 0.5], { reg, debiased });
    assert.equal(a.iterations, b.iterations, `${c0} ${reg} ${debiased}`);
    assert.ok(a.barycenter.every((x, i) => Object.is(x, b.barycenter[i])));
  }
});

test("a result that is not finite, or whose potentials do not resolve reg, is never converged", () => {
  // from a fuzz run (20000 cases): before, each was converged with an infinite or meaningless cost
  const a = [1.604761271737516, 0.0035926827951334415, 79.79908278211951, 0.0006054338861722499, 5.023856242187321, 0.015599958295933903];
  const b = [0.0007585093434900045, 0.8160474228207022];
  const M = [6.2544029159471395e-28, 1.702335923910141e-28, 6.474245158024132e-28, 9.094808669760823e-28, 3.2958354195579888e-28,
    4.911425951868296e-28, 1.9843452284112573e-28, 8.036000197753311e-28, 9.20436780434102e-28, 3.0342972651124e-28, 3.237813566811383e-28,
    8.85337726213038e-18];
  let r = sinkhornUnbalanced(a, b, M, { reg: 1e-35, regM: 1e9, maxIter: 69 });
  assert.equal(r.transportCost, Infinity);
  assert.equal(r.mass, Infinity);
  assert.equal(r.converged, false);
  // finite, but the mass is 5e165 where the optimum's is about 8
  r = sinkhornUnbalanced(a, b, M, { reg: 1e-33, regM: 1e9, maxIter: 69 });
  assert.ok(Number.isFinite(r.mass) && r.mass > 1e100);
  assert.equal(r.converged, false);
  // the same problem at an ordinary scale converges
  r = sinkhornUnbalanced(a, b, M.map((x) => x * 1e17), { reg: 0.1, regM: 1 });
  assert.ok(r.converged && Number.isFinite(r.mass));
  // a cost that overflows with a feasible plan: balanced, divergence, unbalanced
  const big = [1e300, 1e300, 1e300, 1e300], w = [1e10, 1e10];
  const s = sinkhorn(w, w, big, { reg: 1e299, tol: 1e-3 });
  assert.ok(s.marginalError <= 1e-3 && s.transportCost === Infinity);
  assert.equal(s.converged, false);
  assert.equal(sinkhornDivergence(w, w, big, big, big, { reg: 1e299, tol: 1 }).converged, false);
  r = sinkhornUnbalanced(w, w, big, { reg: 1e299, regM: 1e300 });
  assert.ok(Number.isFinite(r.mass) && r.transportCost === Infinity);
  assert.equal(r.converged, false);
});
