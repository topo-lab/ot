import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as ot from "../dist/src/index.js";

await ot.load();
const line = xs => ot.pointCloud(xs.map(x => [x]));
const text = path => readFileSync(new URL(path, import.meta.url), "utf8");

test("split_atom_preserves_measure", () => {
  for (const p of [1, 2, 3]) {
    const split = [[0, 0, 0, 1e8], [1, 1, 1, 2]];
    const permuted = [[0, 1e8, 0, 0], [1, 2, 1, 1]];
    const merged = [[0, 1e8], [3, 2]];
    for (const [x, a] of [split, permuted, merged]) {
      for (const [y, b] of [split, permuted, merged]) {
        assert.equal(ot.wasserstein1d(x, y, { a, b, p }), 0);
        assert.equal(ot.slicedWasserstein(line(x), line(y), { a, b, p, projections: [1] }), 0);
      }
    }
  }
});

const D = [0, 1, 1, 0];
function loss(plan, x = D, y = D) {
  const n = Math.sqrt(x.length), m = Math.sqrt(y.length);
  assert.equal(plan.length, n * m);
  let sum = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++)
    for (let k = 0; k < n; k++) for (let l = 0; l < m; l++)
      sum += (x[i * n + k] - y[j * m + l]) ** 2 * plan[i * m + j] * plan[k * m + l];
  return sum;
}

for (const [label, q, opts] of [
  ["loose", 0.40001, { tol: 1e-4 }],
  ["default", 0.4000000004, {}],
  ["one step", 0.40001, { maxIter: 1, innerMaxIter: 1 }],
]) test("gw_cost_at_returned_plan " + label, () => {
  const r = ot.entropicGromovWasserstein(D, D, [0.4, 0.6], [q, 1 - q], { reg: 0.05, ...opts });
  assert.equal(r.converged, label !== "one step");
  const expected = loss(r.plan);
  assert.ok(r.cost >= 0 && Math.abs(r.cost - expected) < 1e-14, r.cost + " vs " + expected);
  assert.ok(Math.abs(r.cost / expected - 1) < 1e-12, "a small positive loss must survive cancellation");
});

test("gw_cost_at_returned_plan with unequal support sizes and a zero row", () => {
  const x = [0, 1, 2, 1, 0, 1, 2, 1, 0];
  const r = ot.entropicGromovWasserstein(x, D, [1, 0, 2], [2, 1], { reg: 0.5, maxIter: 1, innerMaxIter: 1 });
  assert.ok(Math.abs(r.cost - loss(r.plan, x, D)) < 1e-13);
});

test("gw_stationary_counterexample", () => {
  const a = [0.5, 0.5];
  const r = ot.entropicGromovWasserstein(D, D, a, a, { reg: 0.01, tol: 1e-10 });
  assert.ok(r.converged);
  assert.deepEqual([...r.plan], Array(4).fill(0.25));
  const objective = p => loss(p) + 0.01 * p.reduce((s, x) => s + x * Math.log(x), 0);
  for (const t of [-0.001, 0.001]) {
    const p = r.plan.map((v, i) => v + (i % 3 === 0 ? t : -t));
    assert.deepEqual([p[0] + p[1], p[2] + p[3]], a);
    assert.deepEqual([p[0] + p[2], p[1] + p[3]], a);
    assert.ok(loss(p) < loss(r.plan) && objective(p) < objective(r.plan));
  }
  for (const file of ["../README.md", "../dist/src/index.d.ts", "../docs/NUMERICAL_CONTRACTS.md",
    "../../../python/python/topolab_ot/__init__.py", "../../../crates/ot-core/src/gromov.rs"]) {
    assert.doesNotMatch(text(file), /a local (?:result|plan|optimum)|the result is a stationary point/i, file);
  }
});

for (const entry of ["emd", "emdVerify"]) test("reject_unequal_subnormal_totals " + entry, () => {
  for (const mass of [1, 1e-300, 1e-315, Number.MIN_VALUE]) {
    const a = [mass], b = [mass * 2];
    const r = ot.emd(a, a, [1]);
    assert.deepEqual([...r.plan], a);
    assert.ok(ot.emdVerify(a, a, [1], r).ok);
    assert.throws(() => entry === "emd" ? ot.emd(a, b, [1]) : ot.emdVerify(a, b, [1], r, { tol: 10 }), /mass/);
  }
});

test("euclidean_matches_scaled_norm", () => {
  for (const x of [1, 1e-154, 1e-160, 1e-200, 1e200, Number.MIN_VALUE]) {
    for (const opts of [{ metric: "euclidean" }, { metric: "minkowski", p: 2 }]) {
      assert.equal(ot.pairwiseCost(line([0]), line([x]), opts)[0], x);
      const [d] = ot.pairwiseCost(ot.pointCloud([[0, 0]]), ot.pointCloud([[3*x, 4*x]]), opts);
      assert.ok(Math.abs(d / Math.hypot(3*x, 4*x) - 1) <= 4 * Number.EPSILON);
    }
  }
});

test("emd_bound_names_corrected_target", () => {
  const a = [1], b = [1 + 5e-10];
  const r = ot.emd(a, b, [1]);
  assert.ok(ot.emdVerify(a, b, [1], r).ok);
  assert.ok(Math.abs(r.plan[0] - b[0]) > 4.99e-10);
  const corrected = b[0] * (a[0] / b[0]);
  assert.ok(Math.abs(r.plan[0] - corrected) <= Number.EPSILON);
  for (const file of ["../README.npm.md", "../docs/NUMERICAL_CONTRACTS.md", "../dist/src/index.d.ts"]) {
    assert.match(text(file), /b′ = b × Σa\s*\/\s*Σb/, file);
    assert.doesNotMatch(text(file), /2⁻⁵² Σa of `a` and `b`|2⁻⁵² Σa of them/, file);
  }
});

test("certificate_under_rescaling", () => {
  for (const s of [2 ** -1060, 2 ** -1020, 1, 2 ** 900]) {
    const a = [s, 3*s], b = [2*s, 2*s], M = [0, 1, 1, 0];
    // The first column needs s from the second row, the only off-diagonal flow.
    const r = ot.emd(a, b, M);
    assert.equal(r.cost, s);
    const [w, x, y, z] = r.plan;
    assert.deepEqual([w+x, y+z], a);
    assert.deepEqual([w+y, x+z], b);
    assert.ok(ot.emdVerify(a, b, M, r).ok);
    assert.throws(() => ot.emdVerify(a, [s, 2*s], M, r, { tol: 10 }), /mass/);
    assert.throws(() => ot.emd(a, [s, 2*s], M), /mass/);
    assert.equal(ot.emdVerify(a, b, M, { ...r, plan: [0, s, 2*s, s] }).ok, false);
  }
});

test("gw_cost_at_returned_plan on a ten-point isometry and a stretch", () => {
  const points = [[.10,.20],[.22,.28],[.34,.33],[.46,.36],[.58,.42],
    [.66,.52],[.70,.64],[.66,.76],[.56,.80],[.30,.70]];
  const distances = t => points.flatMap(([x,y]) => points.map(([u,v]) => Math.hypot(t*(x-u), y-v)));
  const a = Array(10).fill(0.1), x = distances(1);
  for (const t of [1, 1.5, 2]) {
    const y = distances(t);
    const r = ot.entropicGromovWasserstein(x, y, a, a, { reg: 0.002, tol: 1e-6, maxIter: 300 });
    const expected = loss(r.plan, x, y);
    assert.ok(r.converged && Math.abs(r.cost / expected - 1) < 1e-9, r.cost + " vs " + expected);
  }
});

test("scale_sweep", () => {
  for (const k of [-550, -537, -523, -512, 0, 500, 512]) {
    const s = 2 ** k;
    const x = line([0]), y = line([s]);
    assert.equal(ot.pairwiseCost(x, y, { metric: "euclidean" })[0] / s, 1);
    if (k < -537 || k >= 512) {
      assert.throws(() => ot.pairwiseCost(x, y), /rescale/);
      assert.throws(() => ot.wasserstein1d([0], [s], { p: 2 }), /rescale/);
      assert.throws(() => ot.slicedWasserstein(x, y, { projections: [1] }), /rescale/);
    } else {
      assert.equal(ot.pairwiseCost(x, y)[0] / s / s, 1);
      assert.equal(ot.wasserstein1d([0], [s], { p: 2 }) / s / s, 1);
      assert.equal(ot.slicedWasserstein(x, y, { projections: [1] }) / s, 1);
    }
  }
});

test("scaled_norm preserves a representable sum of underflowing squares", () => {
  const x = ot.pointCloud([[0, 0, 0, 0]]), y = ot.pointCloud([Array(4).fill(2 ** -538)]);
  assert.equal(ot.pairwiseCost(x, y)[0], Number.MIN_VALUE);
  assert.equal(ot.pairwiseCost(x, y, { metric: "euclidean" })[0], 2 ** -537);
});

test("positive powered transport cost cannot silently underflow", () => {
  assert.throws(() => ot.wasserstein1d([0], [1e-200], { p: 2 }), /underflow/);
  assert.throws(() => ot.slicedWasserstein(line([0]), line([1e-200]), { projections: [1] }), /underflow/);
});
