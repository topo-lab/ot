// Run every committed oracle fixture (POT, SciPy, closed forms) through the
// compiled wasm, via the public TypeScript API. Guards against wasm-specific
// miscompiles and binding mistakes; tolerances match crates/ot-core/tests/oracle.rs.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import * as api from "../dist/src/index.js";

const wasm = await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
await api.initOt(wasm);
const fx = async (name) => JSON.parse(await readFile(new URL(`../../../test/fixtures/${name}.json`, import.meta.url), "utf8")).cases;
const maxDiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

test("sinkhorn fixtures (POT sinkhorn_log)", async () => {
  for (const c of await fx("sinkhorn")) {
    const C = api.pairwiseCost(c.x, c.y, c.d);
    assert.ok(maxDiff(C, c.cost) < 1e-12);
    for (const method of ["log", "dense"]) {
      const r = api.sinkhorn(c.a, c.b, C, { reg: c.reg, tol: 1e-12, maxIter: 100000, method });
      assert.ok(r.converged, `n=${c.n} ${method}`);
      const P = api.sinkhornPlan(c.a, c.b, C, r.f, r.g, c.reg);
      assert.ok(maxDiff(P, c.plan) < 1e-8, `plan diff n=${c.n}`);
      assert.ok(Math.abs(r.transportCost - c.transport_cost) < 1e-8);
    }
  }
});

test("sinkhorn divergence fixtures", async () => {
  for (const c of await fx("sinkhorn_divergence")) {
    const cxy = api.pairwiseCost(c.x, c.y, c.d), cxx = api.pairwiseCost(c.x, c.x, c.d), cyy = api.pairwiseCost(c.y, c.y, c.d);
    const r = api.sinkhornDivergence(c.a, c.b, cxy, cxx, cyy, { reg: c.reg, tol: 1e-12, maxIter: 100000 });
    assert.ok(Math.abs(r.otXY - c.ot_xy) < 1e-8 && Math.abs(r.otXX - c.ot_xx) < 1e-8 && Math.abs(r.otYY - c.ot_yy) < 1e-8);
    assert.ok(Math.abs(r.divergence - c.divergence_transport_cost) < 1e-8 && r.divergence >= -1e-10);
  }
});

test("emd fixtures (POT network simplex) and verification", async () => {
  for (const c of await fx("emd")) {
    const r = api.emd(c.a, c.b, c.cost);
    assert.ok(Math.abs(r.cost - c.emd) < 1e-9 * Math.max(1, Math.abs(c.emd)), `n=${c.n} ${r.cost} vs ${c.emd}`);
    assert.equal(api.emdVerify(c.a, c.b, c.cost, r, 1e-9), "");
  }
});

test("emd fixtures (SciPy HiGHS LP, zero weights) and assignment (SciPy LAPJV)", async () => {
  for (const c of await fx("emd_scipy_lp")) {
    const r = api.emd(c.a, c.b, c.cost);
    assert.ok(Math.abs(r.cost - c.opt) < 1e-8);
  }
  for (const c of await fx("assignment_scipy")) {
    const w = new Float64Array(c.n).fill(1 / c.n);
    const r = api.emd(w, w, c.cost);
    assert.ok(Math.abs(r.cost * c.n - c.opt) < 1e-9);
  }
});

test("1-D fixtures (POT, unnormalised, Gaussian closed form)", async () => {
  for (const c of await fx("one_d")) assert.ok(Math.abs(api.wasserstein1d(c.x, c.y, c.a, c.b, c.p) - c.wp_p) < 1e-10);
  for (const c of await fx("one_d_unnormalised")) assert.ok(Math.abs(api.wasserstein1d(c.x, c.y, c.a, c.b, c.p) - c.wp_p) < 1e-10);
  for (const c of await fx("gaussian_1d")) {
    const w = new Float64Array(c.x.length).fill(1 / c.x.length);
    assert.ok(Math.abs(api.wasserstein1d(c.x, c.y, w, w, 2) - c.w2_sq_exact) < 2e-3 * Math.max(1, c.w2_sq_exact));
  }
});

test("sliced fixtures (POT, explicit projections)", async () => {
  for (const c of await fx("sliced")) assert.ok(Math.abs(api.slicedWasserstein(c.x, c.y, c.d, c.a, c.b, c.projections, c.p) - c.sliced_wp) < 1e-10);
  // seeded directions are unit vectors and reproducible
  const d1 = api.randomDirections(5, 3, 7), d2 = api.randomDirections(5, 3, 7);
  assert.deepEqual(Array.from(d1), Array.from(d2));
  assert.notDeepEqual(Array.from(api.randomDirections(5, 3, 8)), Array.from(d1));
});

const PINNED_D3 = [-0.1996962609486792, -0.11390860397087181, -0.9732143819860679, 0.6330405512809658, -0.022372974650269432, -0.7737952639033074];
const PINNED_D5 = [-0.12326962381536645, -0.07031413955432797, 0.423147783636387, -0.014954926058777485, 0.8947529407682003];

test("randomDirections: unit vectors, isotropic, pinned stream", () => {
  for (let d = 1; d <= 6; d++) {
    const L = 20000, D = api.randomDirections(L, d, 3);
    const mean = new Float64Array(d), second = new Float64Array(d);
    for (let k = 0; k < L; k++) {
      let n = 0;
      for (let c = 0; c < d; c++) { const v = D[k * d + c]; n += v * v; mean[c] += v / L; second[c] += (v * v) / L; }
      assert.ok(Math.abs(n - 1) < 1e-12, `d ${d}`);
    }
    // E[x_c] = 0, E[x_c²] = 1/d; 5 standard errors (σ ≤ 1/√L)
    for (let c = 0; c < d; c++) {
      assert.ok(Math.abs(mean[c]) < 5 / Math.sqrt(L), `d ${d} mean ${mean[c]}`);
      assert.ok(Math.abs(second[c] - 1 / d) < 5 / Math.sqrt(L), `d ${d} second moment ${second[c]}`);
    }
  }
  // the stream for seed 1 (xoshiro128**, splitmix32 seeding): changing it is an API change
  assert.deepEqual(Array.from(api.randomDirections(2, 3, 1)), PINNED_D3);
  assert.deepEqual(Array.from(api.randomDirections(1, 5, 1)), PINNED_D5);
  assert.equal(api.randomDirections(3, 0, 1).length, 0);
});

test("unbalanced fixtures (POT sinkhorn_unbalanced)", async () => {
  for (const c of await fx("unbalanced")) {
    const r = api.sinkhornUnbalanced(c.a, c.b, c.cost, { reg: c.reg, regM: c.reg_m, tol: 1e-12, maxIter: 100000 });
    assert.ok(r.converged && r.f.length === c.a.length && r.g.length === c.b.length);
    const P = api.sinkhornPlan(c.a, c.b, c.cost, r.f, r.g, c.reg);
    assert.ok(maxDiff(P, c.plan) < 1e-7);
    assert.ok(Math.abs(r.transportCost - c.transport_cost) < 1e-7);
  }
});

test("barycenter fixtures (POT IBP and debiased)", async () => {
  for (const c of await fx("barycenter")) {
    const b = api.barycenter(c.hists, c.n, c.cost, c.weights, { reg: c.reg, tol: 1e-12, maxIter: 100000 });
    assert.ok(maxDiff(b, c.barycenter) < 1e-7);
  }
  // debiased: no external oracle (see barycenter.rs); invariant only
  const b = api.barycenter([1, 0, 0, 0, 0, 1], 3, api.pairwiseCost([0, 1, 2], [0, 1, 2], 1), [0.5, 0.5], { reg: 0.5, tol: 1e-12, debiased: true });
  assert.ok(Math.abs(b[0] - b[2]) < 1e-9 && Math.abs(b[0] + b[1] + b[2] - 1) < 1e-9);
});

test("gromov fixtures (POT entropic GW)", async () => {
  for (const c of await fx("gromov")) {
    const r = api.gromovWasserstein(c.c1, c.p, c.c2, c.q, { reg: c.reg, tol: 1e-10, maxIter: 10000 });
    assert.ok(Math.abs(r.gwDist - c.gw_dist) < 1e-4 * Math.max(1e-3, Math.abs(c.gw_dist)));
    assert.equal(r.plan.length, c.n * c.m);
  }
});

test("persistence fixtures (GUDHI/POT Wasserstein, GUDHI and Hera bottleneck, brute force)", async () => {
  const num = (v) => (v === "inf" ? Infinity : v === "-inf" ? -Infinity : v);
  const close = (a, b, rel) => (a === Infinity && b === Infinity) || Math.abs(a - b) <= rel * Math.max(1, Math.abs(b));
  for (const c of await fx("persistence")) {
    const x = c.x.map(num), y = c.y.map(num);
    for (const [key, w] of Object.entries(c.wasserstein)) {
      const [q, p] = key.split(",");
      const r = api.diagramWasserstein(x, y, { order: +q, internalP: p === "inf" ? Infinity : +p });
      assert.ok(close(r.distance, num(w), 1e-12), `${c.kind} (${key}): ${r.distance} vs ${num(w)}`);
      if (Number.isFinite(r.distance)) assert.equal(r.matching.length % 2, 0);
    }
    const b = api.diagramBottleneck(x, y);
    assert.ok(close(b.distance, num(c.bottleneck_gudhi), 4 * Number.EPSILON) && close(b.distance, num(c.bottleneck_hera), 4 * Number.EPSILON));
    if (Number.isFinite(b.distance)) {
      // every point of both diagrams appears exactly once
      const sx = new Int32Array(x.length / 2), sy = new Int32Array(y.length / 2);
      for (let k = 0; k < b.matching.length; k += 2) { if (b.matching[k] >= 0) sx[b.matching[k]]++; if (b.matching[k + 1] >= 0) sy[b.matching[k + 1]]++; }
      assert.ok(sx.every((v) => v === 1) && sy.every((v) => v === 1));
    }
  }
  // defaults: order 1, internal L∞ (GUDHI's)
  assert.equal(api.diagramWasserstein([0, 2], [0, 4]).distance, 2);
});

test("errors surface as JS Errors from every export", () => {
  const H = [0.5, 0.5], C = [0, 1, 1, 0];
  assert.throws(() => api.pairwiseCost([1], [1], 0), /invalid parameter d/);
  assert.throws(() => api.sinkhorn(H, H, C, { reg: 0 }), /reg/);
  assert.throws(() => api.sinkhornPlan(H, H, C, [0], [0, 0], 1), /f: expected/);
  assert.throws(() => api.sinkhornDivergence(H, H, C, C, [1], { reg: 1 }), /expected length/);
  assert.throws(() => api.emd([1], [2], [1]), /equal mass/);
  assert.throws(() => api.wasserstein1d([0], [1], [1], [1], 0), /invalid parameter p/);
  assert.throws(() => api.slicedWasserstein([0], [0], 0, [1], [1], [1]), /invalid parameter d/);
  assert.throws(() => api.sinkhornUnbalanced(H, H, C, { reg: 1, regM: 0 }), /reg_m/);
  assert.throws(() => api.barycenter([1], 2, C, [1], { reg: 1 }), /hists/);
  assert.throws(() => api.gromovWasserstein(C, H, C, H, { reg: 0 }), /reg/);
  assert.throws(() => api.diagramWasserstein([2, 1], []), /dgm1: diagram points/);
  assert.throws(() => api.diagramWasserstein([], [], { order: 0.5 }), /order/);
  assert.throws(() => api.diagramBottleneck([], [0]), /dgm2: expected length/);
  assert.match(api.version(), /^\d+\.\d+\.\d+/);
  // number[] inputs are accepted everywhere (f64 conversion path)
  assert.ok(Math.abs(api.wasserstein1d([0], [3], [1], [1], 2) - 9) < 1e-14);
  const r = api.emd([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1]);
  assert.ok(Math.abs(r.cost - 1.1) < 1e-12 && r.pivots > 0 && r.u.length === 2 && r.v.length === 2);
  assert.match(api.emdVerify([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 9], r, 1e-12), /differs from|duality gap|dual infeasible/);
});
