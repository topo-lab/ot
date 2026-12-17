// Run every committed oracle fixture (POT, SciPy, closed forms) through the
// compiled wasm, via the public TypeScript API. Guards against wasm-specific
// miscompiles and binding mistakes; tolerances match crates/ot-core/tests/oracle.rs.
// POT's conventions the API keeps are checked here call for call: `wasserstein1d`
// returns W_p^p with p = 1 by default (POT's wasserstein_1d), `slicedWasserstein`
// returns W_p with p = 2 by default (POT's sliced_wasserstein_distance).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import * as api from "../dist/src/index.js";

const wasm = await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
await api.load(wasm);
const fixturePath = (name) => process.env.OT_ORACLE_DIR ? resolve(process.env.OT_ORACLE_DIR, `${name}.json`) : new URL(`../../../test/fixtures/${name}.json`, import.meta.url);
const fx = async (name) => JSON.parse(await readFile(fixturePath(name), "utf8")).cases;
const maxDiff = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };
const cloud = (coords, d) => ({ coords: Float64Array.from(coords), d });

test("all pairwise metrics match independent SciPy cdist (minkowski: the p-norm distance)", async () => {
  for (const c of await fx("pairwise_cost")) {
    const cost = api.pairwiseCost(cloud(c.x, c.d), cloud(c.y, c.d), { metric: c.metric, p: c.p });
    assert.equal(cost.length, c.cost.length);
    assert.ok(maxDiff(cost, c.cost) < 1e-11, `${c.metric} p=${c.p}`);
  }
});

test("sinkhorn fixtures (POT sinkhorn_log)", async () => {
  for (const c of await fx("sinkhorn")) {
    const C = api.pairwiseCost(cloud(c.x, c.d), cloud(c.y, c.d));
    assert.ok(maxDiff(C, c.cost) < 1e-12);
    for (const method of ["sinkhornStabilized", "sinkhornKnopp"]) {
      const r = api.sinkhorn(c.a, c.b, C, { reg: c.reg, tol: 1e-12, maxIter: 100000, method });
      assert.ok(r.converged, `n=${c.n} ${method}`);
      const P = api.sinkhornPlan(c.a, c.b, C, r.f, r.g, c.reg);
      assert.ok(maxDiff(P, c.plan) < 1e-8, `plan diff n=${c.n}`);
      assert.ok(Math.abs(r.transportCost - c.transport_cost) < 1e-8);
    }
  }
});

test("zero-mass Sinkhorn fixtures use the converged POT log reference", async () => {
  for (const c of await fx("sinkhorn_zero_weights")) {
    for (const method of ["sinkhornStabilized", "sinkhornKnopp"]) {
      const r = api.sinkhorn(c.a, c.b, c.cost, {reg:c.reg,tol:1e-12,maxIter:100000,method});
      assert.ok(r.converged, method);
      const plan = api.sinkhornPlan(c.a,c.b,c.cost,r.f,r.g,c.reg);
      assert.equal(plan.length,c.plan.length);
      assert.ok(maxDiff(plan,c.plan)<1e-8, `${method}: plan`);
      assert.ok(Math.abs(r.transportCost-c.transport_cost)<1e-8);
    }
  }
});

test("sinkhorn divergence fixtures", async () => {
  for (const c of await fx("sinkhorn_divergence")) {
    const x = cloud(c.x, c.d), y = cloud(c.y, c.d);
    const r = api.sinkhornDivergence(c.a, c.b, api.pairwiseCost(x, y), api.pairwiseCost(x, x), api.pairwiseCost(y, y), { reg: c.reg, tol: 1e-12, maxIter: 100000 });
    assert.ok(Math.abs(r.costXY - c.ot_xy) < 1e-8 && Math.abs(r.costXX - c.ot_xx) < 1e-8 && Math.abs(r.costYY - c.ot_yy) < 1e-8);
    assert.ok(Math.abs(r.divergence - c.divergence_transport_cost) < 1e-8 && r.divergence >= -1e-10);
  }
});

test("emd fixtures (POT network simplex) and verification", async () => {
  for (const c of await fx("emd")) {
    const r = api.emd(c.a, c.b, c.cost);
    assert.ok(Math.abs(r.cost - c.emd) < 1e-9 * Math.max(1, Math.abs(c.emd)), `n=${c.n} ${r.cost} vs ${c.emd}`);
    assert.deepEqual(api.emdVerify(c.a, c.b, c.cost, r, { tol: 1e-9 }), { ok: true, reason: "" });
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
  for (const c of await fx("one_d")) {
    assert.ok(Math.abs(api.wasserstein1d(c.x, c.y, { a: c.a, b: c.b, p: c.p }) - c.wp_p) < 1e-10);
    // POT's default exponent is 1
    if (c.p === 1) assert.equal(api.wasserstein1d(c.x, c.y, { a: c.a, b: c.b }), api.wasserstein1d(c.x, c.y, { a: c.a, b: c.b, p: 1 }));
  }
  for (const c of await fx("one_d_unnormalised")) assert.ok(Math.abs(api.wasserstein1d(c.x, c.y, { a: c.a, b: c.b, p: c.p }) - c.wp_p) < 1e-10);
  for (const c of await fx("gaussian_1d")) {
    // uniform weights by default
    assert.ok(Math.abs(api.wasserstein1d(c.x, c.y, { p: 2 }) - c.w2_sq_exact) < 2e-3 * Math.max(1, c.w2_sq_exact));
  }
  assert.ok((await fx("one_d")).some((c) => c.p === 1), "a p = 1 case pins the default");
});

test("sliced fixtures (POT, explicit projections)", async () => {
  for (const c of await fx("sliced")) {
    const x = cloud(c.x, c.d), y = cloud(c.y, c.d);
    assert.ok(Math.abs(api.slicedWasserstein(x, y, { a: c.a, b: c.b, projections: c.projections, p: c.p }) - c.sliced_wp) < 1e-10);
    // POT's default exponent is 2
    if (c.p === 2) assert.equal(api.slicedWasserstein(x, y, { a: c.a, b: c.b, projections: c.projections }), api.slicedWasserstein(x, y, { a: c.a, b: c.b, projections: c.projections, p: 2 }));
  }
  assert.ok((await fx("sliced")).some((c) => c.p === 2), "a p = 2 case pins the default");
  // seeded directions are unit vectors and reproducible
  const d1 = api.randomDirections(5, 3, { seed: 7 }), d2 = api.randomDirections(5, 3, { seed: 7 });
  assert.deepEqual(Array.from(d1), Array.from(d2));
  assert.notDeepEqual(Array.from(api.randomDirections(5, 3, { seed: 8 })), Array.from(d1));
});

const PINNED_D3 = [-0.1996962609486792, -0.11390860397087181, -0.9732143819860679, 0.6330405512809658, -0.022372974650269432, -0.7737952639033074];
const PINNED_D5 = [-0.12326962381536645, -0.07031413955432797, 0.423147783636387, -0.014954926058777485, 0.8947529407682003];

test("emdVerify rejects the suboptimal v0.1.1 far-pair plans and accepts the optimal ones", async () => {
  // v0.1.1 returned these plans (0.19-1.9 % above the optimum) with u = v = 0 and certified them.
  const cases = await fx("emd_far_pair");
  assert.equal(cases.length, 8);
  for (const c of cases) {
    const n = c.n, cost = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const dx = c.x[2 * i] - c.y[2 * j], dy = c.x[2 * i + 1] - c.y[2 * j + 1];
      const d = Math.sqrt(dx * dx + dy * dy);
      cost[i * n + j] = d * d * d;
    }
    const a = new Float64Array(n).fill(1 / n);
    const result = (s) => {
      const plan = new Float64Array(n * n);
      s.assignment.forEach((j, i) => { plan[i * n + j] = a[i]; });
      return { plan, cost: s.cost, u: Float64Array.from(s.u), v: Float64Array.from(s.v), pivots: 0 };
    };
    const old = result(c.v0_1_1), optimal = result(c.e310372), ours = api.emd(a, a, cost);
    assert.ok(Math.abs(ours.cost - c.optimum_scipy) <= 1e-12 * c.optimum_scipy);
    assert.ok(old.cost > (1 + 1e-3) * c.optimum_scipy);
    for (const tol of [1e-9, 1e-12]) {
      const verdict = api.emdVerify(a, a, cost, old, { tol });
      assert.equal(verdict.ok, false);
      assert.match(verdict.reason, /^Combined complementary slackness and dual feasibility error exceeds tolerance/, `n=${n} tol=${tol}`);
      assert.deepEqual(api.emdVerify(a, a, cost, optimal, { tol }), { ok: true, reason: "" }, `n=${n} tol=${tol}`);
      assert.deepEqual(api.emdVerify(a, a, cost, ours, { tol }), { ok: true, reason: "" }, `n=${n} tol=${tol}`);
    }
    assert.match(api.emdVerify(a, a, cost, old).reason, /^Combined complementary slackness and dual feasibility error exceeds tolerance/);
  }
});

test("emd is exact at any cost scale and cluster placement (exact integer min-cost flow)", async () => {
  const cases = await fx("emd_exact");
  assert.equal(cases.length, 9);
  for (const c of cases) {
    const n = c.x.length / 2, m = c.y.length / 2, cost = new Float64Array(n * m);
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
      const dx = c.x[2 * i] - c.y[2 * j], dy = c.x[2 * i + 1] - c.y[2 * j + 1];
      const d = Math.sqrt(dx * dx + dy * dy);
      cost[i * m + j] = (c.q === 1 ? d : c.q === 2 ? d * d : d * d * d) * c.scale;
    }
    const a = c.a ?? new Float64Array(n).fill(1 / n), b = c.b ?? new Float64Array(m).fill(1 / m);
    const r = api.emd(a, b, cost);
    assert.ok(Math.abs(r.cost - c.optimum) <= 1e-12 * c.optimum, `${c.name}: ${r.cost} vs ${c.optimum}`);
    if (c.assignment) c.assignment.forEach((j, i) => assert.ok(r.plan[i * m + j] > 0, `${c.name}: row ${i}`));
    assert.deepEqual(api.emdVerify(a, b, cost, r), { ok: true, reason: "" }, c.name);
  }
});

test("emdVerify accepts emd's own result at the default tol for total masses from 1e-6 to 1e12", () => {
  // the marginal conditions are relative to Σa, so emd's rounding of the
  // masses (within 2⁻⁵² Σa) passes at every scale
  let seed = 1;
  const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
  for (let e = -6; e <= 12; e++) {
    for (const norm of ["each", "shared"]) {
      for (let k = 0; k < 40; k++) {
        const n = 2 + (k % 9), m = 2 + ((k >> 2) % 9);
        let A = Array.from({ length: n }, rnd), B = Array.from({ length: m }, rnd);
        const sA = A.reduce((x, y) => x + y), sB = B.reduce((x, y) => x + y);
        if (norm === "each") { A = A.map((x) => (x / sA) * 10 ** e); B = B.map((x) => (x / sB) * 10 ** e); }
        else { A = A.map((x) => x * 10 ** e); B = B.map((x) => ((x * sA) / sB) * 10 ** e); }
        const C = Array.from({ length: n * m }, rnd);
        const r = api.emd(A, B, C);
        assert.deepEqual(api.emdVerify(A, B, C, r), { ok: true, reason: "" }, `total 1e${e} (${norm}), ${n} × ${m}`);
      }
    }
  }
  // 1e12 and 1e12 + 0.4 are not whole multiples of one mass: the plan's marginals are rounded
  const a = [1e12, 1e12 + 0.4], b = [1e12 + 0.1, 1e12 + 0.3], M = [0, 1, 1, 0];
  assert.deepEqual(api.emdVerify(a, b, M, api.emd(a, b, M)), { ok: true, reason: "" });
});

test("emdVerify: a cost that is not a number is a violation, not an exception", () => {
  const r = api.emd([1], [1], [4]);
  assert.deepEqual(api.emdVerify([1], [1], [4], { ...r, cost: undefined }), { ok: false, reason: "reported cost is not a number, got undefined" });
  assert.deepEqual(api.emdVerify([1], [1], [4], { ...r, cost: "4" }), { ok: false, reason: "reported cost is not a number, got string 4" });
  // a wrong length is found first, as for a non-finite cost
  assert.equal(api.emdVerify([1], [1], [4], { ...r, u: [0, 0], cost: "4" }).reason, "u: expected length 1, got 2");
});

test("emdVerify: each condition, as in the Rust verify tests", () => {
  const a = [0.4, 0.6], b = [0.5, 0.5], c = [1, 3, 2, 1];
  const r = api.emd(a, b, c);
  // the result is plain data: a spread keeps every array, and copies are tampered with
  const tamper = (f) => { const t = { ...r, plan: Float64Array.from(r.plan), u: Float64Array.from(r.u), v: Float64Array.from(r.v) }; f(t); return t; };
  const reason = (result, tol = 1e-12) => api.emdVerify(a, b, c, result, { tol }).reason;
  assert.equal(reason(r), "");
  assert.match(reason(tamper((t) => { t.plan[0] += 0.1; })), /^row marginal 0/);
  assert.match(reason(tamper((t) => { t.plan[0] += 0.1; t.plan[1] -= 0.1; })), /^column marginal/);
  assert.match(reason(tamper((t) => { t.u[0] += 10; })), /^dual infeasible at/);
  assert.match(reason(tamper((t) => { t.cost += 1; })), /^reported cost/);
  assert.match(reason(tamper((t) => { t.u.fill(-100); })), /^Combined complementary slackness and dual feasibility error exceeds tolerance/);
  assert.equal(reason(tamper((t) => { t.v[1] = NaN; })), "potential v contains a non-finite entry");
  const neg = { plan: [0.6, -0.1, -0.1, 0.6], cost: 0, u: [0, 0], v: [0, 0] };
  assert.match(api.emdVerify([0.5, 0.5], [0.5, 0.5], [0, 1, 1, 0], neg, { tol: 1e-12 }).reason, /^negative plan entry at \(0,1\)/);
  // tolerances follow the costs plans move, not a far pair's 1e18
  const w3 = [1 / 3, 1 / 3, 1 / 3], c3 = [1, 2, 1e18, 2, 1, 1e18, 1e18, 1e18, 0];
  const swapped3 = { plan: [0, w3[0], 0, w3[0], 0, 0, 0, 0, w3[0]], cost: 4 / 3, u: [0, 0, 0], v: [0, 0, 0] };
  assert.match(api.emdVerify(w3, w3, c3, swapped3).reason, /^Combined complementary slackness and dual feasibility error exceeds tolerance/);
  assert.equal(api.emdVerify(w3, w3, c3, api.emd(w3, w3, c3), { tol: 1e-12 }).ok, true);
  // reduced costs are evaluated exactly: (1 − 2⁶⁰) + 2⁶⁰ rounds to 0, the exact value is 1
  const k = 2 ** 60, h = [0.5, 0.5], c2 = [0, 1, 1, 0];
  assert.equal((1 - k) + k, 0);
  assert.match(api.emdVerify(h, h, c2, { plan: [0, 0.5, 0.5, 0], cost: 1, u: [k, k], v: [-k, -k] }).reason, /^Combined complementary slackness and dual feasibility error exceeds tolerance/);
  assert.equal(api.emdVerify(h, h, c2, { plan: [0.5, 0, 0, 0.5], cost: 0, u: [k, k], v: [-k, -k] }, { tol: 1e-12 }).ok, true);
  // a row without mass: no plan can use its arcs, so its dual constraints do not count
  const az = [0.5, 0.5, 0], cz = [0, 1, 1, 0, 1, 1], pz = [0.5, 0, 0, 0.5, 0, 0];
  assert.equal(api.emdVerify(az, h, cz, { plan: pz, cost: 0, u: [0, 0, 100], v: [0, 0] }, { tol: 1e-12 }).ok, true);
  assert.match(api.emdVerify(az, h, cz, { plan: pz, cost: 0, u: [100, 0, 0], v: [0, 0] }, { tol: 1e-12 }).reason, /^dual infeasible at \(0,0\)/);
});

test("randomDirections: unit vectors, isotropic, pinned stream", () => {
  for (let d = 1; d <= 6; d++) {
    const L = 20000, D = api.randomDirections(L, d, { seed: 3 });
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
  assert.deepEqual(Array.from(api.randomDirections(2, 3, { seed: 1 })), PINNED_D3);
  assert.deepEqual(Array.from(api.randomDirections(1, 5)), PINNED_D5, "seed 1 by default");
  // d = 0 has no unit sphere: an error, not an empty array
  assert.throws(() => api.randomDirections(3, 0), { name: "RangeError", message: "d must be an integer from 1 to 4294967295, got 0" });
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
    assert.ok(b.converged && b.iterations >= 1, "fixture barycenters must report convergence");
    assert.ok(maxDiff(b.barycenter, c.barycenter) < 1e-7);
  }
  // debiased: no external oracle (see barycenter.rs); invariant only
  const line = cloud([0, 1, 2], 1);
  const { barycenter: b } = api.barycenter([1, 0, 0, 0, 0, 1], 3, api.pairwiseCost(line, line), [0.5, 0.5], { reg: 0.5, tol: 1e-12, debiased: true });
  assert.ok(Math.abs(b[0] - b[2]) < 1e-9 && Math.abs(b[0] + b[1] + b[2] - 1) < 1e-9);
});

test("gromov fixtures (POT entropic GW, in POT's argument order C1, C2, p, q)", async () => {
  for (const c of await fx("gromov")) {
    const r = api.entropicGromovWasserstein(c.c1, c.c2, c.p, c.q, { reg: c.reg, tol: 1e-10, maxIter: 10000 });
    assert.ok(Math.abs(r.cost - c.gw_discrepancy) < 1e-4 * Math.max(1e-3, Math.abs(c.gw_discrepancy)));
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
      // internalP defaults to Infinity (GUDHI's)
      if (p === "inf") assert.equal(api.diagramWasserstein(x, y, { order: +q }).distance, r.distance);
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
  // the order has no default: GUDHI's is 1, Dionysus' and giotto-tda's 2
  assert.throws(() => api.diagramWasserstein([0, 2], [0, 4]), { name: "TypeError", message: "order must be a number, got undefined" });
  assert.throws(() => api.diagramWasserstein([0, 2], [0, 4], {}), { name: "TypeError", message: "order must be a number, got undefined" });
  assert.equal(api.diagramWasserstein([0, 2], [0, 4], { order: 1 }).distance, 2);
});

test("errors name the parameter: RangeError from every export", () => {
  const H = [0.5, 0.5], C = [0, 1, 1, 0];
  const range = (f, message) => assert.throws(f, (e) => e instanceof RangeError && (message instanceof RegExp ? message.test(e.message) : e.message === message), String(message));
  range(() => api.pairwiseCost({ coords: Float64Array.of(1), d: 0 }, { coords: Float64Array.of(1), d: 1 }), "x.d must be an integer from 1 to 4294967295, got 0");
  range(() => api.sinkhorn(H, H, C, { reg: 0 }), "reg must be positive and finite, got 0");
  range(() => api.sinkhornPlan(H, H, C, [0], [0, 0], 1), "f: expected length 2, got 1");
  range(() => api.sinkhornDivergence(H, H, C, C, [1], { reg: 1 }), "MYY: expected length 4, got 1");
  range(() => api.sinkhornDivergence(H, H, C, [1], C, { reg: 1 }), "MXX: expected length 4, got 1");
  range(() => api.sinkhornDivergence(H, H, [1], C, C, { reg: 1 }), "MXY: expected length 4, got 1");
  range(() => api.emd([1], [2], [1]), /^balanced OT needs equal mass/);
  range(() => api.wasserstein1d([0], [1], { p: 0 }), "p must be finite and ≥ 1, got 0");
  range(() => api.wasserstein1d([0], [1], { a: [1, 1] }), "a must have one weight per value of x (1), got length 2");
  range(() => api.slicedWasserstein({ coords: Float64Array.of(0), d: 1 }, { coords: Float64Array.of(0, 1), d: 2 }, { projections: [1] }), "y.d must equal x.d (1), got 2");
  range(() => api.slicedWasserstein({ coords: Float64Array.of(0, 1), d: 2 }, { coords: Float64Array.of(0, 1), d: 2 }, { projections: [1] }), "projections must hold a positive whole number of directions of 2 coordinates, got length 1");
  range(() => api.slicedWasserstein({ coords: Float64Array.of(0), d: 1 }, { coords: Float64Array.of(0), d: 1 }, { projections: [1], b: [1, 2] }), "b must have one weight per point of y (1), got length 2");
  range(() => api.sinkhornUnbalanced(H, H, C, { reg: 1, regM: 0 }), "regM must be positive (Infinity for balanced OT), got 0");
  range(() => api.barycenter([1], 2, C, [1], { reg: 1 }), "hists must hold whole histograms of n = 2 bins (a positive multiple of 2 entries), got length 1");
  range(() => api.barycenter([1, 0, 0, 1], 2, C, [1], { reg: 1 }), "weights must have one weight per histogram (2), got length 1");
  range(() => api.entropicGromovWasserstein(C, C, H, H, { reg: 0 }), "reg must be positive and finite, got 0");
  range(() => api.entropicGromovWasserstein(C, [0], H, H, { reg: 1 }), "C2: expected length 4, got 1");
  range(() => api.diagramWasserstein([2, 1], [], { order: 1 }), /^D: diagram points/);
  range(() => api.diagramWasserstein([], [2, 1], { order: 1 }), /^E: diagram points/);
  range(() => api.diagramWasserstein([], [], { order: 0.5 }), "order must be finite and ≥ 1, got 0.5");
  range(() => api.diagramWasserstein([], [], { order: 1, internalP: 0.5 }), "internalP must be ≥ 1 or Infinity, got 0.5");
  range(() => api.diagramBottleneck([], [0]), "E must hold (birth, death) pairs, an even number of entries, got length 1");
  range(() => api.wasserstein1d([], [1]), "x is empty");
  range(() => api.sinkhornPlan(H, H, C, [0, NaN], [0, 0], 1), "f[1] must be finite, got NaN");
  range(() => api.sinkhornPlan(H, H, [0, 1, Infinity, 0], [0, 0], [0, 0], 1), "M[2] must be finite, got Infinity");
  // finite potentials whose plan entries overflow are refused like non-finite ones, on both calling paths
  const overflow = "a plan entry a_i b_j exp((f_i + g_j − M_ij) / reg) overflows: f and g are too large for this M and reg (pass the potentials of a solve of this problem)";
  range(() => api.sinkhornPlan(H, H, C, [1e300, 0], [0, 0], 0.1), overflow);
  range(() => api.sinkhornPlan(H, H, C, [800, 0], [0, 0], 1), overflow);
  const big = new Float64Array(400).fill(1 / 20), M400 = new Float64Array(400 * 400), f400 = new Float64Array(400);
  f400[7] = 1e300;
  range(() => api.sinkhornPlan(big, big, M400, f400, new Float64Array(400), 1), overflow);
  range(() => api.sinkhornPlan([NaN, 0.5], H, C, [0, 0], [0, 0], 1), "a: weights must be finite and non-negative");
  range(() => api.sinkhornPlan(H, [0.5, -1], C, [0, 0], [0, 0], 1), "b: weights must be finite and non-negative");
  // reg is checked as by the solvers: an infinite reg is refused, not read as the product plan
  range(() => api.sinkhornPlan(H, H, C, [0, 0], [0, 0], Infinity), "reg must be positive and finite, got Infinity");
  range(() => api.sinkhornPlan(H, H, C, [1e308, 0], [1e308, 0], Infinity), "reg must be positive and finite, got Infinity");
  // a large exponent against a zero weight is an exact 0, and a very negative one underflows to 0
  assert.deepEqual(Array.from(api.sinkhornPlan([0, 1], H, C, [800, 0], [0, 0], 1)), [0, 0, Math.exp(-1) * 0.5, 0.5]);
  assert.deepEqual(Array.from(api.sinkhornPlan(H, H, C, [-1e300, 0], [0, 0], 0.1)), [0, 0, 0.25 * Math.exp(-10), 0.25]);
  range(() => api.wasserstein1d([0, NaN], [1]), "x[1] must be finite, got NaN");
  range(() => api.pairwiseCost({ coords: Float64Array.of(0, 1, NaN, 2), d: 2 }, { coords: Float64Array.of(1, 1), d: 2 }), "x.coords[2] must be finite, got NaN");
  range(() => api.slicedWasserstein({ coords: Float64Array.of(0), d: 1 }, { coords: Float64Array.of(0), d: 1 }, { projections: [NaN] }), "projections[0] must be finite, got NaN");
  range(() => api.sinkhorn([0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25], new Float64Array(16).map((_, i) => ((i >> 2) - (i & 3)) ** 2 / 9), { reg: 5e-324 }), /^epsilonScaling must be a ratio that reaches reg from the largest cost in at most 1024 ε levels \(use a smaller ratio, a larger reg, or no ε-scaling\), got 0\.5$/);
  assert.match(api.version(), /^\d+\.\d+\.\d+/);
  // number[] inputs are accepted everywhere (f64 conversion path)
  assert.ok(Math.abs(api.wasserstein1d([0], [3], { a: [1], b: [1], p: 2 }) - 9) < 1e-14);
  const r = api.emd([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1]);
  assert.ok(Math.abs(r.cost - 1.1) < 1e-12 && r.pivots === 0 && r.u.length === 2 && r.v.length === 2); // greedy start optimal
  assert.match(api.emdVerify([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 9], r, { tol: 1e-12 }).reason, /differs from|Combined complementary slackness and dual feasibility error exceeds tolerance|dual infeasible/);
});

test("wasm errors spell numbers as JavaScript's String(x), with OtError's wording", () => {
  const H = [0.5, 0.5], C = [0, 1, 1, 0];
  // a non-finite value (Rust's spelling was `inf`)
  assert.throws(() => api.sinkhorn(H, H, C, { reg: Infinity }), { name: "RangeError", message: "reg must be positive and finite, got Infinity" });
  // a small value (Rust's spelling was `-0.0000001`), and the same through emd's scratch exports
  assert.throws(() => api.sinkhorn(H, H, C, { reg: 0.1, tol: -1e-7 }), { name: "RangeError", message: "tol must be finite and non-negative, got -1e-7" });
  assert.throws(() => api.emd([1e-7], [2e-7], [1]), { name: "RangeError", message: "balanced OT needs equal mass: sum(a)=1e-7, sum(b)=2e-7" });
});
