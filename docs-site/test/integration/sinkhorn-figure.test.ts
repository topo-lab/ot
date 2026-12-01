/**
 * Integration test of the Sinkhorn figure: its problem and ε values (src/figures/sinkhorn-figure.ts) through
 * the vendored @topolab/ot. The plan from sinkhornPlan is checked against its definition and its marginals,
 * emd against every permutation, and the caption's statements: small ε near emd's permutation with more
 * iterations, large ε near a bᵀ, the cost rising from emd's cost toward ⟨a bᵀ, M⟩ over the sweep; plus the
 * numbers shown by default and after the e2e test's slider moves. Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as ot from "@topolab/ot";
import { EPSILONS, INITIAL_EPS_INDEX, PROBLEM, SWEEP, marginals, productCost } from "../../src/figures/sinkhorn-figure.ts";
import { rows } from "../../src/figures/exact-ot-figure.ts";
import { fixed, sci } from "../../src/figures/plot.ts";

await ot.load();

const a = PROBLEM.a as number[];
const b = PROBLEM.b as number[];
const n = a.length;
const m = b.length;
const M = ot.pairwiseCost(ot.pointCloud(rows(PROBLEM.X)), ot.pointCloud(rows(PROBLEM.Y)));

function solve(eps: number) {
  const r = ot.sinkhorn(a, b, M, { reg: eps });
  return { r, P: ot.sinkhornPlan(a, b, M, r.f, r.g, eps) };
}

function permutations(k: number): number[][] {
  if (k === 1) return [[0]];
  return permutations(k - 1).flatMap((p) => Array.from({ length: k }, (_, i) => [...p.slice(0, i), k - 1, ...p.slice(i)]));
}

const emd = ot.emd(a, b, M);
const best = Math.min(...permutations(n).map((p) => p.reduce((s, j, i) => s + M[i * m + j]! / n, 0)));
const product = M.reduce((s, c) => s + c, 0) / (n * m);

test("emd's cost is the best permutation's, and ⟨a bᵀ, M⟩ is the mean of M", () => {
  assert.ok(Math.abs(emd.cost - best) < 1e-12);
  assert.ok(Math.abs(productCost(a, b, M) - product) < 1e-15);
});

test("every ε of the slider: converged, the plan is a_i b_j exp((f_i + g_j − M_ij)/ε) with marginals a, b and cost ⟨P, M⟩", () => {
  for (const eps of EPSILONS) {
    const { r, P } = solve(eps);
    assert.ok(r.converged, `ε ${eps}`);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < m; j++) {
        const expected = a[i]! * b[j]! * Math.exp((r.f[i]! + r.g[j]! - M[i * m + j]!) / eps);
        assert.ok(Math.abs(P[i * m + j]! - expected) <= 1e-12 * Math.max(expected, 1e-300) + 1e-300, `ε ${eps} P[${i},${j}]`);
      }
    const { rows: rs, cols } = marginals(P, n, m);
    let err = 0;
    rs.forEach((s, i) => (err += Math.abs(s - a[i]!)));
    cols.forEach((s, j) => (err += Math.abs(s - b[j]!)));
    assert.ok(err <= 1e-9 + 1e-15, `ε ${eps}: L¹ marginal error ${err}`);
    let c = 0;
    for (let t = 0; t < n * m; t++) c += P[t]! * M[t]!;
    assert.ok(Math.abs(c - r.cost) < 1e-12, `ε ${eps}: cost`);
    assert.ok(r.cost >= emd.cost - 1e-12 && r.cost <= product + 1e-12, `ε ${eps}: between emd and a bᵀ`);
  }
});

test("small ε: close to emd's permutation and more iterations; large ε: close to a bᵀ", () => {
  const small = solve(EPSILONS[0]);
  let onSupport = 0;
  for (const k of emd.support) onSupport += small.P[k]!;
  assert.ok(onSupport > 0.95, `mass on emd's support ${onSupport}`);
  const large = solve(EPSILONS[EPSILONS.length - 1]!);
  for (const p of large.P) assert.ok(Math.abs(p - 1 / 25) < 0.01, `entry ${p}`);
  assert.ok(small.r.iterations > 10 * large.r.iterations);
});

test("the sweep: 41 converged solves whose cost rises with ε from emd's cost toward ⟨a bᵀ, M⟩", () => {
  const costs = SWEEP.map((eps) => {
    const r = ot.sinkhorn(a, b, M, { reg: eps });
    assert.ok(r.converged, `ε ${eps}`);
    return r.cost;
  });
  for (let k = 1; k < costs.length; k++) assert.ok(costs[k]! > costs[k - 1]!, `rises at ${SWEEP[k]}`);
  assert.ok(costs[0]! - emd.cost < 0.001);
  assert.ok(product - costs[40]! < 0.005);
});

test("the default readouts, and those after the e2e test's slider moves", () => {
  const d = solve(EPSILONS[INITIAL_EPS_INDEX]!).r;
  assert.equal(fixed(d.cost, 4), "0.3580");
  assert.equal(d.iterations, 17);
  assert.equal(sci(d.marginalError), "1.05e-10");
  assert.equal(fixed(emd.cost, 4), "0.3386");
  assert.equal(fixed(product, 4), "0.3945");
  const s = solve(EPSILONS[0]).r;
  assert.equal(fixed(s.cost, 4), "0.3390");
  assert.equal(s.iterations, 783);
  const l = solve(1).r;
  assert.equal(fixed(l.cost, 4), "0.3917");
  assert.equal(l.iterations, 4);
});

test("each computation finishes within 2 s: the sweep with emd, and one solve at the smallest ε", () => {
  let t0 = performance.now();
  ot.emd(a, b, M);
  for (const eps of SWEEP) ot.sinkhorn(a, b, M, { reg: eps });
  const sweepMs = performance.now() - t0;
  t0 = performance.now();
  solve(EPSILONS[0]);
  const oneMs = performance.now() - t0;
  assert.ok(sweepMs < 2000, `sweep ${sweepMs} ms`);
  assert.ok(oneMs < 2000, `one solve ${oneMs} ms`);
});
