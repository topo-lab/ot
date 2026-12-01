/**
 * Integration test of the unbalanced figure: its histograms and ρ values (src/figures/unbalanced-figure.ts)
 * through the vendored @topolab/ot. The plan from sinkhornPlan is checked against the first-order condition
 * of the KL penalties (row sums a ⊙ exp(−f/ρ), column sums b ⊙ exp(−g/ρ)), against the reported mass and
 * cost, and the caption's statements: for ρ ≤ 0.01 almost nothing beyond x = 0.6 and total mass below 0.75;
 * mass, far mass and cost rising with ρ; plus the numbers shown by default and after the e2e test's slider
 * move. Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as ot from "@topolab/ot";
import { A, B, BINS, INITIAL_RHO_INDEX, REG, RHOS, SRC_BINS, XS, XS_A, binRows, readPlan } from "../../src/figures/unbalanced-figure.ts";
import { fixed } from "../../src/figures/plot.ts";

await ot.load();

const a = A as number[];
const b = B as number[];
const M = ot.pairwiseCost(ot.pointCloud(binRows(XS_A)), ot.pointCloud(binRows(XS)));

function solve(rho: number) {
  const r = ot.sinkhornUnbalanced(a, b, M, { reg: REG, regM: rho });
  const P = ot.sinkhornPlan(a, b, M, r.f, r.g, REG);
  return { r, P, q: readPlan(P) };
}

test("the cost matrix is the squared distance between bin centres", () => {
  for (let i = 0; i < SRC_BINS; i++)
    for (let j = 0; j < BINS; j++) assert.ok(Math.abs(M[i * BINS + j]! - (XS_A[i]! - XS[j]!) ** 2) < 1e-15);
});

test("every ρ: converged; marginals a ⊙ exp(−f/ρ) and b ⊙ exp(−g/ρ); mass and cost those of the plan", () => {
  for (const rho of RHOS) {
    const { r, P, q } = solve(rho);
    assert.ok(r.converged, `ρ ${rho}`);
    for (let i = 0; i < SRC_BINS; i++) {
      const expected = a[i]! * Math.exp(-r.f[i]! / rho);
      assert.ok(Math.abs(q.rows[i]! - expected) <= 1e-8 * a[i]! + 1e-18, `ρ ${rho}: row ${i}`);
    }
    for (let j = 0; j < BINS; j++) {
      const expected = b[j]! * Math.exp(-r.g[j]! / rho);
      assert.ok(Math.abs(q.cols[j]! - expected) <= 1e-8 * b[j]! + 1e-18, `ρ ${rho}: column ${j}`);
    }
    let c = 0;
    for (let t = 0; t < P.length; t++) c += P[t]! * M[t]!;
    assert.ok(Math.abs(c - r.cost) < 1e-12, `ρ ${rho}: cost`);
    assert.ok(Math.abs(q.total - r.mass) < 1e-12, `ρ ${rho}: mass`);
  }
});

test("the caption: small ρ destroys mass and keeps it near; as ρ grows, mass, far mass and cost rise", () => {
  const all = RHOS.map((rho) => solve(rho));
  RHOS.forEach((rho, k) => {
    if (rho <= 0.01) {
      assert.ok(all[k]!.q.far < 0.001, `ρ ${rho}: far ${all[k]!.q.far}`);
      assert.ok(all[k]!.r.mass < 0.75, `ρ ${rho}: mass ${all[k]!.r.mass}`);
    }
    if (k > 0) {
      assert.ok(all[k]!.r.mass > all[k - 1]!.r.mass, `mass rises at ρ ${rho}`);
      assert.ok(all[k]!.q.far > all[k - 1]!.q.far, `far mass rises at ρ ${rho}`);
      assert.ok(all[k]!.r.cost > all[k - 1]!.r.cost, `cost rises at ρ ${rho}`);
    }
  });
  const last = all[all.length - 1]!;
  assert.ok(last.r.mass > 1.2 && last.q.far > 0.35);
});

test("the default readouts, and those after the e2e test's slider moves", () => {
  const d = solve(RHOS[INITIAL_RHO_INDEX]!);
  assert.equal(fixed(d.r.cost, 4), "0.0183");
  assert.equal(fixed(d.r.mass, 4), "0.9948");
  assert.equal(fixed(d.q.far, 4), "0.0546");
  const big = solve(10);
  assert.equal(fixed(big.r.cost, 4), "0.1039");
  assert.equal(fixed(big.r.mass, 4), "1.2193");
  assert.equal(fixed(big.q.far, 4), "0.3586");
  const small = solve(0.001);
  assert.equal(fixed(small.r.mass, 4), "0.4169");
  assert.equal(fixed(small.q.far, 4), "0.0000");
});

test("one computation stays well under 50 ms, at the largest ρ too", () => {
  for (const rho of [RHOS[INITIAL_RHO_INDEX]!, 10]) {
    const t0 = performance.now();
    solve(rho);
    const ms = performance.now() - t0;
    assert.ok(ms < 50, `ρ ${rho}: ${ms} ms`);
  }
});
