/**
 * Unit tests of the pure helpers of the Sinkhorn, Sinkhorn divergence and unbalanced figures
 * (src/figures/sinkhorn-figure.ts, divergence-figure.ts, unbalanced-figure.ts, svg-path.ts). Run by
 * `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as S from "../../src/figures/sinkhorn-figure.ts";
import * as D from "../../src/figures/divergence-figure.ts";
import * as U from "../../src/figures/unbalanced-figure.ts";
import { polyline } from "../../src/figures/svg-path.ts";

test("svg-path: a polyline through the points, two decimals", () => {
  assert.equal(polyline([{ x: 1, y: 2 }, { x: 3.456, y: 4 }]), "M1.00,2.00L3.46,4.00");
  assert.equal(polyline([]), "");
});

test("Sinkhorn: ε values increase from 0.003 to 1, the default is 0.05; the sweep spans the same range", () => {
  for (let k = 1; k < S.EPSILONS.length; k++) assert.ok(S.EPSILONS[k]! > S.EPSILONS[k - 1]!);
  assert.equal(S.EPSILONS[0], 0.003);
  assert.equal(S.EPSILONS[S.EPSILONS.length - 1], 1);
  assert.equal(S.EPSILONS[S.INITIAL_EPS_INDEX], 0.05);
  assert.equal(S.SWEEP.length, 41);
  assert.ok(Math.abs(S.SWEEP[0]! - 0.003) < 1e-15);
  assert.ok(Math.abs(S.SWEEP[40]! - 1) < 1e-12);
  assert.ok(Math.abs(S.PROBLEM.a.reduce((s, v) => s + v, 0) - 1) < 1e-12);
});

test("Sinkhorn: product cost, marginals, cell opacity, labels and scales", () => {
  // M = [[0, 1], [2, 3]], a = b = [1/2, 1/2]: ⟨a bᵀ, M⟩ = 6/4
  assert.equal(S.productCost([0.5, 0.5], [0.5, 0.5], [0, 1, 2, 3]), 1.5);
  const { rows, cols } = S.marginals([0.1, 0.2, 0.3, 0.4], 2, 2);
  assert.deepEqual(Array.from(rows).map((v) => +v.toFixed(12)), [0.3, 0.7]);
  assert.deepEqual(Array.from(cols).map((v) => +v.toFixed(12)), [0.4, 0.6]);
  assert.equal(S.planOpacity(0, 0.2), 0);
  assert.equal(S.planOpacity(0.2, 0.2), 0.75);
  assert.equal(S.planOpacity(0.5, 0.2), 0.75);
  assert.ok(Math.abs(S.planOpacity(0.1, 0.2) - 0.375) < 1e-12);
  assert.equal(S.epsLabel(0.003), "0.003");
  assert.equal(S.epsLabel(1), "1");
  assert.equal(S.plotX(0), S.PLOT.W - S.PLOT.right);
  const y = S.costScale(1, 2);
  assert.ok(y(1) < S.PLOT.H - S.PLOT.bottom && y(2) > S.PLOT.top, "both reference values inside the plot");
});

test("divergence: 41 shifts from −0.4 to 0.4, 0.02 apart; β is α moved along x", () => {
  assert.equal(D.SHIFTS.length, 41);
  assert.equal(D.SHIFTS[0], -0.4);
  assert.equal(D.SHIFTS[20], 0);
  assert.equal(D.SHIFTS[40], 0.4);
  assert.equal(D.SHIFTS[D.INITIAL_SHIFT_INDEX], 0.2);
  assert.ok(D.EPSILONS.includes(D.INITIAL_EPS));
  assert.ok(Math.abs(D.WEIGHTS.reduce((s, v) => s + v, 0) - 1) < 1e-12);
  const b = D.shifted(D.CLOUD, 0.25);
  b.forEach((p, k) => {
    assert.ok(Math.abs(p.x - D.CLOUD[k]!.x - 0.25) < 1e-15);
    assert.equal(p.y, D.CLOUD[k]!.y);
  });
  assert.deepEqual(D.rows([{ x: 1, y: 2 }]), [[1, 2]]);
  // every shifted cloud stays inside the plane
  for (const t of [-0.4, 0.4])
    for (const p of D.shifted(D.CLOUD, t)) assert.ok(D.px(p.x) >= D.PLANE.pad && D.px(p.x) <= D.PLANE.W - D.PLANE.pad);
  assert.equal(D.shiftLabel(0.2), "+0.20");
  assert.equal(D.shiftLabel(-0.1), "−0.10");
  assert.equal(D.shiftLabel(0), "0.00");
});

test("unbalanced: a on 18 bins with total 1, b on 30 with total 1.5 and a far bump; ρ values", () => {
  assert.equal(U.A.length, U.SRC_BINS);
  assert.equal(U.B.length, U.BINS);
  assert.ok(Math.abs(U.A.reduce((s, v) => s + v, 0) - 1) < 1e-12);
  assert.ok(Math.abs(U.B.reduce((s, v) => s + v, 0) - 1.5) < 1e-12);
  assert.ok(U.XS_A[U.SRC_BINS - 1]! < U.FAR_FROM);
  const far = U.B.filter((_, j) => U.XS[j]! > U.FAR_FROM).reduce((s, v) => s + v, 0);
  assert.ok(far > 0.4 && far < 0.5, `far bump ${far}`);
  for (let k = 1; k < U.RHOS.length; k++) assert.ok(U.RHOS[k]! > U.RHOS[k - 1]!);
  assert.equal(U.RHOS[U.INITIAL_RHO_INDEX], 0.1);
  assert.deepEqual(U.binRows([0.1, 0.2]), [[0.1], [0.2]]);
});

test("unbalanced: readPlan sums rows, columns and the far mass of an 18 × 30 plan", () => {
  const P = new Float64Array(U.SRC_BINS * U.BINS);
  P[0] = 0.25; // row 0, column 0
  P[U.BINS - 1] = 0.5; // row 0, column 29 (x > 0.6)
  P[U.BINS + 2] = 0.125; // row 1, column 2
  const r = U.readPlan(P);
  assert.equal(r.rows[0], 0.75);
  assert.equal(r.rows[1], 0.125);
  assert.equal(r.cols[29], 0.5);
  assert.equal(r.far, 0.5);
  assert.equal(r.total, 0.875);
});

test("unbalanced: layout, bars, cell opacity and step outlines", () => {
  assert.ok(Math.abs(U.MAT.x0 + U.MAT.w - (U.LAYOUT.W - 8)) < 1e-9);
  assert.ok(Math.abs(U.MAT.h - U.CELL * U.SRC_BINS) < 1e-12);
  assert.equal(U.bar(0), 0);
  assert.ok(Math.abs(U.bar(U.BAR_MAX) - (U.LAYOUT.hist - 4)) < 1e-12);
  assert.equal(U.cellOpacity(0), 0);
  assert.equal(U.cellOpacity(1), 0.9);
  assert.ok(Math.abs(U.cellOpacity(0.03) - 0.45) < 1e-12);
  const left = U.stepPath(U.A, "left");
  const top = U.stepPath(U.B, "top");
  assert.equal((left.match(/L/g) ?? []).length, 2 * U.SRC_BINS - 1);
  assert.equal((top.match(/L/g) ?? []).length, 2 * U.BINS - 1);
  assert.ok(left.startsWith("M"));
  assert.equal(U.rhoLabel(0.001), "0.001");
});
