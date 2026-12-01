/**
 * Integration test of the Exact OT figure: the figure's inputs (src/figures/exact-ot-figure.ts) through the
 * vendored @topolab/ot, checked against independent computations: the cost matrix against its formula,
 * the uniform plans against every permutation, the unequal plans against LP duality evaluated here, and the
 * caption's statements (pivots, support size, no crossing lines under the euclidean metric).
 * Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as ot from "@topolab/ot";
import {
  INITIAL_X,
  INITIAL_Y,
  METRICS,
  WEIGHTS,
  clampPt,
  clonePoints,
  flows,
  metricOptions,
  rows,
  type MetricId,
  type Pt,
  type WeightsId,
} from "../../src/figures/exact-ot-figure.ts";

await ot.load();

function cost(p: Pt, q: Pt, metric: MetricId): number {
  const dx = Math.abs(p.x - q.x);
  const dy = Math.abs(p.y - q.y);
  if (metric === "sqeuclidean") return dx * dx + dy * dy;
  if (metric === "euclidean") return Math.hypot(dx, dy);
  return dx + dy;
}

function solve(X: readonly Pt[], Y: readonly Pt[], metric: MetricId, weights: WeightsId) {
  const M = ot.pairwiseCost(ot.pointCloud(rows(X)), ot.pointCloud(rows(Y)), metricOptions(metric));
  const { a, b } = WEIGHTS[weights];
  const r = ot.emd(a as number[], b as number[], M);
  return { M, r, v: ot.emdVerify(a as number[], b as number[], M, r), a, b };
}

function permutations(k: number): number[][] {
  if (k === 1) return [[0]];
  return permutations(k - 1).flatMap((p) => Array.from({ length: k }, (_, i) => [...p.slice(0, i), k - 1, ...p.slice(i)]));
}

/** Whether segments p1–p2 and q1–q2 cross at a point interior to both. */
function cross(p1: Pt, p2: Pt, q1: Pt, q2: Pt): boolean {
  const o = (a: Pt, b: Pt, c: Pt) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  const d1 = o(q1, q2, p1);
  const d2 = o(q1, q2, p2);
  const d3 = o(p1, p2, q1);
  const d4 = o(p1, p2, q2);
  return d1 * d2 < -1e-12 && d3 * d4 < -1e-12;
}

/** Checks one state of the figure against the independent computations; returns the support as a key. */
function check(label: string, X: readonly Pt[], Y: readonly Pt[], metric: MetricId, weights: WeightsId): string {
  const { M, r, v, a, b } = solve(X, Y, metric, weights);
  const n = X.length;
  const m = Y.length;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++)
      assert.ok(Math.abs(M[i * m + j]! - cost(X[i]!, Y[j]!, metric)) < 1e-12, `${label}: M[${i},${j}]`);
  assert.ok(v.ok, `${label}: emdVerify ${v.reason}`);
  const fl = flows(r.support, r.mass, m);
  assert.ok(fl.length <= n + m - 1, `${label}: support ${fl.length}`);
  // Marginals and cost from the plan.
  const rowSum = new Array(n).fill(0);
  const colSum = new Array(m).fill(0);
  let c = 0;
  for (const f of fl) {
    rowSum[f.i] += f.mass;
    colSum[f.j] += f.mass;
    c += f.mass * M[f.i * m + f.j]!;
  }
  rowSum.forEach((s, i) => assert.ok(Math.abs(s - a[i]!) < 1e-12, `${label}: row ${i}`));
  colSum.forEach((s, j) => assert.ok(Math.abs(s - b[j]!) < 1e-12, `${label}: column ${j}`));
  assert.ok(Math.abs(c - r.cost) < 1e-12, `${label}: cost`);
  // LP duality, evaluated here: dual feasibility and a zero gap prove optimality.
  let dual = 0;
  for (let i = 0; i < n; i++) dual += a[i]! * r.u[i]!;
  for (let j = 0; j < m; j++) dual += b[j]! * r.v[j]!;
  assert.ok(Math.abs(dual - r.cost) < 1e-12, `${label}: duality gap ${dual - r.cost}`);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) assert.ok(M[i * m + j]! - r.u[i]! - r.v[j]! > -1e-12, `${label}: reduced cost ${i},${j}`);
  if (weights === "uniform") {
    assert.equal(r.pivots, 0, `${label}: an assignment, 0 pivots`);
    let best = Infinity;
    for (const p of permutations(n)) best = Math.min(best, p.reduce((s, j, i) => s + M[i * m + j]! / n, 0));
    assert.ok(Math.abs(best - r.cost) < 1e-12, `${label}: ${r.cost} vs best permutation ${best}`);
  }
  if (metric === "euclidean") {
    const drawn = fl.filter((f) => f.mass > 1e-9);
    for (let s = 0; s < drawn.length; s++)
      for (let t = s + 1; t < drawn.length; t++) {
        const f = drawn[s]!;
        const g = drawn[t]!;
        assert.ok(!cross(X[f.i]!, Y[f.j]!, X[g.i]!, Y[g.j]!), `${label}: lines s${f.i + 1}–t${f.j + 1} and s${g.i + 1}–t${g.j + 1} cross`);
      }
  }
  return Array.from(r.support).join(",");
}

test("default clouds: each metric gives a different assignment; unequal weights run the network simplex", () => {
  const keys = METRICS.map((mt) => check(`uniform ${mt.id}`, INITIAL_X, INITIAL_Y, mt.id, "uniform"));
  assert.equal(new Set(keys).size, 3, `three different plans: ${keys.join(" | ")}`);
  for (const mt of METRICS) {
    check(`unequal ${mt.id}`, INITIAL_X, INITIAL_Y, mt.id, "unequal");
    assert.ok(solve(INITIAL_X, INITIAL_Y, mt.id, "unequal").r.pivots > 0, `${mt.id}: pivots > 0`);
  }
});

test("the default readouts", () => {
  const u = solve(INITIAL_X, INITIAL_Y, "sqeuclidean", "uniform");
  assert.equal(u.r.cost.toFixed(4), "0.3386");
  assert.equal(u.r.support.length, 5);
  const e = solve(INITIAL_X, INITIAL_Y, "euclidean", "unequal");
  assert.equal(e.r.cost.toFixed(4), "0.5403");
  assert.equal(e.r.pivots, 7);
  assert.equal(e.r.support.length, 9);
});

test("moved points, as a drag or the arrow keys leave them, keep every check", () => {
  const states: [Pt[], Pt[]][] = [];
  for (const [i, dx, dy] of [
    [0, 0.3, 0],
    [2, 0.02, -0.1],
    [4, -0.1, 0.3],
  ] as const) {
    const X = clonePoints(INITIAL_X);
    X[i] = clampPt(X[i]!.x + dx, X[i]!.y + dy);
    states.push([X, clonePoints(INITIAL_Y)]);
  }
  const Y = clonePoints(INITIAL_Y);
  Y[1] = clampPt(0.1, 0.1); // a target dragged among the sources
  states.push([clonePoints(INITIAL_X), Y]);
  const corner = clonePoints(INITIAL_X).map(() => clampPt(2, 2)); // every source in one corner
  states.push([corner, clonePoints(INITIAL_Y)]);
  states.forEach(([X, Ys], k) => {
    for (const mt of METRICS) for (const w of ["uniform", "unequal"] as const) check(`state ${k} ${mt.id} ${w}`, X, Ys, mt.id, w);
  });
});

test("the e2e expectations: euclidean and unequal readouts after the button clicks", () => {
  const e = solve(INITIAL_X, INITIAL_Y, "euclidean", "uniform");
  assert.equal(e.r.cost.toFixed(4), "0.5696");
});
