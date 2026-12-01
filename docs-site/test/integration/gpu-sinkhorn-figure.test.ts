/**
 * Integration test of the WebGPU Sinkhorn figure's CPU side (src/figures/gpu-sinkhorn-figure.ts) through the
 * vendored @topolab/ot. Node has no WebGPU, so GpuSinkhorn itself runs only in the e2e test (and is compared
 * there with the numbers pinned here); this test covers what both paths share and the fallback: the cost
 * matrix against its formula, the CPU solver `sinkhorn` on the figure's input at every ε of the slider, the
 * plan from `sinkhornPlan` against the plan formula evaluated here, the barycentric map from potentials
 * rounded to f32 (as GpuSinkhorn returns them), and the caption's statements about the map.
 * Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as ot from "@topolab/ot";
import {
  EPS,
  N,
  WEIGHTS,
  X,
  Y,
  barycentricMap,
  epsAt,
  planTotals,
  rows,
  solveOptions,
  spread,
} from "../../src/figures/gpu-sinkhorn-figure.ts";

await ot.load();

const a = WEIGHTS as number[];
const M = ot.pairwiseCost(ot.pointCloud(rows(X)), ot.pointCloud(rows(Y)), { metric: "sqeuclidean" });
const solve = (reg: number) => ot.sinkhorn(a, a, M, solveOptions(reg));

test("pairwiseCost is the squared Euclidean distance", () => {
  for (let i = 0; i < N; i += 17)
    for (let j = 0; j < N; j += 13) {
      const d = (X[i]!.x - Y[j]!.x) ** 2 + (X[i]!.y - Y[j]!.y) ** 2;
      assert.ok(Math.abs(M[i * N + j]! - d) < 1e-15);
    }
});

test("at every ε of the slider, sinkhorn converges and its plan has the marginals, mass and cost it reports", () => {
  for (let s = 0; s <= EPS.steps; s++) {
    const reg = epsAt(s);
    const r = solve(reg);
    assert.ok(r.converged, `ε ${reg}: not converged`);
    const P = ot.sinkhornPlan(a, a, M, r.f, r.g, reg);
    // the plan formula, evaluated here
    for (const [i, j] of [
      [0, 0],
      [5, 200],
      [255, 31],
    ] as const) {
      const p = a[i]! * a[j]! * Math.exp((r.f[i]! + r.g[j]! - M[i * N + j]!) / reg);
      assert.ok(Math.abs(P[i * N + j]! - p) <= 1e-12 * Math.max(p, 1e-300) + 1e-300, `ε ${reg}: P[${i},${j}]`);
    }
    let rowErr = 0;
    for (let i = 0; i < N; i++) {
      let s2 = 0;
      for (let j = 0; j < N; j++) s2 += P[i * N + j]!;
      rowErr += Math.abs(s2 - a[i]!);
    }
    assert.ok(rowErr <= 1e-4 + 1e-12, `ε ${reg}: ‖P1 − a‖₁ = ${rowErr}`);
    const { mass, cost } = planTotals(P, M);
    assert.ok(Math.abs(mass - 1) <= 1e-4, `ε ${reg}: mass ${mass}`);
    assert.ok(Math.abs(cost - r.cost) <= 1e-9 * r.cost, `ε ${reg}: cost ${cost} vs ${r.cost}`);
  }
});

test("the barycentric map from f32-rounded potentials (as GpuSinkhorn returns them) matches the f64 map", () => {
  for (const s of [0, 20, 40, EPS.steps]) {
    const reg = epsAt(s);
    const r = solve(reg);
    const T64 = barycentricMap(ot.sinkhornPlan(a, a, M, r.f, r.g, reg), N, N, Y);
    const f32 = (v: Float64Array) => Float64Array.from(Float32Array.from(v));
    const T32 = barycentricMap(ot.sinkhornPlan(a, a, M, f32(r.f), f32(r.g), reg), N, N, Y);
    let worst = 0;
    for (let i = 0; i < N; i++) worst = Math.max(worst, Math.hypot(T64[i]!.x - T32[i]!.x, T64[i]!.y - T32[i]!.y));
    assert.ok(worst < 1e-3, `ε ${reg}: ${worst}`);
  }
});

test("caption: at ε = 0.001 the images spread like the targets; as ε grows they draw in toward the ring's centre", () => {
  const maps = Array.from({ length: EPS.steps + 1 }, (_, s) => {
    const reg = epsAt(s);
    const r = solve(reg);
    return barycentricMap(ot.sinkhornPlan(a, a, M, r.f, r.g, reg), N, N, Y);
  });
  const sy = spread(Y);
  assert.ok(Math.abs(spread(maps[0]!) - sy) < 0.05 * sy, `${spread(maps[0]!)} vs ${sy}`);
  for (let s = 1; s < maps.length; s++) assert.ok(spread(maps[s]!) < spread(maps[s - 1]!), `step ${s}`);
  const cx = Y.reduce((s, p) => s + p.x, 0) / N;
  const cy = Y.reduce((s, p) => s + p.y, 0) / N;
  for (const q of maps.at(-1)!) assert.ok(Math.hypot(q.x - cx, q.y - cy) < 0.05);
});

test("the default readouts of the CPU solver and the e2e expectations", () => {
  const r = solve(0.01);
  assert.equal(r.cost.toFixed(4), "0.1713");
  assert.equal(r.iterations, 14);
  assert.equal(r.converged, true);
  const t = solve(0.1);
  assert.equal(t.cost.toFixed(4), "0.1957");
  assert.equal(t.iterations, 4);
  const P = ot.sinkhornPlan(a, a, M, r.f, r.g, 0.01);
  assert.equal(planTotals(P, M).mass.toFixed(4), "1.0000");
});

test("the CPU path of one computation (sinkhorn, sinkhornPlan, the map) takes well under 50 ms at every ε", () => {
  solve(0.01);
  let worst = 0;
  for (let s = 0; s <= EPS.steps; s += 2) {
    const reg = epsAt(s);
    const t0 = performance.now();
    const r = solve(reg);
    barycentricMap(ot.sinkhornPlan(a, a, M, r.f, r.g, reg), N, N, Y);
    worst = Math.max(worst, performance.now() - t0);
  }
  assert.ok(worst < 50, `${worst} ms`);
});
