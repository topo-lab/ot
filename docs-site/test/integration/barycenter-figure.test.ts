/**
 * Integration test of the Barycenters figure: the figure's inputs (src/figures/barycenter-figure.ts) through the
 * vendored @topolab/ot, checked against iterative Bregman projection written here (plain, and debiased after
 * Janati, Cuturi and Gramfort), against the exact W₂ barycenter from quantile functions, and against the
 * caption's statements; every setting the figure offers is timed.
 * Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as ot from "@topolab/ot";
import {
  B1,
  B2,
  DEFAULT_LAMBDA,
  DEFAULT_REG,
  MAX_ITER,
  N,
  REGS,
  SUPPORT,
  TOL,
  exactBarycenter,
  histograms,
  moments,
  stepSd,
  supportRows,
  weights,
} from "../../src/figures/barycenter-figure.ts";
import { sci } from "../../src/figures/plot.ts";

await ot.load();

const S = ot.pointCloud(supportRows());
const M = ot.pairwiseCost(S, S);

function solve(lambda: number, reg: number, debiased: boolean) {
  return ot.barycenter(histograms(), N, M, weights(lambda), { reg, tol: TOL, maxIter: MAX_ITER, debiased });
}

function kernel(reg: number): Float64Array {
  const K = new Float64Array(N * N);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) K[i * N + j] = Math.exp(-((SUPPORT[i]! - SUPPORT[j]!) ** 2) / reg);
  return K;
}

/** Plain iterative Bregman projection on K = exp(−M/ε), to a change below 1e-13: p = Π_k (Kᵀu_k)^λ_k. */
function plainIbp(lambda: number, reg: number): Float64Array {
  const K = kernel(reg);
  const hs = [B1, B2];
  const w = weights(lambda);
  const v = hs.map(() => new Float64Array(N).fill(1));
  const KTu = hs.map(() => new Float64Array(N));
  let p = new Float64Array(N);
  for (let it = 0; it < 100000; it++) {
    const prev = p;
    p = new Float64Array(N).fill(1);
    hs.forEach((h, k) => {
      const u = new Float64Array(N);
      for (let i = 0; i < N; i++) {
        let s = 0;
        for (let j = 0; j < N; j++) s += K[i * N + j]! * v[k]![j]!;
        u[i] = h[i]! / s;
      }
      for (let j = 0; j < N; j++) {
        let s = 0;
        for (let i = 0; i < N; i++) s += K[i * N + j]! * u[i]!;
        KTu[k]![j] = s;
        p[j]! *= s ** w[k]!;
      }
    });
    hs.forEach((_, k) => {
      for (let j = 0; j < N; j++) v[k]![j] = p[j]! / KTu[k]![j]!;
    });
    if (it > 2 && l1(p, prev) < 1e-13) break;
  }
  return p;
}

/**
 * How far p is from a fixed point of the barycenter map: Sinkhorn between each input b_k and p gives scalings
 * u_k; the map sends p to Π_k (Kᵀu_k)^λ_k, times d with d ⊙ K d = p when debiased, normalised to mass 1
 * (the scalings are unique only up to a factor). Returns the L¹ distance between p and its image.
 */
function fixedPointGap(p: ArrayLike<number>, lambda: number, reg: number, debiased: boolean): number {
  const K = kernel(reg);
  const w = weights(lambda);
  const out = new Float64Array(N).fill(1);
  [B1, B2].forEach((h, k) => {
    const v = new Float64Array(N).fill(1);
    const u = new Float64Array(N);
    const KTu = new Float64Array(N);
    for (let it = 0; it < 100000; it++) {
      for (let i = 0; i < N; i++) {
        let s = 0;
        for (let j = 0; j < N; j++) s += K[i * N + j]! * v[j]!;
        u[i] = h[i]! / s;
      }
      let err = 0;
      for (let j = 0; j < N; j++) {
        let s = 0;
        for (let i = 0; i < N; i++) s += K[i * N + j]! * u[i]!;
        KTu[j] = s;
        err += Math.abs(v[j]! * s - p[j]!);
        v[j] = p[j]! / s;
      }
      if (err < 1e-13) break;
    }
    for (let j = 0; j < N; j++) out[j]! *= KTu[j]! ** w[k]!;
  });
  if (debiased) {
    const d = new Float64Array(N).fill(1);
    for (let it = 0; it < 100000; it++) {
      const Kd = new Float64Array(N);
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) Kd[i]! += K[i * N + j]! * d[j]!;
      let err = 0;
      for (let j = 0; j < N; j++) {
        err += Math.abs(d[j]! * Kd[j]! - p[j]!);
        d[j] = Math.sqrt((d[j]! * p[j]!) / Kd[j]!);
      }
      if (err < 1e-13) break;
    }
    for (let j = 0; j < N; j++) out[j]! *= d[j]!;
  }
  const total = out.reduce((s, x) => s + x, 0);
  let gap = 0;
  for (let j = 0; j < N; j++) gap += Math.abs(out[j]! / total - p[j]!);
  return gap;
}

/** The fastest of three runs of `fn`, in ms (the machine running the tests may be busy), and its last result. */
function fastest<T>(fn: () => T): { ms: number; out: T } {
  let ms = Infinity;
  let out!: T;
  for (let k = 0; k < 3; k++) {
    const t = performance.now();
    out = fn();
    ms = Math.min(ms, performance.now() - t);
  }
  return { ms, out };
}

function l1(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i]! - b[i]!);
  return s;
}

test("the inputs: two bumps of mass 1 on 48 points", () => {
  assert.equal(SUPPORT.length, 48);
  assert.ok(Math.abs(moments(SUPPORT, B1).mass - 1) < 1e-12);
  assert.ok(Math.abs(moments(SUPPORT, B2).mass - 1) < 1e-12);
  assert.ok(moments(SUPPORT, B1).sd < moments(SUPPORT, B2).sd);
});

test("every setting converges within the budget, in under 2 s (fastest of three); plain IBP agrees with Bregman projection written here to 1e-5 in L1", () => {
  for (const reg of REGS)
    for (const debiased of [false, true])
      for (let k = 0; k <= 20; k++) {
        const lambda = k / 20;
        const label = `ε ${reg} λ ${lambda} ${debiased ? "debiased" : "plain"}`;
        const { ms, out: r } = fastest(() => solve(lambda, reg, debiased));
        assert.ok(ms < 2000, `${label}: ${ms.toFixed(1)} ms`);
        assert.ok(r.converged, `${label}: not converged after ${r.iterations}`);
        assert.ok(r.residual <= TOL && r.change <= TOL, `${label}: residual ${r.residual}`);
        if (!debiased && k % 5 === 0) {
          const err = l1(r.barycenter, plainIbp(lambda, reg));
          assert.ok(err < 1e-5, `${label}: L1 from Bregman projection ${err}`);
        }
      }
});

test("plain and debiased results are fixed points of their barycenter maps to 1e-4 in L1", () => {
  for (const [reg, lambda] of [
    [DEFAULT_REG, DEFAULT_LAMBDA],
    [0.002, 0.25],
  ] as const)
    for (const debiased of [false, true]) {
      const gap = fixedPointGap(solve(lambda, reg, debiased).barycenter, lambda, reg, debiased);
      assert.ok(gap < 1e-4, `ε ${reg} λ ${lambda} ${debiased ? "debiased" : "plain"}: gap ${gap}`);
    }
});

test("plain IBP is wider than the exact barycenter and widens with ε; debiased stays within 0.003 of its spread", () => {
  for (let k = 1; k < 20; k++) {
    const lambda = k / 20;
    const exact = exactBarycenter(SUPPORT, B1, B2, lambda);
    let prev = 0;
    for (const reg of REGS) {
      const pb = solve(lambda, reg, false).barycenter;
      const db = solve(lambda, reg, true).barycenter;
      const plain = { mean: moments(SUPPORT, pb).mean, sd: stepSd(SUPPORT, pb) };
      const deb = { mean: moments(SUPPORT, db).mean, sd: stepSd(SUPPORT, db) };
      assert.ok(plain.sd > exact.sd + 0.005, `λ ${lambda} ε ${reg}: plain sd ${plain.sd} vs exact ${exact.sd}`);
      assert.ok(plain.sd > prev, `λ ${lambda} ε ${reg}: plain sd grows with ε`);
      prev = plain.sd;
      assert.ok(
        Math.abs(deb.sd - exact.sd) < 0.003,
        `λ ${lambda} ε ${reg}: debiased sd ${deb.sd} vs exact ${exact.sd}`,
      );
      assert.ok(
        Math.abs(plain.mean - exact.mean) < 0.005,
        `λ ${lambda} ε ${reg}: plain mean ${plain.mean} vs ${exact.mean}`,
      );
      assert.ok(
        Math.abs(deb.mean - exact.mean) < 0.002,
        `λ ${lambda} ε ${reg}: debiased mean ${deb.mean} vs ${exact.mean}`,
      );
    }
  }
});

test("debiased takes more iterations than plain IBP for every λ strictly between 0 and 1", () => {
  for (const reg of REGS)
    for (let k = 1; k < 20; k++) {
      const plain = solve(k / 20, reg, false);
      const deb = solve(k / 20, reg, true);
      assert.ok(deb.iterations > plain.iterations, `ε ${reg} λ ${k / 20}: ${deb.iterations} vs ${plain.iterations}`);
    }
});

/** The readouts as the figure shows them: iterations, converged, residual, sd and the exact sd. */
function readouts(lambda: number, reg: number, debiased: boolean): string[] {
  const r = solve(lambda, reg, debiased);
  const sd = stepSd(SUPPORT, r.barycenter).toFixed(3);
  const exact = exactBarycenter(SUPPORT, B1, B2, lambda).sd.toFixed(3);
  return [String(r.iterations), String(r.converged), sci(r.residual, 1), `${sd} (exact ${exact})`];
}

test("the default readouts and the ones after the e2e clicks", () => {
  assert.deepEqual(readouts(DEFAULT_LAMBDA, DEFAULT_REG, false), ["11", "true", "2.1e-6", "0.093 (exact 0.060)"]);
  assert.deepEqual(readouts(DEFAULT_LAMBDA, DEFAULT_REG, true), ["83", "true", "9.7e-6", "0.061 (exact 0.060)"]);
  assert.deepEqual(readouts(0.25, DEFAULT_REG, true), ["63", "true", "8.4e-6", "0.052 (exact 0.050)"]);
  assert.deepEqual(readouts(DEFAULT_LAMBDA, 0.02, false), ["10", "true", "4.6e-7", "0.117 (exact 0.060)"]);
});
