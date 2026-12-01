/**
 * Integration test of the 1-D Wasserstein figure: the figure's inputs (src/figures/wasserstein-1d-figure.ts)
 * through the vendored @topolab/ot. wasserstein1d is checked against the monotone coupling the figure draws
 * (its cost) and against exact OT by emd on the 1-D cost matrix; the caption's statements about the curve
 * (the p = 2 parabola and its minimum, p = 1 convex and piecewise linear) are checked on the sweep; the
 * readouts the e2e test expects are pinned. Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as ot from "@topolab/ot";
import {
  INITIAL_X,
  INITIAL_Y,
  clampValue,
  couplingCost,
  mean,
  monotoneCoupling,
  pieceWidth,
  shifted,
  sweep,
} from "../../src/figures/wasserstein-1d-figure.ts";
import { rng } from "../../src/figures/plot.ts";

await ot.load();

const TS = sweep();
const w = (x: readonly number[], y: readonly number[], p: number) => ot.wasserstein1d(x as number[], y as number[], { p });

/** Exact OT on the line by emd, uniform weights, cost |x − y|^p: an algorithm independent of the quantile merge. */
function emdValue(x: readonly number[], y: readonly number[], p: number): number {
  const M = new Float64Array(x.length * y.length);
  x.forEach((a, i) => y.forEach((b, j) => (M[i * y.length + j] = Math.abs(a - b) ** p)));
  return ot.emd(
    x.map(() => 1 / x.length),
    y.map(() => 1 / y.length),
    M,
  ).cost;
}

/** The states the figure can show: the default, shifted, dragged, and random samples. */
function states(): [number[], number[], number][] {
  const out: [number[], number[], number][] = [[[...INITIAL_X], [...INITIAL_Y], 0]];
  for (const t of [-0.5, -0.26, 0.13, 0.5]) out.push([[...INITIAL_X], [...INITIAL_Y], t]);
  const x = [...INITIAL_X];
  x[4] = 0.95;
  out.push([x, [...INITIAL_Y], 0.2]);
  const g = rng(5);
  for (let k = 0; k < 20; k++) {
    const n = 1 + Math.floor(g() * 7);
    const m = 1 + Math.floor(g() * 7);
    out.push([Array.from({ length: n }, () => clampValue(g())), Array.from({ length: m }, () => clampValue(g())), Math.round((g() - 0.5) * 100) / 100]);
  }
  return out;
}

test("the drawn coupling's cost equals wasserstein1d, and both equal exact OT by emd", () => {
  for (const [x, y, t] of states())
    for (const p of [1, 2]) {
      const ys = shifted(y, t);
      const v = w(x, ys, p);
      const c = couplingCost(monotoneCoupling(x, ys), x, ys, p);
      assert.ok(Math.abs(c - v) <= 1e-12, `coupling ${c} vs wasserstein1d ${v}`);
      const e = emdValue(x, ys, p);
      assert.ok(Math.abs(e - v) <= 1e-12, `emd ${e} vs wasserstein1d ${v}`);
    }
});

test("caption: a shift keeps the coupling; p = 2 gives the parabola W(t*) + (t − t*)², t* = mean x − mean y", () => {
  for (const [x, y] of states()) {
    const pairs = (t: number) => monotoneCoupling(x, shifted(y, t)).map((c) => `${c.i}-${c.j}`).join(",");
    assert.equal(pairs(-0.5), pairs(0.5));
    const tStar = mean(x) - mean(y);
    const wStar = w(x, shifted(y, tStar), 2);
    for (const t of TS) {
      const v = w(x, shifted(y, t), 2);
      assert.ok(Math.abs(v - (wStar + (t - tStar) ** 2)) <= 1e-12, `t ${t}: ${v}`);
      assert.ok(v >= wStar - 1e-15);
    }
  }
  const tStar = mean(INITIAL_X) - mean(INITIAL_Y);
  assert.equal(tStar.toFixed(3), "-0.261");
});

test("caption: for p = 1 the curve is convex and piecewise linear, with kinks only at t = x_i − y_j of coupled pairs", () => {
  for (const [x, y] of states()) {
    const ws = TS.map((t) => w(x, shifted(y, t), 1));
    const kinks = monotoneCoupling(x, y).map((c) => x[c.i]! - y[c.j]!);
    for (let k = 1; k < TS.length - 1; k++) {
      const d2 = ws[k - 1]! - 2 * ws[k]! + ws[k + 1]!;
      assert.ok(d2 >= -1e-12, `convex at t = ${TS[k]}: ${d2}`);
      const lo = TS[k - 1]!;
      const hi = TS[k + 1]!;
      if (!kinks.some((s) => s > lo - 1e-9 && s < hi + 1e-9)) assert.ok(Math.abs(d2) <= 1e-12, `linear at t = ${TS[k]}: ${d2}`);
    }
  }
});

test("the default readouts and the e2e expectations", () => {
  assert.equal(w(INITIAL_X, INITIAL_Y, 1).toFixed(4), "0.2610");
  assert.equal(w(INITIAL_X, INITIAL_Y, 2).toFixed(4), "0.0743");
  assert.equal(Math.sqrt(w(INITIAL_X, INITIAL_Y, 2)).toFixed(4), "0.2727");
  assert.equal(w(INITIAL_X, shifted(INITIAL_Y, -0.26), 2).toFixed(4), "0.0062");
  assert.equal(w(INITIAL_X, shifted(INITIAL_Y, 0.1), 1).toFixed(4), "0.3610");
  // x value 1 moved right three times by the arrow key (0.08 → 0.11)
  const x = [...INITIAL_X];
  x[0] = clampValue(0.08 + 0.01 + 0.01 + 0.01);
  assert.equal(x[0], 0.11);
  assert.equal(w(x, INITIAL_Y, 1).toFixed(4), "0.2550");
  // the coupling of the default has eight pieces, each drawn (width at least 0.2 px)
  const pieces = monotoneCoupling(INITIAL_X, INITIAL_Y);
  assert.equal(pieces.filter((c) => pieceWidth(c.mass) >= 0.2).length, 8);
});

test("one computation of the figure (the value and the 101-point curve) takes well under 50 ms", () => {
  for (const p of [1, 2]) w(INITIAL_X, INITIAL_Y, p); // warm
  let worst = 0;
  for (let r = 0; r < 5; r++) {
    const t0 = performance.now();
    w(INITIAL_X, INITIAL_Y, 2);
    for (const t of TS) w(INITIAL_X, shifted(INITIAL_Y, t), 2);
    monotoneCoupling(INITIAL_X, INITIAL_Y);
    worst = Math.max(worst, performance.now() - t0);
  }
  assert.ok(worst < 50, `${worst} ms`);
});
