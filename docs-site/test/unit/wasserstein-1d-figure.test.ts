/**
 * Unit tests of the 1-D Wasserstein figure's pure helpers (src/figures/wasserstein-1d-figure.ts).
 * Run by `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  CURVE,
  INITIAL_X,
  INITIAL_Y,
  LINE,
  PS,
  SHIFT,
  SWEEP_COUNT,
  clampValue,
  couplingCost,
  cx,
  cy,
  lx,
  mean,
  monotoneCoupling,
  nearestValue,
  niceMax,
  pathOf,
  pieceWidth,
  shifted,
  sweep,
} from "../../src/figures/wasserstein-1d-figure.ts";

const close = (a: number, b: number, tol = 1e-12) => assert.ok(Math.abs(a - b) <= tol, `${a} vs ${b}`);

test("defaults: five values of x and four of y in [0, 1]; p is 1 or 2", () => {
  assert.equal(INITIAL_X.length, 5);
  assert.equal(INITIAL_Y.length, 4);
  for (const v of [...INITIAL_X, ...INITIAL_Y]) assert.ok(v >= 0 && v <= 1);
  assert.deepEqual([...PS], [1, 2]);
});

test("sweep: 101 shifts from −0.5 to 0.5 on the slider's 0.01 grid, 0 included", () => {
  const ts = sweep();
  assert.equal(ts.length, SWEEP_COUNT);
  assert.equal(ts[0], SHIFT.min);
  assert.equal(ts.at(-1), SHIFT.max);
  assert.ok(ts.includes(0));
  for (const t of ts) close(Math.round(t * 100) / 100, t);
  assert.deepEqual(shifted([0, 0.5], 0.25), [0.25, 0.75]);
});

test("clampValue rounds to 0.01 and keeps [0, 1]", () => {
  assert.equal(clampValue(0.123), 0.12);
  assert.equal(clampValue(-0.3), 0);
  assert.equal(clampValue(1.7), 1);
});

test("monotone coupling of equal sizes pairs the sorted values", () => {
  const c = monotoneCoupling([0.3, 0.1, 0.2], [5, 7, 6]);
  assert.deepEqual(
    c.map((p) => [p.i, p.j]),
    [
      [1, 0],
      [2, 2],
      [0, 1],
    ],
  );
  for (const p of c) close(p.mass, 1 / 3, 1e-15);
});

test("monotone coupling of unequal sizes splits mass and keeps both marginals", () => {
  const c = monotoneCoupling([0, 1, 2], [0.5, 1.5]);
  assert.deepEqual(
    c.map((p) => [p.i, p.j]),
    [
      [0, 0],
      [1, 0],
      [1, 1],
      [2, 1],
    ],
  );
  close(c[1]!.mass, 1 / 6, 1e-15);
  // the guide's example: W_1^1 = 0.5 and W_2^2 = 0.25
  close(couplingCost(c, [0, 1, 2], [0.5, 1.5], 1), 0.5);
  close(couplingCost(c, [0, 1, 2], [0.5, 1.5], 2), 0.25);
  const d = monotoneCoupling(INITIAL_X, INITIAL_Y);
  const rows = INITIAL_X.map((_, i) => d.filter((p) => p.i === i).reduce((s, p) => s + p.mass, 0));
  const cols = INITIAL_Y.map((_, j) => d.filter((p) => p.j === j).reduce((s, p) => s + p.mass, 0));
  rows.forEach((s) => close(s, 1 / 5, 1e-15));
  cols.forEach((s) => close(s, 1 / 4, 1e-15));
  assert.equal(d.length, 8);
});

test("monotone coupling with weights normalises them", () => {
  const c = monotoneCoupling([0, 1], [0, 1], [3, 1], [1, 1]);
  close(c.reduce((s, p) => s + p.mass, 0), 1, 1e-15);
  close(couplingCost(c, [0, 1], [0, 1], 1), 0.25);
});

test("mean, niceMax, pieceWidth", () => {
  close(mean([1, 2, 3, 6]), 3);
  assert.equal(niceMax(0.761), 1);
  assert.equal(niceMax(0.0062), 0.01);
  assert.equal(niceMax(0.3), 0.5);
  assert.equal(niceMax(0.18), 0.2);
  assert.equal(niceMax(0), 1);
  close(pieceWidth(0.2), 3);
});

test("scales and path: the lines span the panel; the curve's axes map t and W", () => {
  assert.equal(lx(-0.5), LINE.pad);
  assert.equal(lx(1.5), LINE.W - LINE.pad);
  assert.equal(cx(SHIFT.min), CURVE.left);
  assert.equal(cx(SHIFT.max), CURVE.W - CURVE.right);
  const sy = cy(1);
  assert.equal(sy(0), CURVE.H - CURVE.bottom);
  assert.equal(sy(1), CURVE.top);
  assert.equal(pathOf([0, 1], [0, 1], (v) => v, (v) => 2 * v), "M0.00,0.00L1.00,2.00");
});

test("nearestValue grabs the nearest value on the nearer line, within 18 px", () => {
  assert.deepEqual(nearestValue(INITIAL_X, INITIAL_Y, 0, lx(INITIAL_X[2]!) + 4, LINE.top + 3), { side: "x", index: 2 });
  assert.deepEqual(nearestValue(INITIAL_X, INITIAL_Y, 0.1, lx(INITIAL_Y[1]! + 0.1), LINE.bottom), { side: "y", index: 1 });
  assert.equal(nearestValue(INITIAL_X, INITIAL_Y, 0, lx(1.4), LINE.top), null);
});
