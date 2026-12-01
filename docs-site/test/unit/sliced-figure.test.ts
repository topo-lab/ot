/**
 * Unit tests of the sliced Wasserstein figure's pure helpers (src/figures/sliced-figure.ts).
 * Run by `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  COUNTS,
  MAX_COUNT,
  PLANE,
  PLOT,
  SEEDS,
  X,
  Y,
  axisRange,
  axisTicks,
  cloud,
  countX,
  evenDirections,
  ky,
  px,
  py,
  rows,
  spokeOpacity,
} from "../../src/figures/sliced-figure.ts";

test("clouds: ten points each in the unit square, reproducible", () => {
  assert.equal(X.length, 10);
  assert.equal(Y.length, 10);
  for (const p of [...X, ...Y]) assert.ok(p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1);
  assert.deepEqual(cloud(3, 10, 0.34, 0.6, 0.24, 0.1), X);
  assert.deepEqual(rows(X.slice(0, 1)), [[X[0]!.x, X[0]!.y]]);
});

test("counts: the powers of two from 1 to 256; seeds 1 to 32", () => {
  assert.deepEqual([...COUNTS], [1, 2, 4, 8, 16, 32, 64, 128, 256]);
  assert.equal(MAX_COUNT, 256);
  assert.deepEqual(SEEDS, { min: 1, max: 32 });
});

test("evenDirections: unit vectors at π(k + ½)/count", () => {
  const d = evenDirections(4);
  assert.equal(d.length, 8);
  for (let k = 0; k < 4; k++) {
    assert.ok(Math.abs(Math.hypot(d[2 * k]!, d[2 * k + 1]!) - 1) < 1e-15);
    assert.ok(Math.abs(Math.atan2(d[2 * k + 1]!, d[2 * k]!) - (Math.PI * (k + 0.5)) / 4) < 1e-15);
  }
});

test("spokeOpacity falls as 0.7/√count, not below 0.05", () => {
  assert.equal(spokeOpacity(1), 0.7);
  assert.ok(Math.abs(spokeOpacity(4) - 0.35) < 1e-15);
  assert.equal(spokeOpacity(256), 0.05);
});

test("axes: range on a 0.05 grid, ticks every 0.05 or 0.1; the count axis is log2", () => {
  const [lo, hi] = axisRange([0.177, 0.365, 0.3017]);
  assert.ok(Math.abs(lo - 0.15) < 1e-12 && Math.abs(hi - 0.4) < 1e-12);
  assert.deepEqual(axisTicks(lo, hi), [0.15, 0.2, 0.25, 0.3, 0.35, 0.4]);
  assert.deepEqual(axisTicks(0, 0.35), [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35]);
  assert.deepEqual(axisTicks(0, 0.4), [0, 0.1, 0.2, 0.3, 0.4]);
  assert.deepEqual(axisRange([0.2, 0.2]), [0.2, 0.25]);
  assert.equal(countX(1), PLOT.left);
  assert.equal(countX(256), PLOT.W - PLOT.right);
  assert.ok(Math.abs(countX(16) - (PLOT.left + PLOT.W - PLOT.right) / 2) < 1e-12);
  const sy = ky(0, 1);
  assert.equal(sy(0), PLOT.H - PLOT.bottom);
  assert.equal(px(0), PLANE.pad);
  assert.equal(py(1), PLANE.pad);
});
