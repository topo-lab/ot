/**
 * Unit tests of the Reproducible directions figure's pure helpers (src/figures/directions-figure.ts).
 * Run by `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  COUNT,
  DIMS,
  ELEVATION,
  EQUATOR_RY,
  PLOT,
  SEED,
  cell,
  cx,
  cy,
  project,
  toRows,
  toView,
  unitError,
} from "../../src/figures/directions-figure.ts";

const close = (a: number, b: number, tol = 1e-12) => Math.abs(a - b) <= tol;

test("settings and rows of a row-major array", () => {
  assert.deepEqual([...DIMS], [2, 3]);
  assert.ok(COUNT.min <= COUNT.default && COUNT.default <= COUNT.max);
  assert.ok(SEED.min <= SEED.default && SEED.default <= SEED.max);
  assert.deepEqual(toRows([1, 2, 3, 4, 5, 6], 3), [
    [1, 2, 3],
    [4, 5, 6],
  ]);
  assert.deepEqual(toRows([1, 2, 3], 2), [[1, 2]]);
});

test("unitError is the largest distance of a row's length from 1", () => {
  assert.equal(
    unitError([
      [1, 0],
      [0, -1],
    ]),
    0,
  );
  assert.ok(
    close(
      unitError([
        [0.6, 0.8, 0],
        [2, 0, 0],
      ]),
      1,
    ),
  );
});

test("project: an orthographic view from above the equator", () => {
  const s = Math.sin(ELEVATION);
  const c = Math.cos(ELEVATION);
  // The north pole is up and tilted away; the point (0, −1, 0) faces the viewer on the equator's front.
  const north = project([0, 0, 1]);
  assert.ok(close(north.y, c) && close(north.depth, s));
  const near = project([0, -1, 0]);
  assert.ok(close(near.y, -s) && close(near.depth, c));
  const far = project([0, 1, 0]);
  assert.ok(far.depth < 0 && close(far.y, EQUATOR_RY));
  // Lengths are kept: the view is a rotation.
  const p = [0.36, -0.48, 0.8];
  const q = project(p);
  assert.ok(close(q.x ** 2 + q.y ** 2 + q.depth ** 2, 1));
});

test("view coordinates and table cells", () => {
  assert.deepEqual(toView(0, 0), { x: cx, y: cy });
  assert.deepEqual(toView(1, 1), { x: cx + PLOT.r, y: cy - PLOT.r });
  assert.equal(cell(0.5), " 0.500000");
  assert.equal(cell(-0.25, 2), "−0.25");
});
