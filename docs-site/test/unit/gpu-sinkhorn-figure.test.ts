/**
 * Unit tests of the WebGPU Sinkhorn figure's pure helpers (src/figures/gpu-sinkhorn-figure.ts).
 * Run by `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_STEP,
  EPS,
  N,
  PLANE,
  WEIGHTS,
  X,
  Y,
  barycentricMap,
  disc,
  epsAt,
  pickSolver,
  planTotals,
  px,
  py,
  ring,
  rows,
  solveOptions,
  spread,
} from "../../src/figures/gpu-sinkhorn-figure.ts";

test("clouds: 256 points in a disc and 256 in a ring, inside the drawn window; uniform weights", () => {
  assert.equal(X.length, N);
  assert.equal(Y.length, N);
  for (const p of X) assert.ok(Math.hypot(p.x - 0.3, p.y - 0.5) <= 0.16 + 1e-12);
  for (const p of Y) {
    const r = Math.hypot(p.x - 0.7, p.y - 0.5);
    assert.ok(r >= 0.14 - 1e-12 && r <= 0.22 + 1e-12);
  }
  for (const p of [...X, ...Y]) {
    assert.ok(px(p.x) >= PLANE.pad && px(p.x) <= PLANE.W - PLANE.pad);
    assert.ok(py(p.y) >= PLANE.pad && py(p.y) <= PLANE.H - PLANE.pad);
  }
  assert.equal(WEIGHTS.length, N);
  assert.ok(Math.abs(WEIGHTS.reduce((s, w) => s + w, 0) - 1) < 1e-12);
  assert.deepEqual(disc(1, 3, 0, 0, 1), disc(1, 3, 0, 0, 1));
  assert.equal(ring(2, 5, 0, 0, 0.5, 1).length, 5);
  assert.deepEqual(rows([{ x: 1, y: 2 }]), [[1, 2]]);
});

test("ε slider: 0.001 at step 0, 0.01 at the default step 20, 0.1 at 40, 0.5 at the last step", () => {
  assert.equal(epsAt(0), 0.001);
  assert.equal(DEFAULT_STEP, 20);
  assert.equal(epsAt(DEFAULT_STEP), 0.01);
  assert.equal(epsAt(40), 0.1);
  assert.equal(epsAt(EPS.steps), 0.5);
  for (let s = 1; s <= EPS.steps; s++) assert.ok(epsAt(s) > epsAt(s - 1));
  assert.deepEqual(solveOptions(0.05), { reg: 0.05, tol: 1e-4, maxIter: 1000 });
});

test("barycentric map, plan totals and spread", () => {
  // two sources, two targets; row 0 all on target 1, row 1 split evenly
  const P = [0, 0.5, 0.25, 0.25];
  const T = barycentricMap(P, 2, 2, [
    { x: 0, y: 0 },
    { x: 2, y: 4 },
  ]);
  assert.deepEqual(T, [
    { x: 2, y: 4 },
    { x: 1, y: 2 },
  ]);
  assert.deepEqual(planTotals(P, [1, 2, 3, 4]), { mass: 1, cost: 0 * 1 + 0.5 * 2 + 0.25 * 3 + 0.25 * 4 });
  assert.equal(
    spread([
      { x: -1, y: 0 },
      { x: 1, y: 0 },
    ]),
    1,
  );
});

test("pickSolver: no navigator.gpu, a rejected create(), or WebGPU", () => {
  assert.equal(pickSolver(false, false), "cpu-no-gpu");
  assert.equal(pickSolver(true, false), "cpu-no-adapter");
  assert.equal(pickSolver(true, true), "webgpu");
});
