/**
 * Unit tests of the Exact OT figure's pure helpers (src/figures/exact-ot-figure.ts) and of the helpers every
 * figure shares (src/figures/live-figure.ts, src/figures/plot.ts). Run by `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  INITIAL_X,
  INITIAL_Y,
  METRICS,
  PLANE,
  WEIGHTS,
  cellOpacity,
  cellSize,
  clampPt,
  clonePoints,
  flowWidth,
  flows,
  metricOptions,
  nearest,
  px,
  py,
  rows,
  visibleFlow,
  weightRadius,
} from "../../src/figures/exact-ot-figure.ts";
import { computeLabel, errorMessage, formatMs, shouldAutoRun, statusText } from "../../src/figures/live-figure.ts";
import { clamp, fixed, linear, logPosition, logValue, rng, round, sci, ticks } from "../../src/figures/plot.ts";

test("default clouds: five points each inside the unit square; both weight sets sum to 1", () => {
  assert.equal(INITIAL_X.length, 5);
  assert.equal(INITIAL_Y.length, 5);
  for (const p of [...INITIAL_X, ...INITIAL_Y]) assert.ok(p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1);
  for (const w of Object.values(WEIGHTS)) {
    assert.equal(w.a.length, 5);
    assert.equal(w.b.length, 5);
    assert.ok(Math.abs(w.a.reduce((s, v) => s + v, 0) - 1) < 1e-12);
    assert.ok(Math.abs(w.b.reduce((s, v) => s + v, 0) - 1) < 1e-12);
  }
  assert.deepEqual(
    rows(INITIAL_X.slice(0, 2)),
    INITIAL_X.slice(0, 2).map((p) => [p.x, p.y]),
  );
  const copy = clonePoints(INITIAL_X);
  copy[0]!.x = 9;
  assert.notEqual(INITIAL_X[0]!.x, 9);
});

test("metrics: the three options passed to pairwiseCost", () => {
  assert.deepEqual(
    METRICS.map((m) => m.id),
    ["sqeuclidean", "euclidean", "cityblock"],
  );
  assert.deepEqual(metricOptions("sqeuclidean"), { metric: "sqeuclidean" });
  assert.deepEqual(metricOptions("euclidean"), { metric: "euclidean" });
  assert.deepEqual(metricOptions("cityblock"), { metric: "minkowski", p: 1 });
});

test("clampPt rounds to 0.01 and keeps the unit square", () => {
  assert.deepEqual(clampPt(0.123, 0.987), { x: 0.12, y: 0.99 });
  assert.deepEqual(clampPt(-1, 2), { x: 0, y: 1 });
});

test("flows read emd's flat support i·m + j with its masses", () => {
  assert.deepEqual(flows(new Uint32Array([0, 6, 12]), new Float64Array([0.5, 0.25, 0.25]), 5), [
    { i: 0, j: 0, mass: 0.5 },
    { i: 1, j: 1, mass: 0.25 },
    { i: 2, j: 2, mass: 0.25 },
  ]);
  assert.deepEqual(flows([], [], 3), []);
});

test("mark sizes: flow width and point radius scale with mass; tiny entries are not drawn", () => {
  assert.ok(Math.abs(flowWidth(0.2, 1, 5) - 3) < 1e-12);
  assert.ok(Math.abs(flowWidth(0.4, 1, 5) - 6) < 1e-12);
  assert.equal(visibleFlow(4.4e-16, 1, 5), false);
  assert.equal(visibleFlow(0.05, 1, 5), true);
  assert.equal(weightRadius(0.2, 1, 5), 7);
  assert.ok(Math.abs(weightRadius(0.8, 1, 5) - 14) < 1e-12);
});

test("cellOpacity spans 0.04 to 0.4 over [min, max], constant when the matrix is constant", () => {
  assert.equal(cellOpacity(0, 0, 2), 0.04);
  assert.ok(Math.abs(cellOpacity(2, 0, 2) - 0.4) < 1e-12);
  assert.equal(cellOpacity(1, 1, 1), 0.04);
  const c = cellSize(5, 5);
  assert.ok(c.w > 0 && c.h > 0);
});

test("scales map the unit square onto the panel and invert; nearest finds a point within its radius", () => {
  assert.equal(px(0), PLANE.pad);
  assert.equal(px(1), PLANE.W - PLANE.pad);
  assert.equal(py(0), PLANE.H - PLANE.pad);
  assert.ok(Math.abs(px.invert(px(0.37)) - 0.37) < 1e-12);
  assert.ok(Math.abs(py.invert(py(0.81)) - 0.81) < 1e-12);
  const p = INITIAL_Y[2]!;
  assert.deepEqual(nearest(INITIAL_X, INITIAL_Y, px(p.x) + 3, py(p.y)), { side: "y", index: 2 });
  assert.equal(nearest(INITIAL_X, INITIAL_Y, -100, -100), null);
});

test("live-figure: status lines, button labels and the auto-run rule", () => {
  assert.equal(formatMs(0.123), "Computed in this browser in 0.12 ms.");
  assert.equal(formatMs(12.34), "Computed in this browser in 12.3 ms.");
  assert.equal(statusText("running", null), "Computing…");
  assert.equal(statusText("done", 2), "Computed in this browser in 2.0 ms.");
  assert.equal(statusText("error", null, "RangeError: x"), "RangeError: x");
  assert.match(statusText("idle", null), /loads the WebAssembly module/);
  const labels = { idle: "A", running: "B", done: "C" };
  assert.equal(computeLabel("idle", labels), "A");
  assert.equal(computeLabel("running", labels), "B");
  assert.equal(computeLabel("done", labels), "C");
  assert.equal(computeLabel("error", labels), "C");
  assert.equal(shouldAutoRun("auto", false, false), true);
  assert.equal(shouldAutoRun("auto", true, false), false);
  assert.equal(shouldAutoRun("auto", false, true), false);
  assert.equal(shouldAutoRun("manual", false, false), false);
  assert.equal(errorMessage(new RangeError("bad")), "RangeError: bad");
  assert.equal(errorMessage("plain"), "plain");
});

test("plot helpers: linear, ticks, fixed, sci, clamp, round, log sliders, seeded rng", () => {
  const s = linear([0, 10], [100, 0]);
  assert.equal(s(0), 100);
  assert.equal(s(10), 0);
  assert.equal(s.invert(50), 5);
  assert.deepEqual(ticks(0, 1, 4), [0, 0.25, 0.5, 0.75, 1]);
  assert.equal(fixed(Infinity), "∞");
  assert.equal(fixed(-Infinity), "−∞");
  assert.equal(fixed(1.23456, 2), "1.23");
  assert.equal(sci(1.2e-7), "1.20e-7");
  assert.equal(sci(0), "0");
  assert.equal(sci(12345, 1), "1.2e4");
  assert.equal(clamp(5, 0, 1), 1);
  assert.equal(round(0.126), 0.13);
  assert.ok(Math.abs(logValue(0.5, 0.01, 1) - 0.1) < 1e-12);
  assert.ok(Math.abs(logPosition(0.1, 0.01, 1) - 0.5) < 1e-12);
  const a = rng(7);
  const b = rng(7);
  const xs = Array.from({ length: 5 }, a);
  assert.deepEqual(xs, Array.from({ length: 5 }, b));
  for (const x of xs) assert.ok(x >= 0 && x < 1);
});
