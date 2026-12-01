/**
 * Unit tests of the Gromov–Wasserstein figure's pure helpers (src/figures/gromov-figure.ts).
 * Run by `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  ANGLE,
  N,
  PANEL,
  X_RANGE,
  Y_RANGE,
  REGS,
  SOURCE,
  STRETCH,
  gx,
  gy,
  hueColor,
  labelOffsets,
  largestSender,
  ownCopies,
  polyline,
  rows,
  snapStretch,
  sourceHue,
  target,
  targetHues,
  uniform,
} from "../../src/figures/gromov-figure.ts";

const close = (a: number, b: number, tol = 1e-12) => Math.abs(a - b) <= tol;
const dist = (p: { x: number; y: number }, q: { x: number; y: number }) => Math.hypot(p.x - q.x, p.y - q.y);

test("the source: ten points centred on their mean; settings", () => {
  assert.equal(N, 10);
  assert.ok(
    close(
      SOURCE.reduce((s, p) => s + p.x, 0),
      0,
    ),
  );
  assert.ok(
    close(
      SOURCE.reduce((s, p) => s + p.y, 0),
      0,
    ),
  );
  assert.deepEqual([...REGS], [0.002, 0.005, 0.01, 0.02]);
  assert.deepEqual(uniform(4), [0.25, 0.25, 0.25, 0.25]);
  assert.deepEqual(rows([{ x: 1, y: 2 }]), [[1, 2]]);
});

test("target: at stretch 1 an isometry (a reflection and a rotation); stretch scales one axis", () => {
  const T = target(1);
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) assert.ok(close(dist(T[i]!, T[j]!), dist(SOURCE[i]!, SOURCE[j]!)));
  // Undo the rotation: the stretched copy's x is the source's x times the stretch, its y the source's −y.
  const S = target(1.5);
  const c = Math.cos(-ANGLE);
  const s = Math.sin(-ANGLE);
  S.forEach((p, i) => {
    assert.ok(close(p.x * c - p.y * s, SOURCE[i]!.x * 1.5));
    assert.ok(close(p.x * s + p.y * c, -SOURCE[i]!.y));
  });
});

test("snapStretch keeps the slider's steps and range", () => {
  assert.equal(snapStretch(1.26), 1.25);
  assert.equal(snapStretch(0.4), STRETCH.min);
  assert.equal(snapStretch(9), STRETCH.max);
  assert.equal(snapStretch(1.9), 1.9);
});

test("reading a plan: hues, largest senders and own copies", () => {
  const n = 3;
  // Identity plan: each target gets its own source's hue.
  const id = [1 / 3, 0, 0, 0, 1 / 3, 0, 0, 0, 1 / 3];
  assert.deepEqual(targetHues(id, n, n), [0, 0.5, 1]);
  assert.deepEqual(largestSender(id, n, n), [0, 1, 2]);
  assert.equal(ownCopies(id, n), 3);
  // Swap of the last two; the product plan gives every target the mean hue.
  const swap = [1 / 3, 0, 0, 0, 0, 1 / 3, 0, 1 / 3, 0];
  assert.deepEqual(largestSender(swap, n, n), [0, 2, 1]);
  assert.equal(ownCopies(swap, n), 1);
  const prod = new Array(9).fill(1 / 9);
  for (const h of targetHues(prod, n, n)) assert.ok(close(h, 0.5));
  assert.equal(sourceHue(0), 0);
  assert.equal(sourceHue(N - 1), 1);
});

test("hueColor mixes the theme's hues h0, h1, h2", () => {
  assert.equal(hueColor(0), "color-mix(in oklab, var(--h0) 100%, var(--h1))");
  assert.equal(hueColor(0.5), "color-mix(in oklab, var(--h0) 0%, var(--h1))");
  assert.equal(hueColor(0.75), "color-mix(in oklab, var(--h1) 50%, var(--h2))");
  assert.equal(hueColor(2), "color-mix(in oklab, var(--h1) 0%, var(--h2))");
});

test("panel scales, path and label offsets", () => {
  assert.equal(gx(X_RANGE[0]), PANEL.pad);
  assert.equal(gx(X_RANGE[1]), PANEL.W - PANEL.pad);
  assert.equal(gy(Y_RANGE[1]), PANEL.pad);
  // One scale on both axes.
  assert.ok(close(gx(1) - gx(0), gy(0) - gy(1), 1e-9));
  assert.ok(Math.abs(gy(Y_RANGE[0]) - (PANEL.H - PANEL.pad)) < 1);
  assert.match(polyline(SOURCE), /^M[\d.]+,[\d.]+(L[\d.]+,[\d.]+){9}$/);
  for (const o of labelOffsets(SOURCE)) assert.ok(close(Math.hypot(o.dx, o.dy), 13, 1e-9));
  // A horizontal segment above its centroid: labels go up (negative y in the view box).
  const off = labelOffsets([
    { x: 0, y: 1 },
    { x: 1, y: 1 },
    { x: 0.5, y: -2 },
  ]);
  assert.ok(off[0]!.dy < 0);
});
