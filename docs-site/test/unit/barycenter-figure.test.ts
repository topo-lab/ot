/**
 * Unit tests of the Barycenters figure's pure helpers (src/figures/barycenter-figure.ts).
 * Run by `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  B1,
  B2,
  N,
  PLOT,
  REGS,
  SUPPORT,
  Y_MAX,
  areaPath,
  bump,
  plotScales,
  curvePath,
  exactBarycenter,
  histograms,
  moments,
  onGrid,
  stepSd,
  supportRows,
  weights,
} from "../../src/figures/barycenter-figure.ts";

const close = (a: number, b: number, tol = 1e-12) => Math.abs(a - b) <= tol;

test("support, inputs and the arguments for barycenter", () => {
  assert.equal(SUPPORT.length, N);
  assert.equal(SUPPORT[0], 0);
  assert.equal(SUPPORT[N - 1], 1);
  assert.equal(histograms().length, 2 * N);
  assert.deepEqual(Array.from(histograms().subarray(0, N)), [...B1]);
  assert.deepEqual(supportRows([0, 0.5]), [[0], [0.5]]);
  assert.deepEqual(weights(0.25), [0.75, 0.25]);
  assert.deepEqual([...REGS], [0.002, 0.005, 0.01, 0.02]);
  for (const h of [B1, B2, bump(0.5, 0.1)])
    assert.ok(
      close(
        h.reduce((s, v) => s + v, 0),
        1,
      ),
    );
  assert.ok(Math.max(...B1) < Y_MAX && Math.max(...B2) < Y_MAX);
});

test("moments of a two-point histogram; stepSd adds the cell's Δ²/12", () => {
  const m = moments([0, 1], [0.5, 0.5]);
  assert.ok(close(m.mass, 1));
  assert.ok(close(m.mean, 0.5));
  assert.ok(close(m.sd, 0.5));
  assert.ok(close(stepSd([0, 1], [0.5, 0.5]), Math.sqrt(0.25 + 1 / 12)));
});

test("exactBarycenter: the endpoints are the inputs; a shifted copy moves by λ times the shift", () => {
  for (const [lambda, h] of [
    [0, B1],
    [1, B2],
  ] as const) {
    const e = exactBarycenter(SUPPORT, B1, B2, lambda);
    assert.ok(close(e.mean, moments(SUPPORT, h).mean, 1e-12));
    assert.ok(close(e.sd, stepSd(SUPPORT, h), 1e-9));
    assert.ok(
      close(
        e.pieces.reduce((s, p) => s + p.m, 0),
        1,
        1e-12,
      ),
    );
  }
  const xs = Array.from({ length: 11 }, (_, i) => i / 10);
  const a = [0, 0.25, 0.5, 0.25, 0, 0, 0, 0, 0, 0, 0];
  const b = [0, 0, 0, 0, 0, 0.25, 0.5, 0.25, 0, 0, 0];
  const g = exactBarycenter(xs, a, b, 0.5);
  assert.ok(close(g.mean, 0.4));
  assert.ok(close(g.sd, stepSd(xs, a)));
  // Two cells of width 0.1 at 0 and 1 with λ = 0.3: one even piece over [0.25, 0.35].
  const p = exactBarycenter([0, 1], [1, 0], [0, 1], 0.3);
  assert.equal(p.pieces.length, 1);
  assert.ok(close(p.pieces[0]!.z0, -0.5 + 0.3) && close(p.pieces[0]!.z1, 0.5 + 0.3));
  assert.ok(close(p.mean, 0.3));
});

test("onGrid puts each piece's mass in the cells it covers, keeping mass and mean", () => {
  const e = exactBarycenter(SUPPORT, B1, B2, 0.4);
  const h = onGrid(SUPPORT, e.pieces);
  const m = moments(SUPPORT, h);
  assert.ok(close(m.mass, 1, 1e-12));
  assert.ok(close(m.mean, e.mean, 1e-3));
  assert.deepEqual(onGrid([0, 1, 2], [{ z0: 0.5, z1: 1.5, m: 1 }]), [0, 1, 0]);
  assert.deepEqual(onGrid([0, 1, 2], [{ z0: 0, z1: 1, m: 1 }]), [0.5, 0.5, 0]);
});

test("plot scales follow the plot's width; paths", () => {
  const s = plotScales(500);
  assert.equal(s.bx(0), PLOT.l);
  assert.equal(s.bx(1), 500 - PLOT.r);
  assert.equal(s.by(0), PLOT.H - PLOT.b);
  assert.equal(s.by(Y_MAX), PLOT.t);
  const { bx, by } = s;
  assert.equal(
    curvePath(s, [0, 1], [0, Y_MAX * 2]),
    `M${bx(0).toFixed(1)},${by(0).toFixed(1)}L${bx(1).toFixed(1)},${by(Y_MAX).toFixed(1)}`,
  );
  assert.match(areaPath(s, [0, 1], [0, 0.1]), /Z$/);
});
