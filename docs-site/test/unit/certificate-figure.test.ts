/**
 * Unit tests of the certificate figure's pure helpers (src/figures/certificate-figure.ts). Run by
 * `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  CYCLE,
  DELTA,
  PLOT,
  PROBLEM,
  TOLS,
  crossing,
  cycleEntries,
  decadeLabel,
  deltaAt,
  logY,
  perturb,
  planCost,
  plotY,
  quantities,
  reasonNumbers,
  reducedCosts,
  reducedOpacity,
} from "../../src/figures/certificate-figure.ts";
import { polyline } from "../../src/figures/svg-path.ts";

test("the problem: five by five with unequal weights of equal total; three tolerances", () => {
  assert.equal(PROBLEM.X.length, 5);
  assert.equal(PROBLEM.Y.length, 5);
  const sa = PROBLEM.a.reduce((s, v) => s + v, 0);
  const sb = PROBLEM.b.reduce((s, v) => s + v, 0);
  assert.ok(Math.abs(sa - sb) < 1e-12);
  assert.deepEqual([...TOLS], [1e-9, 1e-6, 1e-3]);
});

test("the δ slider spans 1e-12 to 1e-1 a tenth of a decade apart; its default is 1e-8", () => {
  assert.ok(Math.abs(deltaAt(0) - 1e-12) < 1e-24);
  assert.ok(Math.abs(deltaAt(DELTA.steps) - 1e-1) < 1e-14);
  assert.ok(Math.abs(deltaAt(DELTA.initial) / 1e-8 - 1) < 1e-12);
  assert.ok(Math.abs(deltaAt(1) / deltaAt(0) - 10 ** 0.1) < 1e-9);
});

test("the cycle's entries and a perturbation keep every row and column sum", () => {
  const m = 3;
  const c = { i: 0, j: 2, k: 1, l: 0 };
  assert.deepEqual(cycleEntries(c, m), [
    { index: 2, sign: -1 },
    { index: 3, sign: -1 },
    { index: 0, sign: 1 },
    { index: 5, sign: 1 },
  ]);
  const plan = [0, 0, 0.5, 0.5, 0, 0];
  const p = perturb(plan, m, c, 0.125);
  assert.deepEqual(Array.from(p), [0.125, 0, 0.375, 0.375, 0, 0.125]);
  assert.deepEqual(plan, [0, 0, 0.5, 0.5, 0, 0], "the input is not changed");
  for (let i = 0; i < 2; i++) assert.equal(p[i * m]! + p[i * m + 1]! + p[i * m + 2]!, 0.5);
  for (let j = 0; j < m; j++) assert.equal(p[j]! + p[m + j]!, plan[j]! + plan[m + j]!);
  assert.equal(CYCLE.i !== CYCLE.k && CYCLE.j !== CYCLE.l, true);
});

test("quantities: S, G and V as the guide defines them, on a 2 × 2 example", () => {
  // M = [[0, 1], [1, 0]], plan [[0.5, 0], [0, 0.5]], u = v = 0: R = M, G = 0, S = 0, cost = 0.
  const M = [0, 1, 1, 0];
  const id = quantities([0.5, 0, 0, 0.5], M, [0, 0], [0, 0], 1e-9);
  assert.deepEqual(id, { S: 0, G: 0, V: 0, cost: 0 });
  // The anti-diagonal plan: S = G = cost = 1.
  const anti = quantities([0, 0.5, 0.5, 0], M, [0, 0], [0, 0], 1e-9);
  assert.deepEqual(anti, { S: 1, G: 1, V: 0, cost: 1 });
  // u = [1, 1]: R = [[-1, 0], [0, -1]], dual infeasible on the diagonal. min(r, c) = 0.5 there.
  const inf = quantities([0, 0.5, 0.5, 0], M, [1, 1], [0, 0], 0);
  assert.equal(inf.G, 0);
  assert.equal(inf.V, 0.5 * 1 + 0.5 * 1);
  assert.deepEqual(Array.from(reducedCosts(M, [1, 1], [0, 0])), [-1, 0, 0, -1]);
  assert.equal(planCost([0, 0.5, 0.5, 0], M), 1);
});

test("crossing solves δ·rise = tol·(S₀ + δ·rise)", () => {
  const d = crossing(1e-6, 0.3, 0.25);
  assert.ok(Math.abs(d * 0.25 - 1e-6 * (0.3 + d * 0.25)) < 1e-20);
});

test("reasonNumbers reads the duality-gap reason and nothing else", () => {
  assert.deepEqual(reasonNumbers("duality gap: slackness 2.64e-8 + violations 0e+0 > tol·S = 3.02e-10"), {
    G: 2.64e-8,
    V: 0,
    bound: 3.02e-10,
  });
  assert.deepEqual(
    reasonNumbers("dual infeasible at (0,1): M − u − v = -1e+0; slackness 1e-3 + violations 5e-1 > tol·S = 1e-9"),
    { G: 1e-3, V: 0.5, bound: 1e-9 },
  );
  assert.equal(reasonNumbers("negative plan entry at (0,4)"), null);
  assert.equal(reasonNumbers(""), null);
});

test("plot geometry: decades, the floor for zero, labels, paths, cell opacity", () => {
  assert.equal(logY(1), plotY(0));
  assert.equal(logY(1e-14), plotY(PLOT.yLo));
  assert.equal(logY(0), plotY(PLOT.yLo));
  assert.equal(logY(1e-30), plotY(PLOT.yLo));
  assert.equal(logY(10), plotY(PLOT.yHi));
  assert.equal(decadeLabel(-9), "1e-9");
  assert.equal(decadeLabel(0), "1");
  assert.equal(polyline([{ x: 1, y: 2 }, { x: 3.456, y: 4 }]), "M1.00,2.00L3.46,4.00");
  assert.equal(reducedOpacity(0, 1), 0.03);
  assert.ok(Math.abs(reducedOpacity(1, 1) - 0.4) < 1e-12);
  assert.equal(reducedOpacity(-1e-17, 1), 0.03);
  assert.equal(reducedOpacity(0.5, 0), 0.03);
});
