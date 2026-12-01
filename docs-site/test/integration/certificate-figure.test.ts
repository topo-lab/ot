/**
 * Integration test of the certificate figure: its problem and 2-cycle (src/figures/certificate-figure.ts)
 * through the vendored @topolab/ot. emdVerify's verdict is checked against the guide's conditions
 * evaluated here (S, G, V from the formulas), at every slider position and tolerance; the reason's numbers
 * against the same quantities; and the caption's statements (marginals kept, V = 0, G = δ·(R_12 + R_35),
 * the crossing) and the numbers the figure shows by default and after the e2e test's clicks.
 * Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as ot from "@topolab/ot";
import {
  CYCLE,
  DELTA,
  PROBLEM,
  TOLS,
  crossing,
  cycleEntries,
  deltaAt,
  perturb,
  quantities,
  reasonNumbers,
  reducedCosts,
} from "../../src/figures/certificate-figure.ts";
import { rows } from "../../src/figures/exact-ot-figure.ts";
import { fixed, sci } from "../../src/figures/plot.ts";

await ot.load();

const a = PROBLEM.a as number[];
const b = PROBLEM.b as number[];
const n = a.length;
const m = b.length;
const M = ot.pairwiseCost(ot.pointCloud(rows(PROBLEM.X)), ot.pointCloud(rows(PROBLEM.Y)));
const base = ot.emd(a, b, M);
const R = reducedCosts(M, base.u, base.v);
const entries = cycleEntries(CYCLE, m);
const rise = R[entries[2]!.index]! + R[entries[3]!.index]!;

function verify(delta: number, tol: number) {
  const plan = perturb(base.plan, m, CYCLE, delta);
  const q = quantities(plan, M, base.u, base.v, tol);
  return { plan, q, v: ot.emdVerify(a, b, M, { plan, cost: q.cost, u: base.u, v: base.v }, { tol }) };
}

test("the cycle: both losing entries are in emd's support, both gaining ones are not and have R > 0", () => {
  const support = new Set(base.support);
  assert.ok(support.has(entries[0]!.index) && support.has(entries[1]!.index));
  assert.ok(!support.has(entries[2]!.index) && !support.has(entries[3]!.index));
  assert.ok(R[entries[2]!.index]! > 0 && R[entries[3]!.index]! > 0);
  // the slider's largest δ leaves both losing entries positive
  assert.ok(Math.min(base.plan[entries[0]!.index]!, base.plan[entries[1]!.index]!) > DELTA.hi);
  // emd's potentials are dual feasible, and R vanishes on the support
  for (let t = 0; t < n * m; t++) assert.ok(R[t]! > -1e-15, `R[${t}] = ${R[t]}`);
  for (const k of base.support) assert.ok(Math.abs(R[k]!) < 1e-15);
  assert.ok(ot.emdVerify(a, b, M, base).ok, "emd's own plan");
});

test("every slider position and tolerance: marginals kept, V = 0, G = δ·rise, and emdVerify's verdict is G + V ≤ tol·S", () => {
  let fails = 0;
  for (const tol of TOLS)
    for (let s = 0; s <= DELTA.steps; s++) {
      const d = deltaAt(s);
      const { plan, q, v } = verify(d, tol);
      for (let i = 0; i < n; i++) {
        let r = 0;
        for (let j = 0; j < m; j++) r += plan[i * m + j]!;
        assert.ok(Math.abs(r - a[i]!) < 1e-15, `row ${i} at δ ${d}`);
      }
      for (let j = 0; j < m; j++) {
        let c = 0;
        for (let i = 0; i < n; i++) c += plan[i * m + j]!;
        assert.ok(Math.abs(c - b[j]!) < 1e-15, `column ${j} at δ ${d}`);
      }
      assert.equal(q.V, 0);
      assert.ok(Math.abs(q.G - d * rise) <= 1e-15 + 1e-9 * d * rise, `G at δ ${d}: ${q.G} vs ${d * rise}`);
      const holds = q.G + q.V <= tol * q.S;
      const margin = Math.abs(q.G + q.V - tol * q.S) / (tol * q.S);
      if (margin > 1e-6) assert.equal(v.ok, holds, `tol ${tol}, δ ${d}: ${v.reason}`);
      if (!v.ok) {
        fails++;
        assert.match(v.reason, /^duality gap: /, "the first failing condition is the duality gap");
        const nums = reasonNumbers(v.reason)!;
        assert.ok(Math.abs(nums.G - q.G) <= 1e-12 * q.G + 1e-18, `reason G ${nums.G} vs ${q.G}`);
        assert.equal(nums.V, 0);
        assert.ok(Math.abs(nums.bound - tol * q.S) <= 1e-12 * tol * q.S, `reason bound ${nums.bound} vs ${tol * q.S}`);
      }
    }
  assert.ok(fails > 0);
});

test("the crossing: emdVerify holds just below δ* and fails just above it, for each tol", () => {
  for (const tol of TOLS) {
    const d = crossing(tol, base.cost, rise);
    assert.ok(verify(d * 0.99, tol).v.ok, `tol ${tol}: below ${d}`);
    assert.ok(!verify(d * 1.01, tol).v.ok, `tol ${tol}: above ${d}`);
  }
  // each tol moves the crossing by the same factor as tol
  const d9 = crossing(1e-9, base.cost, rise);
  const d6 = crossing(1e-6, base.cost, rise);
  assert.ok(Math.abs(d6 / d9 / 1e3 - 1) < 1e-2);
});

test("the default readouts, and those after the e2e test's clicks", () => {
  assert.equal(base.cost.toFixed(5), "0.30248");
  assert.equal(rise.toFixed(4), "0.2640");
  assert.equal(sci(crossing(1e-9, base.cost, rise), 1), "1.1e-9");
  // default: δ = 1e-8, tol = 1e-9 fails
  const d0 = verify(deltaAt(DELTA.initial), 1e-9);
  assert.equal(sci(deltaAt(DELTA.initial), 1), "1.0e-8");
  assert.equal(d0.v.ok, false);
  assert.equal(fixed(d0.q.S, 6), "0.302480");
  assert.equal(sci(d0.q.G), "2.64e-9");
  assert.equal(sci(d0.q.V), "0");
  assert.equal(sci(1e-9 * d0.q.S), "3.02e-10");
  assert.match(d0.v.reason, /^duality gap: slackness 2\.64\d*e-9 \+ violations 0e\+0 > tol·S = 3\.024\d*e-10$/);
  // tol 1e-6: holds
  const d1 = verify(deltaAt(DELTA.initial), 1e-6);
  assert.equal(d1.v.ok, true);
  assert.equal(sci(1e-6 * d1.q.S), "3.02e-7");
  // δ back to the slider's start (1e-12): holds at 1e-9 too
  assert.equal(verify(deltaAt(0), 1e-9).v.ok, true);
});

test("one computation stays well under 50 ms", () => {
  const t0 = performance.now();
  const Mx = ot.pairwiseCost(ot.pointCloud(rows(PROBLEM.X)), ot.pointCloud(rows(PROBLEM.Y)));
  const r = ot.emd(a, b, Mx);
  verify(1e-8, 1e-9);
  for (let s = 0; s <= DELTA.steps; s++) quantities(perturb(r.plan, m, CYCLE, deltaAt(s)), Mx, r.u, r.v, 1e-9);
  assert.ok(performance.now() - t0 < 50, `${performance.now() - t0} ms`);
});
