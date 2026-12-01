/**
 * Integration test of the Sinkhorn divergence figure: its cloud, shifts and ε values
 * (src/figures/divergence-figure.ts) through the vendored @topolab/ot. sinkhornDivergence is checked against
 * the same combination of three sinkhorn() costs computed here, and the caption's statements against their
 * closed forms: S_ε = t² for every ε, OT_ε(α, β) = t² + OT_ε(α, α), OT_ε(α, α) = OT_ε(β, β) > 0 growing with
 * ε, S_ε = 0 at t = 0. Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as ot from "@topolab/ot";
import { CLOUD, EPSILONS, INITIAL_EPS, INITIAL_SHIFT_INDEX, SHIFTS, WEIGHTS, rows, shifted } from "../../src/figures/divergence-figure.ts";
import { fixed } from "../../src/figures/plot.ts";

await ot.load();

const w = WEIGHTS as number[];
const x = ot.pointCloud(rows(CLOUD));
const MXX = ot.pairwiseCost(x, x);

function at(t: number, eps: number) {
  const y = ot.pointCloud(rows(shifted(CLOUD, t)));
  const MXY = ot.pairwiseCost(x, y);
  const MYY = ot.pairwiseCost(y, y);
  return { d: ot.sinkhornDivergence(w, w, MXY, MXX, MYY, { reg: eps }), MXY, MYY };
}

test("every shift and ε: converged, S_ε = t², OT_ε(α, β) = t² + OT_ε(α, α), and the three costs match sinkhorn()", () => {
  for (const eps of EPSILONS)
    for (const t of SHIFTS) {
      const { d, MXY, MYY } = at(t, eps);
      assert.ok(d.converged, `ε ${eps}, t ${t}`);
      assert.ok(Math.abs(d.divergence - t * t) < 1e-9, `ε ${eps}, t ${t}: S ${d.divergence}`);
      assert.ok(Math.abs(d.costXY - (t * t + d.costXX)) < 1e-9, `ε ${eps}, t ${t}: OT(α, β)`);
      assert.ok(Math.abs(d.costXX - d.costYY) < 1e-9);
      assert.ok(Math.abs(d.divergence - (d.costXY - 0.5 * d.costXX - 0.5 * d.costYY)) < 1e-12);
      if (t === 0.2 || t === -0.4 || t === 0) {
        const xy = ot.sinkhorn(w, w, MXY, { reg: eps }).cost;
        const xx = ot.sinkhorn(w, w, MXX, { reg: eps }).cost;
        const yy = ot.sinkhorn(w, w, MYY, { reg: eps }).cost;
        assert.ok(Math.abs(d.costXY - xy) < 1e-9 && Math.abs(d.costXX - xx) < 1e-9 && Math.abs(d.costYY - yy) < 1e-9);
      }
    }
});

test("at t = 0, S_ε is 0 while OT_ε(α, β) = OT_ε(α, α) > 0, and that offset grows with ε", () => {
  let prev = 0;
  for (const eps of EPSILONS) {
    const { d } = at(0, eps);
    assert.ok(Math.abs(d.divergence) < 1e-12, `ε ${eps}: ${d.divergence}`);
    assert.ok(d.costXY > 0.004);
    assert.ok(d.costXX > prev);
    prev = d.costXX;
  }
});

test("the default readouts, and those after the e2e test's click on ε = 0.1", () => {
  const t = SHIFTS[INITIAL_SHIFT_INDEX]!;
  const { d } = at(t, INITIAL_EPS);
  assert.equal(fixed(d.divergence, 4), "0.0400");
  assert.equal(fixed(d.costXY, 4), "0.0569");
  assert.equal(fixed(d.costXX, 4), "0.0169");
  const e = at(t, 0.1).d;
  assert.equal(fixed(e.divergence, 4), "0.0400");
  assert.equal(fixed(e.costXY, 4), "0.0685");
  assert.equal(fixed(e.costXX, 4), "0.0285");
  // the slider moved to t = −0.4
  assert.equal(fixed(at(-0.4, INITIAL_EPS).d.divergence, 4), "0.1600");
});

test("the 41-shift sweep at each ε stays well under 50 ms", () => {
  for (const eps of EPSILONS) {
    const t0 = performance.now();
    for (const t of SHIFTS) at(t, eps);
    const ms = performance.now() - t0;
    assert.ok(ms < 50, `ε ${eps}: ${ms} ms`);
  }
});
