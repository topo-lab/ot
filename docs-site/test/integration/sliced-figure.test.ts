/**
 * Integration test of the sliced Wasserstein figure: the figure's clouds and directions
 * (src/figures/sliced-figure.ts) through the vendored @topolab/ot. slicedWasserstein is checked against
 * its definition evaluated here (sorted projections, equal sizes), randomDirections against the
 * prefix property and unit length the curve relies on, the reference line against a finer quadrature,
 * and the caption's statements about the estimate across the slider's seeds. Run by
 * `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as ot from "@topolab/ot";
import { COUNTS, MAX_COUNT, REFERENCE_COUNT, SEEDS, X, Y, evenDirections, rows, type Pt } from "../../src/figures/sliced-figure.ts";

await ot.load();

const x = ot.pointCloud(rows(X));
const y = ot.pointCloud(rows(Y));
const sw = (dirs: Float64Array) => ot.slicedWasserstein(x, y, { projections: dirs });

/** SW₂ by its definition, for two clouds of the same size and uniform weights: on each direction W₂² is the
 * mean squared difference of the sorted projections. */
function swByHand(P: readonly Pt[], Q: readonly Pt[], dirs: ArrayLike<number>): number {
  let total = 0;
  const count = dirs.length / 2;
  for (let k = 0; k < count; k++) {
    const u = dirs[2 * k]!;
    const v = dirs[2 * k + 1]!;
    const a = P.map((p) => p.x * u + p.y * v).sort((s, t) => s - t);
    const b = Q.map((p) => p.x * u + p.y * v).sort((s, t) => s - t);
    total += a.reduce((s, ai, i) => s + (ai - b[i]!) ** 2, 0) / a.length;
  }
  return Math.sqrt(total / count);
}

const reference = sw(evenDirections(REFERENCE_COUNT));
const curves = new Map<number, number[]>();
for (let seed = SEEDS.min; seed <= SEEDS.max; seed++) {
  const d = ot.randomDirections(MAX_COUNT, 2, { seed });
  curves.set(
    seed,
    Array.from({ length: MAX_COUNT }, (_, k) => sw(d.subarray(0, 2 * (k + 1)))),
  );
}

test("randomDirections: unit vectors, and a count k returns the first k of the seed's 256 (the curve's premise)", () => {
  for (let seed = SEEDS.min; seed <= SEEDS.max; seed++) {
    const all = ot.randomDirections(MAX_COUNT, 2, { seed });
    for (let k = 0; k < MAX_COUNT; k++) assert.ok(Math.abs(Math.hypot(all[2 * k]!, all[2 * k + 1]!) - 1) < 1e-12);
    for (const k of COUNTS) assert.deepEqual(ot.randomDirections(k, 2, { seed }), all.subarray(0, 2 * k), `seed ${seed}, k ${k}`);
  }
});

test("slicedWasserstein equals its definition evaluated here, for every count of the slider and seeds 1, 2, 3", () => {
  for (const seed of [1, 2, 3])
    for (const k of COUNTS) {
      const d = ot.randomDirections(k, 2, { seed });
      const a = sw(d);
      const b = swByHand(X, Y, d);
      assert.ok(Math.abs(a - b) <= 1e-12, `seed ${seed}, k ${k}: ${a} vs ${b}`);
      assert.equal(a, curves.get(seed)![k - 1], `the readout is the curve's point at k = ${k}`);
    }
  assert.ok(Math.abs(reference - swByHand(X, Y, evenDirections(REFERENCE_COUNT))) <= 1e-12);
});

test("the dashed line: 720 evenly spaced directions agree with 7200 to 1e-5", () => {
  const fine = sw(evenDirections(10 * REFERENCE_COUNT));
  assert.ok(Math.abs(fine - reference) < 1e-5, `${reference} vs ${fine}`);
});

test("caption: one direction can be off by more than half; 256 directions are within 4 % for every seed 1 to 32", () => {
  let offByHalf = 0;
  let worst = 0;
  for (const curve of curves.values()) {
    if (Math.abs(curve[0]! - reference) > 0.5 * reference) offByHalf++;
    worst = Math.max(worst, Math.abs(curve[MAX_COUNT - 1]! - reference) / reference);
  }
  assert.ok(offByHalf > 0, "some seed's single direction is off by more than half");
  assert.ok(worst < 0.04, `worst relative error at 256: ${worst}`);
});

test("the default readouts and the e2e expectations", () => {
  assert.equal(reference.toFixed(4), "0.3017");
  assert.equal(curves.get(1)![15]!.toFixed(4), "0.2924"); // default: 16 directions, seed 1
  assert.equal(curves.get(1)![255]!.toFixed(4), "0.2953"); // 256 directions, seed 1
  assert.equal(curves.get(3)![15]!.toFixed(4), "0.2594"); // 16 directions, seed 3
});

test("one computation of the figure (the 256-point curve, the reference and the readout) takes well under 50 ms", () => {
  let worst = 0;
  for (let r = 0; r < 5; r++) {
    const t0 = performance.now();
    const d = ot.randomDirections(MAX_COUNT, 2, { seed: 7 + r });
    for (let k = 0; k < MAX_COUNT; k++) sw(d.subarray(0, 2 * (k + 1)));
    sw(evenDirections(REFERENCE_COUNT));
    sw(ot.randomDirections(16, 2, { seed: 7 + r }));
    worst = Math.max(worst, performance.now() - t0);
  }
  assert.ok(worst < 50, `${worst} ms`);
});
