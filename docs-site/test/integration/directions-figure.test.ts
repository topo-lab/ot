/**
 * Integration test of the Reproducible directions figure: randomDirections from the vendored @topolab/ot at the
 * figure's settings, checked bit for bit against the method of the guide written here (xoshiro128** seeded by
 * SplitMix with the MurmurHash3 finaliser, disc points by rejection from pairs of outputs scaled to [−1, 1),
 * normalised for d = 2 and mapped to the sphere for d = 3), with the caption's statements and the default
 * numbers. Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import * as ot from "@topolab/ot";
import { COUNT, DEFAULT_DIM, SEED, SHOWN_ROWS, cell, toRows, unitError } from "../../src/figures/directions-figure.ts";
import { sci } from "../../src/figures/plot.ts";

await ot.load();

const rotl = (x: number, k: number) => ((x << k) | (x >>> (32 - k))) >>> 0;

/** The guide's method for d = 2 and 3, written from its description. */
function reference(count: number, d: 2 | 3, seed: number): number[] {
  let sm = seed >>> 0;
  const s = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    sm = (sm + 0x9e3779b9) >>> 0;
    let z = Math.imul(sm ^ (sm >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    s[k] = (z ^ (z >>> 16)) >>> 0;
  }
  const next = () => {
    const r = Math.imul(rotl(Math.imul(s[1]!, 5) >>> 0, 7), 9) >>> 0;
    const t = (s[1]! << 9) >>> 0;
    s[2] = (s[2]! ^ s[0]!) >>> 0;
    s[3] = (s[3]! ^ s[1]!) >>> 0;
    s[1] = (s[1]! ^ s[2]!) >>> 0;
    s[0] = (s[0]! ^ s[3]!) >>> 0;
    s[2] = (s[2]! ^ t) >>> 0;
    s[3] = rotl(s[3]!, 11);
    return r;
  };
  const out: number[] = [];
  while (out.length < count * d) {
    const x = (next() | 0) * 2 ** -31;
    const y = (next() | 0) * 2 ** -31;
    const q = x * x + y * y;
    if (!(q < 1 && q !== 0)) continue;
    if (d === 2) {
      const w = 1 / Math.sqrt(q);
      out.push(x * w, y * w);
    } else {
      const h = 2 * Math.sqrt(1 - q);
      out.push(x * h, y * h, 1 - 2 * q);
    }
  }
  return out;
}

test("every setting of the figure matches the method written here bit for bit, and finishes within 2 s", () => {
  for (const d of [2, 3] as const)
    for (let seed = SEED.min; seed <= SEED.max; seed++) {
      const t = performance.now();
      const got = ot.randomDirections(COUNT.max, d, { seed });
      const ms = performance.now() - t;
      assert.ok(ms < 2000, `d ${d} seed ${seed}: ${ms.toFixed(2)} ms`);
      assert.deepEqual(Array.from(got), reference(COUNT.max, d, seed), `d ${d} seed ${seed}`);
    }
});

test("the caption: unit length, the same numbers on every draw, a longer draw extends a shorter one", () => {
  for (const d of [2, 3] as const)
    for (const seed of [0, SEED.default, SEED.max]) {
      const long = ot.randomDirections(COUNT.max, d, { seed });
      assert.ok(unitError(toRows(long, d)) <= 4.5e-16, `d ${d} seed ${seed}: ${unitError(toRows(long, d))}`);
      assert.deepEqual(Array.from(ot.randomDirections(COUNT.max, d, { seed })), Array.from(long));
      for (const count of [COUNT.min, 2, COUNT.default])
        assert.deepEqual(Array.from(ot.randomDirections(count, d, { seed })), Array.from(long.subarray(0, count * d)));
    }
  // A different seed gives different numbers.
  assert.notDeepEqual(
    Array.from(ot.randomDirections(3, 3, { seed: 7 })),
    Array.from(ot.randomDirections(3, 3, { seed: 8 })),
  );
});

/** The table's rows and the unit readout as the figure shows them. */
function shown(count: number, d: 2 | 3, seed: number): { rows: string[]; unit: string } {
  const rows = toRows(ot.randomDirections(count, d, { seed }), d);
  return {
    rows: rows.slice(0, SHOWN_ROWS).map((r) => r.map((v) => cell(v).replace("\u2007", "+")).join(" ")),
    unit: sci(unitError(rows), 1),
  };
}

test("the default table and the ones after the e2e controls", () => {
  // Positive values are shown after a figure space, written + here.
  assert.deepEqual(shown(COUNT.default, DEFAULT_DIM, SEED.default), {
    rows: ["+0.490384 +0.188670 −0.850839", "−0.520914 +0.752297 +0.403358", "+0.775847 +0.608829 +0.165493"],
    unit: "2.2e-16",
  });
  assert.deepEqual(shown(COUNT.default, DEFAULT_DIM, 8).rows[0], "+0.221922 +0.947557 +0.229970");
  assert.deepEqual(shown(COUNT.default, 2, SEED.default), {
    rows: ["+0.933307 +0.359080", "−0.569279 +0.822145", "+0.786695 +0.617342"],
    unit: "3.3e-16",
  });
  // A count of 2 lists two rows, the same as the first two of the default.
  assert.deepEqual(
    shown(2, DEFAULT_DIM, SEED.default).rows,
    shown(COUNT.default, DEFAULT_DIM, SEED.default).rows.slice(0, 2),
  );
});
