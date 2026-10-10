import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { initOt, wasserstein1d, slicedWasserstein, emd, emdVerify } from '../dist/src/index.js';

await initOt({ module_or_path: readFileSync(new URL('../pkg/ot_wasm_bg.wasm', import.meta.url)) });

test('real WASM preserves transport cost of small residual masses', () => {
  const gap = 2 ** 20;
  for (const exponent of [30, 36, 42, 50]) {
    const delta = 2 ** -exponent;
    const a = [0.5, 0.5], b = [0.5 - delta, 0.5 + delta];
    for (const p of [1, 2, 3]) {
      // Independent two-atom monotone-coupling formula, not a solver fixture.
      const expected = delta * gap ** p;
      assert.equal(wasserstein1d([0, gap], [0, gap], a, b, p), expected);
      assert.equal(wasserstein1d([0, gap], [0, gap], b, a, p), expected);
      assert.equal(wasserstein1d([gap, -gap, 0], [gap, 0], [1, 0, 1], [2 * b[1], 2 * b[0]], p), expected);
    }
    assert.equal(slicedWasserstein([0, gap], [0, gap], 1, a, b, [1]), Math.sqrt(delta * gap ** 2));
  }
});

test('EMD certificate enforces the solver mass contract before target correction', () => {
  const r = { plan: new Float64Array([1]), cost: 0, u: new Float64Array([0]), v: new Float64Array([0]), pivots: 0 };
  for (const target of [2, 1e-100]) {
    for (const tol of [1e-9, 10]) assert.match(emdVerify([1], [target], [0], r, tol), /mass differ/);
    assert.throws(() => emd([1], [target], [0]), /mass/);
  }
  assert.equal(emdVerify([1], [1 + 1e-12], [0], r), '');
  const overflowing = { plan: new Float64Array([1e308, 0, 0, 1e308]), cost: 0, u: new Float64Array([0, 0]), v: new Float64Array([0, 0]), pivots: 0 };
  assert.match(emdVerify([1e308, 1e308], [1e308, 1e308], [0, 0, 0, 0], overflowing), /source weights/);
  assert.match(emdVerify([1, 1], [1e308, 1e308], [0, 0, 0, 0], overflowing), /target weights/);
});

test('real WASM rejects unsupported exponents and overflowing 1-D costs', () => {
  for (const p of [NaN, Infinity, -Infinity]) {
    assert.throws(() => wasserstein1d([0], [2], [1], [1], p), /parameter p/);
    assert.throws(() => slicedWasserstein([0], [2], 1, [1], [1], [1], p), /parameter p/);
  }
  assert.throws(() => wasserstein1d([0], [1e308], [1], [1]), /cost matrix/);
  assert.throws(() => slicedWasserstein([0], [1e308], 1, [1], [1], [1]), /cost matrix/);
  assert.equal(slicedWasserstein([0], [1e154], 1, [1], [1], [1, 1]), 1e154);
});
