import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { initOt, pairwiseCost } from '../dist/src/index.js';
await initOt({module_or_path:readFileSync(new URL('../pkg/ot_wasm_bg.wasm', import.meta.url))});

test('pairwise costs reject nonfinite coordinates and overflow', () => {
  for (const value of [NaN, Infinity, -Infinity]) {
    assert.throws(() => pairwiseCost([value], [0], 1), /x|finite/i);
    assert.throws(() => pairwiseCost([0], [value], 1), /y|finite/i);
  }
  assert.throws(() => pairwiseCost([1e200], [0], 1), /cost|finite/i);
});
test('pairwise costs reject invalid dimensions, metrics and Minkowski exponents', () => {
  for (const d of [1.5, NaN, Infinity]) assert.throws(() => pairwiseCost([0,1], [0,1], d), /dimension|parameter d/i);
  assert.throws(() => pairwiseCost([0], [1], 1, 'unknown'), /metric/i);
  for (const p of [NaN, Infinity, 0.5]) assert.throws(() => pairwiseCost([0], [1], 1, 'minkowski', p), /p|exponent/i);
});
