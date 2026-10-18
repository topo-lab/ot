import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { smallMemory, checkCapacityError } from './small-memory.mjs';
import * as api from '../dist/src/index.js';
const bytes = await readFile(new URL('../pkg/ot_wasm_bg.wasm', import.meta.url));
test('pairwise output allocation fails without poisoning the instance', async () => {
  await api.load(smallMemory(bytes));
  const cloud = { coords: new Float64Array(4096), d: 1 };
  checkCapacityError(assert, () => api.pairwiseCost(cloud, cloud));
  assert.equal(api.isLoaded(), true);
  assert.deepEqual(api.pairwiseCost({coords: Float64Array.of(0),d:1}, {coords:Float64Array.of(1),d:1}), Float64Array.of(1));
  api.unload();
});
