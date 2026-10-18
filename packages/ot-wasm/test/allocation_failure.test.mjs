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
test('EMD scratch reservation fails without poisoning the instance', async () => {
  await api.load(smallMemory(bytes));
  const weights = new Float64Array(4096).fill(1/4096);
  const cost = new Float64Array(4096*4096);
  checkCapacityError(assert, () => api.emd(weights, weights, cost));
  assert.equal(api.isLoaded(), true);
  assert.equal(api.emd([1], [1], [2]).cost, 2);
  api.unload();
});

test('input-copy failures are structured and repeated failures do not leak', async () => {
  await api.load(smallMemory(bytes));
  const values = new Float64Array(9*1024*1024);
  for (let i=0;i<12;i++) checkCapacityError(assert, () => api.wasserstein1d(values, values, {a:values,b:values}));
  assert.ok(api.pairwiseCost({coords: Float64Array.of(0), d:1}, {coords: Float64Array.of(1),d:1}));
  api.unload();
});

test('a refused JS result copy frees its Rust result', async () => {
  await api.load(smallMemory(bytes));
  const NativeArray = globalThis.Float64Array;
  globalThis.Float64Array = new Proxy(NativeArray, {
    construct(target, args, newTarget) {
      if (args[0] instanceof NativeArray) throw new RangeError('injected JS allocation failure');
      return Reflect.construct(target, args, newTarget);
    }
  });
  try { checkCapacityError(assert, () => api.pairwiseCost({coords: Float64Array.of(0), d:1}, {coords: Float64Array.of(1),d:1})); }
  finally { globalThis.Float64Array = NativeArray; }
  assert.ok(api.pairwiseCost({coords: Float64Array.of(0), d:1}, {coords: Float64Array.of(1),d:1}));
  api.unload();
});

import {exerciseInputCopies} from './input-copy-contract.mjs';

test('every array-taking wasm binding refuses an oversized input copy and recovers',async()=>{
 const bindings=await import('../pkg/ot_wasm.js');
 bindings.initSync({module:smallMemory(bytes)});
 const count=exerciseInputCopies(assert,bindings,()=>assert.deepEqual(bindings.pairwise_cost(Float64Array.of(0),Float64Array.of(1),1,0,2),Float64Array.of(1)));
 assert.equal(count,14);
 bindings.__ot_unload();
});
