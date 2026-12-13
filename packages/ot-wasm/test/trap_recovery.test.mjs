import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {smallMemory,checkCapacityError} from './small-memory.mjs';
import * as api from '../dist/src/index.js';
const bytes=await readFile(new URL('../pkg/ot_wasm_bg.wasm',import.meta.url));
test('allocator trap replaces the instance synchronously without fetching or load',async()=>{
 await api.load(await WebAssembly.compile(smallMemory(bytes)));
 const raw=await import('../pkg/ot_wasm.js');
 const saved=api.emd([1],[1],[2]);
 const before=raw.__oom_status();
 let error;
 const fetchBefore=globalThis.fetch;
 globalThis.fetch=()=>{throw Error('recovery must not fetch');};
 try { checkCapacityError(assert,()=>{try {api.pairwiseCost({coords:new Float64Array(4096),d:1},{coords:new Float64Array(4096),d:1});} catch(e){error=e;throw e;}}); }
 finally {globalThis.fetch=fetchBefore;}
 const after=raw.__oom_status();
 assert.notEqual(after.memory,before.memory);
 assert.equal(after.epoch,before.epoch+1);
 assert.ok(error.details.memoryBytes<=error.details.limitBytes);
 assert.ok(error.details.alignment>0);
 assert.ok(error.details.functionId>0);
 assert.ok(error.details.recoveryMilliseconds>=0);
 assert.equal(api.isLoaded(),true);
 assert.equal(api.emd([1],[1],[3]).cost,3);
 assert.deepEqual([...saved.plan],[1]);
 assert.equal(saved.cost,2);
 assert.deepEqual(api.pairwiseCost({coords:Float64Array.of(0),d:1},{coords:Float64Array.of(1),d:1}),Float64Array.of(1));
 api.unload();
});

import {trappingExport} from './trapping-export.mjs';
test('an empty allocation record is an internal trap, then an unaffected call works',async()=>{
 api.unload();
 await api.load(trappingExport(smallMemory(bytes),'pairwise_cost'));
 const raw=await import('../pkg/ot_wasm.js');
 assert.throws(()=>raw.directions_first(2,42,5*1024*1024),error=>error.code==='TOO_LARGE');
 assert.throws(()=>api.pairwiseCost({coords:Float64Array.of(0),d:1},{coords:Float64Array.of(1),d:1}),error=>{
  assert.notEqual(error.code,'TOO_LARGE');
  assert.match(error.message,/internal WebAssembly trap/);
  assert.ok(error.cause instanceof WebAssembly.RuntimeError);
  return true;
 });
 assert.equal(api.isLoaded(),true);
 assert.equal(api.wasserstein1d([0],[1]),1);
 api.unload();
});
