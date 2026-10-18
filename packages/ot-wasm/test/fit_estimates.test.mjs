import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {smallMemory} from './small-memory.mjs';
function failure(invoke) {
 let error; try {invoke();} catch(e) {error=e;}
 assert.equal(error?.code,'TOO_LARGE');
 assert.match(error.message,/\d+\.\d{2} (?:MiB|GiB) requested/);
 assert.match(error.message,/committed.*maximum/);
 assert.notEqual(error.details.phase,'allocator');
 assert.equal(error.details.inUseBytes,null);
 return error;
}
function estimate(error) {
 const n=Math.floor(error.details.estimatedMaxInput);
 assert.ok(n>0,JSON.stringify(error.details));
 assert.ok(error.details.estimateMethod);
 assert.match(error.message,/About .* should fit with these parameters/);
 return n;
}
import * as api from '../dist/src/index.js';
const bytes=smallMemory(await readFile(new URL('../pkg/ot_wasm_bg.wasm',import.meta.url)));
for(const name of ['pairwiseCost','emd','sinkhorn','wasserstein1d','slicedWasserstein']) test(name+' rounded fit succeeds at 64 MiB',async()=>{
 await api.load(bytes);
 const invoke=n=>{
  const x=new Float64Array(n),w=new Float64Array(n).fill(1/n);
  if(name==='pairwiseCost') return api.pairwiseCost({coords:x,d:1},{coords:x,d:1});
  if(name==='emd') return api.emd(w,w,new Float64Array(n*n));
  if(name==='sinkhorn') return api.sinkhorn(w,w,new Float64Array(n*n),{reg:0.1});
  if(name==='wasserstein1d') return api.wasserstein1d(x,x);
  return api.slicedWasserstein({coords:new Float64Array(n*2),d:2},{coords:new Float64Array(n*2),d:2},{projections:Float64Array.of(1,0,-1,0,0,1,0,-1)});
 };
 const start=/1d|sliced/.test(name)?2**21:4096;
 const error=failure(()=>invoke(start));
 const n=estimate(error); assert.ok(n<start);
 assert.ok(invoke(n)!==undefined); api.unload();
});
