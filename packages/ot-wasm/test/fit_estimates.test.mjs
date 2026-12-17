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
 console.log('FIT '+JSON.stringify({message:error.message,details:error.details}));
 const n=Math.floor(error.details.estimatedMaxInput);
 assert.ok(n>0,JSON.stringify(error.details));
 assert.ok(error.details.estimateMethod);
 assert.match(error.message,/About .* should fit with these parameters/);
 return n;
}
import * as api from '../dist/src/index.js';
const bytes=smallMemory(await readFile(new URL('../pkg/ot_wasm_bg.wasm',import.meta.url)));
function uniform(n,seed=42) {
 const x=new Float64Array(n);let state=seed>>>0;
 for(let j=0;j<n;j++){state=(Math.imul(state,1664525)+1013904223)>>>0;x[j]=state/4294967296;}
 return x;
}
function diagrams(n) {const x=uniform(2*n);for(let j=0;j<n;j++)x[2*j+1]=x[2*j]+0.05+0.95*x[2*j+1];return x;}
for(const name of ['pairwiseCost','emd','sinkhorn','wasserstein1d','slicedWasserstein']) test(name+' rounded fit succeeds at 64 MiB',async()=>{
 await api.load(bytes);
 const invoke=n=>{
  const x=uniform(n),w=new Float64Array(n).fill(1/n);
  if(name==='pairwiseCost') return api.pairwiseCost({coords:x,d:1},{coords:x,d:1});
  if(name==='emd') return api.emd(w,w,new Float64Array(n*n));
  if(name==='sinkhorn') return api.sinkhorn(w,w,new Float64Array(n*n),{reg:0.1});
  if(name==='wasserstein1d') return api.wasserstein1d(x,x);
  return api.slicedWasserstein({coords:uniform(n*2),d:2},{coords:uniform(n*2),d:2},{projections:Float64Array.of(1,0,-1,0,0,1,0,-1)});
 };
 const start=/1d|sliced/.test(name)?2**21:4096;
 const error=failure(()=>invoke(start));
 const n=estimate(error); assert.ok(n<start);
 assert.ok(invoke(n)!==undefined); api.unload();
});

for(const name of ['sinkhornPlan','sinkhornDivergence','sinkhornUnbalanced','barycenter','entropicGromovWasserstein','emdVerify','diagramWasserstein','randomDirections','GpuMatmul']) test(name+' rounded fit succeeds at 64 MiB',async()=>{
 await api.load(bytes);
 const raw=await import('../pkg/ot_wasm.js');
 const invoke=n=>{
  if(name==='randomDirections')return raw.directions_first(2,42,n);
  if(name==='GpuMatmul')return raw.matmul_f32(new Float32Array(n),new Float32Array(n),n,1,n);
  if(name==='diagramWasserstein')return api.diagramWasserstein(diagrams(n),diagrams(n),{order:2});
  const w=new Float64Array(n).fill(1/n),c=new Float64Array(n*n),z=new Float64Array(n);
  if(name==='sinkhornPlan')return api.sinkhornPlan(w,w,c,z,z,0.1);
  if(name==='sinkhornDivergence')return api.sinkhornDivergence(w,w,c,c,c,{reg:0.1});
  if(name==='sinkhornUnbalanced')return api.sinkhornUnbalanced(w,w,c,{reg:0.1,regM:1});
  if(name==='barycenter')return api.barycenter(w,n,c,[1],{reg:0.1,maxIter:1});
  if(name==='entropicGromovWasserstein')return api.entropicGromovWasserstein(c,c,w,w,{reg:0.1,maxIter:0});
  return api.emdVerify(w,w,c,{plan:new Float64Array(n*n).fill(1/(n*n)),u:z,v:z,cost:0});
 };
 const start=name==='randomDirections'?5*1024*1024:name==='diagramWasserstein'?3000:name==='GpuMatmul'?8192:4096;
 const error=failure(()=>invoke(start));const n=estimate(error);assert.ok(invoke(n)!==undefined);api.unload();
});
