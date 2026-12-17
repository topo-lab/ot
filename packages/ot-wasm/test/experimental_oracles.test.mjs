import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import * as api from '../dist/src/index.js';
await api.load(await readFile(new URL('../pkg/ot_wasm_bg.wasm',import.meta.url)));
const path=process.env.OT_ORACLE_DIR?resolve(process.env.OT_ORACLE_DIR,'experimental.json'):new URL('../../../test/fixtures/experimental.json',import.meta.url);
const fx=JSON.parse(await readFile(path,'utf8'));
const maxDiff=(a,b)=>Math.max(...a.map((v,i)=>Math.abs(v-b[i])));
fx.barycenter_debiased.forEach((c,i)=>test(`debiased barycenter POT reference ${c.reference_status} #${i}`,()=>{
  const r=api.barycenter(c.hists,c.n,c.cost,c.weights,{reg:c.reg,debiased:true,tol:1e-12,maxIter:50000});
  assert.ok(r.barycenter.every(Number.isFinite));
  assert.equal(r.converged,r.change<=1e-12 && r.residual<=1e-12);
  if(c.reference_status==='accepted') {
    assert.equal(r.converged,true);
    assert.ok(maxDiff(r.barycenter,c.barycenter)<1e-7,`diff=${maxDiff(r.barycenter,c.barycenter)}`);
  }
}));
test('drifting debiased case preserves a starved iterate and its residual',()=>{
  const c=fx.barycenter_stress;
  assert.ok(c.reference_drift>1e-3);
  const r=api.barycenter(c.hists,c.n,c.cost,c.weights,{reg:c.reg,debiased:true,tol:1e-12,maxIter:20});
  assert.equal(r.converged,false);
  assert.equal(r.iterations,20);
  assert.ok(Number.isFinite(r.residual) && r.residual>1e-12);
});
fx.gromov.forEach((c,i)=>test(`local GW vs POT, ${c.name}, reg=${c.reg}, #${i}`,()=>{
  const r=api.entropicGromovWasserstein(c.cost,c.cost,c.weights,c.weights,{reg:c.reg,tol:1e-12,maxIter:10000,innerMaxIter:5000,initialPlan:c.initial});
  assert.ok(r.converged && r.change<=1e-12 && r.marginalError<=1e-12);
  assert.ok(maxDiff(r.plan,c.plan)<1e-8);
  let objective=0;
  for(let i=0;i<c.n;i++) for(let j=0;j<c.n;j++) for(let k=0;k<c.n;k++) for(let l=0;l<c.n;l++) objective+=(c.cost[i*c.n+k]-c.cost[j*c.n+l])**2*r.plan[i*c.n+j]*r.plan[k*c.n+l];
  assert.ok(Math.abs(objective-r.cost)<1e-12);
  assert.ok(Math.abs(r.cost-c.objective)<1e-8);
}));
test('GW initializations expose distinct stationary solutions and budget exhaustion',()=>{
  const C=[0,1,1,0], w=[.5,.5];
  const uniform=api.entropicGromovWasserstein(C,C,w,w,{reg:.05});
  const aligned=api.entropicGromovWasserstein(C,C,w,w,{reg:.05,initialPlan:[.5,0,0,.5]});
  assert.ok(uniform.converged && aligned.converged && uniform.cost>aligned.cost+.1);
  const starved=api.entropicGromovWasserstein([0,1,1,0],[0,2,2,0],[.8,.2],[.3,.7],{reg:.01,maxIter:2,innerMaxIter:0,tol:10});
  assert.equal(starved.converged,false,'a loose outer tolerance must not hide failed inner solves');
  const mass=api.entropicGromovWasserstein(C,C,[1,1],[1,1],{reg:.1,maxIter:0});
  assert.equal(mass.converged,false);
  assert.deepEqual(Array.from(mass.plan),[.5,.5,.5,.5]);
});
test('experimental solvers reject invalid controls and infeasible initial plans',()=>{
  const C=[0,1,1,0], w=[.5,.5];
  const range=(f,re)=>assert.throws(f,(e)=>e instanceof RangeError && re.test(e.message),String(re));
  for(const bad of [NaN,Infinity,-1]) {
    range(()=>api.barycenter(w,2,C,[1],{reg:.5,tol:bad}),/^tol must be finite and non-negative, got /);
    range(()=>api.entropicGromovWasserstein(C,C,w,w,{reg:.5,tol:bad}),/^tol must be finite and non-negative, got /);
  }
  for(const maxIter of [-1,.5,NaN,Infinity,2**32]) {
    range(()=>api.barycenter(w,2,C,[1],{reg:.5,maxIter}),/^maxIter must be an integer/);
    range(()=>api.entropicGromovWasserstein(C,C,w,w,{reg:.5,maxIter}),/^maxIter must be an integer/);
    range(()=>api.entropicGromovWasserstein(C,C,w,w,{reg:.5,innerMaxIter:maxIter}),/^innerMaxIter must be an integer/);
  }
  range(()=>api.entropicGromovWasserstein(C,C,w,w,{reg:.5,initialPlan:[1]}),/^initialPlan: expected length 4, got 1$/);
  range(()=>api.entropicGromovWasserstein(C,C,w,w,{reg:.5,initialPlan:[1,0,0,0]}),/^The marginal error of initialPlan exceeds the allowed tolerance\. Expected at most 1e-10 times the larger of the total mass and 1 \(a coupling of the two weight vectors\), got 1$/);
  range(()=>api.entropicGromovWasserstein(C,C,w,w,{reg:.5,initialPlan:[NaN,0,0,.5]}),/^initialPlan\[0\] must be finite and non-negative, got NaN$/);
  range(()=>api.entropicGromovWasserstein(C,C,w,w,{reg:.5,initialPlan:[.5,1,1,-.5]}),/^initialPlan\[3\] must be finite and non-negative, got -0.5$/);
  range(()=>api.entropicGromovWasserstein([0,2,1,0],C,w,w,{reg:.5}),/^C1\[2\] must be equal to the entry at the transposed position, within a relative 1e-12 \(the structure matrices must be symmetric\), got 1$/);
  range(()=>api.entropicGromovWasserstein(C,[0,NaN,NaN,0],w,w,{reg:.5}),/^C2\[1\] must be finite, got NaN$/);
  range(()=>api.entropicGromovWasserstein(C,C,[-1,2],w,{reg:.5}),/^a: weights must be finite/);
  range(()=>api.entropicGromovWasserstein(C,C,w,[1,NaN],{reg:.5}),/^b: weights must be finite/);
  range(()=>api.barycenter([1,0,1,1],2,C,w,{reg:.5}),/equal mass/);
});
