import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { initOt, sinkhorn, sinkhornDivergence, sinkhornUnbalanced, emd, slicedWasserstein, randomDirections, barycenter, gromovWasserstein } from '../dist/src/index.js';
await initOt({module_or_path:readFileSync(new URL('../pkg/ot_wasm_bg.wasm',import.meta.url))});
const H = [0.5,0.5], C = [0,1,1,0];
test('divergence reports whether all three transport solves converged',()=>{
  const result=sinkhornDivergence(H,H,C,C,C,{reg:.5,tol:1e-12});
  assert.equal(result.converged,true);
  assert.ok(result.marginalError<=1e-12 && result.iterations>0);
  assert.ok(Math.abs(result.divergence)<1e-12);
  const starved=sinkhornDivergence(H,H,C,C,C,{reg:.5,maxIter:0,epsilonScaling:0});
  assert.equal(starved.converged,false);
  assert.equal(starved.iterations,0);
});
test('JS integer controls reject truncation or wraparound at the WASM boundary',()=>{
  for(const bad of [-1,.5,NaN,Infinity,2**32]) {
    assert.throws(()=>sinkhornDivergence(H,H,C,C,C,{reg:.5,maxIter:bad}),/maxIter/);
    assert.throws(()=>sinkhorn(H,H,C,{reg:.5,maxIter:bad}),/maxIter/);
    assert.throws(()=>sinkhornUnbalanced(H,H,C,{reg:.5,regM:1,maxIter:bad}),/maxIter/);
    assert.throws(()=>emd(H,H,C,bad),/maxPivots/);
    assert.throws(()=>slicedWasserstein([0],[1],bad,[1],[1],[1]),/parameter d/);
    assert.throws(()=>randomDirections(bad,2),/parameter l/);
  }
  assert.throws(()=>sinkhorn(H,H,C,{reg:.5,method:'unknown'}),/method/);
  assert.throws(()=>randomDirections(1,0),/parameter d/);
  assert.throws(()=>randomDirections(1,1,.5),/seed/);
  assert.throws(()=>randomDirections(2**30,3),/length/);
});
test('derived numerical overflow is rejected by experimental solvers',()=>{
  assert.throws(()=>barycenter(H,2,[1e308,1e308,1e308,1e308],[1],{reg:1e-308}),/numerical_range/);
  assert.throws(()=>gromovWasserstein([0,1e308,1e308,0],H,C,H,{reg:.5}),/cost matrix/);
});
test('CPU WASM rejects unbounded scaling schedules and nonfinite stopping tolerances', () => {
  for (const a of [H,[0.4,0.6]]) assert.throws(() => sinkhorn(a,H,C,{reg:0.1,epsilonScaling:1-1e-12}), /1024/);
  assert.throws(() => sinkhornUnbalanced(H,H,C,{reg:0.1,regM:1,epsilonScaling:1-1e-12}), /1024/);
  for (const tol of [NaN,Infinity,-1]) {
    assert.throws(() => sinkhorn(H,H,C,{reg:0.1,tol}), /tol/);
    assert.throws(() => sinkhornUnbalanced(H,H,C,{reg:0.1,regM:1,tol}), /tol/);
  }
});
test('CPU WASM rejects overflowing histogram mass and infinite unbalanced penalties', () => {
  assert.throws(() => emd([1e308,1e308],[1e308,1e308],C), /weights/);
  assert.throws(() => sinkhorn(H,H,C,{reg:Infinity}), /reg/);
  // regM = Infinity is balanced OT (it produced NaN before the 2026-10-04
  // performance work, which the audit rejected): balanced Sinkhorn for equal
  // masses, refused for unequal ones, which have no balanced coupling.
  const b = [0.3,0.7];
  const inf = sinkhornUnbalanced(H,b,C,{reg:0.1,regM:Infinity,tol:1e-12});
  const bal = sinkhorn(H,b,C,{reg:0.1,tol:1e-12});
  assert.ok(inf.converged && [...inf.f,...inf.g].every(Number.isFinite));
  assert.ok(Math.abs(inf.mass-1)<1e-12 && Math.abs(inf.transportCost-bal.transportCost)<1e-12);
  assert.throws(() => sinkhornUnbalanced(H,[0.5,1],C,{reg:0.1,regM:Infinity}), /equal mass/);
});
