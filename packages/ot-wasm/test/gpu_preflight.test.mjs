import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GpuSinkhorn } from '../dist/gpu/sinkhorn.js';

// This checks the public solve() preflight without a GPU. Actual hardware
// parity and buffer lifecycle are covered separately by test:gpu.
function countedDevice() {
  let allocations = 0;
  const device = { createBuffer() { allocations++; throw new Error('device allocation reached'); } };
  return { sink: new GpuSinkhorn(device, null, null, null), count: () => allocations };
}
globalThis.GPUBufferUsage ??= { STORAGE: 128, COPY_DST: 8 };
const problem = { x: [0], y: [1], d: 1, a: [1], b: [1] };

test('GPU solve rejects invalid controls before any device allocation', async () => {
  const invalid = {
    maxIter: [-1, 0.5, NaN, Infinity, 2 ** 32],
    checkEvery: [0, -1, 0.5, NaN, Infinity, 2 ** 32],
    levelSweeps: [0, -1, 0.5, NaN, Infinity, 2 ** 32],
    tol: [-1, NaN, Infinity],
    epsilonScaling: [-0.5, 1, 2, NaN, Infinity],
    reach: [0, -1, NaN, -Infinity],
    omega: [0.5, 2, NaN, Infinity],
  };
  for (const [name, values] of Object.entries(invalid)) for (const value of values) {
    const { sink, count } = countedDevice();
    await assert.rejects(sink.solve(problem, { reg: 0.1, [name]: value }), new RegExp(name));
    assert.equal(count(), 0, `${name}=${value}`);
  }
  const { sink, count } = countedDevice();
  await assert.rejects(sink.solve({ ...problem, d: 1.5 }, { reg: 0.1 }), /integer/);
  assert.equal(count(), 0);
});

test('GPU balanced mass feasibility and overflowing totals fail before allocation', async () => {
  for (const invalid of [
    { ...problem, b: [2] },
    { x: [0, 1], y: [0, 1], d: 1, a: [1e308, 1e308], b: [1, 1] },
    { x: [0, 1], y: [0, 1], d: 1, a: [1, 1], b: [1e308, 1e308] },
  ]) {
    const { sink, count } = countedDevice();
    await assert.rejects(sink.solve(invalid, { reg: 0.1 }), /mass/);
    assert.equal(count(), 0);
  }
});

test('GPU preflight keeps supported boundary controls and unequal-mass unbalanced OT', async () => {
  for (const [input, opts] of [
    [problem, { maxIter: 0, tol: 0, epsilonScaling: 0, checkEvery: 1, levelSweeps: 1, omega: 1, reach: Infinity }],
    [{ ...problem, b: [2] }, { reach: 1, omega: 1.5 }],
    [{ ...problem, b: [1 + 1e-12] }, {}],
  ]) {
    const { sink, count } = countedDevice();
    await assert.rejects(sink.solve(input, { reg: 0.1, ...opts }), /device allocation reached/);
    assert.equal(count(), 1);
  }
});
