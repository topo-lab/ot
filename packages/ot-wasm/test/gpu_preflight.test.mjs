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
const cloud = (...v) => ({ coords: Float64Array.from(v), d: 1 });
const problem = { x: cloud(0), y: cloud(1), a: [1], b: [1] };

test('GPU solve rejects invalid controls before any device allocation', async () => {
  const invalid = {
    maxIter: [-1, 0.5, NaN, Infinity, 2 ** 32],
    checkEvery: [0, -1, 0.5, NaN, Infinity, 2 ** 32],
    levelSweeps: [0, -1, 0.5, NaN, Infinity, 2 ** 32],
    tol: [-1, NaN, Infinity],
    epsilonScaling: [-0.5, 1, 2, NaN, Infinity],
    regM: [0, -1, NaN, -Infinity],
    omega: [0.5, 2, NaN, Infinity],
  };
  for (const [name, values] of Object.entries(invalid)) for (const value of values) {
    const { sink, count } = countedDevice();
    await assert.rejects(sink.solve(problem, { reg: 0.1, [name]: value }), (e) => e instanceof RangeError && e.message.startsWith(name));
    assert.equal(count(), 0, `${name}=${value}`);
  }
  for (const [input, opts, error] of [
    [{ ...problem, x: { coords: Float64Array.of(0), d: 1.5 } }, { reg: 0.1 }, { name: "RangeError", message: "x.d must be an integer from 1 to 4294967295, got 1.5" }],
    [{ ...problem, x: { coords: new Float64Array(5), d: 5 }, y: { coords: new Float64Array(5), d: 5 } }, { reg: 0.1 }, { name: "RangeError", message: /^x\.d must be from 1 to 4/ }],
    [{ ...problem, y: { coords: new Float64Array(2), d: 2 } }, { reg: 0.1 }, { name: "RangeError", message: "y.d must equal x.d (1), got 2" }],
    [{ ...problem, x: [0] }, { reg: 0.1 }, { name: "TypeError", message: /^x must be a point cloud/ }],
    [{ ...problem, a: "1" }, { reg: 0.1 }, { name: "TypeError", message: /^a must be a Float32Array, a Float64Array or an array of numbers/ }],
    [{ ...problem, b: [1, 1] }, { reg: 0.1 }, { name: "RangeError", message: "b must have one weight per point of y (1), got length 2" }],
    [problem, {}, { name: "TypeError", message: "reg must be a number, got undefined" }],
    [problem, { reg: 0.1, maxIter: "5" }, { name: "TypeError", message: "maxIter must be a number, got string 5" }],
    [problem, { reg: 1e-50 }, { name: "RangeError", message: /^reg must be > 0 and finite in f32/ }],
  ]) {
    const { sink, count } = countedDevice();
    await assert.rejects(sink.solve(input, opts), error);
    assert.equal(count(), 0);
  }
});

test('GPU balanced mass feasibility and overflowing totals fail before allocation', async () => {
  for (const invalid of [
    { ...problem, b: [2] },
    { x: cloud(0, 1), y: cloud(0, 1), a: [1e308, 1e308], b: [1, 1] },
    { x: cloud(0, 1), y: cloud(0, 1), a: [1, 1], b: [1e308, 1e308] },
  ]) {
    const { sink, count } = countedDevice();
    await assert.rejects(sink.solve(invalid, { reg: 0.1 }), (e) => e instanceof RangeError && /mass/.test(e.message));
    assert.equal(count(), 0);
  }
});

test('GPU preflight keeps supported boundary controls and unequal-mass unbalanced OT', async () => {
  for (const [input, opts] of [
    [problem, { maxIter: 0, tol: 0, epsilonScaling: 0, checkEvery: 1, levelSweeps: 1, omega: 1, regM: Infinity }],
    [{ ...problem, b: [2] }, { regM: 1, omega: 1.5 }],
    [{ ...problem, b: [1 + 1e-12] }, {}],
  ]) {
    const { sink, count } = countedDevice();
    await assert.rejects(sink.solve(input, { reg: 0.1, ...opts }), /device allocation reached/);
    assert.equal(count(), 1);
  }
});
