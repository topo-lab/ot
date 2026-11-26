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
    [{ ...problem, c: [0] }, { reg: 0.1 }, { name: "TypeError", message: 'GpuSinkhorn.solve: unknown key "c" in problem' }],
    [{ ...problem, A: [1] }, { reg: 0.1 }, { name: "TypeError", message: 'GpuSinkhorn.solve: unknown key "A" in problem (did you mean "a"?)' }],
    [{ ...problem, x: { ...problem.x, n: 1 } }, { reg: 0.1 }, { name: "TypeError", message: 'GpuSinkhorn.solve: unknown key "n" in x' }],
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

test('GPU solve: unknown options, entries that are not numbers, cost over reg and device limits fail before allocation', async () => {
  const two = { x: cloud(0, 1), y: cloud(0, 1), a: [0.5, 0.5], b: [0.5, 0.5] };
  for (const [input, opts, error] of [
    [problem, { reg: 0.1, maxiter: 5 }, { name: 'TypeError', message: 'GpuSinkhorn.solve: unknown option "maxiter" (did you mean "maxIter"?)' }],
    [problem, { reg: 0.1, method: 'log' }, { name: 'TypeError', message: 'GpuSinkhorn.solve: unknown option "method"' }],
    [{ ...two, a: ['0.5', 0.5] }, { reg: 0.1 }, { name: 'TypeError', message: 'a[0] must be a number, got string 0.5' }],
    [{ ...two, b: [0.5, null] }, { reg: 0.1 }, { name: 'TypeError', message: 'b[1] must be a number, got null' }],
    // |x − y|² up to 1e30 over reg = 1e-20 overflows f32 in the kernels
    [{ x: cloud(0), y: cloud(1e15), a: [1], b: [1] }, { reg: 1e-20 }, { name: 'RangeError', message: /^reg=1e-20 is too small for points whose squared diameter is 9\.99999\d+e\+29: the cost over reg overflows f32/ }],
  ]) {
    const { sink, count } = countedDevice();
    await assert.rejects(sink.solve(input, opts), error);
    assert.equal(count(), 0);
  }
  // a device whose buffers cannot hold the points
  let allocations = 0;
  const small = new GpuSinkhorn({ limits: { maxStorageBufferBindingSize: 64, maxBufferSize: 1 << 30 }, createBuffer() { allocations++; throw new Error('device allocation reached'); } }, null, null, null);
  const five = Float64Array.from([0, 1, 2, 3, 4]);
  await assert.rejects(small.solve({ x: { coords: five, d: 1 }, y: { coords: five, d: 1 }, a: [0.2, 0.2, 0.2, 0.2, 0.2], b: [0.2, 0.2, 0.2, 0.2, 0.2] }, { reg: 0.1 }), {
    name: 'RangeError', message: "x and y: 5 points need a 80-byte buffer, above this device's limit of 64 bytes",
  });
  assert.equal(allocations, 0);
});

test('GPU solve: Float32Array weights whose totals differ by their f32 rounding are balanced', async () => {
  const pts = (k) => ({ coords: Float64Array.from({ length: k }, (_, i) => i / k), d: 1 });
  // 1/30 and 1/50 in f32: the totals are 1.0000000521540642 and 0.9999999776482582
  const a = new Float32Array(30).fill(1 / 30), b = new Float32Array(50).fill(1 / 50);
  for (const [x, y] of [[a, b], [a, new Float64Array(50).fill(1 / 50)]]) {
    const { sink, count } = countedDevice();
    await assert.rejects(sink.solve({ x: pts(30), y: pts(50), a: x, b: y }, { reg: 0.1 }), /device allocation reached/);
    assert.equal(count(), 1);
  }
  // a real difference is still refused
  const { sink, count } = countedDevice();
  await assert.rejects(sink.solve({ x: pts(30), y: pts(50), a, b: new Float32Array(50).fill(1.01 / 50) }, { reg: 0.1 }), { name: 'RangeError', message: /^balanced OT needs equal mass/ });
  assert.equal(count(), 0);
});

test('GPU classes refuse a device that is not a GPUDevice', async () => {
  await assert.rejects(GpuSinkhorn.create({}), { name: 'TypeError', message: 'GpuSinkhorn.create: device must be a GPUDevice, got an object' });
  const { GpuMatmul } = await import('../dist/src/experimental.js');
  await assert.rejects(GpuMatmul.create({}), { name: 'TypeError', message: 'GpuMatmul.create: device must be a GPUDevice, got an object' });
});

// A device that records nothing but lets GpuMatmul run its host-side code.
function fakeDevice(hooks = {}) {
  const buffer = (size) => ({
    size, destroyed: false,
    destroy() { this.destroyed = true; },
    mapAsync() { return hooks.mapAsync ? hooks.mapAsync(this) : Promise.resolve(); },
    getMappedRange(_o, bytes) { if (this.destroyed) throw new Error('OperationError: buffer destroyed'); return new ArrayBuffer(bytes ?? size); },
    unmap() {},
  });
  return {
    limits: { maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28, maxComputeWorkgroupsPerDimension: 65535 },
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}) }),
    createBuffer: ({ size }) => buffer(size),
    createCommandEncoder: () => ({ copyBufferToBuffer() {}, beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }), finish: () => ({}) }),
    createBindGroup: () => ({}),
    queue: { submit() {}, writeBuffer() {}, onSubmittedWorkDone: () => new Promise((r) => setTimeout(r, 5)) },
    destroy() {},
  };
}
globalThis.GPUBufferUsage ??= { STORAGE: 128, COPY_DST: 8 };
Object.assign(globalThis.GPUBufferUsage, { COPY_SRC: 4, MAP_READ: 1, MAP_WRITE: 2, UNIFORM: 64 });
globalThis.GPUMapMode ??= { READ: 1, WRITE: 2 };

test('GpuMatmul: dimensions that are not numbers are TypeErrors in chain and upload, as in multiply', async () => {
  const { GpuMatmul } = await import('../dist/src/experimental.js');
  const mm = await GpuMatmul.create(fakeDevice(), { cpuMaxFlops: 0 });
  await assert.rejects(mm.multiply([1], [1], '1', 1, 1), { name: 'TypeError', message: 'n must be a number, got string 1' });
  await assert.rejects(mm.chain([[1], [1]], [['1', 1], [1, 1]]), { name: 'TypeError', message: 'shapes[0][0] must be a number, got string 1' });
  await assert.rejects(mm.chain([[1], [1]], [[1, 1], [1, null]]), { name: 'TypeError', message: 'shapes[1][1] must be a number, got null' });
  assert.throws(() => mm.upload([1], '1', 1), { name: 'TypeError', message: 'rows must be a number, got string 1' });
  assert.throws(() => mm.upload([1], 1, undefined), { name: 'TypeError', message: 'cols must be a number, got undefined' });
  mm.dispose();
});

test('GpuMatmul: on a device passed in, dispose() makes a pending sync() and a settled readback reject', async () => {
  const { GpuMatmul } = await import('../dist/src/experimental.js');
  const gone = { name: 'Error', message: 'GpuMatmul has been disposed' };
  // dispose() leaves a device passed in alive, so its queue still resolves
  const a = await GpuMatmul.create(fakeDevice(), { cpuMaxFlops: 0 });
  const pending = a.sync();
  a.dispose();
  await assert.rejects(pending, gone);
  // dispose() between a mapping that settled and the copy out of it
  let mm;
  mm = await GpuMatmul.create(fakeDevice({ mapAsync: () => Promise.resolve().then(() => mm.dispose()) }), { cpuMaxFlops: 0 });
  const mat = mm.upload([1, 2, 3, 4], 2, 2);
  await assert.rejects(mm.read(mat), gone);
});
