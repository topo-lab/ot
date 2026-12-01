/**
 * Unit tests of the GPU matrix product figure's pure helpers (src/figures/gpu-matmul-figure.ts).
 * Run by `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_CPU_MAX_FLOPS,
  DEFAULT_SIZE,
  MODES,
  SIZES,
  cpuMaxFlopsOf,
  createOptions,
  f32Scale,
  flops,
  grouped,
  maxAbs,
  multiplyPath,
  productF64,
  randomMatrix,
  range,
  relDiff,
  shade,
} from "../../src/figures/gpu-matmul-figure.ts";

test("sizes, settings and the create options of each setting", () => {
  assert.deepEqual([...SIZES], [64, 160, 256]);
  assert.equal(DEFAULT_SIZE, 256);
  assert.deepEqual([...MODES], ["default", "zero", "infinity"]);
  assert.deepEqual(createOptions("default"), {});
  assert.deepEqual(createOptions("zero"), { cpuMaxFlops: 0 });
  assert.deepEqual(createOptions("infinity"), { cpuMaxFlops: Infinity });
  assert.equal(DEFAULT_CPU_MAX_FLOPS, 16_000_000);
  assert.equal(cpuMaxFlopsOf("default"), 16_000_000);
  assert.equal(cpuMaxFlopsOf("infinity"), Infinity);
});

test("the path rule: wasm when 2·n·k·m ≤ cpuMaxFlops", () => {
  assert.equal(flops(2, 3, 4), 48);
  assert.equal(multiplyPath(64, 64, 64, DEFAULT_CPU_MAX_FLOPS), "wasm");
  assert.equal(multiplyPath(160, 160, 160, DEFAULT_CPU_MAX_FLOPS), "wasm");
  assert.equal(multiplyPath(200, 200, 200, DEFAULT_CPU_MAX_FLOPS), "wasm");
  assert.equal(multiplyPath(256, 256, 256, DEFAULT_CPU_MAX_FLOPS), "webgpu");
  assert.equal(multiplyPath(64, 64, 64, 0), "webgpu");
  assert.equal(multiplyPath(256, 256, 256, Infinity), "wasm");
});

test("random matrices are f32, in [0, 1), reproducible", () => {
  const A = randomMatrix(1, 3, 4);
  assert.ok(A instanceof Float32Array);
  assert.equal(A.length, 12);
  for (const v of A) assert.ok(v >= 0 && v < 1);
  assert.deepEqual(randomMatrix(1, 3, 4), A);
  assert.notDeepEqual(randomMatrix(2, 3, 4), A);
});

test("productF64, maxAbs, relDiff, range, shade, f32Scale, grouped", () => {
  assert.deepEqual(Array.from(productF64([1, 2, 3, 4], [5, 6, 7, 8], 2, 2, 2)), [19, 22, 43, 50]);
  assert.deepEqual(Array.from(productF64([1, 2, 3], [1, 1, 1], 1, 3, 1)), [6]);
  assert.equal(maxAbs([1, -3, 2]), 3);
  assert.equal(relDiff([1, 2], [1, 2.5], [4, 1]), 0.125);
  assert.deepEqual(range([3, -1, 2]), [-1, 3]);
  assert.equal(shade(0, 0, 1), 0.05);
  assert.ok(Math.abs(shade(1, 0, 1) - 0.9) < 1e-15);
  assert.equal(shade(1, 1, 1), 0.05);
  assert.equal(f32Scale(4), 2 ** -23);
  assert.equal(grouped(33554432), "33,554,432");
  assert.equal(grouped(Infinity), "Infinity");
});
