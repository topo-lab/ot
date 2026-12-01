/**
 * Integration test of the GPU matrix product figure (src/figures/gpu-matmul-figure.ts) through the vendored
 * @topolab/ot/experimental. Node has no WebGPU; `GpuMatmul.create` accepts a device, and a stand-in that only
 * compiles (it has no buffers or queue) lets `multiply` run its wasm path here. That checks, with the figure's
 * matrices: the wasm product against the f64 product (the caption's 1e-6) and against the naive f32 loop (the
 * guide's "bit-identical"), and the path rule the figure reports (a product above cpuMaxFlops reaches the device,
 * which the stand-in cannot serve). The GPU path and upload/product/read run only in the e2e test.
 * Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { GpuMatmul } from "@topolab/ot/experimental";
import {
  DEFAULT_CPU_MAX_FLOPS,
  SIZES,
  f32Scale,
  multiplyPath,
  productF64,
  randomMatrix,
  relDiff,
} from "../../src/figures/gpu-matmul-figure.ts";

/** A device that compiles shaders and pipelines and nothing else. */
function standInDevice() {
  return {
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createComputePipelineAsync: async () => ({}),
    destroy() {},
  } as unknown as GPUDevice;
}

/** The naive f32 loop: C_ij = Σ_p A_ip B_pj, each product and sum rounded to f32, p in order. */
function naiveF32(A: Float32Array, B: Float32Array, n: number, k: number, m: number): Float32Array {
  const C = new Float32Array(n * m);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let p = 0; p < k; p++) s = Math.fround(s + Math.fround(A[i * k + p]! * B[p * m + j]!));
      C[i * m + j] = s;
    }
  return C;
}

test("the wasm path of multiply: error relative to the largest entry below 1e-6 and of the order √k · 2⁻²⁴", async () => {
  const mm = await GpuMatmul.create(standInDevice(), { cpuMaxFlops: Infinity });
  try {
    for (const n of SIZES) {
      const A = randomMatrix(1, n, n);
      const B = randomMatrix(2, n, n);
      const C = await mm.multiply(A, B, n, n, n);
      const ref = productF64(A, B, n, n, n);
      const err = relDiff(C, ref, ref);
      assert.ok(err < 1e-6, `n ${n}: ${err}`);
      assert.ok(err < 4 * f32Scale(n), `n ${n}: ${err} vs √k · 2⁻²⁴ = ${f32Scale(n)}`);
    }
  } finally {
    mm.dispose();
  }
});

test("the guide: the wasm path is bit-identical to the naive f32 loop", async () => {
  const mm = await GpuMatmul.create(standInDevice(), { cpuMaxFlops: Infinity });
  try {
    for (const [n, k, m] of [
      [64, 64, 64],
      [160, 160, 160],
      [17, 33, 9],
    ] as const) {
      const A = randomMatrix(3, n, k);
      const B = randomMatrix(4, k, m);
      const C = await mm.multiply(A, B, n, k, m);
      assert.deepEqual(C, naiveF32(A, B, n, k, m), `${n} × ${k} · ${k} × ${m}`);
    }
  } finally {
    mm.dispose();
  }
});

test("the path the figure reports: multiply stays in wasm exactly when 2·n·k·m ≤ cpuMaxFlops", async () => {
  const mm = await GpuMatmul.create(standInDevice());
  const zero = await GpuMatmul.create(standInDevice(), { cpuMaxFlops: 0 });
  try {
    for (const n of SIZES) {
      const A = randomMatrix(1, n, n);
      const B = randomMatrix(2, n, n);
      const ran = await mm.multiply(A, B, n, n, n).then(
        () => "wasm",
        () => "webgpu", // reached the device, which the stand-in cannot serve
      );
      assert.equal(ran, multiplyPath(n, n, n, DEFAULT_CPU_MAX_FLOPS), `n ${n}`);
      const ranZero = await zero.multiply(A, B, n, n, n).then(
        () => "wasm",
        () => "webgpu",
      );
      assert.equal(ranZero, multiplyPath(n, n, n, 0), `n ${n}, cpuMaxFlops 0`);
    }
  } finally {
    mm.dispose();
    zero.dispose();
  }
});

test("the f64 reference product of the largest size takes well under 50 ms", () => {
  const n = 256;
  const A = randomMatrix(1, n, n);
  const B = randomMatrix(2, n, n);
  productF64(A, B, n, n, n);
  let worst = 0;
  for (let r = 0; r < 3; r++) {
    const t0 = performance.now();
    productF64(A, B, n, n, n);
    worst = Math.max(worst, performance.now() - t0);
  }
  assert.ok(worst < 50, `${worst} ms`);
});
