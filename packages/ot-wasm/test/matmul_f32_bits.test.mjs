// The wasm path of GpuMatmul (the matmul_f32 export) is bit-identical to the
// naive f32 triple loop: each entry summed in increasing k from zero, with a
// separate f32 multiply and add. Math.fround of a double product or sum of
// two f32 values is that f32 operation exactly (a double holds both).
// Every column count from 1 to 40 (every remainder past the 16-column panels,
// and every width under 16) and odd shapes up to 300.
import { test } from "node:test";
import assert from "node:assert/strict";
import * as api from "../dist/src/index.js";

function lcg(seed) {
  let s = seed >>> 0;
  return () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;
}

// Mixed signs and scales, with zeros, negative zeros and subnormals.
function entries(len, r) {
  return Float32Array.from({ length: len }, () => {
    const u = r();
    if (u < 1 / 64) return 0;
    if (u < 2 / 64) return -0;
    if (u < 3 / 64) return (r() - 0.5) * 2 ** -128;
    return (r() - 0.5) * 2 ** Math.floor(r() * 61 - 30);
  });
}

function naive(a, b, n, k, m) {
  const c = new Float32Array(n * m);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      let x = 0;
      for (let kk = 0; kk < k; kk++) x = Math.fround(x + Math.fround(a[i * k + kk] * b[kk * m + j]));
      c[i * m + j] = x;
    }
  }
  return c;
}

test("matmul_f32 gives the naive f32 loop's bits", async () => {
  await api.load();
  const raw = await import("../pkg/ot_wasm.js");
  const r = lcg(20261126);
  const shapes = [];
  for (let m = 1; m <= 40; m++) for (const [n, k] of [[1, 9], [3, 16], [8, 5], [13, 33]]) shapes.push([n, k, m]);
  shapes.push([2, 180, 100], [5, 64, 47], [17, 300, 33], [129, 64, 143], [180, 180, 15], [300, 7, 257], [64, 64, 64], [33, 1, 300]);
  for (const [n, k, m] of shapes) {
    const a = entries(n * k, r), b = entries(k * m, r);
    const got = raw.matmul_f32(a, b, n, k, m);
    const want = naive(a, b, n, k, m);
    assert.deepEqual(new Uint32Array(got.buffer, got.byteOffset, got.length), new Uint32Array(want.buffer), `(${n}, ${k}, ${m})`);
  }
  api.unload();
});
