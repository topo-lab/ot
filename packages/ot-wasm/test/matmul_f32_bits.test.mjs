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

// Infinities, NaN, f32's largest value and sums that overflow, on every path
// of the kernel: the row-axpy loop (fewer than 8 rows), the 2×16 tiles on a
// padded panel (9 to 15 columns left), the 8×4 tiles (1 to 4 left after a
// full panel) and the 4×8 tiles (m ≤ 8, or 5 to 8 left). ±∞ · 0 falls in a
// real column and, through the zero padding, in the padded ones. A result is
// the naive loop's bits, or NaN in both (NaN payloads are not specified).
test("matmul_f32 agrees with the naive f32 loop on infinities, NaN and overflow", async () => {
  await api.load();
  const raw = await import("../pkg/ot_wasm.js");
  const r = lcg(271828);
  const MAX = 3.4028234663852886e38; // f32's largest finite value
  const shapes = [[5, 7, 3], [2, 1, 1], [3, 17, 21], [9, 4, 13], [33, 5, 47], [12, 5, 12], [10, 4, 30], [9, 4, 17], [16, 4, 20], [17, 6, 36], [9, 4, 5], [8, 3, 8], [9, 4, 21], [16, 7, 24]];
  for (const [n, k, m] of shapes) {
    const a = entries(n * k, r), b = entries(k * m, r);
    a[0] = Infinity; b[0] = 0;
    if (n > 1) { a[k + k - 1] = -Infinity; b[(k - 1) * m + m - 1] = 0; }
    if (n > 3 && m > 1) for (let kk = 0; kk < k; kk++) { a[2 * k + kk] = MAX; a[3 * k + kk] = MAX / 2; b[kk * m + 1] = 1; }
    a[n * k - 1] = NaN;
    b[Math.floor(k / 2) * m + m - 1] = NaN;
    b[Math.floor((k * m) / 2)] = -Infinity;
    if (k * m > 2) b[k * m - 2] = MAX;
    const got = raw.matmul_f32(a, b, n, k, m);
    const want = naive(a, b, n, k, m);
    const g = new Uint32Array(got.buffer, got.byteOffset, got.length), w = new Uint32Array(want.buffer);
    let infinite = 0, nan = 0;
    for (let i = 0; i < want.length; i++) {
      assert.ok(g[i] === w[i] || (Number.isNaN(got[i]) && Number.isNaN(want[i])), `(${n}, ${k}, ${m}) at ${i}: ${got[i]} vs ${want[i]}`);
      if (Math.abs(got[i]) === Infinity) infinite++;
      if (Number.isNaN(got[i])) nan++;
    }
    assert.ok(infinite > 0 && nan > 0, `(${n}, ${k}, ${m}): ${infinite} infinite, ${nan} NaN`);
  }
  api.unload();
});
