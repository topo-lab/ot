// Node smoke test for the wasm-bindgen output (run after scripts/build_wasm.sh).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import init, * as ot from "../pkg/ot_wasm.js";

const wasm = await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
await init({ module_or_path: wasm });

test("version", () => assert.match(ot.version(), /^\d+\.\d+\.\d+/));

test("emd hand-solved 2x2", () => {
  // [cost, pivots, k, support (k), mass (k), u (n), v (m)]
  const r = ot.emd_solve(new Float64Array([0.4, 0.6]), new Float64Array([0.5, 0.5]), new Float64Array([1, 3, 2, 1]), 0);
  assert.ok(Math.abs(r[0] - 1.1) < 1e-12);
  assert.deepEqual(Array.from(r.subarray(1, 6)), [0, 3, 0, 2, 3]);
  assert.deepEqual(Array.from(r.subarray(6, 9)).map((v) => +v.toFixed(12)), [0.4, 0.1, 0.5]);
  assert.equal(r.length, 13);
});

test("sinkhorn two-point symmetric", () => {
  const a = new Float64Array([0.5, 0.5]);
  const c = new Float64Array([0, 1, 1, 0]);
  // [transportCost, dualValue, marginalError, iterations, converged, f (n), g (m)]
  const r = ot.sinkhorn_solve(a, a, c, 0.5, 10000, 1e-12, 0.5, 0);
  const sigma = 1 / (1 + Math.exp(-1 / 0.5));
  assert.ok(Math.abs(r[0] - (1 - sigma)) < 1e-8);
  assert.equal(r[4], 1);
  const P = ot.sinkhorn_plan(a, a, c, r.subarray(5, 7), r.subarray(7, 9), 0.5);
  assert.ok(Math.abs(P[0] - 0.5 * sigma) < 1e-8);
});

test("1-D and sliced", () => {
  assert.ok(Math.abs(ot.wasserstein_1d_solve(new Float64Array([0]), new Float64Array([3]), new Float64Array([1]), new Float64Array([1]), 2) - 9) < 1e-14);
  const x = new Float64Array([0, 0, 1, 0]);
  const y = new Float64Array([0, 0, 1, 0]);
  const w = new Float64Array([0.5, 0.5]);
  assert.equal(ot.sliced_wasserstein_solve(x, y, 2, w, w, new Float64Array([1, 0, 0, 1]), 2), 0);
});

test("errors are JS Errors, not traps", () => {
  assert.throws(() => ot.emd_solve(new Float64Array([1]), new Float64Array([0.5]), new Float64Array([1]), 0), /equal mass/);
  assert.throws(() => ot.sinkhorn_solve(new Float64Array([1]), new Float64Array([1]), new Float64Array([1]), 0, 10, 1e-9, 0.5, 0), /reg/);
});
