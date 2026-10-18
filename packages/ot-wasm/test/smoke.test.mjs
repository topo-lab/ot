// Node smoke test of the wasm-bindgen output itself (pkg/, private to the
// package; run after scripts/build_wasm.sh).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import init, * as ot from "../pkg/ot_wasm.js";

const wasm = await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
const exports = await init({ module_or_path: wasm });

test("version", () => assert.match(ot.version(), /^\d+\.\d+\.\d+/));

test("the glue exports what the TypeScript API calls, and instance recovery hooks", () => {
  assert.deepEqual(
    Object.keys(ot).filter((k) => k !== "default" && k !== "initSync").sort(),
    [
      "__oom_on_recover", "__oom_status", "__ot_unload", "barycenter_detailed", "directions_error", "directions_first", "directions_next", "emd_error", "emd_reserve", "emd_run",
      "emd_verify", "gromov_detailed", "matmul_f32",
      "pairwise_cost", "persistence_bottleneck", "persistence_wasserstein", "sinkhorn_divergence_detailed",
      "sinkhorn_plan", "sinkhorn_plan_packed", "sinkhorn_solve", "sliced_wasserstein_solve", "unbalanced_solve", "version", "wasserstein_1d_solve",
    ],
  );
});

test("emd hand-solved 2x2 through the scratch exports", () => {
  // a (n), b (m), M (n·m), then [cost, pivots, k, support (k), mass (k), u (n), v (m)]
  const at = ot.emd_reserve(2 + 2 + 4 + 3 * 4 + 1) / 8;
  new Float64Array(exports.memory.buffer).set([0.4, 0.6, 0.5, 0.5, 1, 3, 2, 1], at);
  assert.equal(ot.emd_run(2, 2, 4, 0), 3);
  const r = new Float64Array(exports.memory.buffer).slice(at + 8, at + 8 + 13);
  assert.ok(Math.abs(r[0] - 1.1) < 1e-12);
  assert.deepEqual(Array.from(r.subarray(1, 6)), [0, 3, 0, 2, 3]);
  assert.deepEqual(Array.from(r.subarray(6, 9)).map((v) => +v.toFixed(12)), [0.4, 0.1, 0.5]);
});

test("sinkhorn two-point symmetric", () => {
  const a = new Float64Array([0.5, 0.5]);
  const c = new Float64Array([0, 1, 1, 0]);
  // [cost, dualValue, marginalError, iterations, converged, f (n), g (m)]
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

test("errors are RangeErrors or Errors (or -1 / -2 and a message), not traps", () => {
  const at = ot.emd_reserve(1 + 1 + 1 + 6 + 1) / 8;
  new Float64Array(exports.memory.buffer).set([1, 0.5, 1], at);
  assert.equal(ot.emd_run(1, 1, 1, 0), -1);
  assert.match(ot.emd_error(), /equal mass/);
  assert.throws(() => ot.sinkhorn_solve(new Float64Array([1]), new Float64Array([1]), new Float64Array([1]), 0, 10, 1e-9, 0.5, 0), (e) => e instanceof RangeError && /reg/.test(e.message));
});

test("__ot_unload forgets the instance; the next init instantiates afresh", async () => {
  ot.__ot_unload();
  assert.throws(() => ot.version(), TypeError);
  const again = await init({ module_or_path: wasm });
  assert.notEqual(again.memory, exports.memory);
  assert.match(ot.version(), /^\d+\.\d+\.\d+/);
});
