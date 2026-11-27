// A buffer that grows past the wasm32 single-allocation ceiling where its size
// is not checked is refused by Rust's standard library with a "capacity
// overflow" panic, before the allocator sees it. memory-phase's panic hook
// (installed by every export's enter()) records it as a refusal of at least
// 2^31 bytes with alignment 0, and the glue reports it as TOO_LARGE. The
// export here writes that record and traps as the hook and the panic do.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { capacityOverflowExport } from "./trapping-export.mjs";
import * as api from "../dist/src/index.js";

const bytes = await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
const tiny = () => [{ coords: Float64Array.of(0), d: 1 }, { coords: Float64Array.of(3), d: 1 }];

test("a capacity-overflow panic is TOO_LARGE with at least 2.00 GiB requested, and the instance recovers", async () => {
  api.unload();
  await api.load(capacityOverflowExport(bytes, "pairwise_cost", 9));
  assert.throws(() => api.pairwiseCost(...tiny()), (e) => {
    assert.ok(e instanceof RangeError, `${e.name}: ${e.message}`);
    assert.equal(e.code, "TOO_LARGE");
    assert.equal(e.details.function, "pairwiseCost");
    assert.equal(e.details.phase, "cost matrix");
    assert.equal(e.details.capacityOverflow, true);
    assert.equal(e.details.alignment, 0);
    assert.equal(e.details.requestedBytes, 2 ** 31);
    assert.ok(e.details.memoryBytes > 0);
    assert.match(e.message, /^pairwiseCost: input too large for WebAssembly memory while building cost matrix; at least 2\.00 GiB requested; exceeds the wasm32 per-allocation ceiling/);
    return true;
  });
  assert.equal(api.isLoaded(), true);
  assert.equal(api.wasserstein1d([0], [1]), 1);
  api.unload();
});

test("a checked refusal knows its size: no 'at least'", async () => {
  await api.load(bytes);
  const raw = await import("../pkg/ot_wasm.js");
  const n = 30_000; // an n×1 by 1×n f32 product: 3.35 GiB of output
  assert.throws(() => raw.matmul_f32(new Float32Array(n), new Float32Array(n), n, 1, n), (e) => {
    assert.equal(e.code, "TOO_LARGE");
    assert.equal(e.details.capacityOverflow, true);
    assert.equal(e.details.alignment, 4);
    assert.equal(e.details.requestedBytes, 4 * n * n);
    // the product's own phase, not another solver's
    assert.equal(e.details.phase, "matrix product");
    assert.match(e.message, /^GpuMatmul: input too large for WebAssembly memory while building matrix product; 3\.35 GiB requested;/);
    assert.doesNotMatch(e.message, /at least/);
    return true;
  });
  assert.deepEqual(api.pairwiseCost(...tiny()), Float64Array.of(9));
  api.unload();
});
