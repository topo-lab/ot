// load(), unload() and isLoaded(): load is idempotent and can be retried
// after a failure; unload drops the instance so its memory can be reclaimed,
// and functions that need the module say so until the next load. The tests
// run in order on one module graph (this file's process).
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import * as api from "../dist/src/index.js";

const wasm = await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
const notLoaded = { name: "Error", message: "@topolab/ot is not loaded: await load() first" };
const H = [0.5, 0.5], C = [0, 1, 1, 0];

test("before load: functions that need the module throw an Error; pointCloud, which does not, works", () => {
  assert.equal(api.isLoaded(), false);
  assert.throws(() => api.version(), notLoaded);
  assert.throws(() => api.sinkhorn(H, H, C, { reg: 1 }), notLoaded);
  assert.throws(() => api.emd(H, H, C), notLoaded);
  assert.throws(() => api.pairwiseCost({ coords: Float64Array.of(0), d: 1 }, { coords: Float64Array.of(1), d: 1 }), notLoaded);
  // Rust since 2026-10-15: they need the module like every other function
  assert.throws(() => api.randomDirections(2, 3), notLoaded);
  assert.throws(() => api.emdVerify([1], [1], [0], { plan: [1], cost: 0, u: [0], v: [0] }), notLoaded);
  assert.equal(api.pointCloud([[1, 2]]).d, 2);
});

test("a failed load is not kept: a later call retries; a successful one is", async () => {
  await assert.rejects(() => api.load(new Uint8Array([0, 1, 2, 3])), WebAssembly.CompileError);
  assert.equal(api.isLoaded(), false);
  const first = api.load(wasm);
  assert.equal(api.load(new Uint8Array([9, 9, 9])), first, "a load in progress is shared, its source kept");
  await first;
  assert.equal(api.isLoaded(), true);
  // loaded: a second call with garbage neither reloads nor throws
  await api.load(new Uint8Array([9, 9, 9]));
  assert.match(api.version(), /^\d+\.\d+\.\d+$/);
});

test("unload drops the module; results already returned stay valid; load brings it back", async () => {
  // a large emd keeps nothing (its scratch is released), a small one keeps its scratch address
  const big = api.emd(new Float64Array(400).fill(1 / 400), new Float64Array(400).fill(1 / 400), new Float64Array(400 * 400).map((_, e) => (e % 401) / 401));
  const small = api.emd([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1]);
  const s = api.sinkhorn(H, H, C, { reg: 0.5 });
  api.unload();
  assert.equal(api.isLoaded(), false);
  assert.throws(() => api.emd(H, H, C), notLoaded);
  assert.throws(() => api.sinkhornPlan(H, H, C, s.f, s.g, 0.5), notLoaded);
  api.unload(); // a second unload does nothing
  // copies, not views of the dropped memory
  assert.ok(Math.abs(small.cost - 1.1) < 1e-12 && small.plan.length === 4 && big.plan.length === 160000);
  assert.ok(s.f.every(Number.isFinite));
  await api.load(wasm);
  assert.equal(api.isLoaded(), true);
  // a fresh instance: emd reserves its scratch again instead of writing to the old address
  const again = api.emd([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1]);
  assert.deepEqual([again.cost, Array.from(again.plan)], [small.cost, Array.from(small.plan)]);
  assert.equal(api.emdVerify([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1], again).ok, true);
});

test("unload while a load is in progress: that load rejects and drops its instance; the next one works", async () => {
  api.unload();
  const pending = api.load(wasm);
  api.unload();
  await assert.rejects(pending, { name: "Error", message: "@topolab/ot: unload() was called while load() was in progress" });
  assert.equal(api.isLoaded(), false);
  assert.throws(() => api.version(), notLoaded);
  // a load started right after the unload waits for the overtaken one, then instantiates afresh
  const p1 = api.load(wasm);
  api.unload();
  const p2 = api.load(wasm);
  await assert.rejects(p1);
  await p2;
  assert.equal(api.isLoaded(), true);
  assert.ok(Math.abs(api.emd([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1]).cost - 1.1) < 1e-12);
});

test("in Node, load() without a source reads the packaged binary, and a file: URL or its string is read from the file", async () => {
  const file = new URL("../pkg/ot_wasm_bg.wasm", import.meta.url);
  for (const source of [undefined, file, file.href, Promise.resolve(file)]) {
    api.unload();
    await api.load(source);
    assert.equal(api.isLoaded(), true, `load(${source === undefined ? "" : String(source)})`);
    assert.ok(Math.abs(api.emd([0.4, 0.6], [0.5, 0.5], [1, 3, 2, 1]).cost - 1.1) < 1e-12);
  }
  // a missing file is the file system's error, and the failed load is not kept
  api.unload();
  await assert.rejects(api.load(new URL("./no-such.wasm", file)), { code: "ENOENT" });
  assert.equal(api.isLoaded(), false);
  await api.load();
  assert.equal(api.isLoaded(), true);
});

for (const mode of ["success", "unload", "failure", "cancel"]) {
  test("release_source_on_settle " + mode, () => {
    execFileSync(process.execPath, ["--expose-gc", fileURLToPath(new URL("./load_gc.mjs", import.meta.url)), mode]);
  });
}

test("a rejected load overtaken by unload cannot clear a queued retry", async () => {
  api.unload();
  let release;
  const held = new Promise(resolve => { release = resolve; });
  const bad = api.load(held);
  api.unload();
  const retry = api.load(wasm);
  release(Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0));
  await assert.rejects(bad);
  await retry;
  assert.equal(api.load(), retry);
  assert.equal(api.emd([1], [1], [2]).cost, 2);
});

test("copied plans and scratch state across unload, reload and rejection", async () => {
  await api.load(wasm);
  const a = api.emd(H, H, C);
  api.unload();
  assert.throws(() => api.emd(H, H, C), notLoaded);
  await api.load(wasm);
  const b = api.emd([1], [0.25, 0.75], [0, 4]);
  assert.throws(() => api.emd([1], [2], [0]), /mass/);
  const again = api.emd(H, H, C);
  assert.deepEqual([...b.plan], [0.25, 0.75]);
  assert.equal(b.cost, 3);
  for (const result of [a, again]) {
    assert.equal(result.cost, 0);
    assert.deepEqual([...result.plan], [0.5, 0, 0, 0.5]);
  }
  api.unload();
});

test("a data URL loads in Node and unloading invalidates the memory accessor", async () => {
  const { wasmMemory } = await import("../dist/src/load.js");
  api.unload();
  await api.load("data:application/wasm;base64," + wasm.toString("base64"));
  assert.equal(api.emd([1], [1], [4]).cost, 4);
  assert.ok(wasmMemory().buffer.byteLength > 0);
  api.unload();
  assert.throws(wasmMemory, notLoaded);
});

test("a file URL still loads on Node without getBuiltinModule", async () => {
  const original = Object.getOwnPropertyDescriptor(process, "getBuiltinModule");
  try {
    Object.defineProperty(process, "getBuiltinModule", { value: undefined, configurable: true });
    await api.load(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
    assert.equal(api.emd([1], [1], [3]).cost, 3);
  } finally {
    if (original) Object.defineProperty(process, "getBuiltinModule", original);
    else delete process.getBuiltinModule;
    api.unload();
  }
});

test("a direction larger than Wasm memory rejects and a smaller request succeeds", async () => {
  const { smallMemory } = await import("./small-memory.mjs");
  // A single 4 MiB direction cannot be split across pieces of a 2 MiB instance.
  await api.load(smallMemory(wasm, 32));
  try {
    assert.throws(() => api.randomDirections(1, 1 << 19), {
      name: "RangeError", code: "TOO_LARGE", message: /directions-scratch/,
    });
    assert.equal(Math.abs(api.randomDirections(1, 1)[0]), 1);
  } finally {
    api.unload();
  }
});

test("a stream error from a supplied Wasm module becomes a RangeError", async () => {
  const { directionsBeforeStart } = await import("./trapping-export.mjs");
  await api.load(directionsBeforeStart(wasm));
  try {
    assert.throws(() => api.randomDirections(2, 3), {
      name: "RangeError", message: /rows.*requested after the stream is started/,
    });
  } finally {
    api.unload();
  }
  await api.load(wasm);
  assert.equal(api.randomDirections(2, 3).length, 6);
  api.unload();
});
