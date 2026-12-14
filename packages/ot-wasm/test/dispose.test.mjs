// GpuMatmul and GpuMatrix free their GPU memory with dispose(), and `using`
// calls it in every engine: under Symbol.for("Symbol.dispose") (where esbuild
// and Babel output looks when the engine has no Symbol.dispose, as released
// Safari) and under Symbol.dispose when the engine or a polyfill defines one
// (decision o8; the same rule as @topolab/tda's handles). No GPU is
// needed: the objects are built on a stand-in device that counts destroy().
import { test } from "node:test";
import { runInNode } from "./alternate_node.mjs";
import assert from "node:assert/strict";
import ts from "typescript";
import { GpuMatmul, GpuMatrix } from "../dist/src/experimental.js";
import { disposeKeys } from "../dist/src/dispose_keys.js";

const REGISTRY = Symbol.for("Symbol.dispose");

/** A device that records what is destroyed. */
function device() {
  const destroyed = [];
  const buffer = (label) => ({ label, destroy() { destroyed.push(label); } });
  return { destroyed, buffer, dev: { destroy() { destroyed.push("device"); }, limits: { maxStorageBufferBindingSize: 1 << 30 } } };
}

/** A GpuMatmul on a stand-in device, with one pooled buffer and a staging buffer (the constructor is private in TypeScript only). */
function matmul(owns) {
  const d = device();
  const mm = new GpuMatmul(d.dev, null, {}, owns);
  mm.pool.set("in0", d.buffer("pool"));
  mm.staging = d.buffer("staging");
  return { mm, ...d };
}

/** `{ using h = make(); }` as TypeScript compiles it for ES2022 (it reads Symbol.dispose at call time). */
const usingAsTypeScript = (() => {
  const out = ts.transpileModule("export function run(make: () => object): void { { using h = make(); } }", {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS },
  }).outputText;
  const module = { exports: {} };
  new Function("module", "exports", out)(module, module.exports);
  return module.exports.run;
})();

/** `{ using h = make(); }` as esbuild and Babel compile it: Symbol.dispose, else the registry symbol. */
function usingAsEsbuild(make) {
  const h = make();
  const dispose = h[Symbol.dispose ?? REGISTRY];
  if (typeof dispose !== "function") throw new TypeError("Object not disposable");
  dispose.call(h);
}

test("GpuMatrix: dispose frees the buffer once; the matrix is then refused", () => {
  const { mm, buffer, destroyed } = matmul(false);
  const m = new GpuMatrix(mm, buffer("matrix"), 2, 2);
  assert.equal(m.alive, true);
  m.dispose();
  m.dispose();
  assert.deepEqual(destroyed, ["matrix"]);
  assert.equal(m.alive, false);
  assert.throws(() => mm.product(m, m), { name: "RangeError", message: "a has been disposed" });
  assert.throws(() => mm.product({}, m), { name: "TypeError", message: "a must be a GpuMatrix" });
});

test("GpuMatmul: dispose frees its pool and staging buffers, and the device only if it made it", async () => {
  for (const owns of [false, true]) {
    const { mm, destroyed } = matmul(owns);
    mm.dispose();
    mm.dispose();
    assert.deepEqual(destroyed, owns ? ["pool", "staging", "device"] : ["pool", "staging"]);
    await assert.rejects(mm.multiply([1], [1], 1, 1, 1), { name: "Error", message: "GpuMatmul has been disposed" });
    await assert.rejects(mm.chain([[1], [1]], [[1, 1], [1, 1]]), { name: "Error", message: "GpuMatmul has been disposed" });
    assert.throws(() => mm.upload([1], 1, 1), { name: "Error", message: "GpuMatmul has been disposed" });
    await assert.rejects(mm.read(new GpuMatrix(mm, { destroy() {} }, 1, 1)), { name: "Error", message: "GpuMatmul has been disposed" });
  }
});

test("`using` disposes both in every engine: native, TypeScript output, esbuild output, no Symbol.dispose", () => {
  assert.deepEqual(disposeKeys({ dispose: undefined, for: Symbol.for }), [REGISTRY]);
  assert.deepEqual(disposeKeys({ dispose: Symbol.dispose, for: Symbol.for }), Symbol.dispose === REGISTRY ? [REGISTRY] : [REGISTRY, Symbol.dispose]);
  for (const run of [usingAsTypeScript, usingAsEsbuild]) {
    const a = matmul(true);
    run(() => a.mm);
    assert.deepEqual(a.destroyed, ["pool", "staging", "device"], run.name);
    const b = matmul(false);
    run(() => new GpuMatrix(b.mm, b.buffer("matrix"), 1, 1));
    assert.deepEqual(b.destroyed, ["matrix"], run.name);
  }
  // an engine without Symbol.dispose (released Safari): esbuild's lookup falls back to the registry symbol
  const c = matmul(true);
  const m = c.mm;
  assert.equal(typeof m[REGISTRY], "function");
  m[REGISTRY]();
  assert.deepEqual(c.destroyed, ["pool", "staging", "device"]);
  // the keys are not enumerable: they change nothing that lists the object
  assert.deepEqual(Object.keys(GpuMatrix.prototype), []);
});

test("`using` natively, where this Node parses it", async (t) => {
  let run;
  try {
    run = new Function("make", "{ using h = make(); }");
  } catch {
    if (process.env.OT_NODE24) return runInNode(process.env.OT_NODE24, import.meta.url, t.name);
    t.skip("this Node does not parse `using`");
    return;
  }
  const a = matmul(true);
  run(() => a.mm);
  assert.deepEqual(a.destroyed, ["pool", "staging", "device"]);
});
