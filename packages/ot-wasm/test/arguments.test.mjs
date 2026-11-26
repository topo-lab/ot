// Arguments: unknown option keys, entries of number arrays, typed arrays from
// another realm, and the sources load() takes.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import vm from "node:vm";
import * as ot from "../dist/src/index.js";
import { GpuMatmul } from "../dist/src/experimental.js";

const wasmFile = new URL("../pkg/ot_wasm_bg.wasm", import.meta.url);
const bytes = readFileSync(wasmFile);
await ot.load(bytes);

const H = [0.5, 0.5], C = [0, 1, 1, 0];
const line = (...v) => ({ coords: Float64Array.from(v), d: 1 });
const unknown = (fn, key, near) => ({ name: "TypeError", message: `${fn}: unknown option "${key}"${near ? ` (did you mean "${near}"?)` : ""}` });

test("an unknown option key is a TypeError naming the function and the key", () => {
  const calls = {
    pairwiseCost: (o) => ot.pairwiseCost(line(0), line(1), o),
    sinkhorn: (o) => ot.sinkhorn(H, H, C, { reg: 0.1, ...o }),
    sinkhornDivergence: (o) => ot.sinkhornDivergence(H, H, C, C, C, { reg: 0.1, ...o }),
    sinkhornUnbalanced: (o) => ot.sinkhornUnbalanced(H, H, C, { reg: 0.1, regM: 1, ...o }),
    emd: (o) => ot.emd(H, H, C, o),
    emdVerify: (o) => ot.emdVerify(H, H, C, ot.emd(H, H, C), o),
    wasserstein1d: (o) => ot.wasserstein1d([0], [1], o),
    slicedWasserstein: (o) => ot.slicedWasserstein(line(0), line(1), { projections: [1], ...o }),
    randomDirections: (o) => ot.randomDirections(2, 2, o),
    barycenter: (o) => ot.barycenter([1, 0, 0, 1], 2, C, H, { reg: 0.5, ...o }),
    gromovWasserstein: (o) => ot.gromovWasserstein(C, C, H, H, { reg: 1, ...o }),
    diagramWasserstein: (o) => ot.diagramWasserstein([0, 1], [0, 2], { order: 1, ...o }),
  };
  for (const [fn, call] of Object.entries(calls)) assert.throws(() => call({ foo: 1 }), unknown(fn, "foo"), fn);
  // a key that differs from a known one only in case
  assert.throws(() => ot.sinkhorn(H, H, C, { reg: 0.1, maxiter: 1 }), unknown("sinkhorn", "maxiter", "maxIter"));
  assert.throws(() => ot.diagramWasserstein([0, 1], [], { order: 1, internalp: 2 }), unknown("diagramWasserstein", "internalp", "internalP"));
  // other names are not guessed
  assert.throws(() => ot.sinkhorn(H, H, C, { reg: 0.1, tolerance: 1e9 }), unknown("sinkhorn", "tolerance"));
  // an option of another function
  assert.throws(() => ot.sinkhorn(H, H, C, { reg: 0.1, regM: 1 }), unknown("sinkhorn", "regM"));
  assert.throws(() => ot.sinkhornDivergence(H, H, C, C, C, { reg: 0.1, method: "dense" }), unknown("sinkhornDivergence", "method"));
  // a known key set to undefined reads as absent
  assert.equal(ot.sinkhorn(H, H, C, { reg: 0.1, maxIter: undefined, method: undefined }).converged, true);
});

test("an unknown option key of the GPU classes is a TypeError before any GPU work", async () => {
  await assert.rejects(GpuMatmul.create(undefined, { cpuMaxflops: 0 }), unknown("GpuMatmul.create", "cpuMaxflops", "cpuMaxFlops"));
});

test("an unknown key of an input object is a TypeError naming the function, the object and the key", async () => {
  const key = (fn, key, where, near) => ({ name: "TypeError", message: `${fn}: unknown key "${key}" in ${where}${near ? ` (did you mean "${near}"?)` : ""}` });
  const x = line(0, 1), y = line(1, 2);
  assert.throws(() => ot.pairwiseCost({ ...x, n: 2 }, y), key("pairwiseCost", "n", "x"));
  assert.throws(() => ot.pairwiseCost(x, { ...y, D: 1 }), key("pairwiseCost", "D", "y", "d"));
  assert.throws(() => ot.slicedWasserstein({ ...x, weights: [1, 1] }, y, { projections: [1] }), key("slicedWasserstein", "weights", "x"));
  const r = ot.emd(H, H, C);
  assert.equal(ot.emdVerify(H, H, C, r).ok, true);
  assert.equal(ot.emdVerify(H, H, C, structuredClone(r)).ok, true);
  assert.equal(ot.emdVerify(H, H, C, { plan: r.plan, cost: r.cost, u: r.u, v: r.v }).ok, true);
  assert.throws(() => ot.emdVerify(H, H, C, { ...r, tol: 1e-6 }), key("emdVerify", "tol", "result"));
  assert.throws(() => ot.emdVerify(H, H, C, { ...r, Plan: r.plan }), key("emdVerify", "Plan", "result", "plan"));
  // a pointCloud is accepted as it is, and so is a key set to undefined that the object has
  assert.equal(ot.pairwiseCost(ot.pointCloud([[0], [1]]), y).length, 4);
});

test("entries of number arrays must be numbers", () => {
  const wrong = (name, i, what) => ({ name: "TypeError", message: `${name}[${i}] must be a number, got ${what}` });
  assert.throws(() => ot.emd(["0.5", 0.5], H, C), wrong("a", 0, "string 0.5"));
  assert.throws(() => ot.emd([0.5, null], H, C), wrong("a", 1, "null"));
  assert.throws(() => ot.emd(H, [0.5, true], C), wrong("b", 1, "boolean true"));
  assert.throws(() => ot.emd(H, H, [0, 1, undefined, 0]), wrong("M", 2, "undefined"));
  // eslint-disable-next-line no-sparse-arrays
  assert.throws(() => ot.emd(H, H, [0, , 1, 0]), wrong("M", 1, "a hole"));
  assert.throws(() => ot.sinkhorn(["0.5", 0.5], H, C, { reg: 0.1 }), wrong("a", 0, "string 0.5"));
  assert.throws(() => ot.emdVerify(H, H, ["0", 1, 1, 0], ot.emd(H, H, C)), wrong("M", 0, "string 0"));
  assert.throws(() => ot.wasserstein1d([0, "1"], [1]), wrong("x", 1, "string 1"));
  assert.throws(() => ot.diagramWasserstein(["0", "1"], [], { order: 1 }), wrong("D", 0, "string 0"));
  assert.throws(() => ot.diagramBottleneck([0, 1], [0, null]), wrong("E", 1, "null"));
  assert.throws(() => ot.barycenter([1, 0, 0, 1], 2, C, [0.5, "0.5"], { reg: 0.5 }), wrong("weights", 1, "string 0.5"));
  assert.throws(() => ot.pointCloud([["1", "2"]]), { name: "TypeError", message: "rows[0][0] must be a number, got string 1" });
  // eslint-disable-next-line no-sparse-arrays
  assert.throws(() => ot.pointCloud([[1, 2], [3, , ]]), { name: "TypeError", message: "rows[1][1] must be a number, got a hole" });
  // non-finite numbers keep their documented rule (a RangeError from the engine)
  assert.throws(() => ot.emd([0.5, NaN], H, C), { name: "RangeError" });
  // the values of the result emdVerify judges are a violation, not an exception
  assert.equal(ot.emdVerify(H, H, C, { ...ot.emd(H, H, C), plan: ["0.5", 0, 0, 0.5] }).ok, false);
});

test("typed arrays from another realm are accepted", () => {
  const other = vm.createContext({});
  const f64 = (v) => vm.runInContext(`new Float64Array(${JSON.stringify(v)})`, other);
  assert.notEqual(Object.getPrototypeOf(f64([1])), Float64Array.prototype);
  const r = ot.emd(f64(H), f64(H), f64(C));
  assert.equal(r.cost, 0);
  assert.equal(ot.sinkhorn(f64(H), f64(H), f64(C), { reg: 0.1 }).converged, true);
  assert.equal(ot.diagramWasserstein(f64([0, 1]), f64([0, 1]), { order: 1 }).distance, 0);
  assert.deepEqual(Array.from(ot.pairwiseCost({ coords: f64([0, 0]), d: 2 }, { coords: f64([3, 4]), d: 2 })), [25]);
  const result = { plan: f64(Array.from(r.plan)), cost: r.cost, u: f64(Array.from(r.u)), v: f64(Array.from(r.v)) };
  assert.deepEqual(ot.emdVerify(f64(H), f64(H), f64(C), result), { ok: true, reason: "" });
  // a typed array of another kind is named as what it is
  assert.throws(() => ot.emd(vm.runInContext("new Float32Array([0.5, 0.5])", other), H, C), {
    name: "TypeError",
    message: "a must be a Float64Array or an array of numbers, got a Float32Array",
  });
});

test("load takes a DataView and bytes from another realm, and names a file path as the mistake", async () => {
  const sources = {
    DataView: () => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength),
    "Uint8Array of another realm": () => {
      const u = vm.runInNewContext(`new Uint8Array(${bytes.length})`);
      u.set(bytes);
      return u;
    },
    "file URL": () => pathToFileURL(wasmFile.pathname),
  };
  for (const [name, source] of Object.entries(sources)) {
    ot.unload();
    await ot.load(source());
    assert.equal(ot.version(), "0.2.0", name);
  }
  ot.unload();
  await assert.rejects(ot.load("/no/such/ot.wasm"), {
    name: "TypeError",
    message: 'load: in Node a string source must be a URL, got "/no/such/ot.wasm"; pass a URL (for a file path, pathToFileURL(path) of node:url) or the module\'s bytes (for example from fs.readFile)',
  });
  // a failed load is not kept
  await ot.load(bytes);
  assert.equal(ot.isLoaded(), true);
});
