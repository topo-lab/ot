// Results are plain data (decision g9): plain objects whose own properties
// are typed arrays, numbers and booleans, with no getters and no methods, so
// that postMessage, structuredClone and a spread keep all of them.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { MessageChannel } from "node:worker_threads";
import * as api from "../dist/src/index.js";

await api.load(await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));

const H = [0.5, 0.5], C = [0, 1, 1, 0];
const x = { coords: Float64Array.of(0, 0, 1, 0, 0, 1), d: 2 }, y = { coords: Float64Array.of(1, 1, 2, 0, 0, 2), d: 2 };
const W = [1 / 3, 1 / 3, 1 / 3];
const M = api.pairwiseCost(x, y);

const results = {
  pointCloud: api.pointCloud([[0, 1], [2, 3]]),
  sinkhorn: api.sinkhorn(W, W, M, { reg: 0.5 }),
  sinkhornDivergence: api.sinkhornDivergence(W, W, M, api.pairwiseCost(x, x), api.pairwiseCost(y, y), { reg: 0.5 }),
  sinkhornUnbalanced: api.sinkhornUnbalanced(W, W, M, { reg: 0.5, regM: 1 }),
  emd: api.emd(W, W, M),
  emdVerify: api.emdVerify(W, W, M, api.emd(W, W, M)),
  barycenter: api.barycenter([1, 0, 0, 1], 2, C, H, { reg: 0.5 }),
  entropicGromovWasserstein: api.entropicGromovWasserstein(C, C, H, H, { reg: 0.5 }),
  diagramWasserstein: api.diagramWasserstein([0, 2], [0, 4, 1, 3], { order: 2 }),
  diagramBottleneck: api.diagramBottleneck([0, 2], [0, 4]),
};

/** Post `value` through a MessageChannel and return what arrives. */
function post(value) {
  const { port1, port2 } = new MessageChannel();
  return new Promise((resolve) => {
    port2.once("message", (v) => { port1.close(); port2.close(); resolve(v); });
    port1.postMessage(value);
  });
}

for (const [name, r] of Object.entries(results)) {
  test(`${name}: a plain object of data that survives postMessage whole`, async () => {
    assert.equal(Object.getPrototypeOf(r), Object.prototype);
    for (const [key, d] of Object.entries(Object.getOwnPropertyDescriptors(r))) {
      assert.ok("value" in d && d.enumerable, `${key} is an enumerable data property`);
      const v = d.value;
      assert.ok(ArrayBuffer.isView(v) || ["number", "boolean", "string"].includes(typeof v), `${key} is data`);
    }
    assert.deepEqual(structuredClone(r), r);
    assert.deepEqual(await post(r), r);
    assert.deepEqual({ ...r }, r);
  });
}

test("emd's arrays are views of one buffer, so a clone carries it once", () => {
  const r = results.emd;
  const buffer = r.plan.buffer;
  for (const k of ["support", "mass", "u", "v"]) assert.equal(r[k].buffer, buffer, k);
  const c = structuredClone(r);
  for (const k of ["support", "mass", "u", "v"]) assert.equal(c[k].buffer, c.plan.buffer, k);
});
