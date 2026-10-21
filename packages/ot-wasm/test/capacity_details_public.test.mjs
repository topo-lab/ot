// What a TOO_LARGE error shows the caller. The fields come from
// scripts/memory_runtime.js and scripts/fit_runtime.js; none of them may name a
// private report, and the diagnostic fields are marked internal in the types.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { smallMemory } from "./small-memory.mjs";
import * as api from "../dist/src/index.js";

const bytes = smallMemory(await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));

function overflow(invoke) {
  try { invoke(); } catch (e) { return e; }
  assert.fail("expected TOO_LARGE");
}

test("a capacity reference states size, limit, unit and parameters, not a report number", async () => {
  await api.load(bytes);
  const n = 4096, w = new Float64Array(n).fill(1 / n);
  const error = overflow(() => api.emd(w, w, new Float64Array(n * n)));
  api.unload();
  assert.equal(error.code, "TOO_LARGE");
  const ref = error.details.capacityReference;
  assert.ok(ref, "emd at a stated uniform workload has a measured reference");
  assert.deepEqual(Object.keys(ref).sort(), ["limitBytes", "parameters", "size", "unit"]);
  assert.doesNotMatch(JSON.stringify(error.details) + error.message, /report/i);
});

test("the types mark the diagnostic fields internal and cite no report", async () => {
  const text = await readFile(new URL("../src/memory.ts", import.meta.url), "utf8");
  assert.doesNotMatch(text, /report/i);
  for (const field of ["inUseBytes", "functionId", "phaseId", "recoveryMilliseconds"]) {
    const at = text.indexOf(`readonly ${field}`);
    assert.ok(at > 0, field);
    const doc = text.slice(text.lastIndexOf("/**", at), at);
    assert.match(doc, /@internal/, `${field} is marked @internal`);
  }
});
