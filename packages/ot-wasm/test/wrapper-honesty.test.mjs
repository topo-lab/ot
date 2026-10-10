// Regression tests for the 2026-09-26 pre-production audit: the wrapper must
// never turn a failure into a plausible-looking answer. Each test names the
// defect it pins. Oracle for the verifier tests: a NaN (or infinite) value, or
// a tolerance that waives the checks, can never be a valid certificate.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile, mkdtemp, cp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import * as api from "../dist/src/index.js";

const PKG = fileURLToPath(new URL("..", import.meta.url));
const wasm = await readFile(join(PKG, "pkg/ot_wasm_bg.wasm"));
await api.initOt(wasm);

const H = [0.5, 0.5], C = [0, 1, 1, 0];

test("emdVerify rejects an all-NaN certificate", () => {
  const msg = api.emdVerify([1], [1], [0], { plan: [NaN], u: [NaN], v: [NaN], cost: NaN, pivots: 0 });
  assert.match(msg, /non-finite|not finite/);
});

test("emdVerify rejects every non-finite field and a tolerance that waives the checks", () => {
  const a = [0.4, 0.6], b = [0.5, 0.5], c = [1, 3, 2, 1];
  // emd returns an EmdResult class whose plan, u and v are getters (not own
  // properties), so a spread copies only cost and pivots: copy the fields.
  const r = api.emd(a, b, c);
  const good = { plan: r.plan, cost: r.cost, u: r.u, v: r.v, pivots: r.pivots };
  assert.equal(api.emdVerify(a, b, c, r), "");
  assert.equal(api.emdVerify(a, b, c, good), "");
  for (const bad of [NaN, Infinity, -Infinity]) {
    assert.match(api.emdVerify(a, b, c, { ...good, plan: [bad, 0, 0.1, 0.5] }), /plan/);
    assert.match(api.emdVerify(a, b, c, { ...good, u: [bad, 0] }), /potential u/);
    assert.match(api.emdVerify(a, b, c, { ...good, v: [0, bad] }), /potential v/);
    assert.match(api.emdVerify(a, b, c, { ...good, cost: bad }), /reported cost/);
    assert.match(api.emdVerify(a, b, [1, bad, 2, 1], good), /cost matrix/);
    assert.match(api.emdVerify([bad, 0.6], b, c, good), /source weights/);
    assert.match(api.emdVerify(a, [0.5, bad], c, good), /target weights/);
    assert.match(api.emdVerify(a, b, c, good, bad), /tolerance/);
  }
  assert.match(api.emdVerify(a, [0, 0], c, good), /target weights/);
  assert.match(api.emdVerify(a, b, c, good, -1e-9), /tolerance/);
  // a zero plan for positive marginals must not pass under a NaN tolerance
  const z = api.emd([1, 0], [1, 0], [0, 1, 1, 0]);
  assert.notEqual(api.emdVerify([1, 0], [1, 0], [0, 1, 1, 0], { plan: [0, 0, 0, 0], cost: z.cost, u: z.u, v: z.v }, NaN), "");
});

test("emdVerify fails closed on a spread or cloned emd result instead of throwing", () => {
  const a = [0.4, 0.6], b = [0.5, 0.5], c = [1, 3, 2, 1];
  const r = api.emd(a, b, c);
  // plan, u and v are getters: a spread and a structured clone keep only cost and pivots
  assert.deepEqual(Object.keys({ ...r }).sort(), ["cost", "pivots"]);
  for (const copy of [{ ...r }, structuredClone(r)])
    assert.equal(api.emdVerify(a, b, c, copy), "plan is missing (a spread or structured clone of an EmdResult drops plan, u and v)");
  assert.match(api.emdVerify(a, b, c, { plan: r.plan, cost: r.cost, v: r.v }), /^u is missing/);
  assert.match(api.emdVerify(a, b, c, { plan: r.plan, cost: r.cost, u: r.u }), /^v is missing/);
  assert.equal(api.emdVerify(a, b, c, null), "result is missing");
  assert.equal(api.emdVerify(a, b, c, undefined), "result is missing");
});

test("barycenter reports convergence and iteration count", () => {
  const ok = api.barycenter([1, 0, 0, 1], 2, C, H, { reg: 0.5, tol: 1e-12 });
  assert.equal(ok.converged, true);
  assert.ok(ok.iterations >= 1 && ok.barycenter instanceof Float64Array && ok.barycenter.length === 2);
  // starved budget: the iterate comes back, flagged as not converged
  const starved = api.barycenter([0.9, 0.1, 0.1, 0.9], 2, C, [0.9, 0.1], { reg: 0.1, maxIter: 1 });
  assert.equal(starved.converged, false);
  assert.equal(starved.iterations, 1);
  assert.ok(starved.barycenter.every(Number.isFinite));
});

test("barycenter rejects a zero iteration budget instead of returning NaN", () => {
  assert.throws(() => api.barycenter([0.9, 0.1, 0.1, 0.9], 2, C, [0.9, 0.1], { reg: 0.1, maxIter: 0 }), /max_iter/);
});

// initOt caches the module-level promise, and wasm-bindgen caches its own
// instance, so the failed-then-good sequence needs a fresh module graph.
test("initOt recovers after a failed load and keeps a successful one", async () => {
  const dir = await mkdtemp(join(tmpdir(), "otwasm-fresh-"));
  await cp(join(PKG, "dist"), join(dir, "dist"), { recursive: true });
  await cp(join(PKG, "pkg"), join(dir, "pkg"), { recursive: true });
  const fresh = await import(join(dir, "dist/src/index.js"));
  await assert.rejects(() => fresh.initOt(new Uint8Array([0, 1, 2, 3])));
  await fresh.initOt(await readFile(join(dir, "pkg/ot_wasm_bg.wasm")));
  assert.match(fresh.version(), /^\d+\.\d+\.\d+/);
  // success stays cached: a second call with garbage must not reload or throw
  await fresh.initOt(new Uint8Array([9, 9, 9]));
});
