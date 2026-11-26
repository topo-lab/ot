// Regression tests for the 2026-09-26 pre-production audit: the wrapper must
// never turn a failure into a plausible-looking answer. Each test names the
// defect it pins. Oracle for the verifier tests: a NaN (or infinite) value, or
// a tolerance that waives the checks, can never be a valid certificate.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import * as api from "../dist/src/index.js";

const PKG = fileURLToPath(new URL("..", import.meta.url));
const wasm = await readFile(join(PKG, "pkg/ot_wasm_bg.wasm"));
await api.load(wasm);

const H = [0.5, 0.5], C = [0, 1, 1, 0];

test("emdVerify rejects an all-NaN certificate", () => {
  const verdict = api.emdVerify([1], [1], [0], { plan: [NaN], u: [NaN], v: [NaN], cost: NaN });
  assert.equal(verdict.ok, false);
  assert.match(verdict.reason, /non-finite|not finite/);
});

test("emdVerify reports every non-finite field of the result, and throws on a problem or tolerance out of range", () => {
  const a = [0.4, 0.6], b = [0.5, 0.5], c = [1, 3, 2, 1];
  const r = api.emd(a, b, c);
  // plain data: a spread is the same certificate
  const good = { ...r };
  assert.deepEqual(api.emdVerify(a, b, c, r), { ok: true, reason: "" });
  assert.deepEqual(api.emdVerify(a, b, c, good), { ok: true, reason: "" });
  const fails = (result, re) => {
    const v = api.emdVerify(a, b, c, result);
    assert.equal(v.ok, false);
    assert.match(v.reason, re);
  };
  for (const bad of [NaN, Infinity, -Infinity]) {
    fails({ ...good, plan: [bad, 0, 0.1, 0.5] }, /plan/);
    fails({ ...good, u: [bad, 0] }, /potential u/);
    fails({ ...good, v: [0, bad] }, /potential v/);
    fails({ ...good, cost: bad }, /reported cost/);
    // the problem itself out of range: a RangeError naming the argument, never ok
    assert.throws(() => api.emdVerify(a, b, [1, bad, 2, 1], good), { name: "RangeError", message: "M: cost matrix must be finite" });
    assert.throws(() => api.emdVerify([bad, 0.6], b, c, good), { name: "RangeError", message: /^a: weights/ });
    assert.throws(() => api.emdVerify(a, [0.5, bad], c, good), { name: "RangeError", message: /^b: weights/ });
    assert.throws(() => api.emdVerify(a, b, c, good, { tol: bad }), { name: "RangeError", message: /^tol must be finite and non-negative/ });
  }
  assert.throws(() => api.emdVerify(a, [0, 0], c, good), { name: "RangeError", message: /^b: weights/ });
  assert.throws(() => api.emdVerify(a, b, c, good, { tol: -1e-9 }), { name: "RangeError", message: /^tol/ });
  assert.throws(() => api.emdVerify(a, b, [1, 2, 3], good), { name: "RangeError", message: "M must have length a.length · b.length (4), got length 3" });
  // a result of the wrong length is a violation, not an exception
  fails({ ...good, plan: [0.4, 0.1, 0.5] }, /^plan: expected length 4, got 3/);
  fails({ ...good, u: [0] }, /^u: expected length 2, got 1/);
  fails({ ...good, v: [0, 0, 0] }, /^v: expected length 2, got 3/);
  // a zero plan for positive marginals must not pass under any tolerance
  const z = api.emd([1, 0], [1, 0], [0, 1, 1, 0]);
  assert.equal(api.emdVerify([1, 0], [1, 0], [0, 1, 1, 0], { plan: [0, 0, 0, 0], cost: z.cost, u: z.u, v: z.v }, { tol: 1 }).ok, false);
});

test("emdVerify: a result that is not an emd result is a TypeError", () => {
  const a = [0.4, 0.6], b = [0.5, 0.5], c = [1, 3, 2, 1];
  const r = api.emd(a, b, c);
  for (const missing of ["plan", "u", "v"]) {
    const { [missing]: _, ...rest } = r;
    assert.throws(() => api.emdVerify(a, b, c, rest), { name: "TypeError", message: `result.${missing} must be an array of numbers, got undefined` });
  }
  // a cost that is not a number is a defect of the result's values: a violation
  assert.deepEqual(api.emdVerify(a, b, c, { ...r, cost: "1" }), { ok: false, reason: "reported cost is not a number, got string 1" });
  assert.throws(() => api.emdVerify(a, b, c, null), { name: "TypeError", message: "result must be an emd result, got null" });
  assert.throws(() => api.emdVerify(a, b, c, undefined), { name: "TypeError", message: "result must be an emd result, got undefined" });
  assert.throws(() => api.emdVerify(a, b, c, r, 1e-9), { name: "TypeError", message: "opts must be an object, got number 1e-9" });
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
  assert.throws(() => api.barycenter([0.9, 0.1, 0.1, 0.9], 2, C, [0.9, 0.1], { reg: 0.1, maxIter: 0 }), { name: "RangeError", message: "maxIter must be an integer from 1 to 4294967295, got 0" });
});
