// randomDirections and emdVerify were TypeScript until 2026-10-15 and are
// Rust (ot-core) since. Their contract is what the TypeScript code returned,
// recorded through the public API (scripts/gen_api_fixtures.mjs): every case
// of the fixtures again through the wasm and the thin TypeScript wrappers,
// then a differential against the old TypeScript code itself
// (test/oracles/typescript_0.2.mjs) on inputs the fixtures do not hold.
import { test } from "node:test";
import { runInNode } from "./alternate_node.mjs";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import * as api from "../dist/src/index.js";
import * as old from "./oracles/typescript_0.2.mjs";
import { flog } from "./oracles/fdlibm_log.mjs";

await api.load(await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));
const fixture = async (name) => JSON.parse(await readFile(new URL(`../../../test/fixtures/${name}.json`, import.meta.url), "utf8"));

const hex = (x) => {
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x, true);
  return v.getBigUint64(0, true).toString(16).padStart(16, "0");
};
const sha256 = (f) => createHash("sha256").update(new Uint8Array(f.buffer, f.byteOffset, f.byteLength)).digest("hex");
const sameBits = (x, y) => x.length === y.length && x.every((v, i) => Object.is(v, y[i]));
// Preserve the archived TypeScript verdict, measured terms and bound.
const currentReason = r => r.reason ? { ...r, reason: r.reason.replace(/^duality gap:/, "Combined complementary slackness and dual feasibility error exceeds tolerance:") } : r;
const outcome = (f) => {
  try {
    const r = f();
    return { ok: r.ok, reason: r.reason };
  } catch (e) {
    return { throws: e.constructor.name, message: e.message };
  }
};

test("randomDirections: every recorded case, bit for bit, and every argument error", async () => {
  const fx = await fixture("random_directions");
  assert.equal(fx.cases.length, 468);
  for (const c of fx.cases) {
    const out = c.seed === null ? api.randomDirections(c.count, c.d) : api.randomDirections(c.count, c.d, { seed: c.seed });
    const what = `count=${c.count} d=${c.d} seed=${c.seed}`;
    assert.deepEqual(Array.from(out.subarray(0, c.d), hex), c.first, what);
    assert.deepEqual(Array.from(out.subarray(out.length - c.d), hex), c.last, what);
    assert.equal(sha256(out), c.sha256, what);
  }
  const bad = {
    "count 0": [0, 3], "count -1": [-1, 3], "count 1.5": [1.5, 3], "count 2^32": [2 ** 32, 1], "count NaN": [NaN, 3],
    "count string": ["3", 3], "count missing": [undefined, 3], "d 0": [4, 0], "d 2.5": [4, 2.5], "d string": [4, "3"],
    "count · d over 2^31 − 1": [46341, 46341], "count · d = 2^31": [65536, 32768], "seed 1.5": [4, 3, { seed: 1.5 }],
    "seed 2^53": [4, 3, { seed: 2 ** 53 }], "seed -2^53": [4, 3, { seed: -(2 ** 53) }], "seed NaN": [4, 3, { seed: NaN }],
    "seed Infinity": [4, 3, { seed: Infinity }], "seed string": [4, 3, { seed: "1" }], "seed null": [4, 3, { seed: null }],
    "opts null": [4, 3, null], "opts array": [4, 3, []], "opts number": [4, 3, 7], "count and d bad": [0, 0], "d and opts bad": [4, 0, null],
  };
  assert.equal(fx.errors.length, Object.keys(bad).length);
  for (const e of fx.errors) {
    assert.throws(() => api.randomDirections(...bad[e.label]), { name: e.throws, message: e.message }, e.label);
  }
});

/** The call's arguments from a case (the encoding of scripts/gen_api_fixtures.mjs). */
const value = (x) => (x === "NaN" ? NaN : x === "Infinity" ? Infinity : x === "-Infinity" ? -Infinity : x === "-0" ? -0 : x);
const array = (v) => {
  if (v === null || typeof v !== "object") return v;
  if (Array.isArray(v)) return v.map(value);
  if (v.object) return {};
  const values = v.values.map(value);
  if (v.typed === "DataView") return new DataView(new ArrayBuffer(8 * values.length));
  if (v.typed.startsWith("Big")) return globalThis[v.typed].from(values.map((x) => BigInt(x)));
  return globalThis[v.typed].from(values);
};
const resultOf = (r, hole) => {
  if (r === null || typeof r !== "object") return r;
  const out = {};
  for (const [k, v] of Object.entries(r)) out[k] = k === "cost" ? value(v) : array(v);
  if (hole) delete out[hole.field][hole.index];
  return out;
};
const argsOf = (c) => {
  const opts = c.opts === undefined ? undefined : c.opts === null || Array.isArray(c.opts) ? c.opts : { tol: value(c.opts.tol) };
  return [array(c.a), array(c.b), array(c.M), resultOf(c.result, c.hole), opts];
};

test("emdVerify: every recorded verdict, reason and error, in the recorded words", async () => {
  const fx = await fixture("emd_verify");
  assert.equal(fx.cases.length, 216);
  for (const c of fx.cases) assert.deepEqual(outcome(() => api.emdVerify(...argsOf(c))), currentReason(c.expected), c.label);
});

// mulberry32, a fixed stream of inputs
const rng = (seed) => () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

test("randomDirections against the old TypeScript code on 2,000 random calls", () => {
  const rand = rng(20261015);
  // On x86-64 the old code's Math.log is fdlibm as written, so it is the
  // oracle as it shipped; elsewhere it runs with fdlibm's log (see
  // test/oracles/fdlibm_log.mjs and src/fdlibm.rs of ot-core).
  const hostLogIsFdlibm = process.arch === "x64";
  for (let t = 0; t < 2000; t++) {
    const d = 1 + Math.floor(rand() * (t % 4 === 0 ? 40 : 6));
    const count = 1 + Math.floor(rand() ** 3 * 3000);
    const seed = Math.floor((rand() - 0.5) * 2 * Number.MAX_SAFE_INTEGER);
    const got = api.randomDirections(count, d, { seed });
    const want = old.randomDirections(count, d, { seed }, hostLogIsFdlibm ? Math.log : flog);
    assert.ok(sameBits(got, want), `count=${count} d=${d} seed=${seed}`);
  }
});

test("on x86-64 hosts Math.log is fdlibm's log as written", {
  skip: process.arch !== "x64" && !process.env.OT_NODE_X64 && "Math.log of this host fuses multiply-adds",
}, (t) => {
  if (process.arch !== "x64") return runInNode(process.env.OT_NODE_X64, import.meta.url, t.name);
  const rand = rng(7);
  for (let t = 0; t < 200000; t++) {
    const x = rand() * 2 ** (Math.floor(rand() * 200) - 100);
    assert.ok(Object.is(Math.log(x), flog(x)), `${x}`);
  }
});

test("emdVerify against the old TypeScript code on 20,000 random results", () => {
  const rand = rng(99);
  const weights = (n) => {
    const w = Array.from({ length: n }, () => (rand() < 0.15 ? 0 : 0.01 + rand()));
    if (w.every((x) => x === 0)) w[0] = 1;
    const s = w.reduce((x, y) => x + y, 0);
    return w.map((x) => x / s);
  };
  const kinds = new Map();
  for (let t = 0; t < 20000; t++) {
    const n = 1 + Math.floor(rand() * 6), m = 1 + Math.floor(rand() * 6);
    const a = weights(n), b = weights(m), scale = 10 ** Math.floor(rand() * 13 - 6);
    const M = Array.from({ length: n * m }, () => (rand() - 0.2) * scale);
    const e = api.emd(a, b, M);
    const r = { plan: Array.from(e.plan), cost: e.cost, u: Array.from(e.u), v: Array.from(e.v) };
    let A = a, B = b, C = M;
    const pick = (len) => Math.floor(rand() * len);
    for (let k = 1 + Math.floor(rand() * 2); k > 0; k--) {
      switch (Math.floor(rand() * 18)) {
        case 1: r.plan[pick(r.plan.length)] += rand() * 1e-3; break;
        case 2: r.u[pick(r.u.length)] += (rand() - 0.5) * scale; break;
        case 3: r.v[pick(r.v.length)] += (rand() - 0.5) * scale * 1e-6; break;
        case 4: r.cost += (rand() - 0.5) * 1e-8 * scale; break;
        case 5: if (r.plan.length > 1) r.plan.pop(); break;
        case 6: r.u.push(0); break;
        case 7: r.plan[pick(r.plan.length)] = NaN; break;
        case 8: r.cost = Infinity; break;
        case 9: { const i = pick(r.plan.length); r.plan[i] = -r.plan[i] - 1e-14; break; }
        case 10: r.u = r.u.map((x) => x + 1e6); r.v = r.v.map((x) => x - 1e6); break;
        case 11: A = A.map((x, i) => (i === 0 ? -1 : x)); break;
        case 12: B = B.map((x, i) => (i === 0 ? 3 * x + 1 : x)); break;
        case 13: C = C.map((x, i) => (i === 0 ? NaN : x)); break;
        case 14: C = C.slice(1); break;
        case 15: r.u[pick(r.u.length)] -= rand() * 1e-10 * scale; break;
        case 16: r.u[pick(r.u.length)] = NaN; break;
        case 17: if (m > 1 && r.plan.length === n * m) { r.plan[0] += 0.01; r.plan[1] -= 0.01; } break;
        default: break;
      }
    }
    const tol = [undefined, 0, 1e-9, 1e-12, 1e-6][Math.floor(rand() * 5)];
    const opts = tol === undefined ? undefined : { tol };
    const got = outcome(() => api.emdVerify(A, B, C, r, opts));
    assert.deepEqual(got, currentReason(outcome(() => old.emdVerify(A, B, C, r, opts))), `case ${t}`);
    const k = got.throws ?? (got.ok ? "ok" : got.reason.split(/[ :]/)[0]);
    kinds.set(k, (kinds.get(k) ?? 0) + 1);
  }
  // the inputs reach every outcome
  for (const k of ["ok", "RangeError", "plan", "u", "potential", "reported", "row", "column", "negative", "dual", "Combined"])
    assert.ok(kinds.get(k) > 0, `${k}: ${JSON.stringify([...kinds])}`);
});
