#!/usr/bin/env node
// Records `randomDirections` and `emdVerify` through the public API of a built
// @topolab/ot package: writes test/fixtures/random_directions.json and
// test/fixtures/emd_verify.json, and the host's Math.log and spelling of
// numbers to test/fixtures/js_math.json. The committed files were recorded on
// 2026-10-15 from the TypeScript implementations of both functions (main
// a7df03e, before they moved to Rust), so they are the contract the Rust port
// is held to, bit for bit and message for message.
//
//   node scripts/gen_api_fixtures.mjs [packageDir] [--out dir] [--arm64 file]
//
// packageDir defaults to packages/ot-wasm (built: dist/ and pkg/). With
// --out, the fixtures go to that directory and the committed ones stay as
// they are (compare them with `cmp`). Six emdVerify cases record the
// outcome of 0.2.0 where the TypeScript code differed: a `cost` that is not
// a number is a violation (it threw), and an entry of `a`, `b` or `M` that
// is not a number is a TypeError naming it (it was a RangeError).
//
// Hosts. The TypeScript randomDirections called Math.log for d >= 4, and V8's
// Math.log is fdlibm's log compiled by the host's C++ compiler: on arm64
// (Apple silicon) clang contracts it into fused multiply-adds, on x86-64 it
// is fdlibm as written. The two differ by one ulp in about 1.2 % of
// arguments, so the TypeScript output for d >= 4 depended on the host. The
// committed random_directions.json was recorded with x86-64 Node 24.4.0
// (under Rosetta 2), whose Math.log equals fdlibm as written (25.7 million
// arguments checked), and --arm64 names the same file recorded with arm64
// Node: each case where that host's output differed carries its hash as
// arm64_sha256.
//
// Encoding. Directions: the SHA-256 of the whole output's bytes (an
// IEEE-754 little-endian Float64Array, as every supported host stores it) and
// the first and last rows as 16-digit hex bit patterns. emdVerify: every
// number is a JSON number except NaN, ±Infinity and −0, which are the strings
// "NaN", "Infinity", "-Infinity" and "-0". `js_only` cases test the
// TypeScript plumbing (arrays holding non-numbers, other typed arrays) and
// are not meaningful to ot-core, which takes f64 slices.
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const flag = (name) => {
  const at = args.indexOf(name);
  return at >= 0 ? resolve(args[at + 1]) : undefined;
};
const outDir = flag("--out") ?? resolve(root, "test/fixtures");
const arm64 = flag("--arm64");
const pkgDir = resolve(args.find((a, i) => !a.startsWith("--") && !String(args[i - 1]).startsWith("--")) ?? resolve(root, "packages/ot-wasm"));
const api = await import(pathToFileURL(resolve(pkgDir, "dist/src/index.js")).href);
await api.load(await readFile(resolve(pkgDir, "pkg/ot_wasm_bg.wasm")));

const hex = (x) => {
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x, true);
  return v.getBigUint64(0, true).toString(16).padStart(16, "0");
};
const sha256 = (f) => createHash("sha256").update(new Uint8Array(f.buffer, f.byteOffset, f.byteLength)).digest("hex");
const enc = (x) => (Number.isNaN(x) ? "NaN" : x === Infinity ? "Infinity" : x === -Infinity ? "-Infinity" : Object.is(x, -0) ? "-0" : x);
const encArr = (v) => Array.from(v, enc);
const outcome = (f) => {
  try {
    const r = f();
    return { ok: r.ok, reason: r.reason };
  } catch (e) {
    return { throws: e.constructor.name, message: e.message };
  }
};

// ------------------------------------------------------------ randomDirections

const COUNTS = [1, 2, 7, 64, 4096, 262144];
const DIMS = [1, 2, 3, 4, 5, 17];
// null: the default seed (opts omitted). 2^32 and 2^32 + 1 fold to 0 and 1.
const SEEDS = [null, 0, 1, 42, 2 ** 31, 2 ** 32 - 1, 2 ** 32, 2 ** 32 + 1, 2 ** 53 - 1, -1, -42, -(2 ** 31), -(2 ** 53 - 1)];
const directions = [];
for (const count of COUNTS)
  for (const d of DIMS)
    for (const seed of SEEDS) {
      const out = seed === null ? api.randomDirections(count, d) : api.randomDirections(count, d, { seed });
      if (out.length !== count * d) throw new Error("length");
      directions.push({
        count,
        d,
        seed,
        sha256: sha256(out),
        first: Array.from(out.subarray(0, d), hex),
        last: Array.from(out.subarray((count - 1) * d), hex),
      });
    }

const directionErrors = [];
const tryDirections = (label, ...argv) => {
  try {
    api.randomDirections(...argv);
    throw new Error(`${label}: expected an error`);
  } catch (e) {
    if (e.message.endsWith("expected an error")) throw e;
    directionErrors.push({ label, throws: e.constructor.name, message: e.message });
  }
};
tryDirections("count 0", 0, 3);
tryDirections("count -1", -1, 3);
tryDirections("count 1.5", 1.5, 3);
tryDirections("count 2^32", 2 ** 32, 1);
tryDirections("count NaN", NaN, 3);
tryDirections("count string", "3", 3);
tryDirections("count missing", undefined, 3);
tryDirections("d 0", 4, 0);
tryDirections("d 2.5", 4, 2.5);
tryDirections("d string", 4, "3");
tryDirections("count · d over 2^31 − 1", 46341, 46341);
tryDirections("count · d = 2^31", 65536, 32768);
tryDirections("seed 1.5", 4, 3, { seed: 1.5 });
tryDirections("seed 2^53", 4, 3, { seed: 2 ** 53 });
tryDirections("seed -2^53", 4, 3, { seed: -(2 ** 53) });
tryDirections("seed NaN", 4, 3, { seed: NaN });
tryDirections("seed Infinity", 4, 3, { seed: Infinity });
tryDirections("seed string", 4, 3, { seed: "1" });
tryDirections("seed null", 4, 3, { seed: null });
tryDirections("opts null", 4, 3, null);
tryDirections("opts array", 4, 3, []);
tryDirections("opts number", 4, 3, 7);
// the count check runs before d's, and both before opts
tryDirections("count and d bad", 0, 0);
tryDirections("d and opts bad", 4, 0, null);

if (arm64) {
  const other = JSON.parse(await readFile(arm64, "utf8")).cases;
  directions.forEach((c, i) => {
    const o = other[i];
    if (o.count !== c.count || o.d !== c.d || o.seed !== c.seed) throw new Error("--arm64: a different grid");
    if (o.sha256 !== c.sha256) c.arm64_sha256 = o.sha256;
  });
}

await writeFile(
  resolve(outDir, "random_directions.json"),
  JSON.stringify(
    {
      oracle:
        `randomDirections(count, d, { seed }) of @topolab/ot-wasm, recorded through the public API from the TypeScript implementation (main a7df03e, 2026-10-15) by scripts/gen_api_fixtures.mjs on ${process.arch} Node ${process.version}. For d >= 4 the TypeScript code called Math.log, which V8 on arm64 compiles with fused multiply-adds: arm64_sha256 is that host's differing output (see the script's header). seed null: the default (opts omitted). sha256: of the output's bytes, a little-endian Float64Array; first and last: the first and last rows as hex bit patterns. errors: argument errors with their exact messages.`,
      cases: directions,
      errors: directionErrors,
    },
    null,
    1,
  ) + "\n",
);

// ------------------------------------------------------------ emdVerify

// mulberry32: a fixed stream of inputs, so a re-run writes the same file
let rs = 0x2f6b1d3;
const rand = () => {
  rs = (rs + 0x6d2b79f5) | 0;
  let t = Math.imul(rs ^ (rs >>> 15), 1 | rs);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const weights = (n, zeros = []) => {
  const w = Array.from({ length: n }, () => 0.05 + rand());
  for (const z of zeros) w[z] = 0;
  const s = w.reduce((x, y) => x + y, 0);
  return w.map((x) => x / s);
};
const costs = (n, m, scale = 1, shift = 0) => Array.from({ length: n * m }, () => shift + scale * rand());
const solved = (a, b, M) => {
  const r = api.emd(a, b, M);
  return { plan: Array.from(r.plan), cost: r.cost, u: Array.from(r.u), v: Array.from(r.v) };
};
const clone = (r) => ({ plan: r.plan.slice(), cost: r.cost, u: r.u.slice(), v: r.v.slice() });

const verify = [];
// kinds of the result's arrays and of the problem's arrays, for js_only cases
const add = (label, a, b, M, result, opts, extra = {}) => {
  verify.push({ label, a, b, M, result, opts, ...extra });
};

// Valid optimal results: square, rectangular, zero-weight rows and columns,
// negative and large costs, a 64 × 64 problem.
const problems = [];
const problem = (label, a, b, M) => problems.push({ label, a, b, M, result: solved(a, b, M) });
problem("square 3", weights(3), weights(3), costs(3, 3));
problem("square 5", weights(5), weights(5), costs(5, 5));
problem("square 8 uniform", Array(8).fill(1 / 8), Array(8).fill(1 / 8), costs(8, 8));
problem("rectangular 3 × 5", weights(3), weights(5), costs(3, 5));
problem("rectangular 6 × 2", weights(6), weights(2), costs(6, 2));
problem("rectangular 1 × 4", [1], weights(4), costs(1, 4));
problem("rectangular 4 × 1", weights(4), [1], costs(4, 1));
problem("zero-weight rows", weights(5, [1, 3]), weights(4), costs(5, 4));
problem("zero-weight columns", weights(4), weights(6, [0, 5]), costs(4, 6));
problem("negative costs", weights(4), weights(4), costs(4, 4, 2, -1));
problem("cost scale 1e6", weights(5), weights(5), costs(5, 5, 1e6));
problem("cost scale 1e-6", weights(5), weights(5), costs(5, 5, 1e-6));
problem("unnormalised masses (sum 7)", weights(4).map((x) => 7 * x), weights(3).map((x) => 7 * x), costs(4, 3));
problem("b scaled by 1 + 1e-12", weights(3), weights(3).map((x) => x * (1 + 1e-12)), costs(3, 3));
problem("square 64", weights(64), weights(64), costs(64, 64));
for (const p of problems) {
  add(`${p.label}`, p.a, p.b, p.M, p.result, undefined);
  for (const tol of [0, 1e-9, 1e-12, 1e-15, 0.5]) add(`${p.label}, tol ${tol}`, p.a, p.b, p.M, p.result, { tol });
}

// Perturbed results of "square 5" and "rectangular 3 × 5".
for (const base of [problems[1], problems[3]]) {
  const { a, b, M, result: r } = base;
  const n = a.length, m = b.length;
  const at = (label, f, opts) => {
    const x = clone(r);
    f(x);
    add(`${base.label}: ${label}`, a, b, M, x, opts);
  };
  at("plan too short", (x) => x.plan.pop());
  at("plan too long", (x) => x.plan.push(0));
  at("u too short", (x) => x.u.pop());
  at("v too long", (x) => x.v.push(0));
  at("plan NaN", (x) => (x.plan[2] = NaN));
  at("plan Infinity", (x) => (x.plan[0] = Infinity));
  at("u NaN", (x) => (x.u[1] = NaN));
  at("u -Infinity", (x) => (x.u[0] = -Infinity));
  at("v NaN", (x) => (x.v[m - 1] = NaN));
  at("cost NaN", (x) => (x.cost = NaN));
  at("cost Infinity", (x) => (x.cost = Infinity));
  at("cost -Infinity", (x) => (x.cost = -Infinity));
  at("plan NaN and cost NaN", (x) => ((x.plan[0] = NaN), (x.cost = NaN)));
  at("row marginal broken", (x) => (x.plan[0] += 0.1));
  at("row marginal off by 1e-7", (x) => (x.plan[m] += 1e-7));
  at("column marginal broken (mass moved within a row)", (x) => {
    const j = x.plan.findIndex((p) => p > 0);
    x.plan[j] -= 0.01;
    x.plan[(j + 1) % m + Math.floor(j / m) * m] += 0.01;
  });
  at("row sum overflows to Infinity", (x) => ((x.plan[0] = 1e308), (x.plan[1] = 1e308)));
  at("negative plan entry, marginals kept", (x) => {
    // a 2 × 2 cycle: −δ where the plan is 0, the marginals unchanged
    let i0 = -1, j0 = -1;
    for (let i = 0; i < n && i0 < 0; i++) for (let j = 0; j < m; j++) if (x.plan[i * m + j] === 0) { i0 = i; j0 = j; break; }
    const i1 = (i0 + 1) % n, j1 = (j0 + 1) % m, d = 1e-13;
    x.plan[i0 * m + j0] -= d;
    x.plan[i0 * m + j1] += d;
    x.plan[i1 * m + j0] += d;
    x.plan[i1 * m + j1] -= d;
  });
  at("negative zero in the plan", (x) => (x.plan[x.plan.indexOf(0)] = -0));
  at("cost + 1", (x) => (x.cost += 1));
  at("cost + 1e-3", (x) => (x.cost += 1e-3));
  at("cost + 1e-14 (within tol · S)", (x) => (x.cost += 1e-14));
  at("cost wrong at tol 0", (x) => (x.cost += 1e-14), { tol: 0 });
  at("u[0] + 10 (dual infeasible)", (x) => (x.u[0] += 10));
  at("v[1] + 0.5 (dual infeasible)", (x) => (x.v[1] += 0.5));
  at("u = -100 (Combined complementary slackness and dual feasibility error exceeds tolerance)", (x) => x.u.fill(-100));
  at("u and v shifted by ±1e9 (same reduced costs)", (x) => ((x.u = x.u.map((t) => t + 1e9)), (x.v = x.v.map((t) => t - 1e9))));
  at("u and v shifted by ±1e300", (x) => ((x.u = x.u.map((t) => t + 1e300)), (x.v = x.v.map((t) => t - 1e300))));
  at("u = 1e308, v = -1e308 (reduced costs overflow)", (x) => ((x.u = x.u.map(() => 1e308)), (x.v = x.v.map(() => -1e308))));
  at("u[0] + 1e-7 at tol 1e-9", (x) => (x.u[0] += 1e-7), { tol: 1e-9 });
  at("swapped plan rows", (x) => {
    const row0 = x.plan.slice(0, m);
    x.plan.splice(0, m, ...x.plan.slice(m, 2 * m));
    x.plan.splice(m, m, ...row0);
  });
  at("all-zero plan", (x) => x.plan.fill(0));
  at("plan scaled by 1 + 1e-12", (x) => (x.plan = x.plan.map((p) => p * (1 + 1e-12))));
}

// An all-NaN result (the pre-production audit's case), and 1 × 1 problems.
add("1 × 1 all NaN", [1], [1], [0], { plan: [NaN], cost: NaN, u: [NaN], v: [NaN] });
add("1 × 1 exact", [1], [1], [3], { plan: [1], cost: 3, u: [1], v: [2] });
add("1 × 1 cost spelled 1e21", [1], [1], [1e21], { plan: [1], cost: 2e21, u: [0], v: [1e21] });
add("1 × 1 tiny numbers", [1e-7], [1e-7], [1e-7], { plan: [1e-7], cost: 1e-21, u: [0], v: [1e-7] }, { tol: 1e-30 });
add("1 × 1 0.1 + 0.2", [0.30000000000000004], [0.3], [1], { plan: [0.3], cost: 0.3, u: [0], v: [1] }, { tol: 1e-30 });

// Argument errors and their order (a problem error is an exception, a defect
// of the result a violation).
{
  const { a, b, M, result: r } = problems[1];
  const err = (label, aa, bb, MM, rr, opts) => add(`error: ${label}`, aa, bb, MM, rr, opts);
  err("tol -1", a, b, M, r, { tol: -1 });
  err("tol NaN", a, b, M, r, { tol: NaN });
  err("tol Infinity", a, b, M, r, { tol: Infinity });
  err("tol -0 (accepted)", a, b, M, r, { tol: -0 });
  err("a negative weight", a.map((x, i) => (i === 2 ? -x : x)), b, M, r);
  err("a NaN weight", a.map((x, i) => (i === 0 ? NaN : x)), b, M, r);
  err("a Infinity weight", a.map((x, i) => (i === 0 ? Infinity : x)), b, M, r);
  err("a all zero", a.map(() => 0), b, M, r);
  err("a empty", [], b, [], { plan: [], cost: 0, u: [], v: r.v });
  err("a total overflows", [1e308, 1e308], [1e308, 1e308], [0, 0, 0, 0], { plan: [1e308, 0, 0, 1e308], cost: 0, u: [0, 0], v: [0, 0] });
  err("b negative weight", a, b.map((x, i) => (i === 1 ? -x : x)), M, r);
  err("b all zero", a, b.map(() => 0), M, r);
  err("b empty", a, [], [], { plan: [], cost: 0, u: r.u, v: [] });
  err("masses differ", a, b.map((x) => 2 * x), M, r);
  err("masses differ by 2e-9", a, b.map((x) => x * (1 + 2e-9)), M, r);
  err("masses differ, tiny totals", a.map((x) => x * 1e-300), b.map((x) => x * 2e-300), M, r);
  err("M too short", a, b, M.slice(1), r);
  err("M too long", a, b, [...M, 0], r);
  err("M NaN", a, b, M.map((x, i) => (i === 3 ? NaN : x)), r);
  err("M Infinity", a, b, M.map((x, i) => (i === 3 ? Infinity : x)), r);
  err("M too short and NaN", a, b, [NaN], r);
  err("a bad and masses differ", a.map(() => -1), b.map((x) => 2 * x), M, r);
  err("b bad and M bad", a, b.map(() => NaN), [NaN], r);
  err("masses differ and plan NaN", a, b.map((x) => 2 * x), M, { ...clone(r), plan: r.plan.map(() => NaN) });
  err("M NaN and plan too short", a, b, M.map(() => NaN), { ...clone(r), plan: [] });
  err("tol -1 and a bad", a.map(() => -1), b, M, r, { tol: -1 });
}

// TypeScript plumbing (js_only): type errors, their order, and arrays the
// result may be (any array, any typed array but a DataView).
{
  const { a, b, M, result: r } = problems[1];
  const js = (label, call) => verify.push({ label: `js: ${label}`, js_only: true, ...call });
  js("a not an array", { a: "x", b, M, result: r });
  js("b a Float32Array", { a, b: { typed: "Float32Array", values: b }, M, result: r });
  js("M an object", { a, b, M: { object: true }, result: r });
  js("opts null", { a, b, M, result: r, opts: null });
  js("opts array", { a, b, M, result: r, opts: [] });
  js("tol string", { a, b, M, result: r, opts: { tol: "1e-9" } });
  js("result null", { a, b, M, result: null });
  js("result a number", { a, b, M, result: 3 });
  js("result.plan missing", { a, b, M, result: { cost: r.cost, u: r.u, v: r.v } });
  js("result.u a string", { a, b, M, result: { ...r, u: "0" } });
  js("result.v a DataView", { a, b, M, result: { ...r, v: { typed: "DataView", values: r.v } } });
  js("result.cost a string", { a, b, M, result: { ...r, cost: String(r.cost) } });
  js("result.cost missing", { a, b, M, result: { plan: r.plan, u: r.u, v: r.v } });
  js("tol -1 and result null (RangeError first)", { a, b, M, result: null, opts: { tol: -1 } });
  js("a bad and result null (TypeError first)", { a: a.map(() => -1), b, M, result: null });
  js("a bad and result.cost a string", { a: a.map(() => -1), b, M, result: { ...r, cost: "0" } });
  js("plan a Float64Array", { a, b, M, result: { ...r, plan: { typed: "Float64Array", values: r.plan } } });
  js("plan a Float32Array (rounded entries)", { a, b, M, result: { ...r, plan: { typed: "Float32Array", values: r.plan } } });
  js("u an Int32Array", { a, b, M, result: { ...r, u: { typed: "Int32Array", values: r.u.map(Math.round) } } });
  js("v a Uint8Array", { a, b, M, result: { ...r, v: { typed: "Uint8Array", values: r.v.map(() => 0) } } });
  js("v a BigInt64Array", { a, b, M, result: { ...r, v: { typed: "BigInt64Array", values: r.v.map(() => 0) } } });
  js("v an empty BigInt64Array", { a, b, M, result: { ...r, v: { typed: "BigInt64Array", values: [] } } });
  js("plan an array holding a string", { a, b, M, result: { ...r, plan: r.plan.map((p, i) => (i === 0 ? String(p) : p)) } });
  js("plan an array holding null", { a, b, M, result: { ...r, plan: r.plan.map((p, i) => (i === 4 ? null : p)) } });
  js("plan an array with a hole", { a, b, M, result: { ...r, plan: r.plan.map((p) => p) }, hole: { field: "plan", index: 6 } });
  js("u an array holding true", { a, b, M, result: { ...r, u: r.u.map((t, i) => (i === 0 ? true : t)) } });
  js("a an array holding the string \"0.2\"", { a: a.map((x, i) => (i === 0 ? String(x) : x)), b, M, result: r });
  js("a an array holding null", { a: a.map((x, i) => (i === 0 ? null : x)), b, M, result: r });
  js("M an array holding a string", { a, b, M: M.map((x, i) => (i === 0 ? String(x) : x)), result: r });
}

/** Build the call's arguments from a case (shared with the tests through the same encoding). */
const decodeValue = (x) => (x === "NaN" ? NaN : x === "Infinity" ? Infinity : x === "-Infinity" ? -Infinity : x === "-0" ? -0 : x);
const decodeArray = (v) => {
  if (v === null || typeof v !== "object") return v;
  if (Array.isArray(v)) return v.map(decodeValue);
  if (v.object) return {};
  const values = v.values.map(decodeValue);
  if (v.typed === "DataView") return new DataView(new ArrayBuffer(8 * values.length));
  if (v.typed.startsWith("Big")) return globalThis[v.typed].from(values.map((x) => BigInt(x)));
  return globalThis[v.typed].from(values);
};
const decodeResult = (r, hole) => {
  if (r === null || typeof r !== "object") return r;
  const out = {};
  for (const [k, val] of Object.entries(r)) out[k] = k === "cost" ? decodeValue(val) : decodeArray(val);
  if (hole) delete out[hole.field][hole.index];
  return out;
};
for (const c of verify) {
  // encode the special values of the stored inputs
  for (const k of ["a", "b", "M"]) if (Array.isArray(c[k])) c[k] = encArr(c[k]);
  if (c.result && typeof c.result === "object")
    for (const k of ["plan", "u", "v"]) {
      if (Array.isArray(c.result[k])) c.result[k] = encArr(c.result[k]);
      else if (c.result[k] && Array.isArray(c.result[k].values)) c.result[k].values = encArr(c.result[k].values);
    }
  if (c.result && typeof c.result === "object" && typeof c.result.cost === "number") c.result.cost = enc(c.result.cost);
  if (c.opts && typeof c.opts.tol === "number") c.opts = { tol: enc(c.opts.tol) };
  const args = [decodeArray(c.a), decodeArray(c.b), decodeArray(c.M), decodeResult(c.result, c.hole)];
  const opts = c.opts === undefined ? undefined : c.opts === null || Array.isArray(c.opts) ? c.opts : { tol: decodeValue(c.opts.tol) };
  c.expected = outcome(() => (c.opts === undefined && !("opts" in c) ? api.emdVerify(...args) : api.emdVerify(...args, opts)));
}

await writeFile(
  resolve(outDir, "emd_verify.json"),
  JSON.stringify(
    {
      oracle:
        "emdVerify(a, b, M, result, opts) of @topolab/ot-wasm, recorded through the public API from the TypeScript implementation (main a7df03e, 2026-10-15) by scripts/gen_api_fixtures.mjs; valid results come from emd on the same build. Numbers are JSON numbers except \"NaN\", \"Infinity\", \"-Infinity\" and \"-0\". expected: { ok, reason } or { throws, message }. js_only cases test the TypeScript plumbing: { typed, values } is a typed array of that kind, { object: true } a plain object, hole deletes one entry of an array.",
      cases: verify,
    },
    null,
    1,
  ) + "\n",
);

// ------------------------------------------------------------ the host's JavaScript

// Math.log (the TypeScript generator's ln) and the spelling of numbers in
// messages (String(x), x.toExponential()), for the Rust tests of fdlibm.rs
// and spell.rs. Hex bit patterns throughout.
const bits = (x) => hex(x);
const fromBits = (h) => {
  const v = new DataView(new ArrayBuffer(8));
  v.setBigUint64(0, BigInt.asUintN(64, h), true);
  return v.getFloat64(0, true);
};
const logArgs = [0, -0, -1, 1, 2, 0.5, Infinity, -Infinity, NaN, 5e-324, 2.2250738585072014e-308, Number.MAX_VALUE, 2 ** -62];
for (let k = 1; k <= 40; k++) logArgs.push(1 - k * 2 ** -53, 1 + k * 2 ** -52, 2 ** (k - 20) * (1 + k * 2 ** -30), 2 ** -k * (1 - k * 2 ** -40));
for (let t = 0; t < 1500; t++) {
  const x = ((rand() * 2 ** 32) | 0) * 2 ** -31, y = ((rand() * 2 ** 32) | 0) * 2 ** -31, q = x * x + y * y;
  if (q > 0 && q < 1) logArgs.push(q);
}
for (let t = 0; t < 1500; t++) logArgs.push(fromBits((BigInt(Math.floor(rand() * 2 ** 31)) << 32n) | BigInt(Math.floor(rand() * 2 ** 32))));
const spellArgs = [0, -0, NaN, Infinity, -Infinity, 1, -1, 0.1, 0.1 + 0.2, 1e21, 1e21 - 65536, 999999999999999900000, 1e-7, 1.5e-7, 1e-6, 9.999999999999999e-7, 5e-324, Number.MAX_VALUE, 2 ** 53, 2 ** 53 + 2, 123456789012345680000];
for (let k = -30; k <= 30; k++) spellArgs.push(10 ** k, -(10 ** k) * 1.5, 2 ** k);
for (let t = 0; t < 2000; t++) spellArgs.push(fromBits((BigInt(Math.floor(rand() * 2 ** 32)) << 32n) | BigInt(Math.floor(rand() * 2 ** 32))));
for (let t = 0; t < 500; t++) spellArgs.push((rand() - 0.5) * 10 ** Math.floor(rand() * 50 - 25));
await writeFile(
  resolve(outDir, "js_math.json"),
  JSON.stringify(
    {
      oracle: `The host's Math.log and number spelling (${process.arch} Node ${process.version}), recorded by scripts/gen_api_fixtures.mjs: log is [x, Math.log(x)] and spelling [x, String(x), x.toExponential()], numbers as hex bit patterns. Math.log here is fdlibm as written (x86-64 V8); arm64 V8 fuses multiply-adds and differs.`,
      log: logArgs.map((x) => [bits(x), bits(Math.log(x))]),
      spelling: spellArgs.map((x) => [bits(x), String(x), x.toExponential()]),
    },
    null,
    1,
  ) + "\n",
);

const counts = verify.reduce((t, c) => ((t[c.expected.throws ?? (c.expected.ok ? "ok" : "violation")] = (t[c.expected.throws ?? (c.expected.ok ? "ok" : "violation")] ?? 0) + 1), t), {});
console.log(`random_directions.json: ${directions.length} cases, ${directionErrors.length} errors`);
console.log(`emd_verify.json: ${verify.length} cases`, counts);
