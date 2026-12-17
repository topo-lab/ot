// Records the npm package's answers for the Python oracle tests.
//
//   node python/tests/oracle/record.mjs [out.json]
//
// Runs every CPU function of the freshly built @topolab/ot (packages/ot-wasm/dist
// and pkg/) on inputs generated from seeds, edge cases and every option
// included, and writes the inputs and the results (or the errors) as JSON.
// Doubles are written as the hex of their bits, so nothing is rounded on the
// way. The default output is python/tests/oracle/out/cases.json (git-ignored);
// tests/test_oracle.py reads it.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const PKG = join(HERE, "..", "..", "..", "packages", "ot-wasm");
const api = await import(join(PKG, "dist", "src", "index.js"));
await api.load(readFileSync(join(PKG, "pkg", "ot_wasm_bg.wasm")));
const OUT = process.argv[2] ?? join(HERE, "out", "cases.json");

// ---------------------------------------------------------------- encoding

const bits = new BigUint64Array(1), dbl = new Float64Array(bits.buffer);
const hex = (x) => { dbl[0] = x; return bits[0].toString(16).padStart(16, "0"); };

/** A value as JSON: doubles by their bits, typed arrays tagged, objects field by field. */
function enc(v, shape) {
  if (v === undefined) return { undef: true };
  if (v === null) return null;
  if (typeof v === "number") return { num: hex(v) };
  if (typeof v === "string" || typeof v === "boolean") return v;
  if (v instanceof Float64Array) return shape ? { f64: Array.from(v, hex), shape } : { f64: Array.from(v, hex) };
  if (v instanceof Uint32Array) return { u32: Array.from(v) };
  if (v instanceof Int32Array) return { i32: Array.from(v) };
  if (Array.isArray(v)) return { f64: v.map(hex), ...(shape ? { shape } : {}) };
  if (typeof v === "object") {
    if (v.coords instanceof Float64Array && typeof v.d === "number" && Object.keys(v).length === 2)
      return { cloud: Array.from(v.coords, hex), d: v.d };
    const o = {};
    for (const [k, x] of Object.entries(v)) o[k] = enc(x);
    return { obj: o };
  }
  throw new Error(`cannot encode ${typeof v}`);
}

// ---------------------------------------------------------------- inputs

/** mulberry32: a small seeded generator, uniform in [0, 1). */
function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const F = (xs) => Float64Array.from(xs);
const uniform = (n) => F(Array.from({ length: n }, () => 1 / n));
const randomWeights = (r, n, total = 1) => {
  const w = Array.from({ length: n }, () => 0.1 + r());
  const s = w.reduce((p, q) => p + q, 0);
  return F(w.map((x) => (x / s) * total));
};
const points = (r, n, d, scale = 1) => ({ coords: F(Array.from({ length: n * d }, () => (r() * 2 - 1) * scale)), d });
const cost = (x, y) => api.pairwiseCost(x, y);
const symmetric = (r, n) => {
  const pts = points(r, n, 2);
  return api.pairwiseCost(pts, pts, { metric: "euclidean" });
};
const diagram = (r, k, essential = 0) => {
  const out = [];
  for (let i = 0; i < k; i++) {
    const b = r() * 4, d = b + r() * 3;
    out.push(b, d);
  }
  for (let i = 0; i < essential; i++) out.push(r() * 4, Infinity);
  return F(out);
};

// ---------------------------------------------------------------- cases

const cases = [];
/**
 * One case: run `fn` of the npm package on `args` (`shapes[i]` is the Python
 * shape of argument `i`, where it has one) and record the result or the error.
 */
function add(fn, args, shapes = {}, note = "") {
  let out;
  try {
    out = { value: enc(api[fn](...args)) };
  } catch (e) {
    out = { error: { name: e.name, message: e.message, code: e.code ?? null } };
  }
  cases.push({ fn, note, args: args.map((a, i) => enc(a, shapes[i])), out });
}
const nm = (a, b) => [a.length, b.length];

// pairwiseCost: every metric, sizes from one point up, duplicates
{
  const r = rng(1);
  const metrics = [["sqeuclidean"], ["euclidean"], ["minkowski", 1], ["minkowski", 1.5], ["minkowski", 3], ["minkowski", 10], ["minkowski", 2]];
  for (const [n, m, d] of [[1, 1, 1], [3, 4, 2], [7, 5, 3], [2, 2, 5]]) {
    const x = points(r, n, d, 3), y = points(r, m, d, 3);
    for (const [metric, p] of metrics) add("pairwiseCost", [x, y, p === undefined ? { metric } : { metric, p }]);
  }
  const x = points(r, 4, 2);
  const dup = { coords: F([...x.coords.subarray(0, 4), ...x.coords.subarray(0, 4)]), d: 2 };
  add("pairwiseCost", [dup, dup], {}, "duplicate points");
  add("pairwiseCost", [x, x, { metric: "euclidean" }], {}, "a cloud with itself");
  add("pairwiseCost", [x, x, {}], {}, "default metric");
  add("pairwiseCost", [x, x, { p: 7 }], {}, "p is read only for minkowski");
  add("pairwiseCost", [x, points(r, 3, 3)], {}, "different dimensions");
  add("pairwiseCost", [{ coords: F([0, NaN]), d: 2 }, x], {}, "NaN");
  add("pairwiseCost", [x, { coords: F([0, 1, Infinity, 0]), d: 2 }], {}, "Infinity");
  add("pairwiseCost", [x, x, { metric: "cosine" }]);
  add("pairwiseCost", [x, x, { metric: "minkowski", p: 0.5 }]);
  add("pairwiseCost", [x, x, { metric: "minkowski", p: Infinity }]);
  add("pairwiseCost", [x, x, { metric: "minkowski", p: NaN }]);
  const far = { coords: F([1e200, 0, -1e200, 0]), d: 2 };
  add("pairwiseCost", [far, far], {}, "squares overflow");
  add("pairwiseCost", [far, far, { metric: "euclidean" }]);
  add("pairwiseCost", [far, far, { metric: "minkowski", p: 1 }], {}, "minkowski stays representable");
  add("pairwiseCost", [{ coords: F([1.7e308, 0]), d: 2 }, { coords: F([-1.7e308, 0]), d: 2 }, { metric: "minkowski", p: 1 }], {}, "minkowski overflows");
}

// sinkhorn, sinkhornPlan: options in every combination that matters, edge cases
{
  const r = rng(2);
  const sizes = [[1, 1], [2, 3], [5, 4], [8, 8]];
  for (const [n, m] of sizes) {
    const x = points(r, n, 2), y = points(r, m, 2);
    const a = randomWeights(r, n), b = randomWeights(r, m), M = cost(x, y);
    for (const reg of [0.05, 0.5]) {
      for (const method of ["sinkhornStabilized", "sinkhornKnopp"]) {
        for (const overrelaxation of [true, false]) {
          const opts = { reg, method, overrelaxation };
          add("sinkhorn", [a, b, M, opts], { 2: [n, m] });
          const s = api.sinkhorn(a, b, M, opts);
          add("sinkhornPlan", [a, b, M, s.f, s.g, reg], { 2: [n, m] });
        }
      }
      for (const epsilonScaling of [0, 0.9]) add("sinkhorn", [a, b, M, { reg, epsilonScaling }], { 2: [n, m] });
    }
    add("sinkhorn", [a, b, M, { reg: 0.1, maxIter: 0 }], { 2: [n, m] }, "no sweeps");
    add("sinkhorn", [a, b, M, { reg: 0.1, maxIter: 5, tol: 0 }], { 2: [n, m] }, "budget exhausted");
    add("sinkhorn", [a, b, M, { reg: 0.1, tol: 1e-12, maxIter: 100000 }], { 2: [n, m] });
  }
  // zero weights, ties, a small reg for the dense fallback, unnormalised mass
  const x = points(r, 4, 2), y = points(r, 4, 2), M = cost(x, y);
  add("sinkhorn", [F([0.5, 0, 0.25, 0.25]), F([0, 0.5, 0.5, 0]), M, { reg: 0.1 }], { 2: [4, 4] }, "zero weights");
  add("sinkhorn", [uniform(4), uniform(4), new Float64Array(16).fill(1), { reg: 0.1 }], { 2: [4, 4] }, "ties");
  add("sinkhorn", [uniform(4), uniform(4), M, { reg: 1e-4, method: "sinkhornKnopp" }], { 2: [4, 4] }, "dense underflows");
  add("sinkhorn", [F([2, 3]), F([1, 4]), F([0, 1, 1, 0]), { reg: 0.2 }], { 2: [2, 2] }, "mass 5");
  const a = uniform(2), b = uniform(2), C = F([0, 1, 1, 0]);
  for (const reg of [0, -1, Infinity, NaN]) add("sinkhorn", [a, b, C, { reg }]);
  for (const maxIter of [-1, 1.5, 2 ** 32]) add("sinkhorn", [a, b, C, { reg: 1, maxIter }]);
  for (const epsilonScaling of [1, -0.1, NaN]) add("sinkhorn", [a, b, C, { reg: 1, epsilonScaling }]);
  for (const tol of [-1, Infinity, NaN]) add("sinkhorn", [a, b, C, { reg: 1, tol }]);
  add("sinkhorn", [a, b, C, { reg: 1, method: "exp" }]);
  add("sinkhorn", [a, F([0.5, 0.6]), C, { reg: 1 }], {}, "mass mismatch");
  add("sinkhorn", [a, b, F([0, 1, 1]), { reg: 1 }], {}, "M too short");
  add("sinkhorn", [a, b, F([0, NaN, 1, 0]), { reg: 1 }], {}, "M NaN");
  add("sinkhorn", [F([-0.5, 1.5]), b, C, { reg: 1 }], {}, "negative weight");
  add("sinkhorn", [F([NaN, 1]), b, C, { reg: 1 }], {}, "NaN weight");
  add("sinkhorn", [F([]), b, F([]), { reg: 1 }], {}, "empty a");
  const s = api.sinkhorn(a, b, C, { reg: 1 });
  add("sinkhornPlan", [a, b, C, F([Infinity, 0]), s.g, 1]);
  add("sinkhornPlan", [a, b, F([0, NaN, 1, 0]), s.f, s.g, 1]);
  add("sinkhornPlan", [a, b, C, s.f, s.g, 0]);
  add("sinkhornPlan", [a, b, C, F([0]), s.g, 1], {}, "f too short");
  add("sinkhornPlan", [a, b, C, s.f, F([0, 0, 0]), 1], {}, "g too long");
  add("sinkhornPlan", [a, b, F([0, 1, 1]), s.f, s.g, 1], {}, "M too short");
  add("sinkhornPlan", [a, b, C, F([1e300, 0]), s.g, 1], {}, "a plan entry overflows");
  add("sinkhornPlan", [F([-1, 2]), b, C, s.f, s.g, 1]);
  // a plan larger than the packed path's 256 entries
  const big = points(r, 20, 2), bigM = cost(big, big);
  const bs = api.sinkhorn(uniform(20), uniform(20), bigM, { reg: 0.1 });
  add("sinkhorn", [uniform(20), uniform(20), bigM, { reg: 0.1 }], { 2: [20, 20] });
  add("sinkhornPlan", [uniform(20), uniform(20), bigM, bs.f, bs.g, 0.1], { 2: [20, 20] });
}

// sinkhornDivergence
{
  const r = rng(3);
  for (const [n, m] of [[1, 1], [3, 4], [6, 5]]) {
    const x = points(r, n, 2), y = points(r, m, 2), a = randomWeights(r, n), b = randomWeights(r, m);
    for (const reg of [0.05, 0.5])
      add("sinkhornDivergence", [a, b, cost(x, y), cost(x, x), cost(y, y), { reg }], { 2: [n, m], 3: [n, n], 4: [m, m] });
    add("sinkhornDivergence", [a, b, cost(x, y), cost(x, x), cost(y, y), { reg: 0.1, maxIter: 3, tol: 0, epsilonScaling: 0 }], { 2: [n, m], 3: [n, n], 4: [m, m] });
  }
  const a = uniform(2), b = uniform(2), C = F([0, 1, 1, 0]);
  add("sinkhornDivergence", [a, b, C, F([0, 1, 1]), C, { reg: 1 }], {}, "MXX too short");
  add("sinkhornDivergence", [a, b, C, C, F([0, NaN, 1, 0]), { reg: 1 }], {}, "MYY NaN");
  add("sinkhornDivergence", [a, F([-1, 2]), C, C, C, { reg: 1 }]);
  add("sinkhornDivergence", [a, b, C, C, C, { reg: 0 }]);
}

// sinkhornUnbalanced
{
  const r = rng(4);
  for (const [n, m] of [[1, 1], [3, 4], [7, 5]]) {
    const x = points(r, n, 2), y = points(r, m, 2), M = cost(x, y);
    const a = randomWeights(r, n, 1), b = randomWeights(r, m, 1.7);
    for (const regM of [0.1, 1, 10]) add("sinkhornUnbalanced", [a, b, M, { reg: 0.1, regM }], { 2: [n, m] });
    add("sinkhornUnbalanced", [a, a.length === b.length ? a : randomWeights(r, m, 1), M, { reg: 0.1, regM: Infinity }], { 2: [n, m] }, "balanced");
    add("sinkhornUnbalanced", [a, b, M, { reg: 0.05, regM: 1, maxIter: 7, tol: 0, epsilonScaling: 0 }], { 2: [n, m] });
    add("sinkhornUnbalanced", [a, b, M, { reg: 0.05, regM: 1, epsilonScaling: 0.8, tol: 1e-6 }], { 2: [n, m] });
  }
  const a = uniform(2), C = F([0, 1, 1, 0]);
  add("sinkhornUnbalanced", [a, F([1, 1]), C, { reg: 0.1, regM: Infinity }], {}, "balanced needs equal mass");
  for (const regM of [0, -1, NaN]) add("sinkhornUnbalanced", [a, a, C, { reg: 0.1, regM }]);
  add("sinkhornUnbalanced", [a, a, C, { reg: 0.1, regM: 1, tol: -1 }]);
  add("sinkhornUnbalanced", [a, a, F([0, 1, Infinity, 0]), { reg: 0.1, regM: 1 }]);
  add("sinkhornUnbalanced", [F([0, 0]), a, C, { reg: 0.1, regM: 1 }], {}, "zero mass");
}

// emd and emdVerify
{
  const r = rng(5);
  const solved = [];
  for (const [n, m, how] of [[1, 1], [2, 2], [3, 5], [10, 10], [10, 10, "uniform"], [20, 20, "uniform"], [6, 9], [30, 17]]) {
    const x = points(r, n, 2), y = points(r, m, 2), M = cost(x, y);
    const a = how === "uniform" ? uniform(n) : randomWeights(r, n), b = how === "uniform" ? uniform(m) : randomWeights(r, m);
    add("emd", [a, b, M], { 2: [n, m] });
    solved.push([a, b, M, api.emd(a, b, M)]);
  }
  const x = points(r, 5, 2);
  add("emd", [uniform(5), uniform(5), new Float64Array(25).fill(2)], { 2: [5, 5] }, "ties");
  const dup = { coords: F([...x.coords.subarray(0, 4), ...x.coords.subarray(0, 4)]), d: 2 };
  add("emd", [uniform(4), uniform(4), cost(dup, dup)], { 2: [4, 4] }, "duplicate points");
  add("emd", [F([0.5, 0, 0.5]), F([0.25, 0.75]), F([1, 2, 3, 4, 5, 6])], { 2: [3, 2] }, "zero weight");
  add("emd", [F([3, 1]), F([2, 2]), F([0, 5, 2, 1])], { 2: [2, 2] }, "mass 4");
  add("emd", [uniform(5), uniform(5), cost(x, x).map((c) => c * 1e12)], { 2: [5, 5] }, "large costs");
  const p = points(r, 8, 2), q = points(r, 9, 2);
  add("emd", [randomWeights(r, 8), randomWeights(r, 9), cost(p, q), { maxPivots: 1 }], { 2: [8, 9] }, "pivot limit");
  add("emd", [randomWeights(r, 8), randomWeights(r, 9), cost(p, q), { maxPivots: 1000 }], { 2: [8, 9] });
  add("emd", [uniform(2), F([0.5, 0.6]), F([0, 1, 1, 0])], {}, "mass mismatch");
  add("emd", [uniform(2), uniform(2), F([0, NaN, 1, 0])]);
  add("emd", [uniform(2), uniform(2), F([0, 1, 1])]);
  add("emd", [F([-1, 2]), uniform(2), F([0, 1, 1, 0])]);
  add("emd", [F([]), F([]), F([])], {}, "empty");
  add("emd", [F([0, 0]), F([0, 0]), F([0, 1, 1, 0])], {}, "zero mass");
  add("emd", [uniform(2), uniform(2), F([0, 1, 1, 0]), { maxPivots: -1 }]);
  add("emd", [uniform(2), uniform(2), F([0, 1, 1, 0]), { maxPivots: 0.5 }]);
  for (const [a, b, M, res] of solved) {
    const n = a.length, m = b.length, sh = { 2: [n, m] };
    add("emdVerify", [a, b, M, res], sh);
    add("emdVerify", [a, b, M, res, { tol: 1e-12 }], sh);
    add("emdVerify", [a, b, M, res, { tol: 0 }], sh, "tol 0 never holds");
    add("emdVerify", [a, b, M, { ...res, cost: res.cost * 1.01 + 0.01 }], sh, "cost mismatch");
    const shifted = Float64Array.from(res.plan);
    shifted[0] += 0.01;
    add("emdVerify", [a, b, M, { ...res, plan: shifted }], sh, "marginal");
    add("emdVerify", [a, b, M, { ...res, u: F([...res.u, 0]) }], sh, "u too long");
    add("emdVerify", [a, b, M, { plan: res.plan, cost: res.cost, u: res.u.map(() => 0), v: res.v.map(() => 0) }], sh, "zero potentials");
  }
  const [a, b, M, res] = solved[2];
  const neg = Float64Array.from(res.plan);
  neg[1] = -1e-3;
  add("emdVerify", [a, b, M, { ...res, plan: neg }], { 2: [3, 5] }, "negative entry");
  const inf = Float64Array.from(res.u);
  inf[0] = Infinity;
  add("emdVerify", [a, b, M, { ...res, u: inf }], { 2: [3, 5] }, "u not finite");
  add("emdVerify", [a, b, M, { ...res, cost: Infinity }], { 2: [3, 5] });
  add("emdVerify", [a, b, M, res, { tol: -1 }]);
  add("emdVerify", [a, b, M, res, { tol: Infinity }]);
  add("emdVerify", [a, F([...b].map((v) => v * 2)), M, res], {}, "mass mismatch");
  add("emdVerify", [a, b, M.subarray(1), res], {}, "M too short");
  add("emdVerify", [a, b, F([...M].map((v, i) => (i === 3 ? NaN : v))), res]);
  add("emdVerify", [F([0, 0, 0]), b, M, res], {}, "zero total");
}

// wasserstein1d and slicedWasserstein
{
  const r = rng(6);
  for (const [n, m] of [[1, 1], [4, 6], [9, 9]]) {
    const x = F(Array.from({ length: n }, () => r() * 5 - 2)), y = F(Array.from({ length: m }, () => r() * 5));
    const a = randomWeights(r, n, 3), b = randomWeights(r, m, 0.2);
    for (const p of [1, 1.5, 2, 3]) {
      add("wasserstein1d", [x, y, { p }]);
      add("wasserstein1d", [x, y, { a, b, p }]);
    }
    add("wasserstein1d", [x, y]);
    add("wasserstein1d", [x, y, { a }]);
  }
  add("wasserstein1d", [F([1, 1, 2, 2]), F([1, 2, 2, 3])], {}, "ties and duplicates");
  add("wasserstein1d", [F([0, 1]), F([0, 1]), { a: F([0, 1]), b: F([1, 0]) }], {}, "zero weights");
  add("wasserstein1d", [F([]), F([1])]);
  add("wasserstein1d", [F([1]), F([])]);
  add("wasserstein1d", [F([NaN]), F([1])]);
  add("wasserstein1d", [F([1]), F([-Infinity])]);
  add("wasserstein1d", [F([1, 2]), F([1]), { a: F([1]) }]);
  add("wasserstein1d", [F([1, 2]), F([1]), { b: F([1, 1]) }]);
  add("wasserstein1d", [F([1, 2]), F([1]), { a: F([-1, 2]) }]);
  add("wasserstein1d", [F([1, 2]), F([1]), { a: F([0, 0]) }]);
  for (const p of [0.5, Infinity, NaN]) add("wasserstein1d", [F([1, 2]), F([1]), { p }]);
  add("wasserstein1d", [F([1e300, -1e300]), F([0]), { p: 2 }], {}, "cost overflows");
  for (const d of [1, 2, 3, 5]) {
    const x = points(r, 6, d), y = points(r, 4, d), projections = api.randomDirections(7, d, { seed: d });
    for (const p of [1, 2, 3]) add("slicedWasserstein", [x, y, { projections, p }], { }, `d=${d}`);
    add("slicedWasserstein", [x, y, { projections, a: randomWeights(r, 6), b: randomWeights(r, 4, 2) }]);
  }
  const x = points(r, 3, 2), y = points(r, 3, 2), P = api.randomDirections(4, 2);
  add("slicedWasserstein", [x, x, { projections: P }], {}, "same cloud");
  add("slicedWasserstein", [x, y, { projections: F([1, 0, 0]) }]);
  add("slicedWasserstein", [x, y, { projections: F([]) }]);
  add("slicedWasserstein", [x, y, { projections: F([1, NaN]) }]);
  add("slicedWasserstein", [{ coords: F([0, Infinity]), d: 2 }, y, { projections: P }]);
  add("slicedWasserstein", [x, y, { projections: P, a: F([1]) }]);
  add("slicedWasserstein", [x, y, { projections: P, b: F([1, -1, 1]) }]);
  add("slicedWasserstein", [x, y, { projections: P, p: 0.9 }]);
  add("slicedWasserstein", [x, points(r, 2, 3), { projections: P }]);
}

// randomDirections: seeds over the whole safe range, every dimension class, more than one piece
{
  for (const d of [1, 2, 3, 4, 7]) for (const seed of [1, 0, -1, 12345, 2 ** 32, 2 ** 32 + 5, 2 ** 53 - 1, -(2 ** 53 - 1)])
    add("randomDirections", [5, d, { seed }]);
  add("randomDirections", [1, 3]);
  add("randomDirections", [100, 3, {}]);
  add("randomDirections", [20000, 3, { seed: 9 }], {}, "two pieces");
  add("randomDirections", [3, 40000, { seed: 2 }], {}, "pieces of one direction");
  for (const [count, d] of [[0, 3], [3, 0], [1.5, 2], [2, -1], [2 ** 32, 1]]) add("randomDirections", [count, d]);
  for (const seed of [1.5, 2 ** 53, -(2 ** 53), Infinity, NaN]) add("randomDirections", [2, 2, { seed }]);
  add("randomDirections", [65536, 32768], {}, "count · d too large");
}

// barycenter
{
  const r = rng(7);
  for (const [k, n] of [[1, 3], [2, 5], [3, 4]]) {
    const support = points(r, n, 1), M = cost(support, support);
    const hists = F(Array.from({ length: k }, () => [...randomWeights(r, n)]).flat());
    const w = randomWeights(r, k);
    for (const reg of [0.05, 0.2]) {
      add("barycenter", [hists, n, M, w, { reg }], { 0: [k, n], 2: [n, n] });
      add("barycenter", [hists, n, M, w, { reg, debiased: true }], { 0: [k, n], 2: [n, n] });
    }
    add("barycenter", [hists, n, M, w, { reg: 0.1, maxIter: 1 }], { 0: [k, n], 2: [n, n] }, "one iteration");
    add("barycenter", [hists, n, M, w, { reg: 0.1, maxIter: 10, tol: 0 }], { 0: [k, n], 2: [n, n] });
    add("barycenter", [hists, n, M, w, { reg: 0.1, tol: 1e-6, debiased: false }], { 0: [k, n], 2: [n, n] });
  }
  const support = points(r, 3, 1), M = cost(support, support);
  const h = F([0.2, 0.3, 0.5, 0.6, 0.2, 0.2]);
  add("barycenter", [h, 3, M, F([1, 0]), { reg: 0.1 }], { 0: [2, 3], 2: [3, 3] }, "zero-weight histogram");
  add("barycenter", [h, 3, M, F([2, 6]), { reg: 0.1 }], { 0: [2, 3], 2: [3, 3] }, "unnormalised weights");
  add("barycenter", [h, 3, M, F([1]), { reg: 0.1 }], { 0: [2, 3], 2: [3, 3] }, "weights too short");
  add("barycenter", [h, 3, M, F([0.5, 0.5]), { reg: 0 }], { 0: [2, 3], 2: [3, 3] });
  add("barycenter", [h, 3, M, F([0.5, 0.5]), { reg: 0.1, maxIter: 0 }], { 0: [2, 3], 2: [3, 3] });
  add("barycenter", [h, 3, M, F([0.5, 0.5]), { reg: 0.1, tol: -1 }], { 0: [2, 3], 2: [3, 3] });
  add("barycenter", [F([0.2, 0.3, 0.5, 0.6, 0.2, 0.3]), 3, M, F([0.5, 0.5]), { reg: 0.1 }], { 0: [2, 3], 2: [3, 3] }, "unequal masses");
  add("barycenter", [h, 3, M.subarray(1), F([0.5, 0.5]), { reg: 0.1 }], { 0: [2, 3] }, "M too short");
  add("barycenter", [h, 3, M, F([-1, 2]), { reg: 0.1 }], { 0: [2, 3], 2: [3, 3] });
  add("barycenter", [h, 3, M, F([0, 0]), { reg: 0.1 }], { 0: [2, 3], 2: [3, 3] });
  add("barycenter", [F([0.2, NaN, 0.5]), 3, M, F([1]), { reg: 0.1 }], { 0: [1, 3], 2: [3, 3] });
}

// entropicGromovWasserstein
{
  const r = rng(8);
  for (const [n, m] of [[2, 3], [3, 3], [4, 5]]) {
    const C1 = symmetric(r, n), C2 = symmetric(r, m), a = randomWeights(r, n), b = randomWeights(r, m);
    const sh = { 0: [n, n], 1: [m, m] };
    for (const reg of [0.05, 0.1]) add("entropicGromovWasserstein", [C1, C2, a, b, { reg }], sh);
    add("entropicGromovWasserstein", [C1, C2, a, b, { reg: 0.1, maxIter: 0 }], sh, "no outer step");
    add("entropicGromovWasserstein", [C1, C2, a, b, { reg: 0.1, maxIter: 3, innerMaxIter: 1 }], sh, "inner budget");
    add("entropicGromovWasserstein", [C1, C2, a, b, { reg: 0.1, tol: 1e-6 }], sh);
    const start = new Float64Array(n * m);
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) start[i * m + j] = a[i] * b[j];
    add("entropicGromovWasserstein", [C1, C2, a, b, { reg: 0.1, initialPlan: start }], { ...sh, 4: [n, m] }, "product start");
  }
  const C1 = symmetric(r, 3), a = uniform(3);
  const diag = F([1 / 3, 0, 0, 0, 1 / 3, 0, 0, 0, 1 / 3]);
  add("entropicGromovWasserstein", [C1, C1, a, a, { reg: 0.05, initialPlan: diag }], { 0: [3, 3], 1: [3, 3] }, "diagonal start");
  add("entropicGromovWasserstein", [C1, C1, a, a, { reg: 0.05, initialPlan: F([1, 0, 0, 0, 0, 0, 0, 0, 0]) }], {}, "start off the marginals");
  add("entropicGromovWasserstein", [C1, C1, a, a, { reg: 0.05, initialPlan: F([1, 0]) }], {}, "start of the wrong length");
  const asym = Float64Array.from(C1);
  asym[1] += 1;
  add("entropicGromovWasserstein", [asym, C1, a, a, { reg: 0.1 }], {}, "C1 not symmetric");
  const nan = Float64Array.from(C1);
  nan[4] = NaN;
  add("entropicGromovWasserstein", [C1, nan, a, a, { reg: 0.1 }]);
  add("entropicGromovWasserstein", [C1, C1, a, a, { reg: 0 }]);
  add("entropicGromovWasserstein", [C1, C1, a, a, { reg: 0.1, innerMaxIter: -2 }]);
  add("entropicGromovWasserstein", [C1, C1, a, F([0.5, 0.5, 0.5]), { reg: 0.1 }], {}, "mass mismatch");
  add("entropicGromovWasserstein", [C1.subarray(1), C1, a, a, { reg: 0.1 }], {}, "C1 too short");
}

// diagramWasserstein and diagramBottleneck
{
  const r = rng(9);
  const pairs = [];
  for (const [k, l, ek, el] of [[0, 0, 0, 0], [1, 0, 0, 0], [3, 4, 0, 0], [6, 5, 1, 1], [10, 12, 2, 2], [4, 4, 1, 2], [40, 35, 0, 0]])
    pairs.push([diagram(r, k, ek), diagram(r, l, el)]);
  pairs.push([F([0, 1, 0, 1, 2, 3]), F([0, 1, 2, 3, 2, 3])], [F([1, 1, 2, 2]), F([])], [F([0, -Infinity]), F([1, Infinity])]);
  pairs.push([F([-Infinity, 0, -Infinity, 2]), F([-Infinity, 1, -Infinity, 5])]);
  for (const [D, E] of pairs) {
    const sh = { 0: [D.length / 2, 2], 1: [E.length / 2, 2] };
    for (const order of [1, 2, 3.5]) for (const internalP of [1, 2, 3, Infinity]) add("diagramWasserstein", [D, E, { order, internalP }], sh);
    add("diagramWasserstein", [D, E, { order: 1 }], sh);
    add("diagramBottleneck", [D, E], sh);
  }
  add("diagramWasserstein", [F([0, 1, 2]), F([]), { order: 1 }], {}, "odd length");
  add("diagramWasserstein", [F([2, 1]), F([]), { order: 1 }], {}, "death < birth");
  add("diagramWasserstein", [F([NaN, 1]), F([]), { order: 1 }]);
  add("diagramWasserstein", [F([Infinity, Infinity]), F([]), { order: 1 }]);
  for (const order of [0.5, Infinity, NaN]) add("diagramWasserstein", [F([0, 1]), F([]), { order }]);
  for (const internalP of [0.5, NaN]) add("diagramWasserstein", [F([0, 1]), F([]), { order: 1, internalP }]);
  add("diagramWasserstein", [F([0, 1e300]), F([]), { order: 2 }], {}, "power overflows");
  add("diagramWasserstein", [F([0, 1e-300]), F([]), { order: 2 }], {}, "power underflows");
  add("diagramBottleneck", [F([0, 1, 2]), F([])]);
  add("diagramBottleneck", [F([1, 0]), F([0, 1])]);
  add("diagramBottleneck", [F([-1.7e308, Infinity]), F([1.7e308, Infinity])], {}, "distance overflows");
}

// engine limits: overflows, the epsilon schedule, sizes refused before allocation
{
  const a = uniform(2), C = F([0, 1, 1, 0]);
  add("sinkhorn", [a, a, F([0, 1, 1, 0]), { reg: 1e-12, epsilonScaling: 0.999 }], {}, "more than 1024 levels");
  add("sinkhorn", [a, a, F([0, 1e300, 1e300, 0]), { reg: 1e-10, epsilonScaling: 0 }], {}, "largest cost over reg overflows");
  add("sinkhornUnbalanced", [a, a, F([0, 1e300, 1e300, 0]), { reg: 1e-10, regM: 1, epsilonScaling: 0 }]);
  add("barycenter", [a, 2, F([1e308, 1e308, 1e308, 1e308]), F([1]), { reg: 1e-308 }], { 0: [1, 2], 2: [2, 2] }, "largest cost over reg overflows");
  add("slicedWasserstein", [{ coords: F([1.5e308, 1.5e308]), d: 2 }, { coords: F([0, 0]), d: 2 }, { projections: F([1, 1]) }], {}, "a projection overflows");
  add("entropicGromovWasserstein", [F([0, 1e200, 1e200, 0]), C, a, a, { reg: 0.1 }], {}, "the gradient overflows");
  const big = uniform(65536);
  add("emdVerify", [big, big, F([0]), { plan: F([0]), cost: 0, u: F([0]), v: F([0]) }], {}, "a length of 2^32");
  add("sinkhorn", [big, big, F([0]), { reg: 1 }], {}, "M of 2^32 entries");
  add("emd", [big, big, F([0])], {}, "M of 2^32 entries");
  const pts = new Float64Array(2 * 65535);
  for (let i = 0; i < 65535; i++) { pts[2 * i] = i; pts[2 * i + 1] = i + 1; }
  add("diagramWasserstein", [pts, pts, { order: 1 }], {}, "too many cost entries");
}

mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, JSON.stringify({ package: "@topolab/ot", version: api.version(), cases }));
const errors = cases.filter((c) => c.out.error).length;
console.log(`record.mjs: ${cases.length} cases (${errors} errors) written to ${OUT}`);
