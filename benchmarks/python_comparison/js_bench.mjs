// topolab OT side of the comparison: the CPU exports of the public TypeScript API
// (packages/ot-wasm/dist, built by scripts/build_wasm.sh + npm run build:ts),
// on the inputs and parameters of data/manifest.json.
//
//   node js_bench.mjs --round 1 [--save]   one timed round (appends out/timings.jsonl);
//                                          --save writes results to out/js/ for the checks
//   node js_bench.mjs --calibrate          stopping-parameter grids + reference solutions (out/cal/js/)
//   --only <text>                          cases whose id contains <text>
//
// Protocol: one untimed call (its result is the one saved and checked), then
// timed calls of the API function alone, each sample a batch of calls when one
// call takes under 1 ms (per-call time = batch time / batch size). A first
// call over the protocol's cap (`cap_s`, size sweep only) is recorded once and
// not repeated. The GPU classes run in the browser (gpu_bench.mjs).
// OTB_SET=sweep reads data_sweep/ and writes out_sweep/ (run_sweep.sh).
import { readFileSync, writeFileSync, appendFileSync, mkdirSync, existsSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { loadavg } from "node:os";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const PKG = fileURLToPath(new URL("../../packages/ot-wasm/", import.meta.url));
const INDEX = pathToFileURL(`${PKG}dist/src/index.js`).href;
const WASM = `${PKG}pkg/ot_wasm_bg.wasm`;
const api = await import(INDEX);
await api.load(readFileSync(WASM));
// Saved results use the field names read by report.py and py_bench.py.
const cloud = (coords, d) => ({ coords, d });

const argv = process.argv.slice(2);
const flag = (k) => argv.includes(k);
const opt = (k, d) => (argv.includes(k) ? argv[argv.indexOf(k) + 1] : d);
const ROUND = +opt("--round", 0), ONLY = opt("--only", ""), SAVE = flag("--save"), CAL = flag("--calibrate");
const SET = process.env.OTB_SET ?? "";
const DATA = `${HERE}${SET ? `data_${SET}` : "data"}/`, OUTD = `${HERE}${SET ? `out_${SET}` : "out"}/`;
const MAN = JSON.parse(readFileSync(`${DATA}manifest.json`, "utf8"));
const PROTO = MAN.protocol;
const CAP_MS = (PROTO.cap_s ?? Infinity) * 1e3;
const PARAMS = existsSync(`${OUTD}params.json`) ? JSON.parse(readFileSync(`${OUTD}params.json`, "utf8")) : {};
const ENV = { node: process.version, otWasm: api.version(), v8: process.versions.v8 };

const load = (name) => { const b = readFileSync(`${DATA}${name}.bin`); return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8); };
const uniform = (n) => new Float64Array(n).fill(1 / n);

// ---------------------------------------------------------------- output
const num = (x) => (Number.isFinite(x) ? x : String(x));
function encode(obj, dir, stem) {
  const out = {};
  for (const [k, v] of Object.entries(obj)) {
    if (ArrayBuffer.isView(v)) {
      if (v.length > 20000) {
        const file = `${stem}_${k}.bin`;
        writeFileSync(`${dir}/${file}`, new Uint8Array(v.buffer, v.byteOffset, v.byteLength));
        out[k] = { bin: file, dtype: v instanceof Float64Array ? "<f8" : v instanceof Float32Array ? "<f4" : "<i4" };
      } else out[k] = Array.from(v, num);
    } else out[k] = typeof v === "number" ? num(v) : v;
  }
  return out;
}
const safe = (s) => s.replace(/[^A-Za-z0-9=._-]+/g, "_");
function saveResult(caseId, label, obj) {
  const dir = `${OUTD}js`;
  mkdirSync(dir, { recursive: true });
  const path = `${dir}/${caseId}.json`;
  const all = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : {};
  all[label] = encode(obj, dir, `${caseId}__${safe(label)}`);
  writeFileSync(path, JSON.stringify(all));
}

// ---------------------------------------------------------------- timing
let sink = 0;
// One untimed call, then untimed calls until WARM_MS have passed (V8 runs
// wasm and JS in tiers: a short call reaches the optimised tier only after
// thousands of calls; emd at n = 8 takes 9 µs cold and 1.2 µs after 10k
// calls), then samples: a call under 1 ms is timed in batches of k calls
// (k·t ≥ 1 ms, t the fastest of three single calls), one sample per batch,
// per-call time = batch time / k; 30 samples under 33 ms a sample, down to
// 3 at 0.33 s, 2 above 1 s, 1 above 5 s. A first call over the cap is the
// only sample (`over: true`).
const WARM_MS = 50;
function bench(call) {
  let t0 = performance.now();
  const res = call();
  const first = performance.now() - t0;
  if (first > CAP_MS) return { res, ts: [first], over: true };
  let one = first;
  if (first < WARM_MS) {
    const tw = performance.now();
    while (performance.now() - tw < WARM_MS) {
      t0 = performance.now();
      call();
      one = performance.now() - t0;
    }
  }
  if (one < 1) {
    for (let i = 0; i < 3; i++) {
      t0 = performance.now();
      call();
      one = Math.min(one, performance.now() - t0);
    }
  }
  const k = one < 1 ? Math.min(100000, Math.ceil(1 / Math.max(one, 1e-4))) : 1;
  const unit = one * k;
  const runs = unit > 5000 ? 1 : unit > 1000 ? 2 : Math.trunc(Math.min(30, Math.max(3, 1000 / Math.max(unit, 0.1))));
  const ts = [];
  for (let i = 0; i < runs; i++) {
    t0 = performance.now();
    for (let j = 0; j < k; j++) {
      const r = call();
      sink += r === undefined ? 0 : 1;
    }
    ts.push((performance.now() - t0) / k);
  }
  return { res, ts, batch: k };
}

// ---------------------------------------------------------------- cases
// build(case, label, tol) -> { call, keep }: call() is the timed API call;
// keep(result) is what gets saved for the float64 checks (untimed).
function build(c, label, tol) {
  const n = c.n;
  switch (c.fn) {
    case "pairwiseCost": {
      const x = load(`pc_x_${n}`), y = load(`pc_y_${n}`);
      const X = cloud(x, 3), Y = cloud(y, 3);
      return { call: () => api.pairwiseCost(X, Y), keep: (M) => ({ cost: M }) };
    }
    case "sinkhorn": {
      const a = uniform(n), C = load(`C_${n}`), opts = { reg: c.reg, tol, maxIter: 100000 };
      if (label === "sinkhorn")
        return { call: () => api.sinkhorn(a, a, C, opts), keep: (r) => ({ f: r.f, g: r.g, transportCost: r.transportCost, iterations: r.iterations, converged: r.converged, marginalError: r.marginalError }) };
      return { call: () => { const r = api.sinkhorn(a, a, C, opts); return api.sinkhornPlan(a, a, C, r.f, r.g, c.reg); }, keep: (P) => ({ planMass: P.reduce((s, v) => s + v, 0) }) };
    }
    case "sinkhornPlan": {
      const a = uniform(n), C = load(`C_${n}`), f = load(`plan_f_${n}`), g = load(`plan_g_${n}`);
      return { call: () => api.sinkhornPlan(a, a, C, f, g, c.reg), keep: (P) => ({ plan: P }) };
    }
    case "sinkhornDivergence": {
      const a = uniform(n), x = cloud(load(`div_x_${n}`), 2), y = cloud(load(`div_y_${n}`), 2);
      const cxy = load(`div_cxy_${n}`), cxx = load(`div_cxx_${n}`), cyy = load(`div_cyy_${n}`);
      const opts = { reg: c.reg, tol, maxIter: 100000 };
      const call = label === "sinkhornDivergence"
        ? () => api.sinkhornDivergence(a, a, cxy, cxx, cyy, opts)
        : () => api.sinkhornDivergence(a, a, api.pairwiseCost(x, y), api.pairwiseCost(x, x), api.pairwiseCost(y, y), opts);
      return { call, keep: (r) => ({ divergence: r.divergence, otXY: r.costXY, otXX: r.costXX, otYY: r.costYY, converged: r.converged, marginalError: r.marginalError, iterations: r.iterations }) };
    }
    case "emd": {
      const a = uniform(n), C = load(`C_${n}`);
      return { call: () => api.emd(a, a, C), keep: (r) => ({ cost: r.cost, pivots: r.pivots }) };
    }
    case "emdVerify": {
      const a = uniform(n), C = load(`C_${n}`), r = api.emd(a, a, C);
      return { call: () => api.emdVerify(a, a, C, r), keep: (s) => ({ verdict: s.reason, cost: r.cost }) };
    }
    case "wasserstein1d": {
      const u = load(`w1_u_${n}`), v = load(`w1_v_${n}`), wa = load(`w1_a_${n}`), wb = load(`w1_b_${n}`);
      const p = label.endsWith("(p=1)") ? 1 : 2;
      return { call: () => api.wasserstein1d(u, v, { a: wa, b: wb, p }), keep: (r) => ({ value: r }) };
    }
    case "slicedWasserstein": {
      const x = cloud(load(`sl_x_${n}`), 3), y = cloud(load(`sl_y_${n}`), 3), P = load(`sl_proj_${n}`), a = uniform(n);
      return { call: () => api.slicedWasserstein(x, y, { a, b: a, projections: P, p: 2 }), keep: (r) => ({ value: r }) };
    }
    case "randomDirections": {
      return {
        call: () => api.randomDirections(c.L, 3, { seed: 1 }),
        keep: (D) => { let e = 0; for (let k = 0; k < c.L; k++) e = Math.max(e, Math.abs(Math.hypot(D[3 * k], D[3 * k + 1], D[3 * k + 2]) - 1)); return { shape: [c.L, 3], maxNormErr: e }; },
      };
    }
    case "sinkhornUnbalanced": {
      const a = uniform(n), C = load(`C_${n}`);
      return { call: () => api.sinkhornUnbalanced(a, a, C, { reg: c.reg, regM: c.reg_m, tol, maxIter: 100000 }), keep: (r) => ({ f: r.f, g: r.g, transportCost: r.transportCost, mass: r.mass, iterations: r.iterations, converged: r.converged }) };
    }
    case "barycenter": {
      const H = load(`bary_hists_${n}`), C = load(`bary_cost_${n}`), w = uniform(c.k);
      return { call: () => api.barycenter(H, n, C, w, { reg: c.reg, tol, maxIter: 100000 }), keep: (r) => ({ p: r.barycenter }) };
    }
    case "entropicGromovWasserstein": {
      const d1 = load(`gw_d1_${n}`), d2 = load(`gw_d2_${n}`), p = uniform(n);
      return { call: () => api.entropicGromovWasserstein(d1, d2, p, p, { reg: c.reg, tol, maxIter: 100000 }), keep: (r) => ({ gwDiscrepancy: r.cost, plan: r.plan, iterations: r.iterations, converged: r.converged, change: r.change, marginalError: r.marginalError }) };
    }
    case "diagramWasserstein": {
      const A = load(c.a), B = load(c.b), order = label.includes("order=2") ? 2 : 1;
      return { call: () => api.diagramWasserstein(A, B, { order }), keep: (r) => ({ value: r.distance, pairs: r.matching.length / 2 }) };
    }
    case "diagramBottleneck": {
      const A = load(c.a), B = load(c.b);
      return { call: () => api.diagramBottleneck(A, B), keep: (r) => ({ value: r.distance, pairs: r.matching.length / 2 }) };
    }
  }
  throw new Error(`no builder for ${c.fn}`);
}

function coldInit(runs = 5) {
  const code = `const t0 = performance.now(); const api = await import(${JSON.stringify(INDEX)});
const { readFileSync } = await import("node:fs"); await api.load(readFileSync(${JSON.stringify(WASM)}));
console.log(performance.now() - t0);`;
  const ts = [];
  for (let i = 0; i <= runs; i++) {
    const r = spawnSync(process.execPath, ["--input-type=module", "-e", code], { encoding: "utf8" });
    if (r.status !== 0) throw new Error(r.stderr);
    if (i > 0) ts.push(+r.stdout.trim().split("\n").pop());
  }
  return ts;
}

// ---------------------------------------------------------------- modes
function calibrate() {
  const dir = `${OUTD}cal/js`;
  mkdirSync(dir, { recursive: true });
  for (const c of MAN.cases) {
    if (ONLY && !c.id.includes(ONLY)) continue;
    const spec = PROTO.calibration[c.fn];
    if (!spec) continue;
    const out = { env: ENV, runs: [] };
    if (c.fn === "GpuSinkhorn.solve") {
      // float64 CPU reference for the f32 GPU problem: same points, same ε, tight tolerance
      const x = cloud(load(`gpu_x_${c.n}`), 2), y = cloud(load(`gpu_y_${c.n}`), 2), a = uniform(c.n);
      const t0 = performance.now();
      const r = api.sinkhorn(a, a, api.pairwiseCost(x, y), { reg: c.reg, tol: PROTO.reference_tol[c.fn], maxIter: 200000 });
      out.ref = { transportCost: r.transportCost, iterations: r.iterations, converged: r.converged, marginalError: r.marginalError, ms: performance.now() - t0, tol: PROTO.reference_tol[c.fn] };
      console.log(`ref ${c.id} cost ${r.transportCost} iters ${r.iterations} conv ${r.converged} ${(performance.now() - t0).toFixed(0)} ms`);
    } else {
      const label = c.ours[0];
      for (const tol of spec.ours) {
        const { call, keep } = build(c, label, tol);
        const t0 = performance.now();
        const res = call();
        const ms = performance.now() - t0;
        out.runs.push({ param: tol, ms, result: encode(keep(res), dir, `${c.id}__${tol}`) });
        console.log(`cal ${c.id.padEnd(12)} ${label.padEnd(24)} ${String(tol).padEnd(8)} ${ms.toFixed(1).padStart(9)} ms`);
        if (ms > CAP_MS) break; // tighter values take longer still
      }
      const rt = PROTO.reference_tol[c.fn];
      if (rt !== undefined) {
        const { call, keep } = build(c, label, rt);
        const t0 = performance.now();
        const res = call();
        out.ref = { ...encode(keep(res), dir, `${c.id}__ref`), tol: rt, ms: performance.now() - t0 };
        console.log(`ref ${c.id} tol ${rt} ${(performance.now() - t0).toFixed(0)} ms`);
      }
    }
    writeFileSync(`${dir}/${c.id}.json`, JSON.stringify(out));
  }
}

function timedRound() {
  mkdirSync(OUTD, { recursive: true });
  // (case, label) pairs a previous round recorded over the cap are not repeated
  const over = new Set();
  if (existsSync(`${OUTD}timings.jsonl`))
    for (const line of readFileSync(`${OUTD}timings.jsonl`, "utf8").split("\n"))
      if (line) { const r = JSON.parse(line); if (r.side === "js" && r.over) over.add(`${r.case}|${r.label}`); }
  for (const c of MAN.cases) {
    if (c.gpu || (ONLY && !c.id.includes(ONLY))) continue;
    for (const label of c.ours) {
      if (over.has(`${c.id}|${label}`)) continue;
      let ts, b = {};
      const spec = PROTO.calibration[c.fn];
      const tol = spec ? PARAMS[c.id]?.[c.ours[0]] : undefined;
      if (spec && tol === undefined) throw new Error(`no calibrated tolerance for ${c.id}: run calibrate.py first`);
      if (c.fn === "initOt") ts = coldInit();
      else {
        const { call, keep } = build(c, label, tol);
        b = bench(call);
        ts = b.ts;
        if (SAVE) saveResult(c.id, label, keep(b.res));
      }
      const rec = { side: "js", round: ROUND, case: c.id, label, param: tol ?? null, times_ms: ts, batch: b.batch ?? 1, over: b.over ?? false, env: ENV, load: loadavg() };
      appendFileSync(`${OUTD}timings.jsonl`, JSON.stringify(rec) + "\n");
      const s = [...ts].sort((p, q) => p - q);
      console.log(`${c.id.padEnd(12)} ${label.slice(0, 44).padEnd(44)} min ${s[0].toPrecision(4).padStart(10)}  med ${s[s.length >> 1].toPrecision(4).padStart(10)} ms${b.over ? "  (over the cap)" : ""}`);
    }
  }
}

if (CAL) calibrate();
else timedRound();
if (sink < 0) console.log(sink);
