// ot-wasm side of the comparison: the CPU exports of the public TypeScript API
// (packages/ot-wasm/dist, built by scripts/build_wasm.sh + npm run build:ts),
// on the inputs and parameters of data/manifest.json.
//
//   node js_bench.mjs --round 1 [--save]   one timed round (appends out/timings.jsonl);
//                                          --save writes results to out/js/ for the checks
//   node js_bench.mjs --calibrate          stopping-parameter grids + reference solutions (out/cal/js/)
//   --only <text>                          cases whose id contains <text>
//
// Protocol: one untimed call (its result is the one saved and checked), then
// timed calls of the API function alone. The GPU classes run in the browser
// (gpu_bench.mjs).
import { readFileSync, writeFileSync, appendFileSync, mkdirSync, existsSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { loadavg } from "node:os";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const PKG = fileURLToPath(new URL("../../packages/ot-wasm/", import.meta.url));
const INDEX = pathToFileURL(`${PKG}dist/src/index.js`).href;
const WASM = `${PKG}dist/pkg/ot_wasm_bg.wasm`;
const api = await import(INDEX);
await api.initOt({ module_or_path: readFileSync(WASM) });

const argv = process.argv.slice(2);
const flag = (k) => argv.includes(k);
const opt = (k, d) => (argv.includes(k) ? argv[argv.indexOf(k) + 1] : d);
const ROUND = +opt("--round", 0), ONLY = opt("--only", ""), SAVE = flag("--save"), CAL = flag("--calibrate");
const MAN = JSON.parse(readFileSync(`${HERE}data/manifest.json`, "utf8"));
const PROTO = MAN.protocol;
const PARAMS = existsSync(`${HERE}out/params.json`) ? JSON.parse(readFileSync(`${HERE}out/params.json`, "utf8")) : {};
const ENV = { node: process.version, otWasm: api.version(), v8: process.versions.v8 };

const load = (name) => { const b = readFileSync(`${HERE}data/${name}.bin`); return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8); };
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
  const dir = `${HERE}out/js`;
  mkdirSync(dir, { recursive: true });
  const path = `${dir}/${caseId}.json`;
  const all = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : {};
  all[label] = encode(obj, dir, `${caseId}__${safe(label)}`);
  writeFileSync(path, JSON.stringify(all));
}

// ---------------------------------------------------------------- timing
let sink = 0;
function bench(call) {
  let t0 = performance.now();
  const res = call();
  const first = performance.now() - t0;
  const runs = first > 5000 ? 1 : first > 1000 ? 2 : Math.trunc(Math.min(30, Math.max(3, 1000 / Math.max(first, 0.1))));
  const ts = [];
  for (let i = 0; i < runs; i++) {
    t0 = performance.now();
    const r = call();
    ts.push(performance.now() - t0);
    sink += r === undefined ? 0 : 1;
  }
  return { res, ts };
}

// ---------------------------------------------------------------- cases
// build(case, label, tol) -> { call, keep }: call() is the timed API call;
// keep(result) is what gets saved for the float64 checks (untimed).
function build(c, label, tol) {
  const n = c.n;
  switch (c.fn) {
    case "pairwiseCost": {
      const x = load(`pc_x_${n}`), y = load(`pc_y_${n}`);
      return { call: () => api.pairwiseCost(x, y, 3), keep: (M) => ({ cost: M }) };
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
      const a = uniform(n), x = load(`div_x_${n}`), y = load(`div_y_${n}`);
      const cxy = load(`div_cxy_${n}`), cxx = load(`div_cxx_${n}`), cyy = load(`div_cyy_${n}`);
      const opts = { reg: c.reg, tol, maxIter: 100000 };
      const call = label === "sinkhornDivergence"
        ? () => api.sinkhornDivergence(a, a, cxy, cxx, cyy, opts)
        : () => api.sinkhornDivergence(a, a, api.pairwiseCost(x, y, 2), api.pairwiseCost(x, x, 2), api.pairwiseCost(y, y, 2), opts);
      return { call, keep: (r) => ({ ...r }) };
    }
    case "emd": {
      const a = uniform(n), C = load(`C_${n}`);
      return { call: () => api.emd(a, a, C), keep: (r) => ({ cost: r.cost, pivots: r.pivots }) };
    }
    case "emdVerify": {
      const a = uniform(n), C = load(`C_${n}`), r = api.emd(a, a, C);
      return { call: () => api.emdVerify(a, a, C, r), keep: (s) => ({ verdict: s, cost: r.cost }) };
    }
    case "wasserstein1d": {
      const u = load(`w1_u_${n}`), v = load(`w1_v_${n}`), wa = load(`w1_a_${n}`), wb = load(`w1_b_${n}`);
      const p = label.endsWith("(p=1)") ? 1 : 2;
      return { call: () => api.wasserstein1d(u, v, wa, wb, p), keep: (r) => ({ value: r }) };
    }
    case "slicedWasserstein": {
      const x = load(`sl_x_${n}`), y = load(`sl_y_${n}`), P = load(`sl_proj_${n}`), a = uniform(n);
      return { call: () => api.slicedWasserstein(x, y, 3, a, a, P, 2), keep: (r) => ({ value: r }) };
    }
    case "randomDirections": {
      return {
        call: () => api.randomDirections(c.L, 3, 1),
        keep: (D) => { let e = 0; for (let k = 0; k < c.L; k++) e = Math.max(e, Math.abs(Math.hypot(D[3 * k], D[3 * k + 1], D[3 * k + 2]) - 1)); return { shape: [c.L, 3], maxNormErr: e }; },
      };
    }
    case "sinkhornUnbalanced": {
      const a = uniform(n), C = load(`C_${n}`);
      return { call: () => api.sinkhornUnbalanced(a, a, C, { reg: c.reg, regM: c.reg_m, tol, maxIter: 100000 }), keep: (r) => ({ ...r }) };
    }
    case "barycenter": {
      const H = load(`bary_hists_${n}`), C = load(`bary_cost_${n}`), w = uniform(c.k);
      return { call: () => api.barycenter(H, n, C, w, { reg: c.reg, tol, maxIter: 100000 }), keep: (p) => ({ p }) };
    }
    case "gromovWasserstein": {
      const d1 = load(`gw_d1_${n}`), d2 = load(`gw_d2_${n}`), p = uniform(n);
      return { call: () => api.gromovWasserstein(d1, p, d2, p, { reg: c.reg, tol, maxIter: 100000 }), keep: (r) => ({ ...r }) };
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
const { readFileSync } = await import("node:fs"); await api.initOt({ module_or_path: readFileSync(${JSON.stringify(WASM)}) });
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
  const dir = `${HERE}out/cal/js`;
  mkdirSync(dir, { recursive: true });
  for (const c of MAN.cases) {
    if (ONLY && !c.id.includes(ONLY)) continue;
    const spec = PROTO.calibration[c.fn];
    if (!spec) continue;
    const out = { env: ENV, runs: [] };
    if (c.fn === "GpuSinkhorn.solve") {
      // float64 CPU reference for the f32 GPU problem: same points, same ε, tight tolerance
      const x = load(`gpu_x_${c.n}`), y = load(`gpu_y_${c.n}`), a = uniform(c.n);
      const t0 = performance.now();
      const r = api.sinkhorn(a, a, api.pairwiseCost(x, y, 2), { reg: c.reg, tol: PROTO.reference_tol[c.fn], maxIter: 200000 });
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
  mkdirSync(`${HERE}out`, { recursive: true });
  for (const c of MAN.cases) {
    if (c.gpu || (ONLY && !c.id.includes(ONLY))) continue;
    for (const label of c.ours) {
      let ts;
      const spec = PROTO.calibration[c.fn];
      const tol = spec ? PARAMS[c.id]?.[c.ours[0]] : undefined;
      if (spec && tol === undefined) throw new Error(`no calibrated tolerance for ${c.id}: run calibrate.py first`);
      if (c.fn === "initOt") ts = coldInit();
      else {
        const { call, keep } = build(c, label, tol);
        const b = bench(call);
        ts = b.ts;
        if (SAVE) saveResult(c.id, label, keep(b.res));
      }
      const rec = { side: "js", round: ROUND, case: c.id, label, param: tol ?? null, times_ms: ts, env: ENV, load: loadavg() };
      appendFileSync(`${HERE}out/timings.jsonl`, JSON.stringify(rec) + "\n");
      const s = [...ts].sort((p, q) => p - q);
      console.log(`${c.id.padEnd(12)} ${label.slice(0, 44).padEnd(44)} min ${s[0].toFixed(2).padStart(10)}  med ${s[s.length >> 1].toFixed(2).padStart(10)} ms`);
    }
  }
}

if (CAL) calibrate();
else timedRound();
if (sink < 0) console.log(sink);
