// randomDirections and emdVerify: the TypeScript code of 0.2.0 before
// 2026-10-15 (packages/ot-wasm/test/oracles/typescript_0.2.mjs, the same
// JavaScript, run as shipped with Math.log) against the Rust code behind the
// public API now. Single thread, alternating rounds (the order of the two
// sides alternates too), the same inputs, outputs checked for agreement
// before timing. Prints JSON lines with medians in microseconds per call
// and the 1-minute load average before and after each row.
//
//   node benchmarks/rust_port/bench.mjs [rounds=9]
import { readFile } from "node:fs/promises";
import { loadavg } from "node:os";
import * as api from "../../packages/ot-wasm/dist/src/index.js";
import * as old from "../../packages/ot-wasm/test/oracles/typescript_0.2.mjs";
import { flog } from "../../packages/ot-wasm/test/oracles/fdlibm_log.mjs";

await api.load(await readFile(new URL("../../packages/ot-wasm/pkg/ot_wasm_bg.wasm", import.meta.url)));
const rounds = Number(process.argv[2] ?? 9);
const median = (v) => { const s = [...v].sort((x, y) => x - y); return s[s.length >> 1]; };
const sameBits = (x, y) => x.length === y.length && x.every((v, i) => Object.is(v, y[i]));

/** Time `f` over enough calls for about 20 ms; µs per call. */
function per(f, reps) {
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < reps; i++) f();
  return Number(process.hrtime.bigint() - t0) / 1e3 / reps;
}
function compare(row, ts, rust) {
  const load0 = loadavg()[0];
  // calibrate reps on the slower side, warm both
  let reps = 1;
  while (per(ts, reps) * reps < 20000 && reps < 1 << 20) reps *= 2;
  for (let w = 0; w < 3; w++) { per(ts, reps); per(rust, reps); }
  const a = [], b = [];
  for (let r = 0; r < rounds; r++) {
    if (r % 2 === 0) { a.push(per(ts, reps)); b.push(per(rust, reps)); }
    else { b.push(per(rust, reps)); a.push(per(ts, reps)); }
  }
  const out = { ...row, reps, ts_us: median(a), rust_us: median(b), ts_over_rust: median(a) / median(b), load1_before: load0, load1_after: loadavg()[0] };
  console.log(JSON.stringify(out));
}

for (const d of [3, 17]) {
  for (const count of [8, 64, 512, 4096, 32768, 262144]) {
    // the old code with fdlibm's log is the bit-exact oracle on every host;
    // with Math.log (timed) it is exact on x86-64 and within an ulp per log on arm64
    if (!sameBits(api.randomDirections(count, d, { seed: 1 }), old.randomDirections(count, d, { seed: 1 }, flog))) throw new Error(`differs: ${count} ${d}`);
    compare({ fn: "randomDirections", count, d }, () => old.randomDirections(count, d, { seed: 1 }), () => api.randomDirections(count, d, { seed: 1 }));
  }
}

const uniform = (n) => new Float64Array(n).fill(1 / n);
for (const n of [8, 64, 256, 1024]) {
  let s = 12345;
  const M = Float64Array.from({ length: n * n }, () => ((s = (s * 1103515245 + 12345) >>> 0) / 2 ** 32));
  const a = uniform(n), r = api.emd(a, a, M);
  const x = api.emdVerify(a, a, M, r), y = old.emdVerify(a, a, M, r);
  if (x.ok !== y.ok || x.reason !== y.reason || !x.ok) throw new Error(`emdVerify differs at n=${n}`);
  compare({ fn: "emdVerify", n }, () => old.emdVerify(a, a, M, r), () => api.emdVerify(a, a, M, r));
}
