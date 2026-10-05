// Run gpu_bench.html in headless Chrome (WebGPU) and collect what it posts.
//
//   node gpu_bench.mjs --round 1 [--save]   one timed round (appends out/timings.jsonl)
//   node gpu_bench.mjs --calibrate          tolerance grid (out/cal/gpu/)
//   --only <text>                           cases whose id contains <text>
//
// Serves the repository root over HTTP (ES modules and fetch need http) and
// accepts POST /result (timing lines), /json and /bin (files under out/).
// Same Chrome flags as packages/ot-wasm/test/run_gpu_parity.mjs; CHROME overrides the binary.
import { createServer } from "node:http";
import { readFile, writeFile, appendFile, mkdir } from "node:fs/promises";
import { dirname, extname, join, normalize, sep } from "node:path";
import { spawn } from "node:child_process";
import { loadavg } from "node:os";
import { fileURLToPath } from "node:url";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SET = process.env.OTB_SET ?? "";
const OUT = join(HERE, SET ? `out_${SET}` : "out"); // OTB_SET=sweep: data_sweep/, out_sweep/
const argv = process.argv.slice(2);
const opt = (k, d) => (argv.includes(k) ? argv[argv.indexOf(k) + 1] : d);
const mode = argv.includes("--calibrate") ? "calibrate" : "round";
const query = new URLSearchParams({ mode, round: opt("--round", "0"), save: argv.includes("--save") ? "1" : "0", only: opt("--only", ""),
  data: SET ? `data_${SET}` : "data", out: SET ? `out_${SET}` : "out" });

const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
let finish;
const done = new Promise((r) => (finish = r));
let failed = false;
const outPath = (url) => {
  const p = normalize(join(OUT, new URL(url, "http://x").searchParams.get("path")));
  if (!p.startsWith(OUT + sep)) throw new Error(`refusing to write outside out/: ${p}`);
  return p;
};
const server = createServer(async (req, res) => {
  try {
    if (req.method === "POST") {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const body = Buffer.concat(chunks);
      if (req.url === "/result") {
        const r = JSON.parse(body.toString("utf8"));
        if (r.done || r.error) {
          if (r.error) { failed = true; console.error(r.error); }
          finish();
        } else {
          r.load = loadavg();
          await appendFile(join(OUT, "timings.jsonl"), JSON.stringify(r) + "\n");
          const s = [...r.times_ms].sort((p, q) => p - q);
          console.log(`${r.case.padEnd(12)} ${r.label.padEnd(44)} min ${s[0].toPrecision(4).padStart(10)}  med ${s[s.length >> 1].toPrecision(4).padStart(10)} ms${r.over ? "  (over the cap)" : ""}`);
        }
      } else {
        const p = outPath(req.url);
        await mkdir(dirname(p), { recursive: true });
        await writeFile(p, body);
      }
      res.writeHead(204);
      res.end();
      return;
    }
    const p = join(ROOT, decodeURIComponent(new URL(req.url, "http://x").pathname));
    const body = await readFile(p);
    // cross-origin isolated: performance.now() resolves 5 µs instead of 100 µs
    res.writeHead(200, { "content-type": types[extname(p)] ?? "application/octet-stream",
      "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" });
    res.end(body);
  } catch (e) {
    res.writeHead(404);
    res.end(String(e));
  }
});
await mkdir(OUT, { recursive: true });
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const url = `http://127.0.0.1:${port}/benchmarks/python_comparison/gpu_bench.html?${query}`;
const args = ["--headless=new", "--enable-unsafe-webgpu", ...(process.platform === "darwin" ? ["--use-angle=metal"] : ["--use-angle=vulkan", "--enable-features=Vulkan"]),
  "--no-sandbox", "--disable-gpu-sandbox", "--no-first-run", `--user-data-dir=${process.env.TMPDIR ?? "/tmp"}/ot-wasm-bench-chrome-${port}`, url];
const child = spawn(chrome, args, { stdio: "ignore" });
const timeout = setTimeout(() => { failed = true; console.error("timeout"); finish(); }, Number(process.env.GPU_BENCH_TIMEOUT_MS ?? 1800000));
await done;
clearTimeout(timeout);
child.kill("SIGKILL");
server.close();
process.exit(failed ? 1 : 0);
