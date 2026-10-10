// Run kernels.html in headless Chrome and print a table of the GEMM kernels.
//
//   node benchmarks/gpu_matmul/run.mjs [--sizes 256,512,1024,2048,4096] [--json out.json]
//
// Serves the repository root over HTTP. Chrome runs with --enable-unsafe-webgpu
// (which exposes chromium-experimental-subgroup-matrix where the GPU has it)
// and --enable-webgpu-developer-features (timestamp queries at full resolution).
// CHROME overrides the binary.
import { createServer } from "node:http";
import { readFile, writeFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const argv = process.argv.slice(2);
const opt = (k, d) => (argv.includes(k) ? argv[argv.indexOf(k) + 1] : d);
const types = { ".html": "text/html", ".js": "text/javascript", ".wgsl": "text/plain" };
const rows = [];
let env = null;
let finish;
const done = new Promise((r) => (finish = r));
let failed = false;
const server = createServer(async (req, res) => {
  if (req.method === "POST") {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const r = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    if (r.env) env = r.env;
    else if (r.done || r.error) {
      if (r.error) { failed = true; console.error(r.error); }
      finish();
    } else {
      rows.push(r);
      const f = (x, d) => (x == null ? "—" : x.toFixed(d));
      console.log(r.error ? `${r.kernel} n=${r.n}: ${r.error}` : `${r.kernel.padEnd(60)} n=${String(r.n).padStart(4)}  GPU ${f(r.gpuMs, 3).padStart(8)} ms ${f(r.gpuTflops, 2).padStart(6)} TFLOP/s   call ${f(r.callMs, 3).padStart(8)} ms   err ${r.relErr.toExponential(1)}`);
    }
    res.writeHead(204);
    res.end();
    return;
  }
  try {
    const p = join(ROOT, decodeURIComponent(new URL(req.url, "http://x").pathname));
    const body = await readFile(p);
    res.writeHead(200, { "content-type": types[extname(p)] ?? "application/octet-stream", "cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp" });
    res.end(body);
  } catch {
    res.writeHead(404);
    res.end();
  }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const url = `http://127.0.0.1:${port}/benchmarks/gpu_matmul/kernels.html?sizes=${opt("--sizes", "256,512,1024,2048,4096")}`;
const args = ["--headless=new", "--enable-unsafe-webgpu", "--enable-webgpu-developer-features", ...(process.platform === "darwin" ? ["--use-angle=metal"] : ["--use-angle=vulkan", "--enable-features=Vulkan"]),
  "--no-sandbox", "--disable-gpu-sandbox", "--no-first-run", `--user-data-dir=${process.env.TMPDIR ?? "/tmp"}/ot-wasm-kernels-chrome-${port}`, url];
const child = spawn(chrome, args, { stdio: "ignore" });
const timeout = setTimeout(() => { failed = true; console.error("timeout"); finish(); }, 900000);
await done;
clearTimeout(timeout);
child.kill("SIGKILL");
server.close();
if (opt("--json")) await writeFile(opt("--json"), JSON.stringify({ env, rows }, null, 1));
process.exit(failed ? 1 : 0);
