// Serve the package over HTTP and run test/gpu_parity.html (or GPU_PAGE) in headless Chrome.
// The page POSTs each result to /result; the runner stops on {done} or timeout.
// WebGPU needs a real GPU (or SwiftShader) and ES modules need http, not file://.
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join } from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const results = [];
let finish;
const done = new Promise((r) => (finish = r));
const server = createServer(async (req, res) => {
  if (req.method === "POST" && req.url === "/result") {
    let body = "";
    for await (const c of req) body += c;
    const r = JSON.parse(body);
    results.push(r);
    console.log(JSON.stringify(r));
    res.writeHead(204); res.end();
    if (r.done || r.error) finish();
    return;
  }
  try {
    const p = join(root, decodeURIComponent(new URL(req.url, "http://x").pathname));
    const body = await readFile(p);
    res.writeHead(200, { "content-type": types[extname(p)] ?? "application/octet-stream" });
    res.end(body);
  } catch { res.writeHead(404); res.end(); }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const args = ["--headless=new", "--enable-unsafe-webgpu", ...(process.platform === "darwin" ? ["--use-angle=metal"] : ["--use-angle=vulkan", "--enable-features=Vulkan"]), "--no-sandbox", "--disable-gpu-sandbox", "--no-first-run", `--user-data-dir=${process.env.TMPDIR ?? "/tmp"}/ot-wasm-chrome-${port}`, `http://127.0.0.1:${port}/${process.env.GPU_PAGE ?? "test/gpu_parity.html"}`];
const child = spawn(chrome, args, { stdio: "ignore" });
const timeout = setTimeout(() => { results.push({ error: "timeout" }); finish(); }, Number(process.env.GPU_TEST_TIMEOUT_MS ?? 300000));
await done;
clearTimeout(timeout);
child.kill("SIGKILL");
server.close();
let ok = results.some((r) => r.done) && !results.some((r) => r.error);
for (const r of results) {
  if ((r.kind === "parity" || r.kind === "parity-omega") && !(r.relCostErr < 2e-3 && r.gpuConverged)) ok = false;
  if (r.kind === "parity-unbalanced" && !(r.relCostErr < 2e-3 && r.massErr < 1e-3 && r.gpuConverged)) ok = false;
  if (r.kind === "errors" && !r.allThrew) ok = false;
  // f32 products: error relative to the largest entry, √k · 2⁻²⁴ ≈ 1e-6 at k = 300
  if ((r.kind === "matmul" || r.kind === "matmul-chain" || r.kind === "matmul-device") && !(r.relErr < 1e-5 && (r.gpuRelErr ?? 0) < 1e-5)) ok = false;
  if (r.kind === "matmul-errors" && !r.allThrew) ok = false;
  if (r.kind === "budget-and-zero" && !(r.shortConverged === false && r.shortIters >= 3 && r.zeroRelErr < 2e-3 && r.available === true)) ok = false;
  if (r.kind === "safety") {
    for (const [name, pass] of Object.entries(r.checks ?? {})) if (!pass) console.log(`safety check failed: ${name} ${JSON.stringify(r.cases)}`);
    if (!r.ok) ok = false;
  }
}
for (const r of results.filter((r) => r.kind === "gpu-regressions")) {
  for (const [name, pass] of Object.entries(r.checks ?? {})) if (!pass) console.log(`check failed: ${name} ${JSON.stringify(r.cases)}`);
  if (!r.ok) ok = false;
}
// The safety and regression results must be present: a page that never reached them is a failure, not a pass.
for (const kind of ["safety", "gpu-regressions"]) if (!results.some((r) => r.kind === kind)) { console.log(`${kind} result missing`); ok = false; }
console.log(ok ? "GPU parity: PASS" : "GPU parity: FAIL");
process.exit(ok ? 0 : 1);
