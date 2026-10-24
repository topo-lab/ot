// The consumer test: what a user gets from `npm install @topolab/ot-wasm`.
//
//   npm run test:consumer               pack, install, type-check, run in Node, bundle
//   npm run test:consumer -- --browser  also open the bundle in headless Chrome
//                                       (CHROME names the binary; WebGPU when the
//                                       machine has a GPU, as for npm run test:gpu)
//   CONSUMER_KEEP=1                     keep the temporary project
//
// 1. Builds dist/ from src/ (npm run build:ts; pkg/ must already hold the wasm)
//    and packs the tarball with scripts/prepare-publication.mjs, the way the
//    package is assembled for publication.
// 2. Creates a fresh project ("type": "module") in a temporary directory and
//    installs the tarball offline; the package must bring no dependency.
//    The type package a user would add (@types/node) is copied from this
//    package's node_modules, so nothing is fetched.
// 3. Type-checks the user code in src/ with this package's TypeScript, under
//    three strict configurations (skipLibCheck false, so the shipped
//    declarations are checked too): NodeNext for Node, Bundler with the DOM
//    for a browser app, and Bundler with the DOM only for a browser app that
//    does not use WebGPU. TypeScript 6's DOM library declares WebGPU, so the
//    browser app adds no @webgpu/types (with skipLibCheck off, its copy of
//    the declarations conflicts with the library's). src/misuse.ts holds
//    `@ts-expect-error` lines, each of which must be a type error.
// 4. Fails when an export that test/exports.test.mjs lists (values and types,
//    both entry points) is not used by the user code outside src/misuse.ts.
// 5. Compiles the Node configuration, runs it in Node (loading first with
//    load() and no source, then from the bytes, a file: URL and a compiled
//    module) and checks its report.
// 6. Bundles src/browser.ts with Vite and checks that the binary is emitted as
//    an asset (through the package's new URL(…, import.meta.url) and through
//    the "./ot.wasm" export) with the package's bytes.
import { execFileSync, spawn } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { extname, join, sep } from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const PKG = fileURLToPath(new URL("../../", import.meta.url));
const SRC = fileURLToPath(new URL("./src/", import.meta.url));
const BROWSER = process.argv.includes("--browser");
const manifest = JSON.parse(readFileSync(join(PKG, "package.json"), "utf8"));
const CONFIGS = ["tsconfig.node.json", "tsconfig.browser.json", "tsconfig.bundler-no-webgpu.json"];

const work = mkdtempSync(join(tmpdir(), "ot-wasm-consumer-"));
const app = join(work, "app");
let failed = true;

function fail(message) {
  throw new Error(message);
}

/** Run a command; on failure print its output and fail. */
function run(cmd, argv, cwd) {
  try {
    return execFileSync(cmd, argv, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], maxBuffer: 1 << 26 });
  } catch (e) {
    fail(`${cmd} ${argv.join(" ")} (in ${cwd}) exited ${e.status}\n${e.stdout ?? ""}${e.stderr ?? ""}`);
  }
}

async function step(name, f) {
  const t0 = Date.now();
  const detail = await f();
  console.log(`consumer: ${name}: ok (${Date.now() - t0} ms)${detail ? `, ${detail}` : ""}`);
}

/** The names of a `const NAME = [...]` list in test/exports.test.mjs. */
function exportList(name) {
  const text = readFileSync(join(PKG, "test/exports.test.mjs"), "utf8");
  const m = new RegExp(`const ${name} = \\[([^\\]]*)\\]`).exec(text);
  if (!m) fail(`test/exports.test.mjs has no ${name}`);
  return [...m[1].matchAll(/"([A-Za-z0-9_]+)"/g)].map((x) => x[1]);
}

/** Names of the package's exports that the user code uses, as values and as types (TypeScript's symbols, not text). */
function usedExports(configs) {
  const values = new Set(), types = new Set();
  const own = `${sep}node_modules${sep}@topolab${sep}ot-wasm${sep}`;
  for (const config of configs) {
    const parsed = ts.getParsedCommandLineOfConfigFile(join(app, config), {}, { ...ts.sys, onUnRecoverableConfigFileDiagnostic: (d) => fail(ts.flattenDiagnosticMessageText(d.messageText, "\n")) });
    const program = ts.createProgram(parsed.fileNames, parsed.options);
    const checker = program.getTypeChecker();
    for (const file of program.getSourceFiles()) {
      if (file.isDeclarationFile || !file.fileName.startsWith(app) || file.fileName.includes(`${sep}node_modules${sep}`)) continue;
      if (file.fileName.endsWith(`${sep}misuse.ts`)) continue;
      const visit = (node) => {
        if (ts.isIdentifier(node) && !ts.isImportSpecifier(node.parent) && !ts.isImportClause(node.parent) && !ts.isNamespaceImport(node.parent)) {
          let symbol = checker.getSymbolAtLocation(node);
          if (symbol && symbol.flags & ts.SymbolFlags.Alias) symbol = checker.getAliasedSymbol(symbol);
          const decl = symbol?.declarations?.[0];
          if (decl && decl.getSourceFile().fileName.split("/").join(sep).includes(own)) {
            let inType = false;
            for (let p = node.parent; p && !ts.isSourceFile(p); p = p.parent) if (ts.isTypeNode(p)) inType = true;
            (inType ? types : values).add(symbol.name);
          }
        }
        ts.forEachChild(node, visit);
      };
      visit(file);
    }
  }
  return { values, types };
}

/** Serve `root` and open it in headless Chrome; resolves with the page's POSTed report. */
async function inChrome(root) {
  const mime = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
  let finish;
  const posted = new Promise((r) => (finish = r));
  const server = createServer(async (req, res) => {
    if (req.method === "POST" && req.url === "/result") {
      let body = "";
      for await (const c of req) body += c;
      res.writeHead(204).end();
      finish(JSON.parse(body));
      return;
    }
    const path = join(root, decodeURIComponent(new URL(req.url, "http://x").pathname).replace(/\/$/, "/index.html"));
    if (!path.startsWith(root) || !existsSync(path)) return res.writeHead(404).end();
    res.writeHead(200, { "content-type": mime[extname(path)] ?? "application/octet-stream" }).end(readFileSync(path));
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const port = server.address().port;
  const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  const gpuFlags = process.platform === "darwin" ? ["--use-angle=metal"] : ["--use-angle=vulkan", "--enable-features=Vulkan"];
  const child = spawn(chrome, ["--headless=new", "--enable-unsafe-webgpu", ...gpuFlags, "--no-sandbox", "--disable-gpu-sandbox", "--no-first-run", `--user-data-dir=${join(work, "chrome")}`, `http://127.0.0.1:${port}/`], { stdio: "ignore" });
  const timer = setTimeout(() => finish({ ok: false, error: "timeout: the page posted no result in 120 s" }), 120_000);
  try {
    return await posted;
  } finally {
    clearTimeout(timer);
    child.kill("SIGKILL");
    server.close();
  }
}

/** The report's CPU values: the ones the README states. */
function checkCpu(cpu, where) {
  const want = { emdCost: "1.333333", sinkhornCost: "1.3334", diagramWasserstein: "0.223607", diagramBottleneck: "0.200000" };
  for (const [k, v] of Object.entries(want)) if (cpu[k] !== v) fail(`${where}: ${k} is ${cpu[k]}, expected ${v}`);
  if (cpu.tooLarge.function !== "pairwiseCost" || cpu.tooLarge.phase !== "cost matrix") fail(`${where}: TOO_LARGE details ${JSON.stringify(cpu.tooLarge)}`);
}

const gpuNote = (gpu) => (gpu.ran ? `WebGPU ran (GpuSinkhorn cost ${gpu.sinkhornCost.toFixed(4)}, GpuMatmul on GPU and in wasm)` : gpu.reason);

try {
  let tarball;
  await step("build and pack", () => {
    if (!existsSync(join(PKG, "pkg/ot_wasm_bg.wasm"))) fail("pkg/ot_wasm_bg.wasm is missing: run npm run build:wasm first");
    run("npm", ["run", "build:ts"], PKG);
    const evidence = JSON.parse(run(process.execPath, ["../../scripts/prepare-publication.mjs", ".", "--out", join(work, "release")], PKG));
    tarball = join(work, "release", evidence.archive);
    return `${evidence.archive} (sha256 ${evidence.sha256.slice(0, 12)}…)`;
  });

  await step("install offline into a fresh project", () => {
    mkdirSync(app);
    writeFileSync(join(app, "package.json"), JSON.stringify({ name: "ot-wasm-consumer", private: true, type: "module" }, null, 2) + "\n");
    run("npm", ["install", tarball, "--offline", "--no-audit", "--no-fund"], app);
    const installed = readdirSync(join(app, "node_modules")).filter((d) => !d.startsWith("."));
    if (JSON.stringify(installed) !== JSON.stringify(["@topolab"])) fail(`the install brought more than the package: ${installed}`);
    const pkg = JSON.parse(readFileSync(join(app, "node_modules/@topolab/ot-wasm/package.json"), "utf8"));
    if (pkg.version !== manifest.version || pkg.private !== undefined || pkg.dependencies !== undefined || pkg.scripts !== undefined)
      fail(`the installed manifest is not the publication one: ${JSON.stringify({ version: pkg.version, private: pkg.private, dependencies: pkg.dependencies })}`);
    // what a user adds for types: @types/node (with its dependency)
    const typePackages = ["@types/node"];
    for (const dep of Object.keys(JSON.parse(readFileSync(join(PKG, "node_modules/@types/node/package.json"), "utf8")).dependencies ?? {})) typePackages.push(dep);
    for (const p of typePackages) cpSync(join(PKG, "node_modules", p), join(app, "node_modules", p), { recursive: true });
    cpSync(SRC, app, { recursive: true });
    return `${tarball.split(sep).pop()}, no dependencies`;
  });

  const tsc = join(PKG, "node_modules/typescript/bin/tsc");
  for (const config of CONFIGS) {
    await step(`tsc --noEmit -p ${config}`, () => {
      run(process.execPath, [tsc, "--noEmit", "-p", config], app);
      const o = JSON.parse(readFileSync(join(app, config), "utf8")).compilerOptions;
      return `module ${o.module}, moduleResolution ${o.moduleResolution}, lib ${o.lib.join("+")}, types [${o.types.join(", ")}], TypeScript ${ts.version}`;
    });
  }

  await step("every export is used by the user code", () => {
    const { values, types } = usedExports(CONFIGS);
    const wantValues = [...exportList("ROOT_VALUES"), ...exportList("EXPERIMENTAL_VALUES")];
    const wantTypes = [...exportList("ROOT_TYPES"), ...exportList("EXPERIMENTAL_TYPES")];
    const missing = [...wantValues.filter((n) => !values.has(n)), ...wantTypes.filter((n) => !types.has(n)).map((n) => `type ${n}`)];
    if (missing.length) fail(`exports not used outside src/misuse.ts: ${missing.join(", ")}`);
    const expectErrors = (readFileSync(join(app, "misuse.ts"), "utf8").match(/@ts-expect-error/g) ?? []).length;
    return `${wantValues.length} values and ${wantTypes.length} types; ${expectErrors} @ts-expect-error lines`;
  });

  await step("run in Node", () => {
    run(process.execPath, [tsc, "-p", "tsconfig.node.json", "--noEmit", "false"], app);
    const out = run(process.execPath, ["out/node.js"], app).trim().split("\n");
    const report = JSON.parse(out[out.length - 1]);
    if (report.version !== manifest.version) fail(`version ${report.version}`);
    checkCpu(report.cpu, "node");
    if (report.loads?.[0] !== "load()") fail(`node: the first load was not load() without a source: ${JSON.stringify(report.loads)}`);
    return `${report.runtime}, ${report.cpu.calls} calls after ${report.loads.join(", then ")}; GPU: ${gpuNote(report.gpu)}`;
  });

  await step("bundle with Vite", async () => {
    const { build, version } = await import("vite");
    await build({ root: app, configFile: false, logLevel: "warn", build: { outDir: join(app, "dist"), emptyOutDir: true, target: "es2022" } });
    const assets = readdirSync(join(app, "dist/assets"));
    const wasm = assets.filter((f) => f.endsWith(".wasm"));
    const js = assets.filter((f) => f.endsWith(".js")).map((f) => readFileSync(join(app, "dist/assets", f), "utf8")).join("\n");
    const bytes = readFileSync(join(app, "node_modules/@topolab/ot-wasm/pkg/ot_wasm_bg.wasm"));
    if (wasm.length === 0) fail(`no .wasm asset in dist/assets: ${assets}`);
    for (const f of wasm) {
      if (!readFileSync(join(app, "dist/assets", f)).equals(bytes)) fail(`dist/assets/${f} differs from the package's binary`);
      if (!js.includes(f)) fail(`the bundle does not refer to ${f}`);
    }
    if (/["'`]ot_wasm_bg\.wasm["'`]/.test(js)) fail("the bundle still refers to ot_wasm_bg.wasm by its source name");
    return `Vite ${version}: ${wasm.join(", ")} (${bytes.length} bytes, the package's binary)`;
  });

  if (BROWSER) {
    await step("run the bundle in headless Chrome", async () => {
      const result = await inChrome(join(app, "dist"));
      if (!result.ok) fail(`the page failed: ${result.error}`);
      checkCpu(result.report.cpu, "browser");
      return `${result.report.runtime.match(/Chrome\/[\d.]+/)?.[0] ?? "Chrome"}; load() fetched ${result.report.wasmUrl}; GPU (default adapter): ${gpuNote(result.report.gpu)}; GPU (explicit device, using): ${gpuNote(result.report.device)}`;
    });
  } else {
    console.log("consumer: browser run skipped (pass --browser)");
  }
  failed = false;
  console.log("consumer: all checks passed");
} catch (e) {
  console.error(`consumer: FAILED: ${e.message}`);
  process.exitCode = 1;
} finally {
  if (failed || process.env.CONSUMER_KEEP === "1") console.log(`consumer: the project is kept at ${app}`);
  else rmSync(work, { recursive: true, force: true });
}
