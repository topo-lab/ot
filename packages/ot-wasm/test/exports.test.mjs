// The package's surface, pinned (decision u4): which entry points exist, what
// each exports at run time and in its type declarations, and that the README's
// API section documents exactly that. The package imports itself by name, so
// the "exports" map of package.json is what resolves.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const PKG = fileURLToPath(new URL("..", import.meta.url));
const manifest = JSON.parse(readFileSync(`${PKG}package.json`, "utf8"));

const ROOT_VALUES = [
  "GpuSinkhorn", "barycenter", "diagramBottleneck", "diagramWasserstein", "emd", "emdVerify", "gromovWasserstein",
  "isLoaded", "load", "pairwiseCost", "pointCloud", "randomDirections", "sinkhorn", "sinkhornDivergence", "sinkhornPlan",
  "sinkhornUnbalanced", "slicedWasserstein", "unload", "version", "wasserstein1d",
];
const ROOT_TYPES = [
  "BarycenterOptions", "BarycenterResult", "CapacityDetails", "CapacityError", "DiagramMatching", "DiagramWassersteinOptions", "EmdOptions", "EmdPlan",
  "EmdResult", "EmdVerification", "EmdVerifyOptions", "EntropicOptions", "GpuSinkhornOptions", "GpuSinkhornProblem",
  "GpuSinkhornResult", "GromovOptions", "GromovResult", "LoadSource", "MetricName", "PairwiseCostOptions", "PointCloud",
  "RandomDirectionsOptions", "SinkhornDivergenceResult", "SinkhornOptions", "SinkhornResult", "SlicedWassersteinOptions",
  "UnbalancedOptions", "UnbalancedResult", "Vec", "Wasserstein1dOptions",
];
const EXPERIMENTAL_VALUES = ["GpuMatmul", "GpuMatrix"];
const EXPERIMENTAL_TYPES = ["GpuMatmulOptions"];

/** Every name a declaration file exports (values and types), via the TypeScript checker. */
function declared(file) {
  const program = ts.createProgram([file], { types: ["@webgpu/types"], lib: ["lib.es2022.d.ts", "lib.dom.d.ts", "lib.esnext.disposable.d.ts"], skipLibCheck: true });
  const checker = program.getTypeChecker();
  const source = program.getSourceFile(file);
  return checker.getExportsOfModule(checker.getSymbolAtLocation(source)).map((s) => s.name).sort();
}

test("package.json exports exactly ., ./experimental, the binary and ./package.json", () => {
  assert.equal(manifest.name, "@topolab/ot-wasm");
  assert.equal(manifest.private, true);
  assert.deepEqual(Object.keys(manifest.exports).sort(), [".", "./experimental", "./ot.wasm", "./package.json"]);
  assert.equal(manifest.exports["./ot.wasm"], "./pkg/ot_wasm_bg.wasm");
});

test("the root exports the documented values, and its declarations the documented types", async () => {
  const root = await import("@topolab/ot-wasm");
  assert.deepEqual(Object.keys(root).sort(), ROOT_VALUES);
  assert.deepEqual(declared(`${PKG}dist/src/index.d.ts`), [...ROOT_VALUES, ...ROOT_TYPES].sort());
});

test("./experimental exports GpuMatmul, GpuMatrix and GpuMatmulOptions, nothing else", async () => {
  const experimental = await import("@topolab/ot-wasm/experimental");
  assert.deepEqual(Object.keys(experimental).sort(), EXPERIMENTAL_VALUES);
  assert.equal(typeof experimental.GpuMatmul.create, "function");
  assert.deepEqual(declared(`${PKG}dist/src/experimental.d.ts`), [...EXPERIMENTAL_VALUES, ...EXPERIMENTAL_TYPES].sort());
});

test("the binary resolves at @topolab/ot-wasm/ot.wasm; built files are private", () => {
  assert.equal(fileURLToPath(import.meta.resolve("@topolab/ot-wasm/ot.wasm")), `${PKG}pkg/ot_wasm_bg.wasm`);
  assert.equal(fileURLToPath(import.meta.resolve("@topolab/ot-wasm/package.json")), `${PKG}package.json`);
  for (const path of ["pkg/ot_wasm.js", "pkg/ot_wasm_bg.wasm", "gpu", "dist/src/index.js", "dist/gpu/sinkhorn.js"])
    assert.throws(() => import.meta.resolve(`@topolab/ot-wasm/${path}`), { code: "ERR_PACKAGE_PATH_NOT_EXPORTED" }, path);
});

test("the README's API section lists every export of each entry point, and nothing else", () => {
  const readme = readFileSync(`${PKG}README.md`, "utf8");
  const section = (title) => {
    const start = readme.indexOf(`\n### ${title}\n`);
    assert.ok(start >= 0, `README has no "### ${title}" section`);
    const end = readme.indexOf("\n### ", start + 1);
    const body = readme.slice(start, end < 0 ? undefined : end);
    // the names in the first column of the section's table
    return [...body.matchAll(/^\| `([A-Za-z0-9]+)`/gm)].map((m) => m[1]).sort();
  };
  assert.deepEqual(section("`@topolab/ot-wasm`"), [...ROOT_VALUES, ...ROOT_TYPES].sort());
  assert.deepEqual(section("`@topolab/ot-wasm/experimental`"), [...EXPERIMENTAL_VALUES, ...EXPERIMENTAL_TYPES].sort());
});

test("version() is the package's version", async () => {
  const { load, version } = await import("@topolab/ot-wasm");
  await load(readFileSync(`${PKG}pkg/ot_wasm_bg.wasm`));
  assert.equal(version(), manifest.version);
});
