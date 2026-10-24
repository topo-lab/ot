/**
 * Every ```js block of README.md runs here as written, and what each
 * `console.log` prints is compared with the comment after it.
 *
 * A block is a complete ES module. It imports from '@topolab/ot-wasm' and loads
 * the module itself. The block is written to a file inside this package, so
 * that Node resolves the package name through the package's own `exports`, as
 * it does for a user. A `console.log` line without a value comment, a block
 * that prints more or fewer times than it has comments, and a block that throws
 * all fail. Blocks marked ```ts (browser and WebGPU code) are not run here but
 * type-checked, each after the quick start (whose names they use), against the
 * package's declarations with the DOM and WebGPU types; the consumer test
 * (test/consumer) runs the same calls in a browser.
 *
 * Values are compared exactly (assert.deepStrictEqual), typed arrays as arrays,
 * and a comment is read as a list of JavaScript values: `// true, '1.3334'` is
 * `[true, '1.3334']`.
 */
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import ts from "typescript";
import { test } from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath, pathToFileURL } from "node:url";

const PKG = fileURLToPath(new URL("..", import.meta.url));
const readme = readFileSync(`${PKG}README.md`, "utf8");

/** The ```js blocks (or those of another language), each with the heading it sits under and its first line number. */
function jsBlocks(text, lang = "js") {
  const lines = text.split("\n");
  const out = [];
  let heading = "";
  for (let i = 0; i < lines.length; i++) {
    const fence = /^```(\S*)\s*$/.exec(lines[i]);
    if (fence) {
      let j = i + 1;
      while (j < lines.length && lines[j] !== "```") j++;
      assert.ok(j < lines.length, `README.md line ${i + 1}: a code block is not closed`);
      if (fence[1] === lang) out.push({ heading, line: i + 2, code: lines.slice(i + 1, j).join("\n") });
      i = j;
      continue;
    }
    const h = /^#{2,4} (.*)$/.exec(lines[i]);
    if (h) heading = h[1];
  }
  return out;
}

/** The value comments of a block's `console.log` lines, in order. */
function expectations(block) {
  return block.code.split("\n").flatMap((line, i) => {
    const at = line.indexOf("console.log(");
    if (at === -1) return [];
    const sep = line.indexOf(" // ", at);
    assert.ok(sep !== -1, `README.md line ${block.line + i}: console.log without the value it prints`);
    const source = line.slice(sep + 4).trim();
    let value;
    try {
      value = new Function(`return [${source}];`)();
    } catch (e) {
      assert.fail(`README.md line ${block.line + i}: the comment "${source}" is not a list of JavaScript values (${e.message})`);
    }
    return [{ line: block.line + i, source, value }];
  });
}

/** Typed arrays as arrays, recursively, so that printed values compare with literals. */
function plain(v) {
  if (ArrayBuffer.isView(v)) return Array.from(v);
  if (Array.isArray(v)) return v.map(plain);
  if (v !== null && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)]));
  return v;
}

/** Run a block as an ES module inside the package; returns the arguments of every console.log, in order. */
async function run(block) {
  const dir = mkdtempSync(`${PKG}test/.readme-`);
  const file = `${dir}/block.mjs`;
  writeFileSync(file, block.code);
  const printed = [];
  const original = console.log;
  console.log = (...args) => {
    printed.push(args);
  };
  try {
    await import(pathToFileURL(file).href);
  } finally {
    console.log = original;
    rmSync(dir, { recursive: true, force: true });
  }
  return printed;
}

const blocks = jsBlocks(readme);

test("the README examples are where they were", () => {
  assert.deepEqual(
    blocks.map((b) => b.heading),
    ["Quick start", "Persistence diagrams", "`TOO_LARGE`: input too large for WebAssembly memory"],
  );
  assert.ok(readme.indexOf("## Quick start") < readme.indexOf("## What is implemented"), "the quick start comes first");
});

for (const block of blocks) {
  test(`README example "${block.heading}" (line ${block.line}) prints what its comments say`, async () => {
    const want = expectations(block);
    assert.ok(want.length >= 1, "an example prints at least one value");
    const got = await run(block);
    assert.equal(got.length, want.length, `${got.length} console.log calls, ${want.length} value comments`);
    got.forEach((args, k) => assert.deepStrictEqual(plain(args), want[k].value, `README.md line ${want[k].line}: // ${want[k].source}`));
  });
}

const tsBlocks = jsBlocks(readme, "ts");

test("the README's TypeScript examples type-check after the quick start", () => {
  assert.equal(tsBlocks.length, 2, "the ```ts blocks: load(url) and GpuSinkhorn");
  const dir = mkdtempSync(`${PKG}test/.readme-`);
  try {
    // what Vite's client types declare for `?url` imports
    writeFileSync(`${dir}/env.d.ts`, 'declare module "*?url" { const url: string; export default url; }\n');
    const files = tsBlocks.map((block, k) => {
      const file = `${dir}/block${k}.ts`;
      writeFileSync(file, `${blocks[0].code}\n${block.code}\n`);
      return file;
    });
    const options = { strict: true, noEmit: true, target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext, moduleResolution: ts.ModuleResolutionKind.Bundler, lib: ["lib.es2022.d.ts", "lib.dom.d.ts"], types: ["@webgpu/types"], skipLibCheck: true };
    const program = ts.createProgram([`${dir}/env.d.ts`, ...files], options);
    const diagnostics = ts.getPreEmitDiagnostics(program).map((d) => {
      const at = d.file ? `${d.file.fileName.split("/").pop()}:${d.file.getLineAndCharacterOfPosition(d.start).line + 1}: ` : "";
      return at + ts.flattenDiagnosticMessageText(d.messageText, "\n");
    });
    assert.deepEqual(diagnostics, []);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
