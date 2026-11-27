/**
 * Unit tests of the live-examples Vite integration (src/integrations/live-examples.mjs):
 * blockId, needsWebGpu, runnableBlocks, moduleOf, allBlocks, and the virtual-module plugin hooks.
 * Run by `npm run test:unit`.
 */
import { describe, test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  allBlocks,
  blockId,
  liveExamples,
  moduleOf,
  needsWebGpu,
  runnableBlocks,
} from "../../src/integrations/live-examples.mjs";

const contentDir = fileURLToPath(new URL("../../content/", import.meta.url));

describe("blockId", () => {
  test("matches standard 32-bit FNV-1a test vectors", () => {
    assert.equal(blockId(""), "811c9dc5");
    assert.equal(blockId("a"), "e40c292c");
    assert.equal(blockId("foobar"), "bf9cf968");
  });

  test("returns eight lowercase hex digits, zero-padded when high bits are zero", () => {
    assert.equal(blockId("s91"), "00b99cf0");
    assert.equal(blockId("s91").length, 8);
    for (const s of ["", "a", "s91", "hello", "topolab/ot"]) {
      assert.match(blockId(s), /^[0-9a-f]{8}$/);
    }
  });

  test("is deterministic and sensitive to whitespace and content changes", () => {
    const code = 'import * as ot from "@topolab/ot";\nconsole.log(ot.version());';
    assert.equal(blockId(code), blockId(code));
    assert.notEqual(blockId(code), blockId(code + "\n"));
    assert.notEqual(blockId(code), blockId(code.replace("ot.version()", "ot.isLoaded()")));
  });

  test("produces no collisions across all runnable blocks in docs-site/content", () => {
    const blocks = allBlocks(contentDir);
    const seen = new Set<string>();
    for (const [id, block] of blocks) {
      assert.equal(id, blockId(block.code));
      assert.ok(!seen.has(id), `duplicate blockId ${id}`);
      seen.add(id);
    }
  });
});

describe("needsWebGpu", () => {
  test("detects imports from @topolab/ot/experimental with single or double quotes", () => {
    assert.equal(needsWebGpu('import { GpuMatmul } from "@topolab/ot/experimental";'), true);
    assert.equal(needsWebGpu("import * as exp from '@topolab/ot/experimental';"), true);
  });

  test("detects GPU solver and matrix identifiers at word boundaries", () => {
    assert.equal(needsWebGpu('import { GpuSinkhorn } from "@topolab/ot";\nawait GpuSinkhorn.create();'), true);
    assert.equal(needsWebGpu("const x = GpuMatmul;"), true);
    assert.equal(needsWebGpu("const m: GpuMatrix = mm.upload(a, 2, 2);"), true);
  });

  test("returns false for CPU examples and partial identifier matches", () => {
    assert.equal(needsWebGpu('import { load, emd } from "@topolab/ot";\nconsole.log(emd);'), false);
    assert.equal(needsWebGpu("const MyGpuSinkhorn = 1; const GpuMatmul2 = 2; const NotGpuMatrixX = 3;"), false);
    assert.equal(needsWebGpu(""), false);
  });
});

describe("runnableBlocks", () => {
  test("extracts js and javascript blocks importing the package and calling console.log", () => {
    const md = [
      "# Title",
      "",
      "```js",
      'import * as ot from "@topolab/ot";',
      "await ot.load();",
      "console.log(ot.version());",
      "```",
      "",
      "```javascript",
      "import { GpuMatmul } from '@topolab/ot/experimental';",
      "const mm = await GpuMatmul.create();",
      "console.log(mm);",
      "```",
    ].join("\n");

    const blocks = runnableBlocks(md);
    assert.equal(blocks.length, 2);
    assert.equal(blocks[0]!.line, 4);
    assert.equal(blocks[0]!.gpu, false);
    assert.ok(blocks[0]!.code.includes("ot.version()"));
    assert.equal(blocks[1]!.line, 10);
    assert.equal(blocks[1]!.gpu, true);
    assert.ok(blocks[1]!.code.includes("GpuMatmul.create()"));
  });

  test("skips non-js fences, blocks without package import, and blocks without console.log", () => {
    const md = [
      "```ts",
      'import * as ot from "@topolab/ot";',
      "console.log(ot.version());",
      "```",
      "",
      "```sh",
      "npm install @topolab/ot",
      "```",
      "",
      "```",
      'import * as ot from "@topolab/ot";',
      "console.log(ot.version());",
      "```",
      "",
      "```js",
      "console.log(1 + 1);",
      "```",
      "",
      "```js",
      'import { load } from "@topolab/ot";',
      "await load();",
      "```",
      "",
      "```js",
      'import { load } from "@topolab/tda";',
      "console.log(load);",
      "```",
      "",
      "```js",
      'import wasm from "@topolab/ot/ot.wasm";',
      "console.log(wasm);",
      "```",
    ].join("\n");

    assert.deepEqual(runnableBlocks(md), []);
  });

  test("handles empty markdown and markdown with no fences", () => {
    assert.deepEqual(runnableBlocks(""), []);
    assert.deepEqual(runnableBlocks("# Just prose\n\nNo code blocks here.\n"), []);
  });

  test("handles an unclosed fence at end of file without looping", () => {
    const md = [
      "```js",
      'import * as ot from "@topolab/ot";',
      "console.log(ot.version());",
    ].join("\n");
    const blocks = runnableBlocks(md);
    assert.equal(blocks.length, 1);
    assert.equal(blocks[0]!.line, 2);
  });
});

describe("moduleOf", () => {
  test("hoists top-level imports and wraps remaining statements in export default async function (console)", () => {
    const code = [
      'import { load, emd } from "@topolab/ot";',
      "import * as exp from '@topolab/ot/experimental'",
      "",
      "await load();",
      "const x = 1;",
      "console.log(x, emd, exp);",
    ].join("\n");

    const mod = moduleOf(code);
    assert.equal(
      mod,
      [
        'import { load, emd } from "@topolab/ot";',
        "import * as exp from '@topolab/ot/experimental'",
        "export default async function (console) {",
        "",
        "await load();",
        "const x = 1;",
        "console.log(x, emd, exp);",
        "}",
        "",
      ].join("\n"),
    );
  });

  test("handles code with no import statements", () => {
    const mod = moduleOf("console.log(42);");
    assert.equal(mod, "\nexport default async function (console) {\nconsole.log(42);\n}\n");
  });

  test("produces an executable async ES module whose console receives logged arguments", async () => {
    const modSource = moduleOf("const a = await Promise.resolve(7);\nconsole.log('val', a * 2);");
    const url = `data:text/javascript;base64,${Buffer.from(modSource).toString("base64")}`;
    const mod = (await import(url)) as { default: (c: { log: (...a: unknown[]) => void }) => Promise<void> };
    const printed: unknown[][] = [];
    await mod.default({ log: (...args: unknown[]) => printed.push(args) });
    assert.deepEqual(printed, [["val", 14]]);
  });
});

describe("allBlocks and liveExamples Vite plugin", () => {
  test("allBlocks skips _ and . entries, recurses into subdirectories, and indexes .md and .mdx", () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "ot-live-ex-"));
    try {
      fs.mkdirSync(path.join(tmp, "_ignored"));
      fs.mkdirSync(path.join(tmp, ".hidden"));
      fs.mkdirSync(path.join(tmp, "guides"));
      const cpuCode = 'import * as ot from "@topolab/ot";\nconsole.log(1);';
      const gpuCode = 'import { GpuSinkhorn } from "@topolab/ot";\nconsole.log(GpuSinkhorn);';
      fs.writeFileSync(path.join(tmp, "start.mdx"), "```js\n" + cpuCode + "\n```\n");
      fs.writeFileSync(path.join(tmp, "guides", "gpu.md"), "```js\n" + gpuCode + "\n```\n");
      fs.writeFileSync(path.join(tmp, "_ignored", "skip.md"), "```js\n" + cpuCode + "\nconsole.log(2);\n```\n");
      fs.writeFileSync(path.join(tmp, ".hidden", "skip.md"), "```js\n" + cpuCode + "\nconsole.log(3);\n```\n");
      fs.writeFileSync(path.join(tmp, "notes.txt"), "```js\n" + cpuCode + "\nconsole.log(4);\n```\n");

      const map = allBlocks(tmp);
      assert.equal(map.size, 2);
      const cpuEntry = map.get(blockId(cpuCode));
      const gpuEntry = map.get(blockId(gpuCode));
      assert.ok(cpuEntry);
      assert.equal(cpuEntry.file, "start.mdx");
      assert.equal(cpuEntry.gpu, false);
      assert.ok(gpuEntry);
      assert.equal(gpuEntry.file, path.join("guides", "gpu.md"));
      assert.equal(gpuEntry.gpu, true);

      const plugin = liveExamples(tmp);
      assert.equal(plugin.resolveId("virtual:live-examples"), "\0virtual:live-examples");
      assert.equal(plugin.resolveId(`virtual:live-example/${blockId(cpuCode)}.js`), `\0virtual:live-example/${blockId(cpuCode)}.js`);
      assert.equal(plugin.resolveId("other-module"), null);

      const registrySource = plugin.load("\0virtual:live-examples");
      assert.ok(typeof registrySource === "string");
      assert.ok(registrySource.includes(`"${blockId(cpuCode)}"`));
      assert.ok(registrySource.includes("gpu: false"));
      assert.ok(registrySource.includes(`"${blockId(gpuCode)}"`));
      assert.ok(registrySource.includes("gpu: true"));

      assert.equal(plugin.load(`\0virtual:live-example/${blockId(cpuCode)}.js`), moduleOf(cpuCode));
      assert.equal(plugin.load("unrelated"), null);
      assert.throws(() => plugin.load("\0virtual:live-example/00000000.js"), /no runnable block 00000000/);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});
