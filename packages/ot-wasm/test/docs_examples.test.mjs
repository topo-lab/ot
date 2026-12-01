/**
 * Every runnable ```js block of the docs site (docs-site/content/) runs here as the page runs it:
 * as the module docs-site/src/integrations/live-examples.mjs makes of it, with a console that records
 * what it prints. Blocks that need WebGPU (selected by needsWebGpu: imports '@topolab/ot/experimental'
 * or uses GpuSinkhorn / GpuMatmul / GpuMatrix) are skipped in Node; every other runnable block runs
 * and any throw fails. Each `console.log(…); // <values>` comment is compared with the printed values,
 * as in readme_examples.test.mjs.
 */
import { describe, test } from "node:test";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { allBlocks, moduleOf, needsWebGpu } from "../../../docs-site/src/integrations/live-examples.mjs";

const contentDir = fileURLToPath(new URL("../../../docs-site/content/", import.meta.url));
const blocks = [...allBlocks(contentDir).entries()];
const gpuBlocks = blocks.filter(([, b]) => needsWebGpu(b.code));
const cpuBlocks = blocks.filter(([, b]) => !needsWebGpu(b.code));

function plain(v) {
  if (ArrayBuffer.isView(v)) return Array.from(v);
  if (Array.isArray(v)) return v.map(plain);
  if (v !== null && typeof v === "object")
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)]));
  return v;
}

/** The value comment of each console.log line, or undefined when the line has none. */
function comments(code) {
  return code
    .split("\n")
    .filter((l) => l.includes("console.log("))
    .map((line) => {
      const sep = line.indexOf(" // ", line.indexOf("console.log("));
      if (sep === -1) return undefined;
      try {
        return { source: line.slice(sep + 4).trim(), value: new Function(`return [${line.slice(sep + 4)}];`)() };
      } catch {
        return undefined;
      }
    });
}

describe("docs examples, run as the page runs them", () => {
  test(`found ${blocks.length} runnable blocks (${cpuBlocks.length} CPU, ${gpuBlocks.length} skipped for WebGPU)`, (t) => {
    assert.ok(cpuBlocks.length >= 1, "expected runnable CPU examples in docs-site/content");
    assert.deepEqual(
      gpuBlocks.map(([, b]) => b.file),
      ["guides/gpu-matmul.mdx", "guides/sinkhorn-webgpu.mdx"],
      "WebGPU skip rule selects exactly the WebGPU guide examples",
    );
    t.diagnostic(
      `ran ${cpuBlocks.length} CPU docs examples, skipped ${gpuBlocks.length} WebGPU docs examples: ${gpuBlocks.map(([, b]) => b.file).join(", ")}`,
    );
  });

  for (const [id, block] of blocks) {
    test(`${block.file} line ${block.line} (${id})`, async (t) => {
      if (needsWebGpu(block.code)) {
        t.skip(`needs WebGPU (${block.file})`);
        return;
      }
      const source = moduleOf(block.code).replace(
        /from\s+["'](@topolab\/ot(?:\/experimental)?)["']/g,
        (_, s) => `from '${import.meta.resolve(s)}'`,
      );
      const mod = await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);
      const printed = [];
      await mod.default({ log: (...args) => printed.push(args) });
      const expected = comments(block.code);
      assert.equal(printed.length, expected.length, `printed ${printed.length} lines, expected ${expected.length}`);
      printed.forEach((args, k) => {
        const e = expected[k];
        if (e) {
          assert.deepStrictEqual(
            plain(args),
            e.value,
            `print ${k + 1}: ${JSON.stringify(plain(args))}, the comment says ${e.source}`,
          );
        }
      });
    });
  }
});
