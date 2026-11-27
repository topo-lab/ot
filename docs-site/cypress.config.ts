import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "cypress";
import { blockId, runnableBlocks } from "./src/integrations/live-examples.mjs";

const root = path.dirname(fileURLToPath(import.meta.url));
const contentDir = path.join(root, "content");

/** Format a value identically to src/scripts/live-examples.ts's show(). */
function showValue(v: unknown): string {
  if (ArrayBuffer.isView(v) && !(v instanceof DataView)) {
    return showValue(Array.from(v as unknown as ArrayLike<number>));
  }
  if (Array.isArray(v)) return `[${v.map(showValue).join(", ")}]`;
  if (typeof v === "string") return v;
  if (typeof v === "number") return Object.is(v, -0) ? "-0" : String(v);
  if (v && typeof v === "object") {
    return `{ ${Object.entries(v)
      .map(([k, x]) => `${k}: ${typeof x === "string" ? `'${x}'` : showValue(x)}`)
      .join(", ")} }`;
  }
  return String(v);
}

/**
 * Parse value comments on each console.log(…) line, matching packages/ot-wasm/test/docs_examples.test.mjs,
 * and format them as the browser runner prints them (null when a console.log line has no value comment).
 */
function expectedOutputLines(code: string): (string | null)[] {
  return code
    .split("\n")
    .filter((l) => l.includes("console.log("))
    .map((line) => {
      const sep = line.indexOf(" // ", line.indexOf("console.log("));
      if (sep === -1) return null;
      try {
        const values = new Function(`return [${line.slice(sep + 4)}];`)() as unknown[];
        return values.map(showValue).join(" ");
      } catch {
        return null;
      }
    });
}

function listMarkdownFiles(dir: string): string[] {
  return fs
    .readdirSync(dir, { withFileTypes: true })
    .sort((a, b) => a.name.localeCompare(b.name))
    .flatMap((entry) => {
      if (entry.name.startsWith("_") || entry.name.startsWith(".")) return [];
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) return listMarkdownFiles(full);
      return /\.mdx?$/.test(entry.name) ? [full] : [];
    });
}

// Smoke tests against `astro preview` (the built site at /ot/docs/; CYPRESS_BASE_URL overrides).
export default defineConfig({
  allowCypressEnv: false,
  e2e: {
    baseUrl: process.env.CYPRESS_BASE_URL ?? "http://localhost:58961/ot/docs",
    specPattern: "cypress/e2e/**/*.cy.ts",
    supportFile: false,
    video: false,
    viewportWidth: 1440,
    viewportHeight: 900,
    defaultCommandTimeout: 10000,
    setupNodeEvents(on) {
      on("task", {
        docsBlocks() {
          return listMarkdownFiles(contentDir).map((full) => {
            const file = path.relative(contentDir, full).replace(/\\/g, "/");
            const slug = file.replace(/\.mdx?$/, "");
            const route = slug === "index" ? "/" : `/${slug}/`;
            const text = fs.readFileSync(full, "utf8");
            const blocks = runnableBlocks(text).map((b) => ({
              id: blockId(b.code),
              line: b.line,
              gpu: b.gpu,
              expectedLines: expectedOutputLines(b.code),
            }));
            return { file, route, blocks };
          });
        },
      });
    },
  },
});
