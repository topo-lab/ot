/**
 * The language choice: the values `?lang=` and the store accept (src/scripts/code-language.ts), the build-time
 * preparation of the language blocks (src/plugins/remark-language-tabs.mjs), and the pages that moved
 * (src/integrations/redirects.mjs), with the Changelog page made from CHANGELOG.md.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { languageOfLabel, parseLanguage, urlWithLanguage } from "../../src/scripts/code-language.ts";
import { fallbackNote, importedNames, remarkLanguageTabs } from "../../src/plugins/remark-language-tabs.mjs";
import { redirectPage } from "../../src/integrations/redirects.mjs";
import { changelogPage } from "../../src/integrations/shared-content.mjs";

test("?lang= and the stored value name a language, case and common short names included", () => {
  assert.equal(parseLanguage("python"), "python");
  assert.equal(parseLanguage("Python"), "python");
  assert.equal(parseLanguage("py"), "python");
  assert.equal(parseLanguage("typescript"), "typescript");
  assert.equal(parseLanguage("ts"), "typescript");
  // The earlier name, and the earlier choice of every language, are TypeScript.
  assert.equal(parseLanguage("javascript"), "typescript");
  assert.equal(parseLanguage("js"), "typescript");
  assert.equal(parseLanguage("all"), "typescript");
  assert.equal(parseLanguage("rs"), "rust");
  assert.equal(parseLanguage("go"), null);
  assert.equal(parseLanguage(null), null);
  assert.equal(languageOfLabel(" Rust "), "rust");
  assert.equal(languageOfLabel("TypeScript"), "typescript");
  assert.equal(languageOfLabel("JavaScript"), null);
  assert.equal(languageOfLabel("All"), null);
});

test("a URL that carries ?lang= follows the choice; one without it is left alone", () => {
  assert.equal(urlWithLanguage("https://topolab.ai/ot/docs/api/?lang=python#emd", "rust"), "https://topolab.ai/ot/docs/api/?lang=rust#emd");
  assert.equal(urlWithLanguage("https://topolab.ai/ot/docs/api/#emd", "rust"), null);
  assert.equal(urlWithLanguage("https://topolab.ai/ot/docs/api/?lang=rust", "rust"), null);
});

test("the names a TypeScript example takes from the package", () => {
  assert.deepEqual(importedNames('import { load, emd, emdVerify } from "@topolab/ot";\nemd(a, b, M);'), ["load", "emd", "emdVerify"]);
  assert.deepEqual(importedNames('import * as ot from "@topolab/ot";\not.sinkhorn(a, b, M, { reg: 1 });'), ["sinkhorn"]);
  assert.deepEqual(importedNames('import { GpuMatmul } from "@topolab/ot/experimental";'), ["GpuMatmul"]);
});

const NAMES = {
  load: { typescript: "load", python: null, rust: null },
  emd: { typescript: "emd", python: "emd", rust: "emd::emd" },
  GpuSinkhorn: { typescript: "GpuSinkhorn", python: null, rust: null },
};
const plain = (node: any): string => (node.value ?? "") + (node.children ?? []).map(plain).join("");

test("the note of a missing panel names the example's functions in that language, or says they are npm-only", () => {
  const rust = fallbackNote("Rust", ["load", "emd"], NAMES);
  assert.equal(plain(rust), "No Rust version of this example; the TypeScript follows. In Rust: emd::emd.");
  assert.equal((rust.children as any[]).find((c) => c.type === "link").url, "/api/?lang=rust#emd::emd");
  const gpu = fallbackNote("Python", ["GpuSinkhorn"], NAMES);
  assert.equal(plain(gpu), "No Python version of this example; the TypeScript follows. GpuSinkhorn is in the npm package only.");
  // The reference says, in Python, why the package has no GpuSinkhorn.
  assert.equal((gpu.children as any[]).find((c) => c.type === "link").url, "/api/?lang=python#GpuSinkhorn");
});

const item = (label: string, children: any[] = []) => ({
  type: "mdxJsxFlowElement",
  name: "TabItem",
  attributes: [{ type: "mdxJsxAttribute", name: "label", value: label }],
  children,
});
const tabs = (...children: any[]) => ({
  type: "root",
  children: [{ type: "mdxJsxFlowElement", name: "Tabs", attributes: [{ type: "mdxJsxAttribute", name: "syncKey", value: "language" }], children }],
});

test("each panel is labelled and a missing panel gets the note, in the order TypeScript, Python, Rust", () => {
  const tree = tabs(item("TypeScript", [{ type: "code", lang: "js", value: 'import { emd } from "@topolab/ot";' }]), item("Rust"));
  remarkLanguageTabs({ names: NAMES })(tree, { path: "x.mdx" });
  const panels = tree.children[0].children;
  assert.deepEqual(panels.map((p: any) => p.attributes[0].value), ["TypeScript", "Python", "Rust"]);
  assert.equal(plain(panels[0].children[0]), "TypeScript");
  assert.deepEqual(panels[0].children[0].data.hProperties.className, ["language-label"]);
  assert.deepEqual(panels[1].children[0].data.hProperties.className, ["language-fallback"]);
  assert.equal(plain(panels[2].children[0]), "Rust");
});

test("a block with an unknown label, a label twice or no TypeScript first fails the build", () => {
  const run = (tree: any) => remarkLanguageTabs({ names: NAMES })(tree, { path: "x.mdx" });
  assert.throws(() => run(tabs(item("TypeScript"), item("Go"))), /labelled "Go"/);
  assert.throws(() => run(tabs(item("JavaScript"), item("Python"))), /labelled "JavaScript"/);
  assert.throws(() => run(tabs(item("TypeScript"), item("Python"), item("Python"))), /twice/);
  assert.throws(() => run(tabs(item("Python"), item("TypeScript"))), /starts with its TypeScript panel/);
  assert.throws(() => run(tabs(item("TypeScript"), item("Rust"), item("Python"))), /TypeScript, Python, Rust/);
});

test("a moved page goes to its new address, keeping the fragment, with a fallback for no scripts", () => {
  const html = redirectPage("/ot/docs/getting-started/?lang=python", "/ot/docs/");
  assert.match(html, /<script src="\/ot\/docs\/redirect\.js" data-to="\/ot\/docs\/getting-started\/\?lang=python"><\/script>/);
  assert.match(html, /<meta http-equiv="refresh" content="0;url=\/ot\/docs\/getting-started\/\?lang=python">/);
  assert.match(html, /<meta name="robots" content="noindex">/);
  const script = readFileSync(new URL("../../public/redirect.js", import.meta.url), "utf8");
  assert.match(script, /location\.hash/);
});

test("the Changelog page is CHANGELOG.md under a title", () => {
  const source = readFileSync(new URL("../../../CHANGELOG.md", import.meta.url), "utf8");
  const page = changelogPage(source);
  assert.match(page, /^---\ntitle: Changelog\n/);
  assert.ok(!page.includes("\n# Changelog"));
  for (const heading of source.match(/^## .*$/gm) ?? []) assert.ok(page.includes(heading), heading);
});
