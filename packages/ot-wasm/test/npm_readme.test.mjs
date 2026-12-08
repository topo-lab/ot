// README.npm.md is the README of the published archive: scripts/prepare-publication.mjs
// puts it there as README.md, in place of the long README.md of the repository, and
// leaves docs/*.md out. So it may link only to absolute URLs, and nothing else in the
// archive may name the long README's sections or a docs/*.md file.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const PKG = fileURLToPath(new URL("..", import.meta.url));
const DOCS_URL = "https://topolab.ai/ot/docs/";
const read = (f) => readFileSync(join(PKG, f), "utf8");
const flat = (t) => t.replace(/\s+/g, " ").trim();
const short = existsSync(join(PKG, "README.npm.md")) ? read("README.npm.md") : "";
const long = read("README.md");

/** The text of a `## name` section, up to the next `## ` heading, without the heading. */
function section(text, name) {
  const head = `\n## ${name}\n`;
  const at = text.indexOf(head);
  assert.ok(at >= 0, `a "## ${name}" section`);
  const end = text.indexOf("\n## ", at + head.length);
  return text.slice(at + head.length, end < 0 ? undefined : end);
}

/** The ```js blocks of a Markdown text. */
const jsBlocks = (text) => [...text.matchAll(/^```js\n([\s\S]*?)^```$/gm)].map((m) => m[1]);

/** Every file under a directory of the package, as package-relative paths. */
function walk(dir) {
  return readdirSync(join(PKG, dir), { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(`${dir}/${e.name}`) : [`${dir}/${e.name}`]));
}

test("README.npm.md exists and is short", () => {
  assert.ok(existsSync(join(PKG, "README.npm.md")), "packages/ot-wasm/README.npm.md exists");
  assert.match(short, /^# @topolab\/ot\n/);
  const lines = short.trimEnd().split("\n").length;
  assert.ok(lines <= 130, `${lines} lines; the long text belongs to the documentation`);
  assert.ok(short.length < long.length / 4, "much shorter than the long README");
});

test("README.npm.md has absolute links only", () => {
  const relative = short.split("\n").filter((line) => /\]\((?!http|#|mailto:)/.test(line));
  assert.deepEqual(relative, []);
  const targets = [...short.matchAll(/\]\(([^)\s]+)\)/g)].map((m) => m[1]);
  assert.ok(targets.length >= 5, "it links to the documentation");
  assert.deepEqual(targets.filter((t) => !t.startsWith("https://topolab.ai/")), []);
});

test("README.npm.md links to the documentation, the API reference, the performance page, the playground and the licences", () => {
  for (const url of [DOCS_URL, `${DOCS_URL}api/js/`, `${DOCS_URL}concepts/performance/`, "https://topolab.ai/ot/playground", "https://topolab.ai/licenses/"]) {
    assert.ok(short.includes(`](${url})`), `a link to ${url}`);
  }
});

test("README.npm.md has none of the words the project does not use", () => {
  // The name is written lower case; the other spelling is assembled here so that this file does not contain it.
  for (const banned of [/fastest/i, /state[ -]of[ -]the[ -]art/i, new RegExp("Topo" + "Lab"), /·/]) {
    assert.doesNotMatch(short, banned);
  }
  assert.doesNotMatch(short, /honest|not copied|not vendored|this package's own|test oracle/i);
});

test("README.npm.md states the install line and the requirements of the long README, browser versions included", () => {
  assert.match(short, /^npm install @topolab\/ot$/m);
  const versions = flat(long).match(/first available together in Chrome \d+, Firefox \d+ and Safari [\d.]+/);
  assert.ok(versions, "the long README names the three browser versions");
  assert.ok(flat(short).includes(versions[0]), `README.npm.md says "${versions[0]}"`);
  // The whole section is the long README's, with the platforms page linked.
  const unlinked = section(short, "Requirements").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1");
  assert.equal(flat(unlinked), flat(section(long, "Requirements")));
});

test("README.npm.md's example is an example of the long README, which readme_examples.test.mjs runs, and loads first", () => {
  const blocks = jsBlocks(short);
  assert.equal(blocks.length, 1, "one example");
  assert.ok(jsBlocks(long).includes(blocks[0]), "the same code as in README.md");
  const calls = [...blocks[0].matchAll(/\bot\.(\w+)\(/g)].map((m) => m[1]);
  assert.equal(calls[0], "load");
  assert.match(blocks[0], /^await ot\.load\(\);$/m);
});

test("README.npm.md keeps the security address and names the third-party notices", () => {
  assert.equal(flat(section(short, "Security")), flat(section(long, "Security")));
  assert.match(section(short, "Security"), /security@topolab\.ai/);
  const licence = section(short, "Licence");
  assert.match(licence, /^MIT\b/m);
  assert.match(licence, /THIRD_PARTY_LICENSES\.md/);
});

// That each of these URLs names a page and heading of the documentation is checked where the documentation is built.
test("every docs URL in README.npm.md and the shipped sources is a page path, with a trailing slash", () => {
  const sources = ["README.npm.md", ...walk("src"), ...walk("gpu")];
  const bad = [];
  let seen = 0;
  for (const f of sources) {
    for (const m of read(f).matchAll(/https:\/\/topolab\.ai\/ot\/docs\/[^\s)"'`\\]*/g)) {
      const url = m[0].replace(/[.,;]+$/, "");
      seen++;
      const path = url.slice(DOCS_URL.length).split("#")[0];
      if (path !== "" && !/^([a-z0-9-]+\/)+$/.test(path)) bad.push(`${f}: ${url}`);
    }
  }
  assert.deepEqual(bad, []);
  assert.ok(seen >= 5);
});

test("nothing in the archive names the long README or a docs/*.md file", () => {
  // The text files of the published archive, besides package.json and the licence texts.
  const files = ["README.npm.md", "CHANGELOG.md", ...walk("dist"), ...walk("pkg").filter((f) => !f.endsWith(".wasm")), "gpu/sinkhorn.wgsl", "gpu/matmul.wgsl", ...walk("src"), ...walk("gpu")];
  const hits = [];
  for (const f of new Set(files)) {
    const m = read(f).match(/\bREADME\b|\bdocs\/[\w.-]+\.md\b|NUMERICAL_CONTRACTS|FIT_ESTIMATES/);
    if (m) hits.push(`${f}: ${m[0]}`);
  }
  assert.deepEqual(hits, []);
});

test("the archive's text names no other package's functions, internal paths, run names or history", () => {
  // the code and the prose of the archive (the licence file names this
  // repository's crates, as its notices must)
  const code = [...walk("dist"), ...walk("pkg").filter((f) => !f.endsWith(".wasm")), "gpu/sinkhorn.wgsl", "gpu/matmul.wgsl"];
  const prose = ["README.npm.md", "CHANGELOG.md"];
  const banned = [
    [/ripsPersistence|cubicalPersistence|persistenceLandscape|persistenceImage|alphaPersistence|cechPersistence|zigzag|Delaunay|prepareComplex/, "another package's functions", [...code, ...prose]],
    [/crates\/|ot-core|ot_core|tda-wasm|ot-wasm\b|test\//, "an internal path or repository name", [...code, ...prose]],
    [/UPSTREAM\.json|sync-musl-math|musl-math-oracle|tda-wasm|since 2026-|copied verbatim|not taken from/, "development detail", ["THIRD_PARTY_LICENSES.md"]],
    [/native build/, "a build that is not published", [...code, ...prose]],
    // the keys of error.details.parameters (the glue's generated signatures keep the binding's names)
    [/"inner_max_iter"|"internal_p"|"initial_plan"|"reported"|"len"/, "an internal parameter name", code],
    [/Stage [SM]\b|fairness correction|Chrome 154|µs|#\d+\b|\bFixed:|previous kernel/, "run names, timing notes or history", [...code, ...prose]],
    [/\bborn\b|\bdies?\b|\balive\b|\bfastest\b|honest|this package's own|not copied/i, "wording the editorial rules exclude", prose],
  ];
  const hits = [];
  for (const [re, what, files] of banned) {
    for (const f of new Set(files)) {
      const text = read(f);
      const m = text.match(re);
      if (m) hits.push(`${f}: ${what} (${m[0]})`);
    }
  }
  assert.deepEqual(hits, []);
});
