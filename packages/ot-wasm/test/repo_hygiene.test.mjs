// What the tracked files of the repository may and may not say. The release rules
// are checked here so that a later change cannot bring a private path, a personal
// address or a second spelling of the name back.
import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync, existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { join, relative } from "node:path";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const SELF = relative(ROOT, fileURLToPath(import.meta.url));
const read = (f) => readFileSync(join(ROOT, f), "utf8");

const tracked = execFileSync("git", ["ls-files", "-z"], { cwd: ROOT, maxBuffer: 1 << 26 })
  .toString("utf8").split("\0").filter(Boolean).filter((f) => existsSync(join(ROOT, f)));

// Text of every tracked file that is not binary (no NUL byte in the first 8 KiB).
function* textFiles() {
  for (const f of tracked) {
    if (f === SELF) continue;
    const buf = readFileSync(join(ROOT, f));
    if (buf.subarray(0, 8192).includes(0)) continue;
    yield [f, buf.toString("utf8")];
  }
}

function offenders(pattern, { except = [] } = {}) {
  const hits = [];
  for (const [f, text] of textFiles()) {
    if (except.includes(f)) continue;
    const m = text.match(pattern);
    if (m) hits.push(`${f}: ${m[0]}`);
  }
  return hits;
}

test("the name is spelled topolab", () => {
  assert.deepEqual(offenders(/TopoLab|Topo Lab|TOPOLAB|(?<![A-Za-z@/.])Topolab(?![A-Za-z])/), []);
});

test("every email address in a tracked file is a topolab.ai address", () => {
  const hits = [];
  for (const [f, text] of textFiles()) {
    for (const m of text.matchAll(/[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}/g)) {
      if (!/@topolab\.ai$/.test(m[0])) hits.push(`${f}: ${m[0]}`);
    }
  }
  assert.deepEqual(hits, []);
});

test("contact addresses: dev@ for the project, security@ in SECURITY.md", () => {
  assert.match(read("SECURITY.md"), /security@topolab\.ai/);
  assert.doesNotMatch(read("SECURITY.md"), /dev@topolab\.ai|topolab\.app/);
  const cff = read("CITATION.cff");
  assert.match(cff, /- name: "topolab"\n\s+email: "dev@topolab\.ai"/);
  const pkg = JSON.parse(read("packages/ot-wasm/package.json"));
  assert.equal(pkg.author, "topolab <dev@topolab.ai>");
});

test("CITATION.cff names the version the package has", () => {
  const pkg = JSON.parse(read("packages/ot-wasm/package.json"));
  assert.match(read("CITATION.cff"), new RegExp(`^version: ${pkg.version.replace(/\./g, "\\.")}$`, "m"));
});

// The crates released on crates.io; every other crate says publish = false.
const PUBLISHED = ["crates/memory-phase/Cargo.toml", "crates/musl-math/Cargo.toml", "crates/ot-core/Cargo.toml"];

test("only the crates released on crates.io can be published, and they ship only their sources and notices", () => {
  const manifests = tracked.filter((f) => /^crates\/[^/]+\/Cargo\.toml$/.test(f));
  assert.ok(manifests.length >= 5);
  const closed = (f) => /^publish\s*=\s*false\s*$/m.test(read(f));
  assert.deepEqual(manifests.filter((f) => !PUBLISHED.includes(f) && !closed(f)), []);
  for (const f of PUBLISHED) {
    assert.ok(!closed(f), `${f} can be published`);
    assert.match(read(f), /^include = \["\/src\/\*\*\/\*\.rs", "\/Cargo\.toml", "\/README\.md", "\/LICENSE"(, "\/THIRD_PARTY_LICENSES\.md")?\]$/m, `${f} lists the files it ships`);
    // The repositories are public (2026-12-03): a released crate says where its source is, so crates.io links it.
    // topolab-ot's is this repository; the two support crates are copies of topo-lab/tda's and name it.
    assert.match(read(f), /^repository(\.workspace = true| = "https:\/\/github\.com\/topo-lab\/tda")$/m, `${f} links its repository`);
  }
});

const workflows = tracked.filter((f) => /^\.github\/workflows\/[^/]+\.ya?ml$/.test(f));

test("no workflow uses a floating runner image", () => {
  assert.ok(workflows.length >= 1);
  assert.deepEqual(offenders(/ubuntu-latest|macos-latest|windows-latest/).filter((h) => h.startsWith(".github/")), []);
});

test("Dependabot covers github-actions, cargo and npm monthly", () => {
  assert.ok(tracked.includes(".github/dependabot.yml"));
  const text = read(".github/dependabot.yml");
  for (const eco of ["github-actions", "cargo", "npm"]) assert.match(text, new RegExp(`package-ecosystem: "${eco}"`));
  assert.equal((text.match(/interval: "monthly"/g) ?? []).length, 3);
});

test("the npm publish job is manual, protected, off by default and uses provenance", () => {
  const f = workflows.find((w) => /publish/.test(w));
  assert.ok(f, "a publish workflow exists");
  const text = read(f);
  assert.match(text, /^on:\n  workflow_dispatch:/m);
  assert.doesNotMatch(text, /^\s+(push|pull_request|release|schedule):/m);
  assert.match(text, /environment:\s*\n?\s*name: npm-publish|environment: npm-publish/);
  assert.match(text, /id-token: write/);
  assert.match(text, /npm publish .*--provenance/);
  assert.match(text, /if: vars\.NPM_PUBLISH_ENABLED == 'true'/);
});

// Paths and names that exist only on the maintainers' machines or in their private
// notes. scripts/check_wasm_paths.mjs lists "/Users/" on purpose: it rejects such
// paths in the built wasm.
const PRIVATE = [
  /rust-port-2026-10/,
  /\/Users\//,
  /\/private\/tmp/,
  /Documents\/topolab/,
  /engineering\/(reports|agents|release)/,
  /benchmarks\/reports/,
  /storage\/private/,
  /\bCONTEXT\.md\b/,
  /\bAGENTS\.md\b/,
  /FLEET-RULES/,
  /\bclaude\.ai\b/i,
  /\b(Claude|Codex|Droid)\b/,
  /topolab research/i,
];

test("no tracked file cites a private path, private report or agent artefact", () => {
  const hits = [];
  for (const pattern of PRIVATE) {
    hits.push(...offenders(pattern, { except: pattern.source === "\\/Users\\/" ? ["scripts/check_wasm_paths.mjs"] : [] }));
  }
  assert.deepEqual(hits, []);
});

// Test inputs copied from other projects must come from permissive ones. The
// inputs of HomCloud, CubicalRipser, giotto-tda and PHAT (GPL, AGPL, LGPL) are not
// part of this repository, and neither are third-party logos.
const PERMISSIVE = new Set(["MIT", "Apache-2.0", "BSD-3-Clause", "BSL-1.0"]);

test("copied upstream test inputs are all from permissive projects", () => {
  const manifests = tracked.filter((f) => /^packages\/ot-wasm\/test\/fixtures\/upstream\/[^/]+\/MANIFEST\.json$/.test(f));
  assert.deepEqual(manifests.map((f) => f.split("/")[5]).sort(), ["lemon", "ott", "pot", "scipy"]);
  for (const f of manifests) {
    const licences = new Set();
    (function walk(o) {
      if (Array.isArray(o)) o.forEach(walk);
      else if (o && typeof o === "object") for (const [k, v] of Object.entries(o)) (k === "license" ? licences.add(v) : walk(v));
    })(JSON.parse(read(f)));
    assert.ok(licences.size >= 1, f);
    for (const l of licences) assert.ok(PERMISSIVE.has(l), `${f}: ${l}`);
  }
});

// topolab's own marks are the one exception: the docs site's copies of web-ui's logo files and its favicon.
const OWN_MARKS = /^docs-site\/(public\/favicon\.svg|src\/assets\/brand\/topolab-[a-z-]+\.svg)$/;

test("no copyleft project's test inputs and no logo is tracked", () => {
  const bad = tracked.filter(
    (f) =>
      /homcloud|cubicalripser|giotto|(^|[/_-])phat([/_.-]|$)/i.test(f) ||
      (/\.(svg|png|jpe?g|gif|ico)$/i.test(f) && !OWN_MARKS.test(f)),
  );
  assert.deepEqual(bad, []);
});
