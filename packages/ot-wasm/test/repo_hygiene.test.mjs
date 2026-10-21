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

test("the name is spelled Topolab", () => {
  assert.deepEqual(offenders(/TopoLab|Topo Lab|TOPOLAB/), []);
});

test("every email address in a tracked file is a topolab.app address", () => {
  const hits = [];
  for (const [f, text] of textFiles()) {
    for (const m of text.matchAll(/[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}/g)) {
      if (!/@topolab\.app$/.test(m[0])) hits.push(`${f}: ${m[0]}`);
    }
  }
  assert.deepEqual(hits, []);
});

test("contact addresses: hello@ for the project, security@ in SECURITY.md", () => {
  assert.match(read("SECURITY.md"), /security@topolab\.app/);
  assert.doesNotMatch(read("SECURITY.md"), /hello@topolab\.app/);
  const cff = read("CITATION.cff");
  assert.match(cff, /- name: "Topolab"\n\s+email: "hello@topolab\.app"/);
  const pkg = JSON.parse(read("packages/ot-wasm/package.json"));
  assert.equal(pkg.author, "Topolab <hello@topolab.app>");
});

test("CITATION.cff names the version the package has", () => {
  const pkg = JSON.parse(read("packages/ot-wasm/package.json"));
  assert.match(read("CITATION.cff"), new RegExp(`^version: ${pkg.version.replace(/\./g, "\\.")}$`, "m"));
});

test("every crate that is not meant for crates.io says publish = false", () => {
  const manifests = tracked.filter((f) => /^crates\/[^/]+\/Cargo\.toml$/.test(f));
  assert.ok(manifests.length >= 5);
  const open = manifests.filter((f) => !/^publish\s*=\s*false\s*$/m.test(read(f)));
  assert.deepEqual(open, []);
});
