// What the npm package says about itself: the README's path for a newcomer, its
// speed and accuracy statements, the links it carries, and the absence of
// anything that only the maintainers can follow. The package's file list is the
// one `npm pack` would ship.
import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const PKG = fileURLToPath(new URL("..", import.meta.url));
const read = (f) => readFileSync(join(PKG, f), "utf8");
const packed = JSON.parse(execFileSync("npm", ["pack", "--dry-run", "--ignore-scripts", "--json"], { cwd: PKG, encoding: "utf8" }))[0]
  .files.map((f) => f.path);
const DOCS = packed.filter((f) => /\.md$/.test(f) && !/^(LICENSE|THIRD_PARTY_LICENSES)/.test(f));
const readme = read("README.md");
const flat = (t) => t.replace(/\s+/g, " ");
/** The text of a `## name` section of the README, up to the next `## ` heading. */
const section = (name) => {
  const at = readme.indexOf(`\n## ${name}\n`);
  assert.ok(at >= 0, `README has a "## ${name}" section`);
  const end = readme.indexOf("\n## ", at + 5);
  return flat(readme.slice(at, end < 0 ? undefined : end));
};

test("the package ships the documents the README relies on", () => {
  for (const f of ["README.md", "CHANGELOG.md", "LICENSE", "THIRD_PARTY_LICENSES.md", "docs/NUMERICAL_CONTRACTS.md", "docs/FIT_ESTIMATES.md"]) {
    assert.ok(packed.includes(f), `${f} is in the package`);
  }
  // The package is a normal package: no honesty file, development history, decision record or internal procedure
  // (founder, 2026-11-13; done here on 2026-11-23). They are gone from the repository too.
  const REPO = join(PKG, "..", "..");
  for (const gone of ["WASM_HONESTY.md", "docs/DEVELOPMENT_HISTORY.md", "docs/DECISIONS.md", "docs/PUBLICATION.md", "docs/ROADMAP.md", "docs/MIGRATION-0.2.md", "docs/MIGRATION-0.3.md"]) {
    assert.ok(!packed.includes(gone), `${gone} is not in the package`);
    assert.ok(!existsSync(join(REPO, gone)), `${gone} is not in the repository`);
  }
  for (const f of ["README.md", "THIRD_PARTY_LICENSES.md", "CHANGELOG.md"]) {
    assert.doesNotMatch(read(f), /honest|not shipped|never shipped|nothing linked|no code taken|not compared with/i, `${f} carries no defensive text`);
  }
  assert.doesNotMatch(read("package.json"), /PUBLICATION/);
});

test("every relative link in a shipped document points at a shipped file", () => {
  const bad = [];
  for (const doc of DOCS) {
    for (const m of read(doc).matchAll(/\]\(([^)\s]+)\)/g)) {
      const target = m[1].split("#")[0];
      if (!target || /^[a-z]+:/i.test(target)) continue;
      const path = normalize(join(dirname(doc), target));
      if (!packed.includes(path)) bad.push(`${doc}: ${m[1]}`);
    }
  }
  assert.deepEqual(bad, []);
});

test("shipped documents and sources cite no private report, decision record or unshipped file", () => {
  const sources = ["src/index.ts", "src/experimental.ts", "src/memory.ts", "src/load.ts", "src/check.ts", "gpu/sinkhorn.ts", "gpu/matmul.ts", "gpu/sinkhorn.wgsl", "gpu/matmul.wgsl"];
  const hits = [];
  for (const f of [...DOCS, ...sources]) {
    const text = read(f);
    for (const p of [
      /\b[Rr]eport[- ]\d+/,
      /\bADR-\d+/,
      /docs\/(DECISIONS|ARCHITECTURE|ROADMAP|REFERENCES|PUBLICATION|RESEARCH_[A-Z]+)/,
      /benchmarks\/[a-z_]+/,
      /\b(CONTRIBUTING|SECURITY)\.md|CITATION\.cff/,
      /rust-port/,
    ]) {
      const m = text.match(p);
      if (m) hits.push(`${f}: ${m[0]}`);
    }
  }
  assert.deepEqual(hits, []);
});

test("the README shows an npm install line and what the package needs", () => {
  assert.match(readme, /^npm install @topolab\/ot$/m);
  assert.match(readme, /^## Requirements$/m);
  assert.match(readme, /^## Quick start$/m);
  assert.match(flat(readme), /Node\.js 20 or later/);
  assert.match(flat(readme), /WebAssembly SIMD/);
  assert.doesNotMatch(readme, /docs\/PUBLICATION/);
});

test("the README documents TOO_LARGE: code, details fields and recovery", () => {
  const errors = section("Errors");
  for (const needle of ["TOO_LARGE", "RangeError", "error.code", "error.details", "requestedBytes", "limitBytes", "memoryBytes", "phase", "estimatedMaxInput", "capacityReference", "load()", "CapacityError"]) {
    assert.ok(errors.includes(needle), `the Errors section mentions ${needle}`);
  }
  assert.match(errors, /next call/i);
  assert.match(errors, /16,777,216/);
  assert.doesNotMatch(flat(readme), /no error classes or codes/i);
  assert.doesNotMatch(flat(readme), /There are no error classes/i);
});

test("the speed section gives size, machine, date and baseline, and only reviewed numbers", () => {
  const speed = section("Speed");
  for (const needle of ["Apple M2 Ultra", "one numerical thread", "2026-10-20", "pre-release build (source commit 96a78bc)", "benchmark report", "best measured configuration", "n = 1000", "n = 4000", "50 diagrams", "200 diagrams"]) {
    assert.ok(speed.includes(needle), `the speed section says ${needle}`);
  }
  assert.match(flat(speed), /the 0\.2\.0 build was not measured/);
  // no internal run names
  assert.doesNotMatch(speed, /Stage [SM]|fairness/);
  // The reviewed ratios of that build.
  for (const ratio of ["1.9×", "1.87×", "2.12×", "5.35×", "5.29×", "2.33×", "1.71×", "1.29×", "1.27×", "2.48×", "2.49×", "1.52×", "1.54×", "21.8×", "21.4×"]) {
    assert.ok(speed.includes(ratio), `the speed section has ${ratio}`);
  }
  // Where topolab OT is slower, the text says so.
  assert.match(speed, /slower/);
  assert.match(speed, /1\.23×/);
  assert.match(speed, /1\.63×/);
  // Claims that the reviewed results do not support.
  for (const gone of [/89 of the 92/, /252 of the 271/, /faster in all/i, /21 \/ 15 ms/, /\bCI-gated\b/, /105 \/ 25 ms/, /GPU is the only practical/i]) {
    assert.doesNotMatch(flat(readme), gone);
  }
});

test("the README states the accuracy figure as absolute and the platforms tested", () => {
  assert.match(flat(readme), /within 1e-7 \(absolute\)/);
  assert.doesNotMatch(flat(readme), /match POT to 1e-7 or better/);
  const platforms = section("Platforms tested");
  for (const needle of ["Apple M2 Ultra", "Rosetta", "Windows", "not tested", "physical"]) {
    assert.ok(platforms.toLowerCase().includes(needle.toLowerCase()), `the platforms section says ${needle}`);
  }
});

test("the README sends Čech users to cechPersistence in @topolab/tda", () => {
  assert.match(flat(readme), /cechPersistence/);
  assert.match(flat(readme), /@topolab\/tda/);
});

test("the numerical contracts say absolute where a tolerance is absolute, name the platforms, and state the diagram limit once", () => {
  const nc = flat(read("docs/NUMERICAL_CONTRACTS.md"));
  assert.match(nc, /\*\*absolute\*\* difference/);
  assert.match(nc, /## Platforms tested/);
  assert.match(nc, /Windows/);
  assert.doesNotMatch(nc, /no size limit/i);
  assert.match(nc, /16,777,216/);
  assert.match(nc, /declared maximum of the module is 4 GiB|4\.00 GiB/);
  assert.doesNotMatch(nc, /2\.00 GiB maximum/);
});

test("memory documents describe topolab OT's own exports only", () => {
  for (const f of ["README.md", "docs/NUMERICAL_CONTRACTS.md", "docs/FIT_ESTIMATES.md"]) {
    const text = read(f);
    for (const tdaOnly of [/commutative ladder|\/ladder/, /Prepared complexes/, /coboundary columns/, /Delaunay triangulation/, /\bcubical/i, /declaredMaxBytes/, /edge list/]) {
      assert.doesNotMatch(text, tdaOnly, `${f} mentions ${tdaOnly}`);
    }
  }
});
