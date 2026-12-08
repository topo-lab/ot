// The repo-root README.md is the repository's front page: one library, three
// packages. The manual of the TypeScript package is this directory's README.md,
// and README.npm.md is the README of the npm archive.
//
// What this catches:
// - a package missing from the page, or an install line that is not the package's own;
// - an example that no test runs: each code block must be, character for character, a block
//   that is run elsewhere (README.npm.md by scripts/prepare-publication.mjs, python/README.md
//   by python/tests/test_readme.py, README.md's Rust blocks by scripts/readme_rust_examples.mjs);
// - a relative link to a file the repository does not have;
// - the manual's content back on the front page.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const PKG = fileURLToPath(new URL("..", import.meta.url));
const REPO = join(PKG, "..", "..");
const read = (f) => readFileSync(join(REPO, f), "utf8");
const readme = read("README.md");
/** The fenced blocks of one language, as the text between the fences. */
const blocks = (text, lang) => [...text.matchAll(new RegExp("^```" + lang + "\\n([\\s\\S]*?)^```$", "gm"))].map((m) => m[1]);
const nameOf = (toml) => /^name = "([^"]+)"/m.exec(read(toml))[1];

test("the front page names the three packages, each with its own install line", () => {
  const npm = JSON.parse(read("packages/ot-wasm/package.json")).name;
  const python = nameOf("python/pyproject.toml");
  const crate = nameOf("crates/ot-core/Cargo.toml");
  for (const line of [`npm install ${npm}`, `pip install ${python}`, `cargo add ${crate}`]) {
    assert.ok(readme.includes("`" + line + "`"), line);
  }
  for (const url of [`https://www.npmjs.com/package/${npm}`, `https://pypi.org/project/${python}/`, `https://crates.io/crates/${crate}`]) {
    assert.ok(readme.includes(`(${url})`), url);
  }
  for (const support of ["memory-phase", "musl-math"]) {
    const name = nameOf(`crates/${support}/Cargo.toml`);
    assert.ok(readme.includes("`" + name + "`"), name);
  }
});

test("each example of the front page is one that a test runs, character for character", () => {
  const sources = {
    js: blocks(read("packages/ot-wasm/README.npm.md"), "js"),
    python: blocks(read("python/README.md"), "python"),
    // scripts/readme_rust_examples.mjs runs the front page's own Rust blocks.
    rust: read("scripts/readme_rust_examples.mjs").includes('path.join(ROOT, "README.md")') ? blocks(readme, "rust") : [],
  };
  for (const [lang, known] of Object.entries(sources)) {
    const mine = blocks(readme, lang);
    assert.equal(mine.length, 1, `one ${lang} example`);
    assert.ok(known.includes(mine[0]), `the ${lang} example is not a block of the file whose examples are run`);
  }
  const languages = [...readme.matchAll(/^```([a-z]+)$/gm)].map((m) => m[1]);
  assert.deepEqual(languages, ["js", "python", "rust", "bash"], "the three examples, then the build commands");
});

test("every relative link of the front page leads to a file or folder of the repository", () => {
  const prose = readme.replace(/^```[\s\S]*?^```$/gm, "");
  const targets = [...prose.matchAll(/\]\(([^)\s]+)\)/g)].map((m) => m[1]).filter((t) => !/^(https?|mailto):/.test(t) && !t.startsWith("#"));
  assert.ok(targets.length >= 15, `${targets.length} relative links`);
  assert.deepEqual(targets.filter((t) => !existsSync(join(REPO, t.split("#")[0]))), []);
});

test("the front page stays short, and the package's README keeps the manual", () => {
  assert.ok(readme.split("\n").length <= 200, "README.md is the front page; the reference goes to packages/ot-wasm/README.md");
  assert.doesNotMatch(readme, /\n## API\n/);
  assert.match(readFileSync(join(PKG, "README.md"), "utf8"), /\n## API\n/);
  assert.match(readme, /\[packages\/ot-wasm\/README\.md\]\(packages\/ot-wasm\/README\.md\)/);
});
