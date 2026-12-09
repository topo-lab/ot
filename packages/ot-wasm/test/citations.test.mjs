// Citations in the repository's text read outside the documentation (README.md, the package's README files and
// doc comments): no numbers, only ([reference](https://topolab.ai/ot/docs/references/#slug)) links to an entry
// of the documentation's References page, and no author-year or arXiv citations in running prose. That every
// slug is an entry of that page is checked where the documentation is built.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const PKG = fileURLToPath(new URL("..", import.meta.url));
const REPO = join(PKG, "..", "..");
const REFS_URL = "https://topolab.ai/ot/docs/references/#";

/** Walk a directory recursively, returning absolute paths matching `filter`. */
function walk(dir, filter) {
  return readdirSync(dir, { withFileTypes: true })
    .sort((a, b) => a.name.localeCompare(b.name))
    .flatMap((e) => {
      if (e.name.startsWith("_") || e.name.startsWith(".")) return [];
      const p = join(dir, e.name);
      if (e.isDirectory()) return walk(p, filter);
      return filter(e.name) ? [p] : [];
    });
}

const files = () =>
  [
    join(REPO, "README.md"),
    join(PKG, "README.md"),
    join(PKG, "README.npm.md"),
    ...walk(join(PKG, "src"), (n) => /\.ts$/.test(n)),
    ...walk(join(PKG, "gpu"), (n) => /\.ts$/.test(n)),
  ].filter((f) => existsSync(f));

test("README and package sources cite without numbers, by links that read \"reference\"", () => {
  const LINK = new RegExp(`\\[([^\\][()]+)\\]\\(${REFS_URL.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}([^)]+)\\)`, "g");
  const bad = [];
  let seen = 0;
  for (const file of files()) {
    const rel = file.slice(REPO.length + 1);
    const text = readFileSync(file, "utf8");
    for (const m of text.matchAll(LINK)) {
      seen++;
      if (!/^[\p{Ll}\p{N}-]+$/u.test(m[2])) bad.push(`${rel}: #${m[2]} is not an entry's id`);
      if (m[1] !== "reference") bad.push(`${rel}: a reference link reads "reference", not "${m[1]}"`);
    }
    for (const m of text.matchAll(/\[@[\wÀ-ɏ-]+/g)) bad.push(`${rel}: ${m[0]}…]: a site citation outside the site`);
  }
  assert.deepEqual(bad, []);
  assert.ok(seen >= 10, `expected reference links in README and doc comments, got ${seen}`);
});

test("running prose in README and package sources has no author-year or arXiv citations", () => {
  const patterns = [
    [/\bet al\./g, "author et al."],
    [/\([A-ZÀ-Ý][a-zà-ÿ-]+(?:\s+(?:and|&)\s+[A-ZÀ-Ý][a-zà-ÿ-]+)?\s+(?:19|20)\d\d\b/g, "parenthetical author-year"],
    [/\b[A-ZÀ-Ý][a-zà-ÿ-]+\s+\((?:19|20)\d\d\)/g, "narrative author (year)"],
    [/\barXiv:\d{4}\.\d+|https?:\/\/arxiv\.org\//gi, "arXiv link in prose"],
  ];
  const hits = [];
  for (const file of files().filter((f) => !f.endsWith(join("packages", "ot-wasm", "README.md")))) {
    const rel = file.slice(REPO.length + 1);
    readFileSync(file, "utf8")
      .split("\n")
      .forEach((line, i) => {
        for (const [re, kind] of patterns) {
          re.lastIndex = 0;
          const m = re.exec(line);
          if (m) hits.push(`${rel}:${i + 1}: ${kind} (${m[0]})`);
        }
      });
  }
  assert.deepEqual(hits, []);
});
