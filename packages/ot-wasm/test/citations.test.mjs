// Numbers follow the entries of the OT References page in reading order.
import MarkdownIt from "markdown-it";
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
    join(REPO, "python", "README.md"),
    join(REPO, "crates", "ot-core", "README.md"),
    ...walk(join(PKG, "dist"), (n) => n.endsWith(".d.ts")),
    join(PKG, "README.md"),
    join(PKG, "README.npm.md"),
    ...walk(join(PKG, "src"), (n) => /\.ts$/.test(n)),
    ...walk(join(PKG, "gpu"), (n) => /\.ts$/.test(n)),
  ].filter((f) => existsSync(f));

const entries = {
  "kerber-morozov-and-nigmetov-2017": 34,
  "schmitzer-2019": 2, "thibault-et-al-2021": 3, "jonker-and-volgenant-1987": 8,
  "blackman-and-vigna-2021": 19, "steele-lea-and-flood-2014": 20, "marsaglia-1972": 21,
  "marsaglia-and-bray-1964": 22, "sun-microsystems-1993": 23, "chizat-et-al-2018": 24,
  "janati-cuturi-and-gramfort-2020": 28, "genevay-peyré-and-cuturi-2018": 6,
  "peyré-cuturi-and-solomon-2016": 30, "ye-et-al-2026": 37,
};

test("citations_follow_founder_rule in READMEs, sources and generated API comments", () => {
  const markdown = new MarkdownIt();
  const cited = new Set();
  let generated = 0;
  const LINK = new RegExp(`\\[([^\\][()]+)\\]\\(${REFS_URL.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}([^)]+)\\)`, "g");
  const bad = [];
  let seen = 0;
  for (const file of files()) {
    const rel = file.slice(REPO.length + 1);
    const text = readFileSync(file, "utf8");
    for (const m of text.matchAll(LINK)) {
      seen++;
      if (!/^[\p{Ll}\p{N}-]+$/u.test(m[2])) bad.push(`${rel}: #${m[2]} is not an entry's id`);
      const number = entries[m[2]];
      if (!number || m[1] !== String(number)) bad.push(`${rel}: ${m[2]} needs [${number}], got [${m[1]}]`);
      cited.add(m[2]);
      if (file.endsWith(".d.ts")) generated++;
      const rendered = markdown.renderInline(m[0]);
      assert.ok(rendered.includes(`href="${REFS_URL}${encodeURIComponent(m[2])}">${m[1]}</a>`), rendered);
    }
    for (const m of text.matchAll(/\[@[\wÀ-ɏ-]+/g)) bad.push(`${rel}: ${m[0]}…]: a site citation outside the site`);
  }
  assert.deepEqual(bad, []);
  assert.deepEqual(cited, new Set(Object.keys(entries)));
  assert.ok(generated > 0, "missing generated API citations");
  assert.doesNotMatch(readFileSync(join(REPO, "docs/REFERENCES.md"), "utf8"), /^Used for:/im);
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
  for (const file of files()) {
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
