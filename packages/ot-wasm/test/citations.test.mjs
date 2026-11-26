// Numbered citations and the split between References and Licences.
// Keeps the bibliography on docs-site/content/references.md, every [@slug] citation
// on the site, and every numbered [n](https://topolab.ai/ot/docs/references/#slug)
// citation in README.md and package doc comments consistent with one another.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const PKG = fileURLToPath(new URL("..", import.meta.url));
const REPO = join(PKG, "..", "..");
const SITE = join(REPO, "docs-site");
const CONTENT = join(SITE, "content");
const REFS_URL = "https://topolab.ai/ot/docs/references/#";

/** Heading id matching github-slugger for plain headings of words, accents, spaces and punctuation. */
const slugOf = (heading) =>
  heading
    .toLowerCase()
    .replace(/[^\p{L}\p{N} _-]/gu, "")
    .replace(/ /g, "-");

/** Parse docs-site/content/references.md into ordered `###` entries: slug -> { n, heading, line }. */
function parseBibliography() {
  const lines = readFileSync(join(CONTENT, "references.md"), "utf8").split("\n");
  const entries = new Map();
  let inFrontmatter = lines[0] === "---";
  for (let i = inFrontmatter ? 1 : 0; i < lines.length; i++) {
    if (inFrontmatter) {
      if (lines[i] === "---") inFrontmatter = false;
      continue;
    }
    const m = /^### (.+)$/.exec(lines[i]);
    if (!m) continue;
    const heading = m[1].trim();
    const slug = slugOf(heading);
    assert.ok(!entries.has(slug), `duplicate bibliography slug: ${slug}`);
    let j = i + 1;
    while (j < lines.length && lines[j].trim() === "") j++;
    const line = j < lines.length && !lines[j].startsWith("#") ? lines[j].trim() : "";
    entries.set(slug, { n: entries.size + 1, heading, line });
  }
  return entries;
}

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

const CITE = /\[@([\wÀ-ɏ-]+(?:\s*;\s*@[\wÀ-ɏ-]+)*)(?:,\s*([^\]]+))?\]/g;

test("References and Licences are separate pages, both in nav and footer", () => {
  const refs = readFileSync(join(CONTENT, "references.md"), "utf8");
  const licencesPath = join(CONTENT, "licences.md");
  assert.ok(existsSync(licencesPath), "docs-site/content/licences.md exists");
  const licences = readFileSync(licencesPath, "utf8");

  assert.match(refs, /^title:\s*References$/m);
  assert.doesNotMatch(refs, /^## Licences$/m, "References must not contain a Licences section");
  assert.doesNotMatch(refs, /\bUsed for:/i, "References entries are bibliographic only (no Used for notes)");
  assert.match(licences, /^title:\s*Licences$/m);

  const nav = JSON.parse(readFileSync(join(CONTENT, "nav.json"), "utf8"));
  const items = nav.groups.flatMap((g) => g.items ?? []);
  assert.ok(items.includes("references"), "nav.json includes references");
  assert.ok(items.includes("licences"), "nav.json includes licences");

  const footer = readFileSync(join(SITE, "src", "components", "Footer.astro"), "utf8");
  assert.ok(footer.includes("/references/"), "Footer.astro links to /references/");
  assert.ok(footer.includes("/licences/"), "Footer.astro links to /licences/");
});

test("bibliography has numbered ### entries, each with a bibliographic line", () => {
  const entries = parseBibliography();
  assert.ok(entries.size >= 40, `expected at least 40 bibliography entries, got ${entries.size}`);
  for (const [slug, e] of entries) {
    assert.ok(e.line.length > 0, `entry ${slug} has a bibliographic line`);
  }
});

test("every [@slug] citation in docs-site/content resolves to References and no page links to /references/#licences", () => {
  const entries = parseBibliography();
  const files = walk(CONTENT, (name) => /\.mdx?$/.test(name));
  let totalCitations = 0;
  const bad = [];
  const staleLicenceLinks = [];

  for (const file of files) {
    const rel = file.slice(CONTENT.length + 1);
    const text = readFileSync(file, "utf8");
    if (text.includes("/references/#licences")) staleLicenceLinks.push(rel);
    for (const m of text.matchAll(CITE)) {
      for (const rawSlug of m[1].split(";")) {
        const slug = rawSlug.trim().replace(/^@/, "");
        totalCitations++;
        if (!entries.has(slug)) bad.push(`${rel}: unknown slug @${slug}`);
      }
    }
  }

  assert.deepEqual(staleLicenceLinks, []);
  assert.deepEqual(bad, []);
  assert.ok(totalCitations >= 30, `expected at least 30 citations across guides, got ${totalCitations}`);
});

test("numbered [n](https://topolab.ai/ot/docs/references/#slug) citations in README and package sources match the bibliography", () => {
  const entries = parseBibliography();
  const files = [
    join(REPO, "README.md"),
    join(PKG, "README.md"),
    join(PKG, "README.npm.md"),
    ...walk(join(PKG, "src"), (n) => /\.ts$/.test(n)),
    ...walk(join(PKG, "gpu"), (n) => /\.ts$/.test(n)),
  ].filter((f) => existsSync(f));

  const LINK = new RegExp(`\\[\\[(\\d+)\\]\\(${REFS_URL.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}([^)]+)\\)\\]`, "g");
  const bad = [];
  let seen = 0;

  for (const file of files) {
    const rel = file.slice(REPO.length + 1);
    const text = readFileSync(file, "utf8");
    for (const m of text.matchAll(LINK)) {
      const n = Number(m[1]);
      const slug = m[2];
      seen++;
      const entry = entries.get(slug);
      if (!entry) {
        bad.push(`${rel}: unknown slug #${slug} in [[${n}](...)]`);
      } else if (entry.n !== n) {
        bad.push(`${rel}: #${slug} is [${entry.n}] in references.md, written as [${n}]`);
      }
    }
  }

  assert.deepEqual(bad, []);
  assert.ok(seen >= 10, `expected numbered citation links in README and doc comments, got ${seen}`);
});

test("running prose in guides, README and package sources has no author-year or arXiv citations", () => {
  const files = [
    ...walk(CONTENT, (name) => /\.mdx?$/.test(name)).filter(
      (f) => !f.endsWith("/references.md") && !f.endsWith("/licences.md"),
    ),
    join(REPO, "README.md"),
    join(PKG, "README.npm.md"),
    ...walk(join(PKG, "src"), (n) => /\.ts$/.test(n)),
    ...walk(join(PKG, "gpu"), (n) => /\.ts$/.test(n)),
  ].filter((f) => existsSync(f));

  const patterns = [
    [/\bet al\./g, "author et al."],
    [/\([A-ZÀ-Ý][a-zà-ÿ-]+(?:\s+(?:and|&)\s+[A-ZÀ-Ý][a-zà-ÿ-]+)?\s+(?:19|20)\d\d\b/g, "parenthetical author-year"],
    [/\b[A-ZÀ-Ý][a-zà-ÿ-]+\s+\((?:19|20)\d\d\)/g, "narrative author (year)"],
    [/\barXiv:\d{4}\.\d+|https?:\/\/arxiv\.org\//gi, "arXiv link in prose"],
  ];

  const hits = [];
  for (const file of files) {
    const rel = file.slice(REPO.length + 1);
    const lines = readFileSync(file, "utf8").split("\n");
    lines.forEach((line, i) => {
      for (const [re, kind] of patterns) {
        re.lastIndex = 0;
        const m = re.exec(line);
        if (m) hits.push(`${rel}:${i + 1}: ${kind} (${m[0]})`);
      }
    });
  }

  assert.deepEqual(hits, []);
});

test("remark-citations plugin matches bibliography numbers and rejects unknown slugs", async (t) => {
  if (!existsSync(join(SITE, "node_modules", "unist-util-visit"))) {
    t.skip("docs-site/node_modules not installed in this job");
    return;
  }
  const mod = await import(pathToFileURL(join(SITE, "src", "plugins", "remark-citations.mjs")).href);
  const pluginEntries = mod.loadBibliography(join(CONTENT, "references.md"));
  const parsed = parseBibliography();
  assert.equal(pluginEntries.size, parsed.size);
  for (const [slug, e] of parsed) {
    assert.equal(pluginEntries.get(slug)?.n, e.n, `slug ${slug} number matches`);
  }

  const transform = mod.remarkCitations({ bibliography: join(CONTENT, "references.md") })();
  const badTree = {
    type: "root",
    children: [{ type: "paragraph", children: [{ type: "text", value: "See [@does-not-exist-2099]." }] }],
  };
  assert.throws(() => transform(badTree, { path: "/fake/guide.md" }), /no reference "does-not-exist-2099"/);
});
