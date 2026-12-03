/**
 * Checks of every built page (dist/, after `npm run build`), from a visitor's pass over the live site
 * (2026-12-03):
 *  1. every version of a package the pages state is the version of that package in this repository;
 *  2. every page has one h1, a description, and no id twice;
 *  3. every link from one page of the site to another lands on a page, and its anchor on an element there;
 *  4. the blocks with no example in Python or in Rust are the ones registered below, so that a new gap, or a gap
 *     filled, shows here and the register is kept up to date.
 * Run by `npm run test:integration`.
 *
 * The same file is in the TDA docs (tda repository) and the OT docs (ot repository); a change is copied across.
 */
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const DIST = path.join(SITE, "dist");
const REPO = path.resolve(SITE, "..");
const OT = existsSync(path.join(REPO, "packages/ot-wasm/package.json"));
const LIB = OT ? "ot" : "tda";

/** The base the site was built for, from the sitemap: "/tda/docs/" for production, "/" for a local build. */
const sitemap = readFileSync(path.join(DIST, "sitemap-0.xml"), "utf8");
const locs = [...sitemap.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => new URL(m[1]).pathname);
const BASE = locs.reduce((a, b) => (a.length <= b.length ? a : b));

/** The built pages, as their path under the base ("guides/rips-complex/") and their HTML. */
const PAGES = new Map<string, string>();
(function walk(dir: string) {
  for (const name of readdirSync(dir)) {
    const file = path.join(dir, name);
    if (statSync(file).isDirectory()) walk(file);
    else if (name === "index.html") PAGES.set(path.relative(DIST, dir).split(path.sep).join("/") + (dir === DIST ? "" : "/"), readFileSync(file, "utf8"));
  }
})(DIST);

/** A page that only sends the reader to another (an earlier URL). */
const isRedirect = (html: string) => /http-equiv="refresh"/i.test(html) || /\sdata-to="/.test(html);
const CONTENT = [...PAGES].filter(([, html]) => !isRedirect(html));

/** The text a reader sees: no tags, no scripts or styles, entities decoded, white space collapsed. */
function text(html: string): string {
  return html
    .replace(/<(script|style|template)[\s\S]*?<\/\1>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&#(\d+);/g, (_, n) => String.fromCharCode(Number(n)))
    .replace(/\s+/g, " ");
}

/** The versions of this repository's three packages, from their manifests. */
function manifests(): Record<string, string> {
  const toml = (file: string) => /^version = "([^"]+)"/m.exec(readFileSync(path.join(REPO, file), "utf8"))![1];
  const npm = JSON.parse(readFileSync(path.join(REPO, OT ? "packages/ot-wasm/package.json" : "package.json"), "utf8"));
  return {
    [npm.name]: npm.version,
    [`topolab-${LIB}`]: toml(OT ? "crates/ot-core/Cargo.toml" : "rust/tda-core/Cargo.toml"),
    [`topolab-${LIB}:python`]: toml("python/pyproject.toml"),
  };
}

test("the site was built", () => {
  assert.ok(CONTENT.length >= 15, `${CONTENT.length} pages in dist/; run npm run build first`);
});

test("every version the pages state is the package's version in this repository (1)", () => {
  const want = manifests();
  // The Rust crate and the Python package share a name and, so far, a version; a statement names one of them.
  assert.equal(want[`topolab-${LIB}`], want[`topolab-${LIB}:python`], "the crate and the Python package have one version");
  const npmName = OT ? "@topolab/ot" : "@topolab/tda";
  const stale: string[] = [];
  for (const [page, html] of CONTENT) {
    if (page.startsWith("changelog/")) continue; // the changelog names every version, by design
    const t = text(html);
    const statements = [
      ...[...t.matchAll(new RegExp(`(${npmName.replace("/", "\\/")}|topolab-${LIB}|topolab_${LIB})\\s+(\\d+\\.\\d+\\.\\d+)\\b`, "g"))].map((m) => [m[1], m[2], m[0]]),
      // "version 0.4.0 (@topolab/tda)", as the citation is written
      ...[...t.matchAll(new RegExp(`version (\\d+\\.\\d+\\.\\d+) \\(\\s*(${npmName.replace("/", "\\/")})`, "g"))].map((m) => [m[2], m[1], m[0]]),
      // "The version is 0.4.0.", as the overview says of the npm package
      ...[...t.matchAll(/The version is (\d+\.\d+\.\d+)/g)].map((m) => [npmName, m[1], m[0]]),
    ];
    for (const [name, version, said] of statements) {
      const expected = name === npmName ? want[npmName] : want[`topolab-${LIB}`];
      if (version !== expected) stale.push(`${page || "/"}: "${said}" (the package is ${expected})`);
    }
  }
  assert.deepEqual(stale, []);
});

test("every page has one h1, a description, and no id twice (2)", () => {
  const problems: string[] = [];
  for (const [page, html] of CONTENT) {
    const h1 = (html.match(/<h1[\s>]/g) ?? []).length;
    if (h1 !== 1) problems.push(`${page || "/"}: ${h1} h1`);
    if (!/<meta name="description" content="[^"]{20,}"/.test(html)) problems.push(`${page || "/"}: no description`);
    const ids = [...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]);
    const twice = [...new Set(ids.filter((id, i) => ids.indexOf(id) !== i))];
    if (twice.length) problems.push(`${page || "/"}: ids twice: ${twice.slice(0, 5).join(", ")}`);
  }
  assert.deepEqual(problems, []);
});

test("every link between the site's pages lands on a page, and its anchor on an element there (3)", () => {
  const ids = new Map([...PAGES].map(([page, html]) => [page, new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]))]));
  const broken: string[] = [];
  let checked = 0;
  for (const [page, html] of CONTENT) {
    const main = /<main[\s\S]*<\/main>/.exec(html)?.[0] ?? html;
    for (const [, raw] of main.matchAll(/<a\s[^>]*href="([^"]+)"/g)) {
      const href = raw.replace(/&amp;/g, "&");
      if (/^(https?:|mailto:|data:)/.test(href)) continue;
      const url = new URL(href, `https://site${BASE}${page}`);
      if (!url.pathname.startsWith(BASE)) continue; // another site of topolab.ai
      if (/\.(md|txt|json|xml|svg|png|webp|wasm|js|css)$/.test(url.pathname)) continue;
      const target = decodeURIComponent(url.pathname.slice(BASE.length));
      checked++;
      if (!PAGES.has(target)) {
        broken.push(`${page || "/"} → ${href}: no page`);
        continue;
      }
      const anchor = decodeURIComponent(url.hash.slice(1));
      if (anchor && !isRedirect(PAGES.get(target)!) && !ids.get(target)!.has(anchor)) broken.push(`${page || "/"} → ${href}: no #${anchor}`);
    }
  }
  assert.ok(checked > 100, `${checked} links`);
  assert.deepEqual(broken, []);
});

/**
 * The blocks that show another language's example because theirs is not written yet, by page: the notes "No Python
 * version of this example" and "No Rust version of this example". Fill a gap, or open one, and update this.
 */
const GAPS: Record<"Python" | "Rust", Record<string, number>> = OT
  ? {
      Python: { "guides/gpu-matmul/": 1, "guides/sinkhorn-webgpu/": 1 },
      Rust: {
        "guides/barycenters/": 1,
        "guides/certificates/": 1,
        "guides/exact-ot/": 1,
        "guides/gpu-matmul/": 1,
        "guides/gromov-wasserstein/": 1,
        "guides/sinkhorn-cpu/": 2,
        "guides/sinkhorn-webgpu/": 1,
        "guides/unbalanced/": 1,
      },
    }
  : {
      Python: {},
      Rust: {
        "guides/alpha-complex/": 3,
        "guides/box-filtration/": 2,
        "guides/cech-and-witness/": 2,
        "guides/commutative-ladders/": 2,
        "guides/coupled-alpha/": 2,
        "guides/cubical-complexes/": 4,
        "guides/diagram-distances/": 1,
        "guides/ellipsoid-complexes/": 2,
        "guides/k-fold-cover/": 1,
        "guides/prepared-complexes/": 1,
        "guides/rips-complex/": 4,
        "guides/two-parameter-persistence/": 4,
        "guides/vectorizations/": 3,
        "guides/vineyards/": 4,
        "guides/volume-optimal-cycles/": 2,
        "guides/wing-complex/": 1,
        "guides/zigzag-persistence/": 2,
      },
    };

for (const lang of ["Python", "Rust"] as const) {
  test(`the blocks with no ${lang} example are the registered ones (4)`, () => {
    const found: Record<string, number> = {};
    for (const [page, html] of CONTENT) {
      const n = (text(html).match(new RegExp(`No ${lang} version of this example`, "g")) ?? []).length;
      if (n) found[page] = n;
    }
    assert.deepEqual(found, GAPS[lang], `the ${lang} gaps changed: update GAPS in this file`);
  });
}
