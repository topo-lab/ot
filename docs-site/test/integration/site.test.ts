/**
 * Checks of the built site (dist/, after `npm run build`): every inline script is allowed by the Content
 * Security Policy in vercel.json, the Changelog page renders CHANGELOG.md, every moved page lands on a page
 * and an anchor that exist, and every link of the package READMEs to the docs resolves in the build.
 * Run by `npm run test:integration`.
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const DIST = path.join(SITE, "dist");
const REPO = path.resolve(SITE, "..");
const BASE = "/ot/docs/";

function htmlFiles(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const file = path.join(dir, name);
    if (statSync(file).isDirectory()) htmlFiles(file, out);
    else if (name.endsWith(".html")) out.push(file);
  }
  return out;
}

/** The built page of a path below the base ("getting-started/"), or null. */
function page(rel: string): string | null {
  const file = path.join(DIST, rel.replace(/[?#].*$/, ""), "index.html");
  return existsSync(file) ? readFileSync(file, "utf8") : null;
}
const hasId = (html: string, id: string) => html.includes(`id="${id}"`);

test("every inline script of the build is allowed by vercel.json's script-src", () => {
  const vercel = JSON.parse(readFileSync(path.join(SITE, "vercel.json"), "utf8"));
  const csp: string = vercel.headers
    .flatMap((h: { headers: { key: string; value: string }[] }) => h.headers)
    .find((h: { key: string }) => h.key === "Content-Security-Policy").value;
  const allowed = new Set([...csp.matchAll(/'sha256-([^']+)'/g)].map((m) => m[1]));
  const missing = new Map<string, string>();
  for (const file of htmlFiles(DIST)) {
    for (const m of readFileSync(file, "utf8").matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g)) {
      if (!m[1].trim()) continue;
      const hash = createHash("sha256").update(m[1]).digest("base64");
      if (!allowed.has(hash)) missing.set(hash, `${path.relative(DIST, file)}: ${m[1].trim().slice(0, 60)}`);
    }
  }
  assert.deepEqual([...missing.entries()], [], "add these hashes to vercel.json's script-src");
});

test("the Changelog page renders every section of CHANGELOG.md", () => {
  const html = page("changelog/");
  assert.ok(html, "dist/changelog/index.html");
  const source = readFileSync(path.join(REPO, "CHANGELOG.md"), "utf8");
  const sections = source.match(/^## .*$/gm) ?? [];
  assert.ok(sections.length >= 3, "the npm package, the Python package and the crate");
  const text = html.replace(/<[^>]+>/g, "").replace(/&#x27;|&#39;/g, "'");
  for (const s of sections) assert.ok(text.includes(s.slice(3).replace(/`/g, "")), s);
});

test("every moved page lands on a built page and an anchor it has", () => {
  const moved = htmlFiles(DIST)
    .map((f) => readFileSync(f, "utf8"))
    .map((html) => /<script src="[^"]*redirect\.js" data-to="([^"]+)"/.exec(html)?.[1])
    .filter((to): to is string => !!to);
  assert.ok(moved.length >= 59, `${moved.length} moved pages`);
  for (const to of moved) {
    assert.ok(to.startsWith(BASE), to);
    const rel = to.slice(BASE.length);
    const html = page(rel);
    assert.ok(html, `${to}: no page`);
    const anchor = rel.split("#")[1];
    if (anchor) assert.ok(hasId(html!, anchor), `${to}: no anchor`);
  }
  for (const rel of ["python/getting-started/", "rust/getting-started/", "api/python/", "api/js/"]) assert.ok(page(rel), rel);
});

test("every link of the package READMEs to the docs resolves in the build", () => {
  const readmes = ["python/README.md", "crates/ot-core/README.md", "README.md", "packages/ot-wasm/README.md", "packages/ot-wasm/README.npm.md"];
  let count = 0;
  for (const readme of readmes) {
    const text = readFileSync(path.join(REPO, readme), "utf8");
    for (const m of text.matchAll(/https:\/\/topolab\.ai\/ot\/docs\/([^\s)>"'`]*)/g)) {
      count++;
      const rel = m[1];
      const html = page(rel);
      assert.ok(html, `${readme}: ${m[0]} has no page`);
      const to = /data-to="([^"]+)"/.exec(html!)?.[1];
      const target = to ? to.slice(BASE.length) : rel;
      const anchor = (rel.split("#")[1] ?? target.split("#")[1]) || null;
      const lang = /[?&]lang=([a-z]+)/.exec(target)?.[1];
      if (lang) assert.ok(["typescript", "python", "rust"].includes(lang), `${m[0]}: ?lang=${lang}`);
      if (anchor) assert.ok(hasId(page(target)!, anchor), `${readme}: ${m[0]} has no anchor #${anchor}`);
    }
  }
  assert.ok(count >= 5, `${count} links`);
});
