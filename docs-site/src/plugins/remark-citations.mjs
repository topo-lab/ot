/**
 * Numbered citations. The References page (content/references.md) is the one bibliography of the site:
 * each `###` entry is a source, numbered [1], [2], … in the order of the page. In any other page a
 * citation is written `[@slug]`, `[@slug, Thm. 2.18]` (a locator) or `[@a; @b]`, the slug being the
 * entry's anchor on the References page, and becomes `[12]` linked to that entry, its title the entry's
 * bibliographic line. On the References page each entry's heading gets its number and a "Cited in:" line.
 * An unknown slug fails the build.
 */
import fs from "node:fs";
import GithubSlugger from "github-slugger";
import { visit, SKIP } from "unist-util-visit";

/** Markdown inline syntax to plain text, for a link's title. */
const plain = (s) =>
  s
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/[*_`]/g, "")
    .trim();

/** The entries of the References page, in order: slug → { n, heading, line }. */
export function loadBibliography(file) {
  const lines = fs.readFileSync(file, "utf8").split("\n");
  const slugger = new GithubSlugger();
  const entries = new Map();
  let inFrontmatter = lines[0] === "---";
  for (let i = inFrontmatter ? 1 : 0; i < lines.length; i++) {
    if (inFrontmatter) {
      if (lines[i] === "---") inFrontmatter = false;
      continue;
    }
    const h = /^(#{2,6}) (.*)$/.exec(lines[i]);
    if (!h) continue;
    const slug = slugger.slug(h[2]);
    if (h[1] !== "###") continue;
    let j = i + 1;
    while (j < lines.length && lines[j].trim() === "") j++;
    const line = j < lines.length && !lines[j].startsWith("#") ? plain(lines[j]) : h[2];
    entries.set(slug, { n: entries.size + 1, heading: h[2], line });
  }
  return entries;
}

const CITE = /\[@([\wÀ-ɏ-]+(?:\s*;\s*@[\wÀ-ɏ-]+)*)(?:,\s*([^\]]+))?\]/g;

/** Every page that cites each entry: slug → [{ title, url }], from the Markdown files under `dir`. */
export function citingPages(dir) {
  const by = new Map();
  const walk = (d) =>
    fs
      .readdirSync(d, { withFileTypes: true })
      .sort((a, b) => a.name.localeCompare(b.name))
      .flatMap((e) => {
        if (e.name.startsWith("_") || e.name.startsWith(".")) return [];
        const p = `${d}/${e.name}`;
        if (e.isDirectory()) return walk(p);
        return /\.mdx?$/.test(e.name) ? [p] : [];
      });
  for (const file of walk(dir)) {
    const rel = file.slice(dir.length + 1).replace(/\.mdx?$/, "").replace(/(^|\/)index$/, "");
    if (rel === "references" || rel === "licences") continue;
    const text = fs.readFileSync(file, "utf8");
    const title = /^title:\s*(.*)$/m.exec(text)?.[1]?.replace(/^["']|["']$/g, "") ?? file;
    const url = rel ? `/${rel}/` : "/";
    for (const m of text.matchAll(CITE)) {
      for (const slug of m[1].split(";").map((x) => x.trim().replace(/^@/, ""))) {
        const list = by.get(slug) ?? [];
        if (!list.some((x) => x.url === url)) list.push({ title, url });
        by.set(slug, list);
      }
    }
  }
  return by;
}

/** Links written for readers outside the site (README, doc comments) point here; on the site they are local. */
const SITE = "https://topolab.ai/ot/docs/";

export function remarkCitations({ bibliography }) {
  const entries = loadBibliography(bibliography);
  const citing = citingPages(bibliography.replace(/\/references\.md$/, ""));
  return () => (tree, file) => {
    const path = String(file.path ?? file.history?.[0] ?? "");
    if (path.endsWith("/references.md")) {
      const slugger = new GithubSlugger();
      visit(tree, "heading", (node) => {
        const text = node.children.map((c) => c.value ?? "").join("");
        const slug = slugger.slug(text);
        const entry = node.depth === 3 ? entries.get(slug) : undefined;
        if (!entry) return;
        node.data = { ...node.data, hProperties: { ...node.data?.hProperties, id: slug } };
        node.children.unshift({ type: "text", value: `[${entry.n}] ` });
        node.cite = slug;
      });
      // After each entry, "Cited in:" and the pages that cite it.
      const kids = tree.children;
      for (let i = kids.length - 1; i >= 0; i--) {
        const slug = kids[i].cite;
        if (!slug) continue;
        delete kids[i].cite;
        let end = i + 1;
        while (end < kids.length && kids[end].type !== "heading") end++;
        const pages = citing.get(slug) ?? [];
        if (pages.length === 0) continue;
        const children = [{ type: "text", value: "Cited in: " }];
        pages.forEach((pg, k) => {
          if (k > 0) children.push({ type: "text", value: ", " });
          children.push({ type: "link", url: pg.url, children: [{ type: "text", value: pg.title }] });
        });
        children.push({ type: "text", value: "." });
        kids.splice(end, 0, { type: "paragraph", data: { hProperties: { className: ["cited-in"] } }, children });
      }
      return;
    }
    visit(tree, "link", (node) => {
      if (node.url.startsWith(SITE)) node.url = node.url.slice(SITE.length - 1);
    });
    visit(tree, "text", (node, index, parent) => {
      if (!parent || index === undefined || !CITE.test(node.value)) return;
      CITE.lastIndex = 0;
      const out = [];
      let last = 0;
      for (const m of node.value.matchAll(CITE)) {
        if (m.index > last) out.push({ type: "text", value: node.value.slice(last, m.index) });
        const slugs = m[1].split(";").map((s) => s.trim().replace(/^@/, ""));
        out.push({ type: "text", value: "[" });
        slugs.forEach((slug, k) => {
          const entry = entries.get(slug);
          if (!entry) throw new Error(`${path}: no reference "${slug}" on the References page`);
          if (k > 0) out.push({ type: "text", value: ", " });
          out.push({
            type: "link",
            url: `/references/#${slug}`,
            title: entry.line,
            data: { hProperties: { className: ["cite"] } },
            children: [{ type: "text", value: String(entry.n) }],
          });
        });
        if (m[2]) out.push({ type: "text", value: `, ${m[2].trim()}` });
        out.push({ type: "text", value: "]" });
        last = m.index + m[0].length;
      }
      if (last < node.value.length) out.push({ type: "text", value: node.value.slice(last) });
      parent.children.splice(index, 1, ...out);
      return [SKIP, index + out.length];
    });
  };
}
