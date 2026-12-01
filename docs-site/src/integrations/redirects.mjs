/**
 * The pages that moved, written into the build as small HTML pages at their old paths: the separate references
 * (TypeDoc's pages under api/js/, the Python page api/python/) now land on their entry of the one API reference,
 * and the getting-started pages of Python and Rust on the one Getting started in that language (`?lang=`).
 * Each page loads public/redirect.js, which keeps the fragment the reader came with (a meta refresh drops it),
 * and has a meta refresh and a link for a browser without scripts. They are not pages of the site: not in the
 * sitemap, not in the search index.
 *
 * `moves` maps an old path below the base ("python/getting-started/") to its new path ("getting-started/?lang=python").
 */
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const escape = (s) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");

/** The HTML of a moved page whose new address is `to` (an absolute path). */
export function redirectPage(to, base) {
  const t = escape(to);
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved</title>
<meta name="robots" content="noindex">
<link rel="canonical" href="https://topolab.ai${t}">
<script src="${escape(base)}redirect.js" data-to="${t}"></script>
<meta http-equiv="refresh" content="0;url=${t}">
</head>
<body><p>This page moved to <a href="${t}">${t}</a>.</p></body>
</html>
`;
}

export function redirects({ moves, base }) {
  return {
    name: "docs-redirects",
    hooks: {
      "astro:build:done": ({ dir }) => {
        const root = fileURLToPath(dir);
        for (const [from, to] of Object.entries(moves)) {
          const file = path.join(root, from, "index.html");
          mkdirSync(path.dirname(file), { recursive: true });
          writeFileSync(file, redirectPage(`${base}${to}`, base));
        }
      },
    },
  };
}
