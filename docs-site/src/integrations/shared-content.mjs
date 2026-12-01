/**
 * Reads the docs content (content/, or $OT_DOCS_CONTENT) into this project at build and dev time:
 *
 *   <shared>/**\/*.{md,mdx}  → src/content/docs/   (Starlight's docs collection; `_` files are not pages)
 *
 *   <repository>/CHANGELOG.md → src/content/docs/changelog.md (the Changelog page, `changelogPage`)
 *
 * The destination is gitignored: nothing is edited here. In `astro dev` the shared folder is watched and
 * changed files are copied again, so Astro's own watcher picks them up.
 */
import {
  cpSync,
  readFileSync,
  writeFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  rmSync,
  watch,
} from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const isPage = (name) => /\.(md|mdx)$/.test(name) && !name.startsWith("_");

function syncPages(from, to) {
  mkdirSync(to, { recursive: true });
  for (const name of readdirSync(to))
    rmSync(path.join(to, name), { recursive: true, force: true });
  cpSync(from, to, {
    recursive: true,
    filter: (src) => {
      const name = path.basename(src);
      if (src === from) return true;
      if (name.startsWith("_") || name.startsWith(".")) return false;
      return isPage(name) || !/\.[a-z]+$/i.test(name); // directories and pages only
    },
  });
}

/**
 * The Changelog page from the repository's CHANGELOG.md, its one source: the file's text after its `#` title,
 * under the page's frontmatter.
 */
export function changelogPage(markdown) {
  const body = markdown.replace(/^# [^\n]*\n+/, "");
  return `---\ntitle: Changelog\ndescription: The changes of each release of the npm package, the Python package and the Rust crate, from the repository's CHANGELOG.md.\n---\n\n${body}`;
}

export function sharedContent({ from, changelog }) {
  return {
    name: "ot-shared-content",
    hooks: {
      "astro:config:setup": ({ config, command, logger }) => {
        const root = fileURLToPath(config.root);
        if (!existsSync(path.join(from, "nav.json")))
          throw new Error(
            `OT_DOCS_CONTENT=${from} is not the shared docs content (no nav.json)`,
          );
        const pages = path.join(root, "src/content/docs");
        syncPages(from, pages);
        if (changelog) writeFileSync(path.join(pages, "changelog.md"), changelogPage(readFileSync(changelog, "utf8")));
        logger.info(`shared content from ${from}`);
        if (command === "dev") {
          watch(from, { recursive: true }, (_event, rel) => {
            if (
              !rel ||
              !isPage(path.basename(rel)) ||
              rel.split(path.sep).some((p) => p.startsWith("_"))
            )
              return;
            const src = path.join(from, rel);
            const dest = path.join(pages, rel);
            if (existsSync(src)) {
              mkdirSync(path.dirname(dest), { recursive: true });
              cpSync(src, dest);
            } else rmSync(dest, { force: true });
          });
        }
      },
    },
  };
}
