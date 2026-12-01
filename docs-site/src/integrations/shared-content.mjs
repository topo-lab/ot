/**
 * Reads the docs content (content/, or $OT_DOCS_CONTENT) into this project at build and dev time:
 *
 *   <shared>/**\/*.{md,mdx}  → src/content/docs/   (Starlight's docs collection; `_` files are not pages)
 *   <shared>/_typedoc/       → .typedoc/           (TypeDoc's entry points, resolved against this project's
 *                                                   node_modules, so the API is this project's package)
 *
 * Both destinations are gitignored: nothing is edited here. starlight-typedoc writes src/content/docs/api/js/,
 * which this sync leaves alone; the content's own pages under api/ (api/python.md) are copied beside it. In
 * `astro dev` the shared folder is watched and changed files are copied again, so Astro's own watcher picks
 * them up.
 */
import {
  cpSync,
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
    if (name !== "api")
      rmSync(path.join(to, name), { recursive: true, force: true });
  // api/js/ is TypeDoc's; the other pages under api/ come from the shared content.
  const api = path.join(to, "api");
  if (existsSync(api))
    for (const name of readdirSync(api))
      if (name !== "js")
        rmSync(path.join(api, name), { recursive: true, force: true });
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

export function sharedContent({ from }) {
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
        const typedoc = path.join(root, ".typedoc");
        syncPages(from, pages);
        rmSync(typedoc, { recursive: true, force: true });
        cpSync(path.join(from, "_typedoc"), typedoc, { recursive: true });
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
