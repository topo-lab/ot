import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

function htmlFiles(dir, out = []) {
  for (const name of readdirSync(dir)) {
    const file = path.join(dir, name);
    if (statSync(file).isDirectory()) htmlFiles(file, out);
    else if (name.endsWith(".html")) out.push(file);
  }
  return out;
}

/**
 * The skip link targets `<main>`. Starlight does not put an id on that element,
 * and the page component is not ours to fork. Stamp the target onto the built HTML.
 */
export function mainSkipTarget() {
  return {
    name: "main-skip-target",
    hooks: {
      "astro:build:done": ({ dir }) => {
        const root = fileURLToPath(dir);
        for (const file of htmlFiles(root)) {
          const html = readFileSync(file, "utf8");
          const next = html.replace(
            /<main(?![^>]*\bid=)([^>]*)>/,
            '<main id="main-content" tabindex="-1"$1>',
          );
          if (next !== html) writeFileSync(file, next);
        }
      },
    },
  };
}
