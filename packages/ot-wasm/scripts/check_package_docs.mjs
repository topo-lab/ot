// The npm tarball must carry LICENSE, THIRD_PARTY_LICENSES.md, CHANGELOG.md and
// the docs the package's README links to, and `npm pack --ignore-scripts` only
// sees files that physically sit in this directory. The repo-root files are the
// source of truth; the copies here must be byte-identical. Two files exist only
// in this directory: README.md, the manual of the TypeScript package (the
// repo-root README.md is the repository's front page, for the three packages),
// and README.npm.md, the short README that the published archive carries as its
// README.md (scripts/prepare-publication.mjs, which also leaves docs/*.md out
// of the archive).
//   node scripts/check_package_docs.mjs          fail if a copy is missing or differs
//   node scripts/check_package_docs.mjs --write  refresh the copies from the repo root
import { readFileSync, copyFileSync, existsSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";

const FILES = ["LICENSE", "THIRD_PARTY_LICENSES.md", "CHANGELOG.md", "docs/NUMERICAL_CONTRACTS.md", "docs/FIT_ESTIMATES.md"];
const write = process.argv.includes("--write");
let bad = 0;
for (const f of FILES) {
  const root = fileURLToPath(new URL(`../../../${f}`, import.meta.url));
  const copy = fileURLToPath(new URL(`../${f}`, import.meta.url));
  if (write) { mkdirSync(dirname(copy), { recursive: true }); copyFileSync(root, copy); console.log(`synced ${f}`); continue; }
  if (!existsSync(copy)) { console.error(`packages/ot-wasm/${f} is missing (run: npm run sync:docs)`); bad++; continue; }
  if (!readFileSync(root).equals(readFileSync(copy))) { console.error(`packages/ot-wasm/${f} differs from the repo-root ${f} (run: npm run sync:docs)`); bad++; }
}
if (bad) process.exit(1);
if (!write) console.log(`package docs in sync: ${FILES.join(", ")}`);
