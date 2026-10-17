import { readFileSync, writeFileSync } from "node:fs";
import { execute, compare, fixtureRoot } from "../../../../packages/ot-wasm/test/upstream_cases.mjs";

const mismatches = [];
for (const name of ["pot", "scipy", "lemon", "ott"]) {
  const base = new URL(`${name}/`, fixtureRoot);
  const manifest = JSON.parse(readFileSync(new URL("MANIFEST.json", base), "utf8"));
  for (const entry of manifest.cases) {
    const c = JSON.parse(readFileSync(new URL(entry.file, base), "utf8"));
    let ours;
    try {
      ours = execute(c);
      compare(c, ours, entry);
    } catch (error) {
      mismatches.push({ package: name, id: c.id, error: error.message, ours });
      console.log(`${name}/${c.id}: ${error.message}`);
    }
  }
}
writeFileSync(new URL("./comparison.json", import.meta.url), `${JSON.stringify(mismatches)}\n`);
console.log(`${mismatches.length} mismatches`);
