// Fail when a built artifact names a local path: a home directory, a temporary
// directory, a Windows drive, or a cargo or rustup directory. Panic locations
// carry source paths into the wasm; scripts/build_wasm.sh remaps them, and this
// check proves that it did.
//   node scripts/check_wasm_paths.mjs <file or directory>...
// Directories are scanned recursively; every file is read as bytes.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";

const PATTERNS = ["/Users/", "/home/", "/private/", "C:\\", "c:\\", ".cargo/registry", ".cargo/git", ".rustup/"];

const targets = process.argv.slice(2);
if (targets.length === 0) {
  console.error("usage: node scripts/check_wasm_paths.mjs <file or directory>...");
  process.exit(2);
}

function files(p) {
  if (!statSync(p).isDirectory()) return [p];
  return readdirSync(p).sort().flatMap((name) => files(join(p, name)));
}

// The printable run around a match, so the report shows the whole path.
function context(text, at) {
  const printable = (c) => c >= 0x20 && c < 0x7f;
  let s = at;
  let e = at;
  while (s > 0 && printable(text.charCodeAt(s - 1)) && at - s < 200) s--;
  while (e < text.length && printable(text.charCodeAt(e)) && e - at < 200) e++;
  return text.slice(s, e);
}

let bad = 0;
let scanned = 0;
for (const target of targets) {
  for (const f of files(target)) {
    const text = readFileSync(f).toString("latin1");
    scanned++;
    for (const p of PATTERNS) {
      for (let at = text.indexOf(p); at !== -1; at = text.indexOf(p, at + p.length)) {
        console.error(`${f}: contains ${JSON.stringify(p)}: ${context(text, at)}`);
        bad++;
      }
    }
  }
}
if (bad) {
  console.error(`${bad} local path(s) found; see scripts/build_wasm.sh for the remapping`);
  process.exit(1);
}
console.log(`no local paths in ${scanned} file(s) under ${targets.join(", ")}`);
