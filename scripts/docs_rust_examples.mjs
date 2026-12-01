// Every ```rust block of the docs site (docs-site/content/) compiles and runs against the crate at
// this commit (crates/ot-core, topolab-ot on crates.io), and prints what its comments say.
//
//   node scripts/docs_rust_examples.mjs
//
// Each block is a whole program (it has `fn main`). The blocks become the binaries of one temporary
// crate with a path dependency on crates/ot-core, built once with `cargo build --release --offline`
// under the toolchain that rust-toolchain.toml pins (RUSTUP_TOOLCHAIN, as the temporary crate lies
// outside the repository). The crate's dependencies are path crates of this repository only, so the
// build needs no registry. Every line with a `println!` ends in `// <text>`, and prints exactly <text>,
// one line, in order; a block prints nothing else. Exits non-zero on the first block that fails.
//
// One more binary uses every crate item that the API reference names (docs-site/content/_reference/rust.json),
// so a renamed or removed item fails here as well as in the reference's generator.
import { spawnSync } from "node:child_process";
import { mkdtempSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const CONTENT = path.join(ROOT, "docs-site/content");
const CRATE = path.join(ROOT, "crates/ot-core");
const REFERENCE = path.join(CONTENT, "_reference/rust.json");

/** A program that names every item of rust.json: a `use` of each, a value of each method (which `use` cannot import). */
export function referenceProgram(reference) {
  const items = new Set();
  for (const f of Object.values(reference.functions)) for (const i of f.items) items.add(i);
  for (const r of Object.values(reference.results)) for (const i of [r.item, r.also]) if (i) items.add(i);
  for (const o of reference.only) items.add(o.item);
  const uses = [];
  const values = [];
  [...items].sort().forEach((item, k) => {
    const parts = item.split("::");
    const isMethod = parts.length === 3 && /^[A-Z]/.test(parts[1]) && /^[a-z]/.test(parts[2]);
    if (isMethod) values.push(`    let _ = topolab_ot::${item};`);
    else uses.push(`#[allow(unused_imports)]\nuse topolab_ot::${item} as Item${k};`);
  });
  return `${uses.join("\n")}\n\nfn main() {\n${values.join("\n")}\n}`;
}

/** The generated API reference holds signatures, not programs; its items are checked by `referenceProgram`. */
const GENERATED = new Set(["api/index.mdx"]);

/** The pages of the docs content: .md and .mdx files, without `_` files and folders. */
function pages(dir) {
  return readdirSync(dir, { withFileTypes: true })
    .sort((a, b) => a.name.localeCompare(b.name))
    .flatMap((e) => {
      if (e.name.startsWith("_") || e.name.startsWith(".")) return [];
      const p = path.join(dir, e.name);
      if (e.isDirectory()) return pages(p);
      return /\.mdx?$/.test(e.name) ? [p] : [];
    });
}

/** The ```rust blocks of a page, with their first line number. */
export function rustBlocks(text) {
  const lines = text.split("\n");
  const out = [];
  for (let i = 0; i < lines.length; i++) {
    const fence = /^```(\S*)/.exec(lines[i]);
    if (!fence) continue;
    let j = i + 1;
    while (j < lines.length && lines[j] !== "```") j++;
    if (fence[1] === "rust") out.push({ line: i + 2, code: lines.slice(i + 1, j).join("\n") });
    i = j;
  }
  return out;
}

/** What each println! line says it prints: the text after `// ` on that line. */
export function expectedOutput(code) {
  return code
    .split("\n")
    .filter((l) => l.includes("println!("))
    .map((l) => {
      const at = l.indexOf(" // ", l.indexOf("println!("));
      if (at === -1) throw new Error(`a println! without a comment of what it prints: ${l.trim()}`);
      return l.slice(at + 4);
    });
}

function toolchain() {
  const toml = readFileSync(path.join(ROOT, "rust-toolchain.toml"), "utf8");
  const m = /^channel\s*=\s*"([^"]+)"/m.exec(toml);
  if (!m) throw new Error("cannot read the channel from rust-toolchain.toml");
  return m[1];
}

function main() {
  const blocks = pages(CONTENT)
    .filter((file) => !GENERATED.has(path.relative(CONTENT, file).split(path.sep).join("/")))
    .flatMap((file) =>
    rustBlocks(readFileSync(file, "utf8")).map((b) => ({ ...b, file: path.relative(CONTENT, file) })),
  );
  if (blocks.length === 0) throw new Error("no ```rust blocks in docs-site/content");
  blocks.push({ file: "_reference/rust.json", line: 1, code: referenceProgram(JSON.parse(readFileSync(REFERENCE, "utf8"))) });
  const work = mkdtempSync(path.join(tmpdir(), "ot-docs-rust-"));
  try {
    mkdirSync(path.join(work, "src/bin"), { recursive: true });
    writeFileSync(
      path.join(work, "Cargo.toml"),
      [
        "[package]",
        'name = "ot-docs-examples"',
        'version = "0.0.0"',
        'edition = "2021"',
        "publish = false",
        "",
        "[dependencies]",
        `topolab-ot = { path = ${JSON.stringify(CRATE)} }`,
        "",
        "# its own workspace, outside the repository's",
        "[workspace]",
        "",
      ].join("\n"),
    );
    blocks.forEach((b, k) => {
      if (!/\bfn main\s*\(/.test(b.code)) throw new Error(`${b.file} line ${b.line}: a block needs fn main`);
      writeFileSync(path.join(work, `src/bin/block${k}.rs`), `// ${b.file} line ${b.line}\n${b.code}\n`);
    });
    const env = { ...process.env, RUSTUP_TOOLCHAIN: toolchain(), CARGO_TARGET_DIR: path.join(work, "target") };
    const build = spawnSync("cargo", ["build", "--release", "--offline", "--bins", "--quiet"], {
      cwd: work,
      env,
      stdio: "inherit",
    });
    if (build.status !== 0) throw new Error("the docs' Rust blocks do not compile");
    blocks.forEach((b, k) => {
      const run = spawnSync(path.join(work, "target/release", `block${k}`), [], { encoding: "utf8" });
      const where = `${b.file} line ${b.line}`;
      if (run.status !== 0) throw new Error(`${where}: exit ${run.status}\n${run.stderr}`);
      const printed = run.stdout.split("\n");
      if (printed.at(-1) === "") printed.pop();
      const expected = expectedOutput(b.code);
      if (JSON.stringify(printed) !== JSON.stringify(expected))
        throw new Error(`${where}: printed\n${printed.join("\n")}\nthe comments say\n${expected.join("\n")}`);
      console.log(`ok ${where}`);
    });
    console.log(`docs Rust examples: ${blocks.length - 1} blocks compiled and ran, and the API reference's crate items exist (${env.RUSTUP_TOOLCHAIN})`);
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    main();
  } catch (error) {
    console.error(`docs Rust examples: ${error instanceof Error ? error.message : String(error)}`);
    process.exitCode = 1;
  }
}
