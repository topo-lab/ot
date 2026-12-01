// The API reference page (content/api/index.md): one entry per function and type of the three packages, written
// in each language on its own.
//
//   node scripts/api-reference.mjs          # write content/api/index.md
//   node scripts/api-reference.mjs --check  # exit 1 when the committed page differs, or the sources disagree
//
// Three sources, read as they are:
//   - TypeScript: the declarations of the installed @topolab/ot (node_modules, the vendored tarball): signatures,
//     doc comments, option interfaces and the defaults their comments state ("Default 10000.");
//   - Python: content/_reference/python.json, which python/scripts/api_reference.py writes from the installed
//     topolab_ot (signatures, defaults, docstrings);
//   - Rust: content/_reference/rust.json, which names the crate's items for each npm function and the Rust name of
//     each parameter and field (and, as `error`, the error type of a function whose `Result` the source does not
//     name plainly; otherwise the `Result`'s, else `OtError`); the signatures, fields, defaults and rustdoc are
//     read from crates/ot-core/src.
//
// With a language chosen, an entry shows that language only (see "the page" below). `problems()` lists every
// disagreement between the packages (a function, a parameter, a default or a result field that one has and
// another lacks, other than the differences declared below); the test (test/unit/api-reference.test.ts) fails on
// any, and on a committed page that is not what this produces.
import { readFileSync, writeFileSync } from "node:fs";
import GithubSlugger from "github-slugger";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SITE = path.resolve(HERE, "..");
const CONTENT = path.join(SITE, "content");
const PAGE = path.join(CONTENT, "api/index.md");
const PKG = path.join(SITE, "node_modules/@topolab/ot/dist");
const CRATE_SRC = path.resolve(SITE, "../crates/ot-core/src");
const DOCS_RS = "https://docs.rs/topolab-ot/latest/topolab_ot";
const DOCS_URL = "https://topolab.ai/ot/docs/";

// ---------------------------------------------------------------- the declared differences

/** npm functions and classes with no counterpart in Python or Rust, and why. */
const NPM_ONLY = {
  load: "There is no WebAssembly module to load.",
  unload: "There is no WebAssembly module to load.",
  isLoaded: "There is no WebAssembly module to load.",
  pointCloud: "A point cloud is an `(n, d)` array in Python and a row-major slice with its dimension `d` in Rust.",
  GpuSinkhorn: "It runs on WebGPU.",
  GpuMatmul: "It runs on WebGPU.",
  GpuMatrix: "It runs on WebGPU.",
};
/** npm functions the crate has no item for (but Python has). */
const NOT_IN_CRATE = { version: "The crate's version is its Cargo version." };
/** Python names with no npm counterpart. */
const PYTHON_ONLY = { __version__: "The version of the package, the value `version()` returns." };
/** Parameters of an npm function that the Python function does not take, with what stands for them. */
const NPM_ONLY_PARAMS = {
  barycenter: {
    n: "The number of support points: `hists` holds `k` histograms of `n` bins, row-major.",
  },
};
/** The JavaScript error of each Python exception of a docstring's Raises. */
const JS_ERROR = { ValueError: "`RangeError`", TypeError: "`TypeError`", RuntimeError: "`Error`", MemoryError: "`RangeError`" };

// ---------------------------------------------------------------- names

/** The Python spelling of an npm name: `maxIter` → `max_iter`, `wasserstein1d` → `wasserstein_1d`; `M`, `MXY`, `C1` stay. */
export function snake(name) {
  if (/^[A-Z0-9]+$/.test(name)) return name;
  return name
    .replace(/([a-z])([0-9])/g, "$1_$2")
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .toLowerCase();
}


// ---------------------------------------------------------------- TypeScript

function tsFile(rel) {
  const file = path.join(PKG, rel);
  return ts.createSourceFile(file, readFileSync(file, "utf8"), ts.ScriptTarget.Latest, true);
}

/** The text of a node's doc comment, without the comment markers and tags; null when it has none. */
function docText(node) {
  const docs = node.jsDoc ?? [];
  if (docs.length === 0) return null;
  const raw = docs[docs.length - 1].getText();
  return raw
    .replace(/^\/\*\*\s?/, "")
    .replace(/\s*\*\/$/, "")
    .split("\n")
    .map((l) => l.replace(/^\s*\* ?/, ""))
    .join("\n")
    .trim();
}
const isInternal = (node) => /@internal\b/.test(docText(node) ?? "");
/** The comment without its `@` tags. */
const stripTags = (text) => (text ?? "").replace(/^@\w+.*$/gm, "").trim();

/** Every declaration of the package's public modules. */
function readTypeScript() {
  const files = {
    index: tsFile("src/index.d.ts"),
    load: tsFile("src/load.d.ts"),
    check: tsFile("src/check.d.ts"),
    memory: tsFile("src/memory.d.ts"),
    experimental: tsFile("src/experimental.d.ts"),
    sinkhorn: tsFile("gpu/sinkhorn.d.ts"),
    matmul: tsFile("gpu/matmul.d.ts"),
  };
  const functions = new Map();
  const interfaces = new Map();
  const aliases = new Map();
  const classes = new Map();
  for (const sf of Object.values(files)) {
    for (const st of sf.statements) {
      if (ts.isFunctionDeclaration(st) && st.name && !isInternal(st)) {
        functions.set(st.name.text, {
          name: st.name.text,
          params: st.parameters.map((p) => ({ name: p.name.getText(), type: p.type?.getText() ?? "unknown", optional: !!p.questionToken })),
          returns: st.type?.getText() ?? "void",
          signature: `function ${st.getText().replace(/^export declare function /, "").replace(/;$/, "")}`,
          doc: stripTags(docText(st)),
        });
      } else if (ts.isInterfaceDeclaration(st)) {
        interfaces.set(st.name.text, {
          name: st.name.text,
          extends: (st.heritageClauses ?? []).flatMap((h) => h.types.map((t) => t.getText())),
          props: st.members
            .filter((m) => ts.isPropertySignature(m) && !isInternal(m))
            .map((m) => ({ name: m.name.getText(), type: m.type?.getText() ?? "unknown", optional: !!m.questionToken, doc: stripTags(docText(m)) })),
          doc: stripTags(docText(st)),
          text: st.getText(),
        });
      } else if (ts.isTypeAliasDeclaration(st) && st.modifiers?.some((m) => m.kind === ts.SyntaxKind.ExportKeyword)) {
        aliases.set(st.name.text, { name: st.name.text, text: st.getText().replace(/^export /, ""), doc: stripTags(docText(st)) });
      } else if (ts.isClassDeclaration(st) && st.name) {
        const members = [];
        for (const m of st.members) {
          const priv = m.modifiers?.some((x) => x.kind === ts.SyntaxKind.PrivateKeyword);
          if (priv || isInternal(m) || ts.isConstructorDeclaration(m)) continue;
          if (!m.name || ts.isComputedPropertyName(m.name)) continue;
          const isStatic = !!m.modifiers?.some((x) => x.kind === ts.SyntaxKind.StaticKeyword);
          const text = m
            .getText()
            .replace(/\/\*\*[\s\S]*?\*\/\s*/g, "")
            .replace(/;$/, "")
            .replace(/\s+/g, " ");
          members.push({ name: m.name.getText(), static: isStatic, text, doc: stripTags(docText(m)), method: ts.isMethodDeclaration(m) });
        }
        classes.set(st.name.text, { name: st.name.text, doc: stripTags(docText(st)), members });
      }
    }
  }
  const exportsOf = (sf) =>
    sf.statements.flatMap((st) => {
      if (ts.isExportDeclaration(st) && st.exportClause && ts.isNamedExports(st.exportClause))
        return st.exportClause.elements.map((e) => e.name.text);
      const exported = st.modifiers?.some((m) => m.kind === ts.SyntaxKind.ExportKeyword);
      return exported && st.name ? [st.name.text] : [];
    });
  return { functions, interfaces, aliases, classes, root: exportsOf(files.index), experimental: exportsOf(files.experimental) };
}

/** The properties of an interface with those it extends; a property of the interface itself wins. */
function allProps(js, name) {
  const it = js.interfaces.get(name);
  if (!it) return [];
  const own = new Map(it.props.map((p) => [p.name, p]));
  const inherited = it.extends.flatMap((e) => allProps(js, e)).filter((p) => !own.has(p.name));
  return [...inherited, ...it.props];
}

/** The default a doc comment states, as a JS literal ("10000", "true", "\"log\"", "Infinity"), or null. */
export function statedDefault(doc) {
  const text = doc.replace(/\s+/g, " ");
  // `"log"` (stabilised, default) / `"sqeuclidean"` (default)
  let m = /`([^`]+)` \((?:[^()]*, )?default\)/.exec(text);
  if (m) return m[1];
  // Default 10000. / Default `false` / (default `true`; …) / (default 1e-9)
  m = /\b[Dd]efault:? (`[^`]+`|-?[0-9][0-9.e+-]*\b)/.exec(text);
  if (m) return m[1].replace(/`/g, "");
  // 0 (default): …
  m = /(\S+) \(default\)/.exec(text);
  if (m) return m[1].replace(/`/g, "");
  return null;
}

/** A JS literal as a value to compare with Python's and Rust's. */
function jsValue(literal) {
  if (literal === null) return { type: "none" };
  if (literal === "true" || literal === "false") return { type: "bool", value: literal === "true" };
  if (literal === "Infinity") return { type: "number", value: "inf" };
  if (/^".*"$/.test(literal)) return { type: "string", value: literal.slice(1, -1) };
  if (/^-?[0-9][0-9.e+-]*$/.test(literal) && Number.isFinite(Number(literal))) return { type: "number", value: Number(literal) };
  return { type: "text", value: literal };
}
const sameValue = (x, y) => x.type === y.type && x.value === y.value;
const showValue = (v) => (v.type === "none" ? "none" : JSON.stringify(v.value));

// ---------------------------------------------------------------- Rust

const rustFiles = new Map();
function rustSource(module) {
  const rel = module === "" ? "lib.rs" : `${module}.rs`;
  if (!rustFiles.has(rel)) rustFiles.set(rel, readFileSync(path.join(CRATE_SRC, rel), "utf8"));
  return rustFiles.get(rel);
}
/** Where a root re-export of lib.rs is defined. */
const ROOT_ITEMS = { OtError: "error", check_reg: "kernel", matrix_len: "util" };

/** The text from `start` to the matching close of the bracket at `open`. */
function balanced(src, open) {
  const pairs = { "(": ")", "{": "}", "<": ">" };
  const close = pairs[src[open]];
  let depth = 0;
  for (let i = open; i < src.length; i++) {
    if (src[i] === src[open]) depth++;
    else if (src[i] === close && --depth === 0) return i;
  }
  throw new Error(`unbalanced ${src[open]} at ${open}`);
}

/** The `///` lines right above the line that starts at `at` (attributes skipped), without their markers. */
function docAbove(src, at) {
  const lines = src.slice(0, at).split("\n");
  lines.pop();
  const doc = [];
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].trim();
    if (line.startsWith("///")) doc.unshift(line.replace(/^\/\/\/ ?/, ""));
    else if (line.startsWith("#[") || (doc.length === 0 && line === "")) continue;
    else if (/^[\])]*,?$/.test(line) && line) continue;
    else break;
  }
  return doc.join("\n");
}

/** Rustdoc Markdown as the site's: intra-doc links as code, links to crate paths as their text. */
export function fromRustdoc(md) {
  return md
    .replace(/\[(`[^`]+`)\]\((?!https?:)[^)]*\)/g, "$1")
    .replace(/\[(`[^`]+`)\](?!\()/g, "$1")
    .replace(/\[([^\]`]+)\]\((?!https?:)[^)]*\)/g, "$1")
    .trim();
}

/** The summary (the first paragraph) and the `# Errors` section of a doc comment, each on one line. */
function docSections(doc) {
  const summary = fromRustdoc(doc.split(/\n\s*\n/)[0] ?? "").replace(/\s*\n\s*/g, " ");
  const at = doc.search(/^# Errors\s*$/m);
  let errors = "";
  if (at >= 0) {
    const rest = doc.slice(at).split("\n").slice(1).join("\n");
    const end = rest.search(/^# /m);
    errors = fromRustdoc(end >= 0 ? rest.slice(0, end) : rest).replace(/\s*\n\s*/g, " ");
  }
  return { summary, errors };
}

/**
 * A crate item by its path below topolab_ot (`sinkhorn::sinkhorn`, `sinkhorn::SinkhornResult::plan`, `OtError`):
 * its kind, its declaration as the source writes it (a signature, a struct, an enum's first line), its fields and
 * arguments, the defaults of an options struct, its page on docs.rs, and its rustdoc summary and `# Errors`.
 * @returns {any}
 */
export function rustItem(itemPath) {
  const parts = itemPath.split("::");
  let module;
  let owner = null;
  let name;
  if (parts.length === 1) {
    module = ROOT_ITEMS[parts[0]];
    if (!module) throw new Error(`no root item ${itemPath}`);
    name = parts[0];
  } else if (parts.length === 2) [module, name] = parts;
  else [module, owner, name] = parts;
  const src = rustSource(module);
  const publicModule = !["kernel", "util"].includes(module);
  const base = publicModule ? `${DOCS_RS}/${module}` : DOCS_RS;
  if (owner) {
    const impl = new RegExp(`\\nimpl ${owner} \\{`).exec(src);
    if (!impl) throw new Error(`no impl ${owner} in ${module}.rs`);
    const body = src.slice(impl.index, balanced(src, src.indexOf("{", impl.index + 1)));
    const fn = new RegExp(`\\n    pub fn ${name}\\b`).exec(body);
    if (!fn) throw new Error(`no method ${itemPath}`);
    const at = fn.index + 1;
    const sig = body.slice(at, body.indexOf(" {", balanced(body, body.indexOf("(", at)))).trim();
    return { kind: "method", path: itemPath, decl: dedent(sig), args: argNames(sig), url: `${base}/struct.${owner}.html#method.${name}`, ...docSections(docAbove(body, at + 4)) };
  }
  const fn = new RegExp(`\\npub fn ${name}\\b`).exec(src);
  if (fn) {
    const at = fn.index + 1;
    const end = src.indexOf(" {", balanced(src, src.indexOf("(", at)));
    const sig = src.slice(at, end).trim();
    return { kind: "fn", path: itemPath, decl: sig, args: argNames(sig), url: `${base}/fn.${name}.html`, ...docSections(docAbove(src, at)) };
  }
  const st = new RegExp(`\\npub struct ${name}\\b`).exec(src);
  if (st) {
    const open = src.indexOf("{", st.index);
    const body = src.slice(open + 1, balanced(src, open));
    const fields = [...body.matchAll(/^(\s*)pub ([a-z_0-9]+): ([^\n]+),$/gm)].map((m) => ({
      name: m[2],
      type: m[3],
      doc: fromRustdoc(docAbove(body, m.index + m[1].length)).replace(/\s*\n\s*/g, " "),
    }));
    const decl = `pub struct ${src.slice(st.index + 12, open).trim()} {\n${fields.map((f) => `    pub ${f.name}: ${f.type},`).join("\n")}\n}`;
    return { kind: "struct", path: itemPath, decl, fields, defaults: rustDefaults(src, name, fields), url: `${base}/struct.${name}.html`, ...docSections(docAbove(src, st.index + 1)) };
  }
  const en = new RegExp(`\\npub enum ${name}\\b`).exec(src);
  if (en) {
    const open = src.indexOf("{", en.index);
    const body = src.slice(open + 1, balanced(src, open));
    const variants = [...body.matchAll(/^    ([A-Z][A-Za-z0-9]*)/gm)].map((m) => m[1]);
    return { kind: "enum", path: itemPath, decl: `pub enum ${name} { ${variants.join(", ")} }`, variants, url: `${base}/enum.${name}.html`, ...docSections(docAbove(src, en.index + 1)) };
  }
  throw new Error(`no item ${itemPath} in crates/ot-core/src/${module}.rs`);
}

function dedent(text) {
  const lines = text.split("\n");
  const indent = Math.min(...lines.slice(1).filter((l) => l.trim()).map((l) => /^ */.exec(l)[0].length), Infinity);
  if (!Number.isFinite(indent) || indent <= 4) return text.replace(/^    /gm, (m, off) => (off === 0 ? m : ""));
  return [lines[0], ...lines.slice(1).map((l) => l.slice(indent - 4))].join("\n");
}

function argNames(sig) {
  const open = sig.indexOf("(");
  const inner = sig.slice(open + 1, balanced(sig, open));
  return [...inner.matchAll(/(?:^|,)\s*(?:&?(?:mut )?self|([a-z_][a-z0-9_]*):)/g)].map((m) => m[1]).filter(Boolean);
}

/** The values of `impl Default for NAME`, or of `#[derive(Default)]` for the field types. */
function rustDefaults(src, name, fields) {
  const impl = new RegExp(`\\nimpl Default for ${name} \\{`).exec(src);
  const out = {};
  if (impl) {
    const body = src.slice(impl.index, balanced(src, src.indexOf("{", impl.index + 1)));
    for (const m of body.matchAll(/^\s+([a-z_0-9]+): ([^\n]+),$/gm)) out[m[1]] = m[2];
    return out;
  }
  const derive = src.slice(Math.max(0, src.lastIndexOf("#[derive", src.indexOf(`pub struct ${name}`))), src.indexOf(`pub struct ${name}`));
  if (!/\bDefault\b/.test(derive)) return null;
  for (const f of fields) out[f.name] = f.type === "bool" ? "false" : /^Option</.test(f.type) ? "None" : /^(usize|u32|u64|i64|f64)$/.test(f.type) ? "0" : null;
  return out;
}

/** A Rust literal as a value to compare with npm's: `10_000` → 10000, `Some(0.5)` → 0.5, `Method::Log` → "log". */
function rustValue(literal) {
  if (literal === "true" || literal === "false") return { type: "bool", value: literal === "true" };
  if (literal === "None") return { type: "none" };
  const some = /^Some\((.*)\)$/.exec(literal);
  if (some) return rustValue(some[1]);
  const variant = /^[A-Z][A-Za-z]*::([A-Z][A-Za-z]*)$/.exec(literal);
  if (variant) return { type: "string", value: variant[1].toLowerCase() };
  if (literal === "f64::INFINITY") return { type: "number", value: "inf" };
  const n = Number(literal.replace(/_/g, ""));
  if (Number.isFinite(n)) return { type: "number", value: n };
  return { type: "text", value: literal };
}

// ---------------------------------------------------------------- Markdown

/** Escapes what MDX would read as JSX or an expression, outside code spans; `|` too in a table cell. */
function mdx(text, cell = false) {
  return text
    .split(/(`[^`]*`)/)
    .map((part, i) => {
      if (i % 2 === 1) return cell ? part.replace(/\|/g, "\\|") : part;
      let p = part.replace(/([{}])/g, "\\$1").replace(/<(?=[A-Za-z/!])/g, "&lt;");
      if (cell) p = p.replace(/\|/g, "\\|");
      return p;
    })
    .join("");
}

/** A doc comment of the npm package as Markdown for this page. */
function fromTsDoc(text, anchors) {
  return text
    .replace(/\{@link ([A-Za-z0-9_.]+)\}/g, (_, target) => {
      const [head, member] = target.split(".");
      const anchor = anchors.get(head);
      const label = member ? `${head}.${member}` : head;
      return anchor ? `[\`${label}\`](#${anchor})` : `\`${label}\``;
    })
    .replace(/ ?\(\[reference\]\(https:\/\/topolab\.ai\/ot\/docs\/references\/#([^)]+)\)\)/g, " [@$1]")
    .replace(/https:\/\/topolab\.ai\/ot\/docs\/([a-z0-9/-]+)\/(#[a-z0-9-]+)?/g, (_, page, hash) => {
      const text = hash ? hash.slice(1).replace(/-/g, " ").replace(/^./, (c) => c.toUpperCase()) : page;
      return `[${text}](/${page}/${hash ?? ""})`;
    })
    .replace(/\s*\n\s*/g, " ")
    .trim();
}

/** Python Markdown (from python.json) for this page: `#py:name` links to the entry of that name. */
function fromPython(text, pyAnchors) {
  return text.replace(/\(#py:([A-Za-z0-9_]+)\)/g, (_, name) => {
    const anchor = pyAnchors.get(name);
    if (!anchor) throw new Error(`python.json links ${name}, which has no entry`);
    return `(#${anchor})`;
  });
}

const code = (s) => `\`${s}\``;
/** A GFM table; a `|` in a cell (a union type in a code span, too) is escaped. */
const table = (head, rows) => [
  `| ${head.join(" | ")} |`,
  `| ${head.map(() => "---").join(" | ")} |`,
  ...rows.map((r) => `| ${r.map((c) => c.replace(/(?<!\\)\|/g, "\\|")).join(" | ")} |`),
];
const fence = (lang, text) => ["```" + lang, text, "```"];


// ---------------------------------------------------------------- the model

/** The three sources; a test passes `overrides` ({ py, rust }) to check that a disagreement is found. */
export function readSources(overrides = {}) {
  const js = readTypeScript();
  const py = overrides.py ?? JSON.parse(readFileSync(path.join(CONTENT, "_reference/python.json"), "utf8"));
  const rust = overrides.rust ?? JSON.parse(readFileSync(path.join(CONTENT, "_reference/rust.json"), "utf8"));
  return { js, py, rust };
}

/** Option interfaces, by the function or method that takes them (their old pages redirect there). */
function optionOwners(js) {
  const owners = new Map();
  for (const f of js.functions.values())
    for (const p of f.params) if (js.interfaces.has(p.type) && /Options$/.test(p.type)) owners.set(p.type, f.name);
  owners.set("EntropicOptions", "sinkhorn");
  owners.set("GpuSinkhornOptions", "GpuSinkhorn");
  owners.set("GpuSinkhornProblem", "GpuSinkhorn");
  owners.set("GpuMatmulOptions", "GpuMatmul");
  return owners;
}

/** The interfaces that get an entry of their own: results and inputs, not option bags. */
function entryInterfaces(js) {
  const owners = optionOwners(js);
  return [...js.root, ...js.experimental].filter((n) => js.interfaces.has(n) && !owners.has(n)).sort((a, b) => a.localeCompare(b, "en", { sensitivity: "base" }));
}

/** The npm parameters of a function, options flattened (`opts.maxIter`), with their types, docs and defaults. */
function npmParams(js, f) {
  const out = [];
  for (const p of f.params) {
    if (js.interfaces.has(p.type) && /Options$/.test(p.type)) {
      for (const prop of allProps(js, p.type)) {
        out.push({
          key: `${p.name}.${prop.name}`,
          name: prop.name,
          option: true,
          required: !prop.optional,
          type: prop.type,
          doc: prop.doc,
          default: prop.optional ? statedDefault(prop.doc) : null,
        });
      }
    } else out.push({ key: p.name, name: p.name, option: false, required: !p.optional, type: p.type, doc: null, default: null });
  }
  return out;
}

/** Every entry of the page, in its group, and the anchor of every name. */
export function model(overrides = {}) {
  const { js, py, rust } = readSources(overrides);
  const anchors = new Map(); // npm name → anchor
  const pyAnchors = new Map(); // python name → anchor
  for (const n of [...js.functions.keys(), ...js.classes.keys(), ...js.interfaces.keys(), ...js.aliases.keys()]) anchors.set(n, n);
  for (const [opt, owner] of optionOwners(js)) anchors.set(opt, owner);
  for (const n of Object.keys(py.functions)) {
    const npm = [...js.functions.keys()].find((k) => snake(k) === n);
    pyAnchors.set(n, npm && npm in NPM_ONLY ? npm : n);
  }
  for (const n of Object.keys(py.classes)) pyAnchors.set(n, n);
  for (const n of Object.keys(py.variables)) pyAnchors.set(n, n);
  return { js, py, rust, anchors, pyAnchors };
}

// ---------------------------------------------------------------- the checks

/** Every disagreement between the three packages that is not declared above; empty when they agree. */
export function problems(overrides = {}) {
  const { js, py, rust } = model(overrides);
  const out = [];
  const npmFunctions = [...js.functions.keys()].filter((n) => js.root.includes(n));
  const pyFunctions = new Set(Object.keys(py.functions));
  // Which functions exist.
  for (const n of npmFunctions) {
    if (n in NPM_ONLY) {
      if (pyFunctions.has(snake(n))) out.push(`${n} is declared npm-only but Python has ${snake(n)}`);
      continue;
    }
    if (!pyFunctions.has(snake(n))) out.push(`npm has ${n}, Python has no ${snake(n)}`);
    if (!(n in rust.functions) && !(n in NOT_IN_CRATE)) out.push(`npm has ${n}, rust.json maps no crate item to it`);
  }
  for (const n of pyFunctions)
    if (!npmFunctions.some((k) => snake(k) === n) && !(n in PYTHON_ONLY)) out.push(`Python has ${n}, npm has no function of that name`);
  for (const n of Object.keys(rust.functions)) if (!npmFunctions.includes(n)) out.push(`rust.json maps ${n}, which npm does not export`);
  for (const n of [...js.root, ...js.experimental])
    if (js.classes.has(n) && !(n in NPM_ONLY)) out.push(`npm exports the class ${n}; declare it npm-only or document its counterparts`);
  // The parameters: names (after case conversion), kinds and defaults.
  for (const n of npmFunctions) {
    if (n in NPM_ONLY) continue;
    const f = js.functions.get(n);
    const pf = py.functions[snake(n)];
    if (!pf) continue;
    const npm = npmParams(js, f).filter((p) => !(NPM_ONLY_PARAMS[n] && p.key in NPM_ONLY_PARAMS[n]));
    const pyParams = new Map(pf.parameters.map((p) => [p.name, p]));
    for (const p of npm) {
      const q = pyParams.get(snake(p.name));
      if (!q) {
        out.push(`${n}: npm parameter ${p.key} has no Python parameter ${snake(p.name)}`);
        continue;
      }
      pyParams.delete(snake(p.name));
      if (p.option !== (q.kind === "keyword")) out.push(`${n}: ${p.key} is ${p.option ? "an option" : "positional"} in npm, ${q.kind} in Python`);
      if (p.option && p.required !== !("value" in q)) out.push(`${n}: ${p.key} is ${p.required ? "required" : "optional"} in npm, ${"value" in q ? "has a default" : "required"} in Python`);
      if (p.option && !p.required) {
        const a = jsValue(p.default);
        const b = q.value ?? { type: "none" };
        if (!sameValue(a, b)) out.push(`${n}: the default of ${p.key} is ${showValue(a)} in npm, ${showValue(b)} in Python`);
      }
    }
    for (const q of pyParams.values()) out.push(`${n}: Python parameter ${q.name} has no npm parameter`);
    // Rust: every name of rust.json is an argument or a field, every argument and field is mapped, defaults agree.
    const r = rust.functions[n];
    if (!r) continue;
    let item;
    let opts = null;
    try {
      item = rustItem(r.items[0]);
      const optsType = /opts: &([A-Za-z]+)/.exec(item.decl)?.[1];
      if (optsType) opts = rustItem(`${r.items[0].split("::")[0]}::${optsType}`);
      for (const extra of r.items.slice(1)) rustItem(extra);
    } catch (e) {
      out.push(`${n}: ${e.message}`);
      continue;
    }
    const used = new Set();
    for (const p of npmParams(js, f)) {
      const target = r.params[p.key];
      if (target === undefined) {
        out.push(`${n}: rust.json gives no Rust name for ${p.key}`);
        continue;
      }
      used.add(target);
      if (target.startsWith("opts.")) {
        const field = target.slice(5);
        if (!opts?.fields.some((x) => x.name === field)) out.push(`${n}: ${target} is not a field of the Rust options`);
        else if (p.option && !p.required) {
          const rv = rustValue(opts.defaults?.[field] ?? "None");
          const jv = jsValue(p.default);
          if (!sameValue(rv, jv)) out.push(`${n}: the default of ${p.key} is ${showValue(jv)} in npm, ${showValue(rv)} in Rust`);
        }
      } else if (!item.args.includes(target)) out.push(`${n}: ${target} is not an argument of ${r.items[0]}`);
    }
    for (const k of Object.keys(r.params)) if (!npmParams(js, f).some((p) => p.key === k)) out.push(`${n}: rust.json maps ${k}, which is not an npm parameter`);
    const extras = new Set(Object.keys(r.extra ?? {}));
    for (const a of item.args) if (a !== "opts" && !used.has(a) && !extras.has(a)) out.push(`${n}: the Rust argument ${a} is neither mapped nor listed as extra`);
    for (const fld of opts?.fields ?? [])
      if (!used.has(`opts.${fld.name}`) && !extras.has(`opts.${fld.name}`)) out.push(`${n}: the Rust field opts.${fld.name} is neither mapped nor listed as extra`);
  }
  // Results: the fields of each npm result interface, the Python class and the Rust struct.
  for (const [name, r] of Object.entries(rust.results)) {
    const it = js.interfaces.get(name);
    const pc = py.classes[name];
    if (!it) out.push(`rust.json maps the result ${name}, which npm does not declare`);
    if (!pc) out.push(`npm has the result ${name}, Python has no class of that name`);
    if (!it || !pc) continue;
    const pyFields = pc.fields.map((f) => f.name);
    const npmFields = allProps(js, name).map((p) => p.name);
    if (JSON.stringify(npmFields.map(snake)) !== JSON.stringify(pyFields)) out.push(`${name}: npm fields ${npmFields.join(", ")} differ from Python's ${pyFields.join(", ")}`);
    if (JSON.stringify(Object.keys(r.fields)) !== JSON.stringify(npmFields)) out.push(`${name}: rust.json lists the fields ${Object.keys(r.fields).join(", ")}, npm has ${npmFields.join(", ")}`);
    if (r.item) {
      const st = rustItem(r.item);
      const also = r.also ? rustItem(r.also) : null;
      for (const [k, v] of Object.entries(r.fields)) {
        if (v === null) continue;
        const [owner, field] = v.includes(".") ? v.split(".") : [null, v];
        const fields = owner ? also?.fields : st.fields;
        if (!fields?.some((x) => x.name === field)) out.push(`${name}: ${k} maps to ${v}, which is not a field`);
      }
    }
  }
  for (const name of Object.keys(py.classes)) if (!(name in rust.results)) out.push(`Python has the class ${name}, rust.json has no result of that name`);
  for (const o of rust.only) {
    try {
      rustItem(o.item);
    } catch (e) {
      out.push(e.message);
    }
  }
  return out;
}

// ---------------------------------------------------------------- the page
//
// Each entry is written for each language on its own: with a language chosen (src/styles/code-language.css), an
// entry shows that language only: its name as the heading (and anchor), its signature, its parameters, its
// result, its errors and its own text (TypeScript: the doc comment; Python: the docstring; Rust: the rustdoc
// summary of each crate item, linked to docs.rs). What a language lacks is said once per group (`LACKS`), and
// the entry is left out of that language.

/** The languages, in the order of the language switch. */
export const LANGS = ["typescript", "python", "rust"];

/** Why a language lacks the entries of a group that it lacks: `{names}` is replaced by their names. */
const LACKS = {
  Functions: {
    python: "The Python package loads its compiled module on import and takes a point cloud as an `(n, d)` array, so it has no {names}.",
    rust: "The crate is linked into the program, takes a point cloud as a row-major slice with its dimension, and its version is the one Cargo resolves, so it has no {names}.",
  },
  Classes: {
    python: "The Python package computes on the CPU, so it has no {names}, which run on WebGPU.",
    rust: "The crate computes on the CPU, so it has no {names}, which run on WebGPU.",
  },
  Types: {
    python:
      "The Python package raises `MemoryError` where the npm package throws a `CapacityError`, takes a point cloud as an `(n, d)` array and the plan to verify as an `EmdResult` or a mapping, and computes on the CPU, so it has no {names}.",
    rust: "The crate returns an `Err` in place of a `CapacityError`, takes a point cloud as a row-major slice, computes on the CPU, and gives its other results as the types of its functions, so it has no {names}.",
  },
  "Type aliases": {
    python: "The Python package takes NumPy arrays and the metric's name as a string, so it has no {names}.",
    rust: "The crate takes slices and enums, so it has no {names}.",
  },
  Variables: {
    typescript: "The npm package gives its version with [`version`](#version), so it has no {names}.",
    rust: "The crate's version is the one Cargo resolves, so it has no {names}.",
  },
};

/**
 * The entries whose computation topolab TDA has too, run by the same Rust code (topolab TDA's diagram distances
 * are a verbatim copy of the module `persistence`): the name, which is the anchor, of the TDA entry in each
 * language, on its page.
 */
const TDA_API = "https://topolab.ai/tda/docs/api/diagrams/";
const SHARED = {
  diagramWasserstein: { typescript: "diagramWasserstein", python: "diagram_wasserstein", rust: "distances::wasserstein" },
  diagramBottleneck: { typescript: "diagramBottleneck", python: "diagram_bottleneck", rust: "distances::bottleneck" },
};

function sharedNote(name, lang) {
  const other = SHARED[name]?.[lang];
  if (!other) return [];
  const link = `[${code(other)}](${TDA_API}?lang=${lang}#${other})`;
  return [lang === "rust" ? `The crate \`topolab-tda\` has the same function, the same code: ${link}.` : `topolab TDA has the same function, run by the same Rust code: ${link}.`, ""];
}

const HEADER = `---
title: API reference
description: Every function and type of topolab OT in TypeScript (@topolab/ot), Python (topolab_ot) and Rust (topolab_ot), each written in the language you choose.
---

<!-- Generated by scripts/api-reference.mjs from the npm package's declarations, content/_reference/python.json, content/_reference/rust.json and the crate's source; run it, never edit this page. -->

One entry per function and type of the three packages, written in the language chosen at the top of the page: TypeScript, Python or Rust. An entry gives, in that language, the name, the signature, the parameters, the result, the errors and the package's own text: the npm package's documentation comment in TypeScript, the Python package's docstring in Python, and in Rust the summary of each crate item, linked to its page on docs.rs. What a language does not have is said once, at the top of its group. Each package's conventions (arrays, errors, threads, memory) are on [Getting started](/getting-started/#conventions).
`;

/** A function's declaration, one parameter per line when it is longer than the Python signatures' 88 columns. */
function jsSignature(f) {
  if (f.signature.length <= 88) return f.signature;
  const params = f.params.map((p) => `  ${p.name}${p.optional ? "?" : ""}: ${p.type},`);
  return [`function ${f.name}(`, ...params, `): ${f.returns}`].join("\n");
}

/** A block of Markdown shown for the languages listed (src/styles/code-language.css). */
const block = (langs, md) => [`<div class="lang-text" data-lang="${langs.join(" ")}">`, "", md, "", "</div>", ""];

/** "`a`", "`a` or `b`", "`a`, `b` or `c`". */
function list(names, word = "or") {
  const c = names.map(code);
  return c.length < 2 ? (c[0] ?? "") : `${c.slice(0, -1).join(", ")} ${word} ${c.at(-1)}`;
}

/** A last sentence of an option's comment that only says its default, or that it is required: the Default column's. */
const withoutDefault = (doc, stated, required) =>
  stated !== null ? doc.replace(/\s*Default (`[^`]+`|[^\s.]+(?:\.\d+)?)\.$/, "") : required ? doc.replace(/\s*Required\.$/, "") : doc;

/** Python text in TypeScript: the function's parameter names, the literals, and links to TypeScript entries. */
function pyToTs(text, params, anchors) {
  return text
    .replace(/\(#py:([A-Za-z0-9_]+)\)/g, (_, name) => {
      const npm = [...anchors.keys()].find((k) => k === name || snake(k) === name);
      return `(#${npm ?? name})`;
    })
    .replace(/\[`([a-z0-9_]+)`\]\(#/g, (whole, name) => {
      const npm = [...anchors.keys()].find((k) => snake(k) === name);
      return npm ? `[\`${npm}\`](#` : whole;
    })
    .replace(/`([^`]+)`/g, (_, inner) => {
      const out = inner
        .replace(/\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b/g, (w) => params.get(w) ?? w)
        .replace(/\binf\b/g, "Infinity")
        .replace(/\bNone\b/g, "undefined")
        .replace(/\bTrue\b/g, "true")
        .replace(/\bFalse\b/g, "false");
      return `\`${out}\``;
    });
}

/** The error type of a crate function: rust.json's `error` for the entry, else the `Result`'s, else `OtError`. */
function rustError(r, item) {
  const name = r?.error ?? /->\s*Result<[\s\S]*,\s*(?:crate::)?(?:[a-z_]+::)*([A-Z]\w*)>\s*$/.exec(item.decl)?.[1] ?? "OtError";
  const module = item.path.split("::")[0];
  for (const candidate of [name, `${module}::${name}`]) {
    try {
      const e = rustItem(candidate);
      return `[${code(name)}](${e.url})`;
    } catch {
      // Not at that path; the next.
    }
  }
  return code(name);
}

// --- one entry, in each language --------------------------------------------------------------------------------

function tsFunction(m, name) {
  const { js, py, anchors } = m;
  const f = js.functions.get(name);
  const pf = name in NPM_ONLY ? null : py.functions[snake(name)];
  const out = [`### ${name} {#${name}}`, "", ...fence("ts", jsSignature(f)), ""];
  if (f.doc) out.push(mdx(fromTsDoc(f.doc, anchors)), "");
  out.push(...sharedNote(name, "typescript"));
  const params = npmParams(js, f);
  const names = new Map(params.map((p) => [snake(p.name), p.name]));
  if (params.length) {
    const rows = params.map((p) => {
      const meaning = p.doc
        ? withoutDefault(fromTsDoc(p.doc, anchors), p.option && !p.required ? p.default : null, p.required)
        : pf?.args[snake(p.name)]
          ? pyToTs(pf.args[snake(p.name)], names, anchors)
          : (NPM_ONLY_PARAMS[name]?.[p.key] ?? code(p.type));
      const def = p.required ? "required" : p.default !== null ? code(p.default) : "optional";
      return [code(p.key), mdx(meaning || code(p.type), true), def];
    });
    out.push(...table(["Parameter", "Meaning", "Default"], rows), "");
  }
  const ret = f.returns.replace(/^Promise<(.*)>$/, "$1");
  out.push(`**Returns** ${anchors.has(ret) && (js.interfaces.has(ret) || js.classes.has(ret)) ? `[${code(f.returns)}](#${anchors.get(ret)})` : code(f.returns)}`, "");
  if (pf?.raises.length) {
    out.push("**Errors**", "");
    for (const [exc, text] of pf.raises) out.push(`- ${JS_ERROR[exc] ?? code(exc)}: ${mdx(pyToTs(text, names, anchors))}`);
    out.push("");
  }
  const refs = pf?.references ?? [];
  if (refs.length) out.push(`**References** ${refs.map((s) => `[@${s}]`).join(", ")}`, "");
  return out;
}

function pyFunction(m, name) {
  const { py, pyAnchors } = m;
  const pyName = snake(name);
  const pf = py.functions[pyName];
  const out = [`### ${pyName} {#${pyName}}`, "", ...fence("python", pf.signature), ""];
  for (const para of pf.doc) out.push(mdx(fromPython(para, pyAnchors)), "");
  out.push(...sharedNote(name, "python"));
  if (pf.parameters.length) {
    const rows = pf.parameters.map((q) => [
      code(q.name),
      mdx(withoutDefault(fromPython(pf.args[q.name] ?? code(q.type), pyAnchors), null, !("default" in q)), true),
      "default" in q ? code(q.default) : "required",
    ]);
    out.push(...table(["Parameter", "Meaning", "Default"], rows), "");
  }
  if (pf.result) out.push(`**Returns** ${mdx(fromPython(pf.result, pyAnchors))}`, "");
  if (pf.raises.length) {
    out.push("**Errors**", "");
    for (const [exc, text] of pf.raises) out.push(`- ${code(exc)}: ${mdx(fromPython(text, pyAnchors))}`);
    out.push("");
  }
  if (pf.references?.length) out.push(`**References** ${pf.references.map((s) => `[@${s}]`).join(", ")}`, "");
  return out;
}

/** A crate item's declaration, summary and docs.rs link; an options struct's fields with their defaults. */
function rustItemLines(item, first) {
  const link = `[${code(item.path)}](${item.url})`;
  const out = first ? [] : [`#### ${link}`, ""];
  out.push(...fence("rust", item.decl), "");
  if (item.summary) out.push(`${mdx(item.summary)}${first ? ` ${link} on docs.rs.` : ""}`, "");
  else if (first) out.push(`${link} on docs.rs.`, "");
  if (item.kind === "struct" && item.fields.length) {
    if (item.defaults) {
      out.push(...table(["Field", "Meaning", "Default"], item.fields.map((f) => [code(`${f.name}: ${f.type}`), mdx(f.doc, true), item.defaults[f.name] ? code(item.defaults[f.name]) : "required"])), "");
    } else out.push(...table(["Field", "Meaning"], item.fields.map((f) => [code(`${f.name}: ${f.type}`), mdx(f.doc, true)])), "");
  }
  if (item.errors) out.push(`**Errors** ${mdx(item.errors)}`, "");
  return out;
}

function rustFunction(m, name) {
  const r = m.rust.functions[name];
  const items = r.items.map(rustItem);
  const out = [`### ${items[0].path} {#${items[0].path}}`, ""];
  items.forEach((item, i) => out.push(...rustItemLines(item, i === 0)));
  if (r.note) out.push(mdx(r.note), "");
  out.push(...sharedNote(name, "rust"));
  if (!items[0].errors && /->\s*Result</.test(items[0].decl)) out.push(`**Errors** An \`Err\` of ${rustError(r, items[0])}.`, "");
  return out;
}

function tsResult(m, name) {
  const { js, anchors } = m;
  const it = js.interfaces.get(name);
  const props = allProps(js, name);
  const decl = `interface ${name}${it.extends.length ? ` extends ${it.extends.join(", ")}` : ""} {\n${props.map((p) => `  ${p.name}${p.optional ? "?" : ""}: ${p.type};`).join("\n")}\n}`;
  const out = [`### ${name} {#${name}}`, "", ...fence("ts", decl), ""];
  if (it.doc) out.push(mdx(fromTsDoc(it.doc, anchors)), "");
  if (props.length) out.push(...table(["Field", "Meaning"], props.map((p) => [code(p.name), mdx(fromTsDoc(p.doc || code(p.type), anchors), true)])), "");
  return out;
}

function pyResult(m, name) {
  const { py, pyAnchors } = m;
  const pc = py.classes[name];
  const decl = ["@dataclass(frozen=True)", `class ${name}:`, ...pc.fields.map((f) => `    ${f.name}: ${f.type}`)].join("\n");
  const out = [`### ${name} {#${name}}`, "", ...fence("python", decl), ""];
  for (const para of pc.doc) out.push(mdx(fromPython(para, pyAnchors)), "");
  if (pc.fields.length) out.push(...table(["Field", "Meaning"], pc.fields.map((f) => [code(f.name), mdx(fromPython(f.doc ?? code(f.type), pyAnchors), true)])), "");
  if (pc.references?.length) out.push(`**References** ${pc.references.map((s) => `[@${s}]`).join(", ")}`, "");
  return out;
}

function rustResult(m, name) {
  const r = m.rust.results[name];
  const items = [r.item, r.also].filter(Boolean).map(rustItem);
  const out = [`### ${items[0].path} {#${items[0].path}}`, ""];
  items.forEach((item, i) => out.push(...rustItemLines(item, i === 0)));
  if (r.note) out.push(mdx(r.note), "");
  return out;
}

function tsClass(m, name) {
  const { js, anchors } = m;
  const c = js.classes.get(name);
  const decl = [`class ${name} {`, ...c.members.map((x) => `  ${x.text};`), "}"].join("\n");
  const out = [`### ${name} {#${name}}`, "", ...fence("ts", decl), ""];
  if (js.experimental.includes(name)) out.push(`From ${code("@topolab/ot/experimental")}.`, "");
  if (c.doc) out.push(mdx(fromTsDoc(c.doc, anchors)), "");
  out.push(...table(["Member", "Meaning"], c.members.map((x) => [code(`${x.static ? "static " : ""}${x.name}${x.method ? "()" : ""}`), mdx(fromTsDoc(x.doc ?? "", anchors), true)])), "");
  // The option and problem objects of its methods.
  const bags = { GpuSinkhorn: ["GpuSinkhornProblem", "GpuSinkhornOptions"], GpuMatmul: ["GpuMatmulOptions"] }[name] ?? [];
  for (const bag of bags) {
    const it = js.interfaces.get(bag);
    out.push(`**\`${bag}\`**: ${mdx(fromTsDoc(it.doc, anchors))}`, "");
    out.push(...table(["Field", "Meaning"], it.props.map((p) => [code(`${p.name}${p.optional ? "?" : ""}: ${p.type}`), mdx(fromTsDoc(p.doc ?? "", anchors), true)])), "");
  }
  return out;
}

function tsAlias(m, name) {
  const a = m.js.aliases.get(name);
  return [`### ${name} {#${name}}`, "", ...fence("ts", a.text), "", ...(a.doc ? [mdx(fromTsDoc(a.doc, m.anchors)), ""] : [])];
}

function rustOnly(o) {
  const item = rustItem(o.item);
  return [`### ${o.item} {#${o.item}}`, "", ...rustItemLines(item, true), mdx(o.text), ""];
}

// --- the model of the page: groups of entries, each with its view in each language ---------------------------

/** The groups of the page, each entry with its id (= its name) and its Markdown in each language that has it. */
export function groups(overrides = {}) {
  const m = model(overrides);
  const { js, py, rust } = m;
  const byName = (a, b) => a.localeCompare(b, "en", { sensitivity: "base" });
  const out = [];
  const entry = (name, views) => ({ name, views: Object.fromEntries(Object.entries(views).filter(([, v]) => v)) });
  out.push({
    title: "Functions",
    entries: js.root
      .filter((n) => js.functions.has(n))
      .sort(byName)
      .map((n) =>
        entry(n, {
          typescript: tsFunction(m, n),
          python: !(n in NPM_ONLY) && py.functions[snake(n)] ? pyFunction(m, n) : null,
          rust: rust.functions[n] ? rustFunction(m, n) : null,
        }),
      ),
  });
  out.push({
    title: "Classes",
    entries: [...js.root, ...js.experimental]
      .filter((n) => js.classes.has(n))
      .sort(byName)
      .map((n) => entry(n, { typescript: tsClass(m, n) })),
  });
  out.push({
    title: "Types",
    text: {
      typescript: "The results of the functions and the package's input types.",
      python: "The results of the functions, frozen dataclasses.",
      rust: "The results of the functions, structs.",
    },
    entries: entryInterfaces(js).map((n) =>
      entry(n, {
        typescript: tsResult(m, n),
        python: py.classes[n] ? pyResult(m, n) : null,
        rust: rust.results[n]?.item ? rustResult(m, n) : null,
      }),
    ),
  });
  out.push({
    title: "Type aliases",
    entries: js.root
      .filter((n) => js.aliases.has(n))
      .sort(byName)
      .map((n) => entry(n, { typescript: tsAlias(m, n) })),
  });
  out.push({
    title: "Variables",
    entries: Object.keys(py.variables).map((n) =>
      // A name that starts or ends with `_` written so that Markdown does not read it as emphasis.
      entry(n, { python: [`### ${n.replace(/_/g, "\\_")} {#${n.replace(/_/g, "\\_")}}`, "", ...fence("python", `${n}: ${py.variables[n].type}`), "", mdx(PYTHON_ONLY[n]), ""] }),
    ),
  });
  out.push({
    title: "In the crate only",
    rustOnly: true,
    text: { rust: "Items of the crate with no function of their own in the npm and Python packages." },
    entries: rust.only.map((o) => entry(o.item.split("::").pop(), { rust: rustOnly(o) })),
  });
  // A result the crate has no struct for: its note says what the crate returns.
  const notes = Object.entries(rust.results)
    .filter(([, r]) => !r.item && r.note)
    .map(([, r]) => mdx(r.note));
  out.find((g) => g.title === "Types").rustNotes = notes;
  return { m, groups: out };
}

/** The anchor (the name) of an entry in each language, when that language has it. */
function idsOf(e) {
  const ids = {};
  for (const lang of LANGS) {
    const heading = e.views[lang]?.[0];
    if (heading) ids[lang] = /\{#([^}]+)\}$/.exec(heading)[1];
  }
  return ids;
}

function renderEntry(e) {
  const views = LANGS.filter((l) => e.views[l]).map((l) => [l, e.views[l]]);
  const headings = views.map(([, lines]) => lines[0]);
  const out = ['<div class="ref-entry">', ""];
  const done = new Set();
  views.forEach(([lang, lines], i) => {
    const same = views.filter((_, j) => headings[j] === headings[i]).map(([l]) => l);
    let body = lines;
    if (same.length > 1) {
      body = lines.slice(1);
      if (!done.has(headings[i])) out.push(...block(same, headings[i]));
      done.add(headings[i]);
    }
    out.push(...block([lang], body.join("\n").trim()));
  });
  out.push("</div>", "");
  return out;
}

/** The page. */
/**
 * The References page's entries by first author and year (`Janati|2020` → its slug), from its `###` headings.
 */
function bibliography() {
  const slugger = new GithubSlugger();
  const out = new Map();
  for (const m of readFileSync(new URL("../content/references.md", import.meta.url), "utf8").matchAll(/^### (.+)$/gm)) {
    const heading = m[1].trim();
    const slug = slugger.slug(heading);
    const first = heading.split(/[ ,]/)[0];
    const year = /\b((?:19|20)\d\d)\b/.exec(heading)?.[1];
    if (year) out.set(`${first}|${year}`, slug);
  }
  return out;
}

/**
 * The crate's rustdoc cites by author and year ("Janati et al. 2020"), as docs.rs shows it; on this site a
 * citation is `[@slug]`, numbered by the References plugin (src/plugins/remark-citations.mjs). A citation in
 * parentheses becomes `[@slug]` (with what follows the year, such as "§3.2", as its locator); one in running
 * text becomes the authors' names, then `[@slug]`. Outside code: lines in code fences and spans stay as they are.
 */
export function citeRustdoc(page) {
  const refs = bibliography();
  const AUTHORS = String.raw`([A-ZÀ-Ý][\p{L}'-]+)(?: et al\.|(?:, [A-ZÀ-Ý][\p{L}'-]+)*(?:,? and [A-ZÀ-Ý][\p{L}'-]+)?)`;
  const ONE = new RegExp(String.raw`${AUTHORS} ((?:19|20)\d\d)`, "gu");
  const slugOf = (first, year) => refs.get(`${first}|${year}`);
  const inProse = (line) =>
    line
      .replace(
        new RegExp(String.raw`\((${AUTHORS} ((?:19|20)\d\d))(?: ([^()]*))?\)`, "gu"),
        (all, _cite, first, year, locator) => {
          const slug = slugOf(first, year);
          if (!slug) return all;
          return locator ? ` [@${slug}, ${locator.replace(/^,\s*/, "")}]` : ` [@${slug}]`;
        },
      )
      .replace(ONE, (all, first, year) => {
        const slug = slugOf(first, year);
        return slug ? `${all.slice(0, -5).replace(/ et al\.$/, " and co-authors")} [@${slug}]` : all;
      })
      .replace(/ {2,}\[@/g, " [@");
  let fenced = false;
  return page
    .split("\n")
    .map((line) => {
      if (/^\s*```/.test(line)) fenced = !fenced;
      if (fenced) return line;
      return line
        .split(/(`[^`]*`)/)
        .map((part, i) => (i % 2 ? part : inProse(part)))
        .join("");
    })
    .join("\n");
}

export function render(overrides = {}) {
  const { groups: gs } = groups(overrides);
  const lines = [HEADER];
  lines.push(...block(["typescript"], "From `@topolab/ot` (npm); the WebGPU classes from `@topolab/ot/experimental`."));
  lines.push(...block(["python"], "From `topolab_ot` (PyPI: `topolab-ot`)."));
  lines.push(...block(["rust"], "From the crate `topolab_ot` (crates.io: `topolab-ot`), [on docs.rs](https://docs.rs/topolab-ot)."));
  for (const g of gs) {
    const parts = { typescript: [], python: [], rust: [] };
    for (const lang of LANGS) {
      const text = typeof g.text === "string" ? g.text : g.text?.[lang];
      if (text) parts[lang].push(text);
      if (g.rustOnly) continue;
      const missing = g.entries.filter((e) => !e.views[lang]).map((e) => e.name);
      if (missing.length) {
        const template = LACKS[g.title]?.[lang];
        if (!template) throw new Error(`${g.title}: ${lang} has no ${missing.join(", ")}; say why in LACKS`);
        parts[lang].push(template.replace("{names}", list(missing)));
      }
      if (lang === "rust" && g.rustNotes?.length) parts.rust.push(g.rustNotes.join(" "));
    }
    const shown = LANGS.filter((lang) => parts[lang].length || g.entries.some((e) => e.views[lang]));
    lines.push(shown.length === LANGS.length ? `## ${g.title}` : block(shown, `## ${g.title}`).join("\n"), "");
    for (const lang of LANGS) {
      if (!parts[lang].length) continue;
      const md = parts[lang].join("\n\n");
      const same = LANGS.filter((l) => parts[l].length && parts[l].join("\n\n") === md);
      if (same[0] === lang) lines.push(...block(same, md));
    }
    for (const e of g.entries) lines.push(...renderEntry(e));
  }
  const page = citeRustdoc(lines.join("\n").replace(/\n{3,}/g, "\n\n").trimEnd() + "\n");
  const ids = [...page.matchAll(/^#{2,4} .* \{#([^}]+)\}$/gm)].map((x) => x[1]);
  const twice = ids.filter((id, i) => ids.indexOf(id) !== i);
  if (twice.length) throw new Error(`an anchor twice: ${twice.join(", ")}`);
  return page;
}

/**
 * The name, which is the anchor, of each npm function and class in each language (null where the language does
 * not have it), for the guides' notes on a missing panel (src/plugins/remark-language-tabs.mjs).
 */
export function names() {
  const { groups: gs } = groups();
  const out = {};
  for (const g of gs.filter((x) => x.title === "Functions" || x.title === "Classes"))
    for (const e of g.entries) {
      const ids = idsOf(e);
      out[e.name] = { typescript: ids.typescript ?? null, python: ids.python ?? null, rust: ids.rust ?? null };
    }
  return out;
}

/** The old URLs of the reference (TypeDoc's pages under api/js/, the Python page) and where each now lands. */
export function oldUrls() {
  const m = model();
  const { js } = m;
  const out = { "api/js/": "api/", "api/js/topolab/ot/": "api/", "api/js/topolab/ot/experimental/": "api/#classes", "api/python/": "api/?lang=python" };
  const owners = optionOwners(js);
  const kind = (n) => (js.functions.has(n) ? "functions" : js.classes.has(n) ? "classes" : js.interfaces.has(n) ? "interfaces" : "type-aliases");
  for (const n of [...js.root, ...js.experimental]) {
    if (!js.functions.has(n) && !js.classes.has(n) && !js.interfaces.has(n) && !js.aliases.has(n)) continue;
    const mod = js.experimental.includes(n) ? "topolab/ot/experimental" : "topolab/ot";
    out[`api/js/${mod}/${kind(n)}/${n.toLowerCase()}/`] = `api/#${owners.has(n) ? owners.get(n) : n}`;
  }
  return out;
}

function main(argv) {
  const page = render();
  const issues = problems();
  if (argv[0] === "--check") {
    let failed = false;
    if (readFileSync(PAGE, "utf8") !== page) {
      console.error("content/api/index.md differs from its sources: run node scripts/api-reference.mjs");
      failed = true;
    }
    for (const p of issues) console.error(`disagreement: ${p}`);
    process.exitCode = failed || issues.length ? 1 : 0;
    return;
  }
  writeFileSync(PAGE, page);
  console.log(`wrote ${path.relative(SITE, PAGE)}`);
  for (const p of issues) console.error(`disagreement: ${p}`);
  if (issues.length) process.exitCode = 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main(process.argv.slice(2));

export { PAGE, DOCS_URL };
