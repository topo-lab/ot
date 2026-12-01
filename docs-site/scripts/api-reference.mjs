// The API reference page (content/api/index.mdx): one entry per function and class, for the three packages.
//
//   node scripts/api-reference.mjs          # write content/api/index.mdx
//   node scripts/api-reference.mjs --check  # exit 1 when the committed page differs, or the sources disagree
//
// Three sources, read as they are:
//   - JavaScript: the TypeScript declarations of the installed @topolab/ot (node_modules, the vendored tarball):
//     signatures, doc comments, option interfaces and the defaults their comments state ("Default 10000.");
//   - Python: content/_reference/python.json, which python/scripts/api_reference.py writes from the installed
//     topolab_ot (signatures, defaults, docstrings);
//   - Rust: content/_reference/rust.json, which names the crate's items for each npm function and the Rust name of
//     each parameter and field; the signatures, fields and defaults are read from crates/ot-core/src.
//
// Each entry's text is written once: the description is the doc comment of the npm declaration, a parameter's
// meaning is its option's doc comment (or, for a positional array, the Python docstring's), the errors and
// references are the Python docstring's. The signature and the names are given in each language.
// `problems()` lists every disagreement between the packages (a function, a parameter, a default or a result
// field that one has and another lacks, other than the differences declared below); the test
// (test/unit/api-reference.test.ts) fails on any, and on a committed page that is not what this produces.
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SITE = path.resolve(HERE, "..");
const CONTENT = path.join(SITE, "content");
const PAGE = path.join(CONTENT, "api/index.mdx");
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
    n: "The number of support points: `hists` holds `k` histograms of `n` bins, row-major. Python reads it from the shape of `hists`, `(k, n)`.",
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

const anchorOf = (name) => name.toLowerCase();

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

/**
 * A crate item by its path below topolab_ot (`sinkhorn::sinkhorn`, `sinkhorn::SinkhornResult::plan`, `OtError`):
 * its kind, its declaration as the source writes it (a signature, a struct, an enum's first line), its fields and
 * arguments, the defaults of an options struct, and its page on docs.rs.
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
    return { kind: "method", path: itemPath, decl: dedent(sig), args: argNames(sig), url: `${base}/struct.${owner}.html#method.${name}` };
  }
  const fn = new RegExp(`\\npub fn ${name}\\b`).exec(src);
  if (fn) {
    const at = fn.index + 1;
    const end = src.indexOf(" {", balanced(src, src.indexOf("(", at)));
    const sig = src.slice(at, end).trim();
    return { kind: "fn", path: itemPath, decl: sig, args: argNames(sig), url: `${base}/fn.${name}.html` };
  }
  const st = new RegExp(`\\npub struct ${name}\\b`).exec(src);
  if (st) {
    const open = src.indexOf("{", st.index);
    const body = src.slice(open + 1, balanced(src, open));
    const fields = [...body.matchAll(/^\s*pub ([a-z_0-9]+): ([^\n]+),$/gm)].map((m) => ({ name: m[1], type: m[2] }));
    const decl = `pub struct ${src.slice(st.index + 12, open).trim()} {\n${fields.map((f) => `    pub ${f.name}: ${f.type},`).join("\n")}\n}`;
    return { kind: "struct", path: itemPath, decl, fields, defaults: rustDefaults(src, name, fields), url: `${base}/struct.${name}.html` };
  }
  const en = new RegExp(`\\npub enum ${name}\\b`).exec(src);
  if (en) {
    const open = src.indexOf("{", en.index);
    const body = src.slice(open + 1, balanced(src, open));
    const variants = [...body.matchAll(/^    ([A-Z][A-Za-z0-9]*)/gm)].map((m) => m[1]);
    return { kind: "enum", path: itemPath, decl: `pub enum ${name} { ${variants.join(", ")} }`, variants, url: `${base}/enum.${name}.html` };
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

function tabs(panels) {
  const out = ['<Tabs syncKey="language">'];
  for (const [label, lines] of panels) out.push(`<TabItem label="${label}">`, "", ...lines, "", "</TabItem>");
  out.push("</Tabs>", "");
  return out;
}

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
  for (const n of [...js.functions.keys(), ...js.classes.keys(), ...js.interfaces.keys(), ...js.aliases.keys()]) anchors.set(n, anchorOf(n));
  for (const [opt, owner] of optionOwners(js)) anchors.set(opt, anchorOf(owner));
  for (const n of Object.keys(py.functions)) {
    const npm = [...js.functions.keys()].find((k) => snake(k) === n);
    pyAnchors.set(n, npm ? anchorOf(npm) : n.toLowerCase());
  }
  for (const n of Object.keys(py.classes)) pyAnchors.set(n, anchorOf(n));
  for (const n of Object.keys(py.variables)) pyAnchors.set(n, n.toLowerCase());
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

const HEADER = `---
title: API reference
description: Every function and class of topolab OT in JavaScript, Python and Rust, with its parameters, defaults, results, errors and sources.
---

import { Tabs, TabItem } from "@astrojs/starlight/components";

{/* Generated by scripts/api-reference.mjs from the npm package's declarations, content/_reference/python.json and content/_reference/rust.json; run it, never edit this page. */}

One entry per function and class of the three packages: \`@topolab/ot\` (npm), \`topolab-ot\` (Python, module \`topolab_ot\`) and \`topolab-ot\` (the Rust crate, \`topolab_ot\`, whose items link to docs.rs). The language selector in the header shows the signatures and the parameter names in one language or in all three. Each package's conventions (arrays, errors, threads, memory) are on [Getting started](/getting-started/#conventions). The groups are those of the npm package's reference, functions first.
`;

function packagesLine(parts) {
  return [`<p class="api-packages">${parts.join(" · ")}</p>`, ""];
}

/** A function's declaration, one parameter per line when it is longer than the Python signatures' 88 columns. */
function jsSignature(f) {
  if (f.signature.length <= 88) return f.signature;
  const params = f.params.map((p) => `  ${p.name}${p.optional ? "?" : ""}: ${p.type},`);
  return [`function ${f.name}(`, ...params, `): ${f.returns}`].join("\n");
}

function renderFunction(m, name) {
  const { js, py, rust, anchors, pyAnchors } = m;
  const f = js.functions.get(name);
  const pyName = snake(name);
  const pf = name in NPM_ONLY ? null : py.functions[pyName];
  const r = rust.functions[name];
  const lines = [`### \`${name}\``, ""];
  if (pyName !== name && pf) lines.push(`<span id="${pyName}" />`, "");
  const avail = [];
  if (name in NPM_ONLY) avail.push("npm only");
  else if (!r) avail.push("npm and Python");
  if (/\(experimental\)/i.test(f.doc)) avail.push("experimental");
  if (avail.length) lines.push(...packagesLine(avail));
  // Signatures.
  const rustPanel = [];
  if (r) {
    const items = r.items.map(rustItem);
    rustPanel.push(...fence("rust", items.filter((i) => i.kind === "fn" || i.kind === "method").map((i) => i.decl).join("\n\n")));
    rustPanel.push("", items.map((i) => `[\`${i.path}\`](${i.url})`).join(", ") + " on docs.rs.");
    if (r.note) rustPanel.push("", mdx(r.note));
    if (r.extra) rustPanel.push("", "Rust arguments and fields npm has no parameter for:", "", ...Object.entries(r.extra).map(([k, v]) => `- \`${k}\`: ${mdx(v)}`));
  } else rustPanel.push(mdx(`Not in the crate. ${NOT_IN_CRATE[name] ?? NPM_ONLY[name]}`));
  lines.push(
    ...tabs([
      ["JavaScript", fence("ts", jsSignature(f))],
      ["Python", pf ? fence("python", pf.signature) : [mdx(`Not in the Python package. ${NPM_ONLY[name]}`)]],
      ["Rust", rustPanel],
    ]),
  );
  if (f.doc) lines.push(mdx(fromTsDoc(f.doc, anchors)), "");
  // Parameters.
  const params = npmParams(js, f);
  if (params.length) {
    const rows = params.map((p) => {
      const jsCell = code(p.option ? `${p.key}${p.default !== null && !p.required ? ` = ${p.default}` : ""}` : p.key);
      const meaning = p.doc ? fromTsDoc(p.doc, anchors) : pf?.args[p.name] ? fromPython(pf.args[p.name], pyAnchors) : NPM_ONLY_PARAMS[name]?.[p.key] ?? "";
      if (!pf && !r) return [jsCell, mdx(meaning, true)];
      const q = pf?.parameters.find((x) => x.name === snake(p.name));
      const pyCell = q ? code("default" in q ? `${q.name}=${q.default}` : q.name) : "—";
      let rustCell = "—";
      const target = r?.params[p.key];
      if (target) {
        if (target.startsWith("opts.")) {
          const optsType = /opts: &([A-Za-z]+)/.exec(rustItem(r.items[0]).decl)[1];
          const def = rustItem(`${r.items[0].split("::")[0]}::${optsType}`).defaults?.[target.slice(5)];
          rustCell = code(def ? `${target} = ${def}` : target);
        } else rustCell = code(target);
      }
      return [jsCell, pyCell, rustCell, mdx(meaning, true)];
    });
    // An npm-only parameter without a doc comment is described by the entry's text.
    const described = !pf && !r ? rows.filter((row) => row[1]) : rows;
    if (described.length && !pf && !r) lines.push("**Parameters**", "", ...table(["Parameter", "Meaning"], described), "");
    else if (described.length) lines.push("**Parameters**", "", '<div class="lang-table">', "", ...table(["JavaScript", "Python", "Rust", "Meaning"], rows), "", "</div>", "");
  }
  // Result.
  const ret = f.returns.replace(/^Promise<(.*)>$/, "$1");
  if (js.interfaces.has(ret)) lines.push(`**Returns** a [\`${ret}\`](#${anchorOf(ret)}).`, "");
  // Errors.
  if (pf?.raises.length) {
    const rows = pf.raises.map(([exc, text]) => {
      const rustErr = exc === "TypeError" ? "—" : exc === "RuntimeError" ? "`Err(OtError::IterationLimit)`" : name === "emdVerify" ? "`Err(Rejection::Problem(_))`" : "`Err(OtError)`";
      return [JS_ERROR[exc] ?? "—", code(exc), r ? rustErr : "—", mdx(fromPython(text, pyAnchors), true)];
    });
    lines.push("**Errors**", "", '<div class="lang-table">', "", ...table(["JavaScript", "Python", "Rust", "When"], rows), "", "</div>", "");
  }
  // References.
  const refs = pf?.references ?? [];
  if (refs.length) lines.push(`**References**: ${refs.map((s) => `[@${s}]`).join(", ")}.`, "");
  return lines;
}

function renderResult(m, name) {
  const { js, py, rust, anchors, pyAnchors } = m;
  const it = js.interfaces.get(name);
  const pc = py.classes[name];
  const r = rust.results[name];
  const lines = [`### \`${name}\``, ""];
  const npmOnly = !pc;
  if (npmOnly) lines.push(...packagesLine(["npm only"]));
  const props = allProps(js, name);
  let rustPanel;
  if (r?.item) {
    const st = rustItem(r.item);
    const also = r.also ? rustItem(r.also) : null;
    rustPanel = [...fence("rust", [st.decl, also?.decl].filter(Boolean).join("\n\n")), "", [st, also].filter(Boolean).map((i) => `[\`${i.path}\`](${i.url})`).join(", ") + " on docs.rs."];
  } else rustPanel = [mdx(r?.note ?? "Not in the crate.")];
  if (r?.item && r.note) rustPanel.push("", mdx(r.note));
  const pyPanel = pc
    ? fence("python", ["@dataclass(frozen=True)", `class ${name}:`, ...pc.fields.map((f) => `    ${f.name}: ${f.type}`)].join("\n"))
    : [mdx(`Not in the Python package. ${NPM_ONLY[name] ?? ""}`.trim())];
  const jsDecl = `interface ${name}${it.extends.length ? ` extends ${it.extends.join(", ")}` : ""} {\n${props.map((p) => `  ${p.name}${p.optional ? "?" : ""}: ${p.type};`).join("\n")}\n}`;
  lines.push(...tabs([["JavaScript", fence("ts", jsDecl)], ["Python", pyPanel], ["Rust", rustPanel]]));
  if (it.doc) lines.push(mdx(fromTsDoc(it.doc, anchors)), "");
  if (props.length) {
    lines.push("**Fields**", "");
    if (npmOnly) lines.push(...table(["Field", "Meaning"], props.map((p) => [code(p.name), mdx(fromTsDoc(p.doc ?? "", anchors), true)])), "");
    else {
      const rows = props.map((p) => {
        const rf = r?.fields[p.name];
        const rustCell = rf === null || rf === undefined ? "—" : rf.startsWith(".") || rf.endsWith("()") ? code(rf) : / /.test(rf) ? mdx(rf, true) : rf.includes(".") ? `${code(rf.split(".")[1])} of ${code(rf.split(".")[0])}` : code(rf);
        const doc = p.doc ? fromTsDoc(p.doc, anchors) : fromPython(pc.fields.find((f) => f.name === snake(p.name))?.doc ?? "", pyAnchors);
        return [code(p.name), code(snake(p.name)), rustCell, mdx(doc, true)];
      });
      lines.push('<div class="lang-table">', "", ...table(["JavaScript", "Python", "Rust", "Meaning"], rows), "", "</div>", "");
    }
  }
  return lines;
}

function renderClass(m, name) {
  const { js, anchors } = m;
  const c = js.classes.get(name);
  const lines = [`### \`${name}\``, ""];
  const experimental = js.experimental.includes(name);
  lines.push(...packagesLine(["npm only", ...(experimental ? ["experimental, from `@topolab/ot/experimental`"] : [])]).map((l) => l.replace(/`([^`]+)`/g, "<code>$1</code>")));
  const decl = [`class ${name} {`, ...c.members.map((x) => `  ${x.text};`), "}"].join("\n");
  lines.push(...tabs([["JavaScript", fence("ts", decl)], ["Python", [mdx(`Not in the Python package. ${NPM_ONLY[name]}`)]], ["Rust", [mdx(`Not in the crate. ${NPM_ONLY[name]}`)]]]));
  if (c.doc) lines.push(mdx(fromTsDoc(c.doc, anchors)), "");
  lines.push("**Members**", "", ...table(["Member", "Meaning"], c.members.map((x) => [code(`${x.static ? "static " : ""}${x.name}${x.method ? "()" : ""}`), mdx(fromTsDoc(x.doc ?? "", anchors), true)])), "");
  // The option and problem bags of its methods.
  const bags = { GpuSinkhorn: ["GpuSinkhornProblem", "GpuSinkhornOptions"], GpuMatmul: ["GpuMatmulOptions"] }[name] ?? [];
  for (const bag of bags) {
    const it = js.interfaces.get(bag);
    lines.push(`**\`${bag}\`**: ${mdx(fromTsDoc(it.doc, anchors))}`, "");
    lines.push(...table(["Field", "Meaning"], it.props.map((p) => [code(`${p.name}${p.optional ? "?" : ""}: ${p.type}`), mdx(fromTsDoc(p.doc ?? "", anchors), true)])), "");
  }
  return lines;
}

function renderAlias(m, name) {
  const { js, anchors } = m;
  const a = js.aliases.get(name);
  return [`### \`${name}\``, "", ...packagesLine(["npm only"]), ...fence("ts", a.text), "", ...(a.doc ? [mdx(fromTsDoc(a.doc, anchors)), ""] : [])];
}

function renderRustOnly(o) {
  const item = rustItem(o.item);
  const short = o.item.split("::").pop();
  return [
    `### \`${short}\``,
    "",
    ...packagesLine(["Rust only"]),
    ...tabs([
      ["JavaScript", [mdx("Not in the npm package.")]],
      ["Python", [mdx("Not in the Python package.")]],
      ["Rust", [...fence("rust", item.decl), "", `[\`${o.item}\`](${item.url}) on docs.rs.`]],
    ]),
    mdx(o.text),
    "",
  ];
}

/** The page. */
export function render() {
  const m = model();
  const { js, py } = m;
  const byName = (a, b) => a.localeCompare(b, "en", { sensitivity: "base" });
  const lines = [HEADER];
  lines.push("## Functions", "");
  for (const n of js.root.filter((n) => js.functions.has(n)).sort(byName)) lines.push(...renderFunction(m, n));
  lines.push("## Classes", "");
  for (const n of [...js.root, ...js.experimental].filter((n) => js.classes.has(n)).sort(byName)) lines.push(...renderClass(m, n));
  lines.push("## Interfaces", "", "The results of the functions (in Python, frozen dataclasses; in Rust, structs) and the npm package's input types.", "");
  for (const n of entryInterfaces(js)) lines.push(...renderResult(m, n));
  lines.push("## Type aliases", "");
  for (const n of js.root.filter((n) => js.aliases.has(n)).sort(byName)) lines.push(...renderAlias(m, n));
  lines.push("## Variables", "");
  for (const n of Object.keys(py.variables)) {
    lines.push(`### \`${n}\``, "", ...packagesLine(["Python only"]), ...fence("python", `${n}: ${py.variables[n].type}`), "", mdx(PYTHON_ONLY[n]), "");
  }
  lines.push("## In the crate only", "", "Items of the Rust crate with no function of their own in the npm and Python packages.", "");
  for (const o of m.rust.only) lines.push(...renderRustOnly(o));
  return lines.join("\n").replace(/\n{3,}/g, "\n\n").trimEnd() + "\n";
}

/**
 * The npm name of each entry with its anchor and its Python and Rust names, for the guides' notes on a missing
 * twin (src/plugins/remark-language-tabs.mjs) and the redirects of the old reference pages.
 */
export function names() {
  const m = model();
  const out = {};
  for (const n of [...m.js.functions.keys()].filter((k) => m.js.root.includes(k))) {
    const pyName = n in NPM_ONLY ? null : m.py.functions[snake(n)] ? snake(n) : null;
    const r = m.rust.functions[n];
    out[n] = { anchor: anchorOf(n), python: pyName, rust: r ? r.items[0] : null };
  }
  for (const n of [...m.js.root, ...m.js.experimental].filter((k) => m.js.classes.has(k))) out[n] = { anchor: anchorOf(n), python: null, rust: null };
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
    out[`api/js/${mod}/${kind(n)}/${n.toLowerCase()}/`] = `api/#${owners.has(n) ? anchorOf(owners.get(n)) : anchorOf(n)}`;
  }
  return out;
}

function main(argv) {
  const page = render();
  const issues = problems();
  if (argv[0] === "--check") {
    let failed = false;
    if (readFileSync(PAGE, "utf8") !== page) {
      console.error("content/api/index.mdx differs from its sources: run node scripts/api-reference.mjs");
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
