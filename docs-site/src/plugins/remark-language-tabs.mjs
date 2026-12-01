/**
 * The language blocks of the MDX pages: every `<Tabs syncKey="language">`, whose `<TabItem>`s are labelled
 * JavaScript, Python and Rust, in that order (a missing one is allowed, JavaScript is not). The language choice
 * (src/scripts/code-language.ts) opens the reader's language in every block; this plugin prepares each block
 * for it at build time:
 *
 *   - each panel starts with its language's name, a `.language-label` paragraph that the CSS shows only when
 *     the reader shows all languages (src/styles/code-language.css), so the stacked panels are labelled;
 *   - a block without a panel for Python or Rust gets one: a `.language-fallback` note that names the
 *     functions of the JavaScript panel in that language, each linked to its entry in the API reference (or
 *     says that they are in the npm package only). With that panel open, the CSS shows the JavaScript panel
 *     under the note, so the reader sees the example and where its counterparts are, not an empty box.
 *
 * `names` maps each npm function or class to its anchor in the API reference and its Python and Rust names
 * (scripts/api-reference.mjs `names()`). A block with an unknown label, a label twice, or no JavaScript
 * panel fails the build.
 */
import { visit, SKIP } from "unist-util-visit";

export const LANGUAGES = ["JavaScript", "Python", "Rust"];
/** The npm functions a code block uses that are plumbing of the npm package, not computations. */
const PLUMBING = new Set(["load", "unload", "isLoaded", "pointCloud", "version"]);

const attr = (node, name) => node.attributes?.find((a) => a.type === "mdxJsxAttribute" && a.name === name)?.value;
const isTabs = (node) => node.type === "mdxJsxFlowElement" && node.name === "Tabs" && attr(node, "syncKey") === "language";
const isItem = (node) => node.type === "mdxJsxFlowElement" && node.name === "TabItem";

const text = (value) => ({ type: "text", value });
const inlineCode = (value) => ({ type: "inlineCode", value });
const link = (url, children) => ({ type: "link", url, children });

/** The names a JavaScript code block imports from the package. */
export function importedNames(code) {
  const out = [];
  for (const m of code.matchAll(/import\s*\{([^}]*)\}\s*from\s*["']@topolab\/ot(?:\/experimental)?["']/g))
    for (const part of m[1].split(",")) {
      const name = part.trim().split(/\s+as\s+/)[0];
      if (name) out.push(name);
    }
  for (const m of code.matchAll(/\bot\.([A-Za-z][A-Za-z0-9]*)\s*\(/g)) out.push(m[1]);
  return [...new Set(out)];
}

/** A comma-separated list of inline nodes, "a, b and c". */
function list(items) {
  const out = [];
  items.forEach((item, i) => {
    if (i > 0) out.push(text(i === items.length - 1 ? " and " : ", "));
    out.push(item);
  });
  return out;
}

/** The note of a block that has no panel for `language`. */
export function fallbackNote(language, used, names) {
  const key = language === "Python" ? "python" : "rust";
  const computed = used.filter((n) => names[n] && !PLUMBING.has(n));
  const there = computed.filter((n) => names[n][key]);
  const missing = computed.filter((n) => !names[n][key]);
  const children = [text(`No ${language} version of this example; the JavaScript follows.`)];
  if (there.length) {
    children.push(text(` In ${language}: `));
    children.push(
      ...list(
        there.map((n) => {
          const shown = key === "python" ? names[n].python : names[n].rust;
          return link(`/api/#${names[n].anchor}`, [inlineCode(shown)]);
        }),
      ),
    );
    children.push(text("."));
  }
  if (missing.length) {
    children.push(text(" "));
    children.push(...list(missing.map((n) => link(`/api/#${names[n].anchor}`, [inlineCode(n)]))));
    children.push(text(missing.length === 1 ? " is in the npm package only." : " are in the npm package only."));
  }
  return {
    type: "paragraph",
    data: { hName: "p", hProperties: { className: ["language-fallback"] } },
    children,
  };
}

function label(language) {
  return {
    type: "paragraph",
    data: { hName: "p", hProperties: { className: ["language-label"], dataPagefindIgnore: "" } },
    children: [text(language)],
  };
}

/** The remark plugin; `names` as described above. */
export function remarkLanguageTabs({ names = {} } = {}) {
  return (tree, file) => {
    visit(tree, (node) => {
      if (!isTabs(node)) return;
      const where = `${file.path ?? "a page"}, line ${node.position?.start.line ?? "?"}`;
      const items = node.children.filter(isItem);
      const labels = items.map((item) => attr(item, "label"));
      for (const l of labels) if (!LANGUAGES.includes(l)) throw new Error(`${where}: a language tab labelled "${l}"; use ${LANGUAGES.join(", ")}`);
      if (new Set(labels).size !== labels.length) throw new Error(`${where}: a language appears twice`);
      if (labels[0] !== "JavaScript") throw new Error(`${where}: a language block starts with its JavaScript panel`);
      const order = labels.map((l) => LANGUAGES.indexOf(l));
      if (order.some((v, i) => i > 0 && v < order[i - 1])) throw new Error(`${where}: the panels go JavaScript, Python, Rust`);
      for (const item of items) item.children.unshift(label(attr(item, "label")));
      const jsCode = [];
      visit(items[0], "code", (c) => {
        if (/^(js|javascript|ts|typescript)$/.test(c.lang ?? "")) jsCode.push(c.value);
      });
      const used = importedNames(jsCode.join("\n"));
      for (const language of LANGUAGES.slice(1)) {
        if (labels.includes(language)) continue;
        const panel = {
          type: "mdxJsxFlowElement",
          name: "TabItem",
          attributes: [{ type: "mdxJsxAttribute", name: "label", value: language }],
          children: [fallbackNote(language, used, names)],
        };
        const at = node.children.indexOf(items[items.length - 1]) + 1;
        // Keep the order JavaScript, Python, Rust.
        const before = node.children.findIndex((c) => isItem(c) && LANGUAGES.indexOf(attr(c, "label")) > LANGUAGES.indexOf(language));
        node.children.splice(before === -1 ? at : before, 0, panel);
        items.splice(before === -1 ? items.length : items.findIndex((c) => LANGUAGES.indexOf(attr(c, "label")) > LANGUAGES.indexOf(language)), 0, panel);
      }
      return SKIP;
    });
  };
}
