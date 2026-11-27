import { definePlugin } from "@expressive-code/core";

const LANGUAGE = {
  bash: "Shell",
  css: "CSS",
  html: "HTML",
  js: "JavaScript",
  jsx: "JavaScript",
  json: "JSON",
  md: "Markdown",
  mjs: "JavaScript",
  py: "Python",
  rust: "Rust",
  sh: "Shell",
  shell: "Shell",
  toml: "TOML",
  ts: "TypeScript",
  tsx: "TypeScript",
  yaml: "YAML",
  yml: "YAML",
};

/**
 * Counts are keyed by the source path. Expressive Code does not reuse one
 * parent-document object for every block, so a WeakMap on that object never
 * sees the second block.
 */
const counts = new Map();

function nextLabel(codeBlock, base) {
  const file = codeBlock.parentDocument?.sourceFilePath ?? "";
  const key = `${file}\0${base}`;
  const n = (counts.get(key) ?? 0) + 1;
  counts.set(key, n);
  return n === 1 ? base : `${base} (${n})`;
}

function findPre(node) {
  if (!node || typeof node !== "object") return;
  if (node.type === "element" && node.tagName === "pre") return node;
  for (const child of node.children ?? []) {
    const found = findPre(child);
    if (found) return found;
  }
}

/**
 * Names each code block from its filename or language. Expressive Code adds
 * `tabindex` and `role="region"` when the block actually overflows; the name
 * is what makes those regions distinguishable.
 */
export function codeBlockNames() {
  return definePlugin({
    name: "Code block names",
    hooks: {
      postprocessRenderedBlock({ codeBlock, renderData }) {
        const pre = findPre(renderData.blockAst);
        if (!pre) return;
        const langId = codeBlock.language || "text";
        const lang = LANGUAGE[langId] ?? langId;
        const title =
          typeof codeBlock.props?.title === "string"
            ? codeBlock.props.title.trim()
            : "";
        const base = title ? `${title} (${lang})` : `${lang} code`;
        pre.properties ??= {};
        pre.properties.ariaLabel = nextLabel(codeBlock, base);
      },
    },
  });
}
