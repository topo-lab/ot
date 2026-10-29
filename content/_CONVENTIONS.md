# Shared docs content

One source for the @topolab/ot-wasm docs, rendered by ot-site (`src/docs/`, MDX via @mdx-js/rollup) and by the
Starlight variant (`products/ot-docs-starlight`, which reads this folder through `OT_DOCS_CONTENT`). Files whose
name starts with `_` are not pages.

The portable subset both renderers accept:

- Frontmatter: `title` and `description` only. The page title is rendered from `title`; the body has no `#` heading.
- Headings `##` and `###`; their ids are github-slugger slugs in both renderers.
- Code fences with a language, GFM tables, lists, emphasis, inline code. Escape `|` inside table cells as `\|`.
- Admonitions: `:::note`, `:::tip`, `:::caution` or `:::danger`, with an optional `[Title]` (remark-directive).
- Links between pages: the root-relative docs path with a trailing slash (`/guides/exact-ot/#inputs`);
  `_plugins/remark-docs-links.mjs` rewrites them for each renderer. The API reference is not linked by path.
- Components: `.mdx` pages may import `@ot-docs/RunExample` (the live example). Each renderer aliases that
  specifier to its own implementation. No other imports.
- `nav.json` is the sidebar order for both renderers.
- `_typedoc/` holds the two TypeDoc entry points from which both renderers generate the API reference.
