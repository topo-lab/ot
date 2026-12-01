// @ts-check
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "astro/config";
import { unified } from "@astrojs/markdown-remark";
import react from "@astrojs/react";
import starlight from "@astrojs/starlight";
import tailwindcss from "@tailwindcss/vite";
import starlightLinksValidator from "starlight-links-validator";
import starlightTypeDoc, { typeDocSidebarGroup } from "starlight-typedoc";
import { mainSkipTarget } from "./src/integrations/main-skip-target.mjs";
import { liveExamples } from "./src/integrations/live-examples.mjs";
import { codeBlockNames } from "./src/plugins/code-block-names.mjs";
import { remarkCitations } from "./src/plugins/remark-citations.mjs";
import { sharedContent } from "./src/integrations/shared-content.mjs";

const root = path.dirname(fileURLToPath(import.meta.url));

/** The docs content lives in content/; OT_DOCS_CONTENT points elsewhere. */
const CONTENT = path.resolve(root, process.env.OT_DOCS_CONTENT ?? "content");

/**
 * /ot/docs/ beside ot-site at /ot/ (topolab-site docs/URL_HIERARCHY.md); BASE_PATH=/ for a preview deployment at
 * a domain root.
 */
const base = process.env.BASE_PATH ?? "/ot/docs/";

const { default: remarkDocsLinks } = await import(/* @vite-ignore */ path.join(CONTENT, "_plugins/remark-docs-links.mjs"));

/**
 * nav.json orders the sidebar for both renderers; its "generated: api" group is TypeDoc's. starlight-typedoc
 * finds its placeholder group by label, so the placeholder goes in unchanged and nav.json's label is given
 * to the plugin instead (relabelling the placeholder left the group empty).
 */
const nav = JSON.parse(readFileSync(path.join(CONTENT, "nav.json"), "utf8"));
const apiLabel = nav.groups.find((/** @type {{ generated?: string }} */ g) => g.generated === "api")?.label ?? "API reference";
const sidebar = nav.groups.map(
  (/** @type {{ label: string, items?: (string | { label: string, link: string })[], generated?: string }} */ g) =>
    g.generated === "api"
      ? typeDocSidebarGroup
      : {
          label: g.label,
          items: (g.items ?? []).map((item) =>
            typeof item !== "string" ? { label: item.label, link: item.link } : item === "" ? { slug: "index" } : { slug: item },
          ),
        },
);

export default defineConfig({
  site: "https://topolab.ai",
  base,
  integrations: [
    sharedContent({ from: CONTENT }),
    mainSkipTarget(),
    starlight({
      title: "topolab OT",
      description:
        "Documentation of topolab OT: optimal transport in the browser, Web Workers and Node.js, from a Rust core compiled to WebAssembly.",
      favicon: "/favicon.svg",
      /**
       * Search ranks a title match through the concept and symbol fields Head.astro writes, not through
       * Pagefind's title field (which favours a camelCase API title over the guide of the same name).
       * Measured on the built index (10 queries per site): concept queries list the guide first, exact
       * symbol queries the API page; the other weights stay at Starlight's defaults.
       */
      pagefind: { ranking: { metaWeights: { title: 0, concept: 10, symbol: 5 } } },
      components: {
        Head: "./src/components/Head.astro",
        Sidebar: "./src/components/Sidebar.astro",
        SiteTitle: "./src/components/SiteTitle.astro",
        ThemeProvider: "./src/components/ThemeProvider.astro",
        ThemeSelect: "./src/components/ThemeSelect.astro",
        Footer: "./src/components/Footer.astro",
        SkipLink: "./src/components/SkipLink.astro",
      },
      customCss: ["./src/styles/global.css"],
      expressiveCode: {
        plugins: [codeBlockNames()],
        themes: ["github-dark-default"],
        styleOverrides: {
          borderRadius: "0",
          borderColor: "var(--night-line)",
          borderWidth: "0.5px",
          codeBackground: "var(--night)",
          codeFontFamily: "var(--font-mono)",
          codeFontSize: "var(--text-label)",
          codeLineHeight: "1.9",
          uiFontFamily: "var(--font-mono)",
          frames: {
            editorTabBarBackground: "var(--night-surface)",
            terminalTitlebarBackground: "var(--night-surface)",
            frameBoxShadowCssValue: "none",
          },
        },
      },
      sidebar,
      plugins: [
        starlightTypeDoc({
          entryPoints: [path.join(root, ".typedoc/ot.ts"), path.join(root, ".typedoc/experimental.ts")],
          tsconfig: path.join(root, ".typedoc/tsconfig.json"),
          // Per language: api/js/ from TypeDoc; api/python is a page of the content (python/scripts/api_reference.py),
          // and the Rust reference is docs.rs.
          output: "api/js",
          sidebar: { label: apiLabel, collapsed: true },
          typeDoc: {
            name: "@topolab/ot",
            plugin: [path.join(root, "typedoc-union-cells.mjs")],
            readme: "none",
            entryFileName: "index",
            disableSources: true,
            excludeInternal: true,
            excludePrivate: true,
            useCodeBlocks: true,
            parametersFormat: "table",
            interfacePropertiesFormat: "table",
            classPropertiesFormat: "table",
            typeDeclarationFormat: "table",
            expandParameters: true,
          },
        }),
        starlightLinksValidator({ errorOnLocalLinks: true }),
      ],
    }),
    react(),
  ],
  markdown: {
    // Starlight's own plugins (asides, headings) are added to this processor by the integration.
    processor: unified({
      remarkPlugins: [
        remarkCitations({ bibliography: path.join(CONTENT, "references.md") }),
        [remarkDocsLinks, { prefix: base, trailingSlash: true }],
      ],
    }),
  },
  vite: {
    plugins: [tailwindcss(), liveExamples(CONTENT)],
    resolve: {
      alias: {
        // The components the content imports: Getting started's example and the guides' live figures.
        "@ot-docs/RunExample": path.join(root, "src/components/RunExample.astro"),
        "@ot-docs/figures": path.join(root, "src/figures"),
      },
    },
    optimizeDeps: { exclude: ["@topolab/ot"] },
    server: { fs: { allow: [root, CONTENT] } },
  },
});
