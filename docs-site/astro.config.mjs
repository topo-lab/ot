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
import { mainSkipTarget } from "./src/integrations/main-skip-target.mjs";
import { redirects } from "./src/integrations/redirects.mjs";
import { liveExamples } from "./src/integrations/live-examples.mjs";
import { codeBlockNames } from "./src/plugins/code-block-names.mjs";
import { remarkCitations } from "./src/plugins/remark-citations.mjs";
import { remarkLanguageTabs } from "./src/plugins/remark-language-tabs.mjs";
import { remarkHeadingIds } from "./src/plugins/remark-heading-ids.mjs";
import { names as apiNames, oldUrls as oldApiUrls } from "./scripts/api-reference.mjs";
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

/** nav.json orders the sidebar. */
const nav = JSON.parse(readFileSync(path.join(CONTENT, "nav.json"), "utf8"));
const sidebar = nav.groups.map((/** @type {{ label: string, items: (string | { label: string, link: string })[] }} */ g) => ({
  label: g.label,
  items: g.items.map((item) => (typeof item !== "string" ? { label: item.label, link: item.link } : item === "" ? { slug: "index" } : { slug: item })),
}));

/** Pages that moved; each old path lands on its new place (src/integrations/redirects.mjs). */
const moves = {
  ...oldApiUrls(),
  "python/getting-started/": "getting-started/?lang=python",
  "rust/getting-started/": "getting-started/?lang=rust",
};

export default defineConfig({
  site: "https://topolab.ai",
  base,
  integrations: [
    sharedContent({ from: CONTENT, changelog: path.resolve(root, "../CHANGELOG.md") }),
    mainSkipTarget(),
    redirects({ moves, base }),
    starlight({
      title: "topolab OT",
      description:
        "Documentation of topolab OT: optimal transport in the browser, Web Workers and Node.js, from a Rust core compiled to WebAssembly.",
      favicon: "/favicon.svg",
      /**
       * Search ranks a title match through the concept field Head.astro writes, not through Pagefind's title
       * field (which favours a camelCase API title over the guide of the same name). The API reference is one
       * long page; pageLength 0.25 (Starlight's default 0.75) lets a name that is one of its headings rank it
       * among the first. Measured on the built index (12 queries): concept queries list the guide first; a
       * function's name lists its guide and the reference among the first three pages.
       */
      pagefind: { ranking: { metaWeights: { title: 0, concept: 10 }, pageLength: 0.25 } },
      components: {
        Head: "./src/components/Head.astro",
        Sidebar: "./src/components/Sidebar.astro",
        SiteTitle: "./src/components/SiteTitle.astro",
        ThemeProvider: "./src/components/ThemeProvider.astro",
        // The header's right side: the language and theme switches (in the mobile menu on a phone).
        ThemeSelect: "./src/components/HeaderControls.astro",
        MobileMenuFooter: "./src/components/MobileMenuFooter.astro",
        MarkdownContent: "./src/components/MarkdownContent.astro",
        PageTitle: "./src/components/PageTitle.astro",
        Footer: "./src/components/Footer.astro",
        SkipLink: "./src/components/SkipLink.astro",
      },
      customCss: ["./src/styles/global.css", "./src/styles/code-language.css"],
      expressiveCode: {
        plugins: [codeBlockNames()],
        // Light code on the light theme, night code on the dark one: Starlight shows the theme of its data-theme.
        themes: ["github-dark-default", "github-light-default"],
        styleOverrides: {
          borderRadius: "0",
          borderColor: "var(--code-line)",
          borderWidth: "0.5px",
          codeBackground: "var(--code-bg)",
          codeFontFamily: "var(--font-mono)",
          codeFontSize: "var(--text-label)",
          codeLineHeight: "1.9",
          uiFontFamily: "var(--font-mono)",
          frames: {
            editorBackground: "var(--code-bg)",
            terminalBackground: "var(--code-bg)",
            editorTabBarBackground: "var(--code-surface)",
            terminalTitlebarBackground: "var(--code-surface)",
            frameBoxShadowCssValue: "none",
          },
        },
      },
      sidebar,
      plugins: [
        starlightLinksValidator({ errorOnLocalLinks: true }),
      ],
    }),
    react(),
  ],
  markdown: {
    // Starlight's own plugins (asides, headings) are added to this processor by the integration.
    processor: unified({
      remarkPlugins: [
        // The API reference's `{#name}` anchors (scripts/api-reference.mjs), weighed in search as Pagefind weighs headings.
        [remarkHeadingIds, { searchWeight: null }],
        [remarkLanguageTabs, { names: apiNames() }],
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
