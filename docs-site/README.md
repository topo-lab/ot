# docs-site: the topolab OT documentation

The documentation of topolab OT (`@topolab/ot`) on Astro + Starlight, served at topolab.ai/ot/docs/. It lives in the library
repository, so a change to the API and its documentation land together.

- `content/`: the pages (`nav.json` is the sidebar; `content/_CONVENTIONS.md` says how a page is written);
  `src/integrations/shared-content.mjs` copies them into `src/content/docs/` at build and dev time
  (git-ignored), so edit `content/`, never the copy. The Changelog page is the repository's `CHANGELOG.md`.
- One page for three languages: the reader picks TypeScript, Python or Rust with the language switch in the
  header (or in a code block's tabs, or with `?lang=typescript|python|rust`; `ts`, `py`, `rs`, and `javascript`,
  `js` for TypeScript), and every `<Tabs syncKey="language">` block and the API reference show it
  (`src/scripts/code-language.ts`, `src/plugins/remark-language-tabs.mjs`, `src/styles/code-language.css`). The
  choice is kept in localStorage `topolab-docs:language`; a stored `javascript` (the earlier name) or `all` (an
  earlier choice) is kept as `typescript`.
- The header and the theme, the same components under the same file names as the TDA docs (tda repository,
  `docs-site/`), so a change is copied across: the right of the header, after search, holds the language switch
  then the theme switch (`src/components/HeaderControls.astro`, in Starlight's ThemeSelect slot); on a phone both are
  in the mobile menu, labelled (`MobileMenuFooter.astro`). `LanguageSwitch.astro` is a menu button
  (`src/scripts/language-switch.ts` opens it and asks for the choice with the `topolab-docs:language` event, which
  `code-language.ts` answers). `ThemeToggle.astro` is web-ui's ThemeToggle (v0.4.5): Moon in the light theme, Sun
  in the dark, named for what pressing it does. The theme is localStorage `topolab-theme` (the key every topolab
  site uses; absent = the system setting), put on `<html>` as topolab.css's `dark` class (and Starlight's
  `data-theme`) before the first paint by `ThemeProvider.astro`, and kept current, with the system and other tabs,
  by `src/scripts/theme.ts`. The dark theme is topolab.css's `.dark` (web-ui v0.4.5, byte for byte): the Radix dark
  scales on the night ground (#111113); the figures read the theme's variables.
- Icons, inlined from `src/components/icons.ts` (`Icon.astro`), `aria-hidden`, with no request: TypeScript, Python
  and Rust from Simple Icons 16.37.0 (CC0-1.0, npm `simple-icons`, `icons/<name>.svg`), in the logos' colours
  (TypeScript #3178C6 with white letters, Python #3776AB and #FFD43B; Rust's one-colour mark in `currentColor`);
  check, chevron, moon and sun from Lucide 1.46.0 (ISC), in `currentColor`. `MarkdownContent.astro` puts the
  language's icon before each language tab's name; an unselected tab dims its name, not its icon.
- Every page as Markdown at its path with `.md` for the trailing slash (`src/pages/[...slug].md.ts`): the title, then
  the source without MDX imports, comments and components, each tab's code under its language in bold. The page title
  (`src/components/PageTitle.astro`, the same file as the TDA docs) shows the sidebar group, then Copy page (which
  copies it) and Markdown (which opens it).
- Code blocks, their run bars and outputs sit on the `--code-*` surface of `src/styles/global.css` (Radix slate: light
  in the light theme, night in the dark), and Expressive Code draws github-light-default or github-dark-default on it
  by Starlight's `data-theme`.
- `src/figures/`: the live figures the guides import (`@ot-docs/figures/<Name>Figure`). Each computes with the
  package in the page; `LiveFigure.tsx` is the frame they share (auto-run switch, Hide/Show, compute button).
  Each has unit tests of its helpers (`test/unit/`), an integration test against the package
  (`test/integration/`) and a Cypress test (`cypress/e2e/figure-*.cy.ts`).
- The API reference, `content/api/index.md`, is generated: `node scripts/api-reference.mjs` writes it from the
  installed package's declarations, `content/_reference/python.json` (`python/scripts/api_reference.py`, run with
  the Python package installed) and `content/_reference/rust.json` with the crate's source. Each entry is written
  in each language on its own (one `.lang-text` block per language): its name in that language as the heading and
  anchor (`{#name}`, `src/plugins/remark-heading-ids.mjs`, the same file as the TDA docs'), its signature,
  parameters, result, errors and the package's own text (the npm doc comment, the docstring, or the rustdoc summary
  of each crate item, linked to docs.rs). What a language lacks is said once per group, with the reason; a link to
  another language's anchor lands on the entry in the language shown. The unit tests fail when it is stale or when
  the packages disagree.
- Moved pages (the old references under `api/js/` and `api/python/`, the Python and Rust getting-started pages)
  are written into the build as redirects (`src/integrations/redirects.mjs`).
- `vercel.json`'s `script-src` lists the SHA-256 of every inline script; `test/integration/site.test.ts` fails
  on one that is missing.
- `vendor/topolab-ot-0.2.0.tgz` is the packed library the site installs, as any user would. Refresh it from
  `../packages/ot-wasm` (`npm pack`), and write the new tarball's integrity into `package-lock.json`: npm keeps the
  old integrity for a changed file under the same name.

Commands: `npm run dev`, `npm run check`, `npm run build`, `npm run preview`, `npm run test:unit`,
`npm run test:integration` (against the build), `npm run test:e2e` (against the preview), `npm run gate` (all of them).
