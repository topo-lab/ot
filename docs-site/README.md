# docs-site: the topolab OT documentation

The documentation of topolab OT (`@topolab/ot`) on Astro + Starlight, served at topolab.ai/ot/docs/. It lives in the library
repository, so a change to the API and its documentation land together.

- `content/`: the pages (`nav.json` is the sidebar; `content/_CONVENTIONS.md` says how a page is written);
  `src/integrations/shared-content.mjs` copies them into `src/content/docs/` at build and dev time
  (git-ignored), so edit `content/`, never the copy. The Changelog page is the repository's `CHANGELOG.md`.
- One page for three languages: the reader picks JavaScript, Python, Rust or all three in the header (or in a
  code block's tabs, or with `?lang=`), and every `<Tabs syncKey="language">` block shows it
  (`src/scripts/code-language.ts`, `src/plugins/remark-language-tabs.mjs`, `src/styles/code-language.css`).
- `src/figures/`: the live figures the guides import (`@ot-docs/figures/<Name>Figure`). Each computes with the
  package in the page; `LiveFigure.tsx` is the frame they share (auto-run switch, Hide/Show, compute button).
  Each has unit tests of its helpers (`test/unit/`), an integration test against the package
  (`test/integration/`) and a Cypress test (`cypress/e2e/figure-*.cy.ts`).
- The API reference, `content/api/index.mdx`, is generated: `node scripts/api-reference.mjs` writes it from the
  installed package's declarations, `content/_reference/python.json` (`python/scripts/api_reference.py`, run with
  the Python package installed) and `content/_reference/rust.json` with the crate's source. The unit tests fail
  when it is stale or when the packages disagree.
- Moved pages (the old references under `api/js/` and `api/python/`, the Python and Rust getting-started pages)
  are written into the build as redirects (`src/integrations/redirects.mjs`).
- `vercel.json`'s `script-src` lists the SHA-256 of every inline script; `test/integration/site.test.ts` fails
  on one that is missing.
- `vendor/topolab-ot-0.2.0.tgz` is the packed library the site installs, as any user would. Refresh it from
  `../packages/ot-wasm` (`npm pack`), and write the new tarball's integrity into `package-lock.json`: npm keeps the
  old integrity for a changed file under the same name.

Commands: `npm run dev`, `npm run check`, `npm run build`, `npm run preview`, `npm run test:unit`,
`npm run test:integration` (against the build), `npm run test:e2e` (against the preview), `npm run gate` (all of them).
