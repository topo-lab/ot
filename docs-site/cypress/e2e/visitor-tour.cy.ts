/// <reference types="cypress" />
/**
 * A visitor's tour of the whole site, every page read from the sitemap (2026-12-03):
 *  1. every page opens in each language with no error, one h1, and no code block with another language's install
 *     line (the overview's table names all three packages, by design: tables are not code blocks);
 *  2. every page fits a 390 px phone, with nothing scrolling sideways;
 *  3. search finds pages and leads to one;
 *  4. an address the site does not have answers with the site's 404 page.
 * The live examples are set to manual, so that the tour measures the pages, not the computations (code-blocks.cy.ts
 * and auto-run-switch.cy.ts run those).
 *
 * The same file is in the TDA docs (tda repository) and the OT docs (ot repository); a change is copied across.
 */

const LANGS = ["typescript", "python", "rust"] as const;
const INSTALL: Record<(typeof LANGS)[number], RegExp> = {
  typescript: /\bnpm install @topolab\//,
  python: /\bpip install topolab-/,
  rust: /\bcargo add topolab-/,
};

/** The site's pages, as paths under the base Cypress serves, from the sitemap. */
function pages(): Cypress.Chainable<string[]> {
  return cy.request("sitemap-0.xml").then((res) => {
    const paths = [...String(res.body).matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => new URL(m[1]).pathname);
    const base = paths.reduce((a, b) => (a.length <= b.length ? a : b));
    return paths.map((p) => "/" + p.slice(base.length));
  });
}

/**
 * Opens a page with the live examples on manual, the language chosen, and console.error watched, and waits until it
 * is the page shown: the address is its own and the document has loaded (a page change is animated, and the page
 * before can still be on screen for a moment).
 */
function open(path: string, lang?: string) {
  cy.visit(lang ? `${path}?lang=${lang}` : path, {
    onBeforeLoad(win) {
      win.localStorage.setItem("topolab-docs:live-examples", "manual");
      cy.stub(win.console, "error").as("consoleError");
    },
  });
  cy.location("pathname").should("match", new RegExp(`${path.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`));
  cy.document().its("readyState").should("eq", "complete");
  cy.get("html").should("not.have.attr", "data-astro-transition");
}

describe("every page, in each language", () => {
  it("opens with no error, one h1, and no code block with another language's install line", () => {
    pages().then((list) => {
      expect(list.length, "pages in the sitemap").to.be.greaterThan(10);
      for (const path of list) {
        for (const lang of LANGS) {
          open(path, lang);
          cy.get("main h1").should("have.length", 1);
          cy.get("@consoleError").should("not.have.been.called");
          cy.get("main").then(($main) => {
            const shown = [...$main[0].querySelectorAll("pre")]
              .filter((el) => (el as HTMLElement).offsetHeight > 0)
              .map((el) => el.textContent ?? "")
              .join("\n");
            for (const other of LANGS.filter((l) => l !== lang)) {
              expect(
                INSTALL[other].test(shown),
                `${path}?lang=${lang} shows the ${other} install line`,
              ).to.equal(false);
            }
          });
        }
      }
    });
  });
});

describe("every page at phone width", () => {
  it("fits 390 px, nothing scrolling sideways", () => {
    cy.viewport(390, 844);
    pages().then((list) => {
      for (const path of list) {
        open(path);
        cy.get("main h1").should("be.visible");
        // Retried until the page has settled (fonts and code blocks lay out after load); an overflow that stays fails.
        cy.document().should((doc) => {
          const over = doc.documentElement.scrollWidth - doc.documentElement.clientWidth;
          expect(over, `${path} scrolls sideways by ${over}px`).to.be.at.most(0);
        });
      }
    });
  });
});

describe("search", () => {
  it("finds pages and leads to one", () => {
    open("/");
    cy.get("header").contains("button", "Search").click();
    cy.get('dialog[open] input[type="search"], .pagefind-ui__search-input')
      .first()
      .type("persistence", { delay: 20 });
    cy.get(".pagefind-ui__result", { timeout: 10000 }).should("have.length.greaterThan", 0);
    cy.get(".pagefind-ui__result-link").first().click();
    cy.get("main h1").should("be.visible");
    cy.location("pathname").should("not.eq", "/");
  });
});

describe("an address the site does not have", () => {
  it("answers 404 with the site's page, which leads back", () => {
    cy.request({ url: "/no-such-page/", failOnStatusCode: false }).its("status").should("eq", 404);
    cy.visit("/no-such-page/", { failOnStatusCode: false });
    cy.get("main h1").should("be.visible");
    cy.get("header a").first().should("have.attr", "href");
  });
});
