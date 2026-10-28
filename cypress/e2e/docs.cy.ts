// The same smoke checks as ot-site's docs journeys: every page renders, search finds "sinkhorn", the live
// example produces output, and nothing overflows horizontally at 390px.
const VIEWPORTS = [
  { name: "desktop", width: 1440, height: 900 },
  { name: "phone", width: 390, height: 844 },
] as const;

const PAGES: string[] = [];
before(() => {
  cy.request("/sitemap-0.xml").then((r) => {
    const locs = [...String(r.body).matchAll(/<loc>https:\/\/topolab\.ai\/ot(\/[^<]*)<\/loc>/g)];
    PAGES.splice(0, PAGES.length, ...locs.map((m) => m[1]));
    expect(PAGES.length, "pages in the sitemap").to.be.greaterThan(20);
  });
});

function assertNoOverflow() {
  cy.window().then((win) => {
    const sw = win.document.documentElement.scrollWidth;
    expect(sw, `scrollWidth at ${win.location.pathname}`).to.be.at.most(win.innerWidth + 1);
  });
}

for (const vp of VIEWPORTS) {
  describe(`docs at ${vp.width}×${vp.height}`, () => {
    beforeEach(() => cy.viewport(vp.width, vp.height));

    it("renders every page without horizontal overflow", () => {
      cy.wrap(null).then(() => {
        for (const page of PAGES) {
          cy.visit(page);
          cy.get("h1").should("not.be.empty");
          cy.get(".sl-markdown-content").find("p, li, table, pre").should("exist");
          assertNoOverflow();
          cy.get("body").invoke("prop", "innerText").should("not.match", /PLACEHOLDER|lorem ipsum|github\.com\/topo-lab/);
        }
      });
    });

    it("runs the live example with the real wasm", () => {
      cy.visit("/getting-started/");
      cy.get("astro-island").should("not.have.attr", "ssr"); // hydrated
      cy.get("#run-example").scrollIntoView().contains("button", "Run example").click();
      cy.get('[data-testid="run-example-output"]', { timeout: 30000 })
        .should("contain.text", "emd cost         1.333333")
        .and("contain.text", "emdVerify        ok: true")
        .and("contain.text", "sinkhorn cost    1.3334")
        .and("contain.text", "converged        true");
      cy.screenshot(`${vp.name}-run-example`, { capture: "viewport", overwrite: true });
    });

    it("finds sinkhorn in the search and opens a result", () => {
      cy.visit("/");
      cy.get('button[data-open-modal]').filter(":visible").first().click();
      cy.get("dialog[open] input").type("sinkhorn");
      cy.get("dialog[open] .pagefind-ui__result-link", { timeout: 20000 }).should("have.length.at.least", 3);
      cy.screenshot(`${vp.name}-search`, { capture: "viewport", overwrite: true });
      cy.get("dialog[open] .pagefind-ui__result-link").first().click();
      cy.get("h1").should("not.be.empty");
      cy.location("pathname").should("match", /^\/ot\/.+/);
    });
  });
}

describe("chrome", () => {
  it("draws no divider after the empty social-icons slot of the header", () => {
    cy.visit("/");
    cy.get("header .social-icons").then(($el) => {
      expect(getComputedStyle($el[0]!, "::after").display).to.eq("none");
    });
  });

  it("keeps the footer out of the search index", () => {
    cy.visit("/");
    cy.get(".topolab-footer").should("have.attr", "data-pagefind-ignore");
    cy.get('button[data-open-modal]').filter(":visible").first().click();
    cy.get("dialog[open] input").type("optimal transport");
    cy.get("dialog[open] .pagefind-ui__result-link", { timeout: 20000 }).should("have.length.at.least", 1);
    cy.get("dialog[open] .pagefind-ui__results").should("not.contain.text", "© 2026 topolab");
  });

  it("scrolls the sidebar to the current page on a deep link into the API reference", () => {
    cy.viewport(1440, 600);
    cy.visit("/api/topolab/ot-wasm/interfaces/unbalancedoptions/");
    cy.get("#starlight__sidebar").then(($pane) => {
      const box = $pane[0]!.getBoundingClientRect();
      const link = $pane[0]!.querySelector('[aria-current="page"]')!.getBoundingClientRect();
      expect(link.top, "link top").to.be.at.least(box.top);
      expect(link.bottom, "link bottom").to.be.at.most(box.bottom);
    });
  });
});

/** Types a query into the open search dialog and checks the first result's link. */
function firstResult(query: string, href: RegExp) {
  cy.get("dialog[open] input").clear().type(query);
  cy.get("dialog[open] .pagefind-ui__result-link", { timeout: 20000 }).should(($links) => {
    expect($links.first().attr("href"), `first result for "${query}"`).to.match(href);
  });
}

describe("search ranking", () => {
  it("lists the guide first for a concept and the API page first for a symbol", () => {
    cy.visit("/");
    cy.get("button[data-open-modal]").filter(":visible").first().click();
    firstResult("sinkhorn", /\/ot\/guides\/sinkhorn-cpu\/$/);
    firstResult("gromov wasserstein", /\/ot\/guides\/gromov-wasserstein\/$/);
    firstResult("barycenter", /\/ot\/guides\/barycenters\/$/);
    firstResult("sinkhornDivergence", /\/ot\/api\/topolab\/ot-wasm\/functions\/sinkhorndivergence\/$/);
    firstResult("emdVerify", /\/ot\/api\/topolab\/ot-wasm\/functions\/emdverify\/$/);
  });
});
