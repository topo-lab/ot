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
