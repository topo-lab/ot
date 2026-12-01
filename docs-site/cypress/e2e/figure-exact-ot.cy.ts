/**
 * End-to-end test of the Exact OT figure (guides/exact-ot): it computes on view in auto mode with the values
 * of the integration test, reacts to its controls and to the keyboard, computes nothing in manual mode or
 * while hidden, and fits a 390 px screen.
 */
const FIG = "[data-testid=exact-ot-figure]";
const PATH = "/guides/exact-ot/";

const visitWith = (mode: "auto" | "manual", collapsed = false) =>
  cy.visit(PATH, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", mode);
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", collapsed ? "1" : "0");
    },
  });

const ready = () => cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");

describe("Exact OT figure", () => {
  it("computes in auto mode and reacts to the metric, the weights and the arrow keys", () => {
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=exact-cost]", { timeout: 30000 }).should("have.text", "0.3386");
    cy.get("[data-testid=exact-pivots]").should("have.text", "0");
    cy.get("[data-testid=exact-verify]").should("have.text", "ok");
    cy.get(`${FIG} .ot-fig__flow`).should("have.length", 5);

    cy.get("[data-testid=exact-metric-euclidean]").click().should("have.attr", "aria-pressed", "true");
    cy.get("[data-testid=exact-cost]").should("have.text", "0.5696");

    cy.get("[data-testid=exact-weights-unequal]").click();
    cy.get("[data-testid=exact-cost]").should("have.text", "0.5403");
    cy.get("[data-testid=exact-pivots]").should("have.text", "7");
    cy.get("[data-testid=exact-support]").should("have.text", "9 of at most 9");
    cy.get("[data-testid=exact-verify]").should("have.text", "ok");

    // Move source 1 with the keyboard: the cost changes and the plan stays certified.
    cy.get(`${FIG} [aria-label^="Source 1 at"]`).focus().type("{rightarrow}{rightarrow}{rightarrow}");
    cy.get(`${FIG} [aria-label^="Source 1 at (0.48, 0.60)"]`).should("exist");
    cy.get("[data-testid=exact-cost]").should("not.have.text", "0.5403");
    cy.get("[data-testid=exact-verify]").should("have.text", "ok");
    cy.get(FIG).contains("button", "Reset points").click();
    cy.get("[data-testid=exact-cost]").should("have.text", "0.5403");

    cy.get(`${FIG} details summary`).click();
    cy.get(`${FIG} details table tbody tr`).should("have.length", 9);
  });

  it("loads no WebAssembly in manual mode until the compute button", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("manual");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=exact-cost]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Compute the plan").click();
    cy.get("[data-testid=exact-cost]", { timeout: 30000 }).should("have.text", "0.3386");
    cy.get(FIG).contains("button", "Compute again");
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", true);
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=exact-cost]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=exact-cost]", { timeout: 30000 }).should("have.text", "0.3386");
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    cy.get("[data-testid=exact-cost]", { timeout: 30000 }).should("have.text", "0.3386");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
