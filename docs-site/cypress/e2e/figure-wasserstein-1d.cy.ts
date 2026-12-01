/**
 * End-to-end test of the 1-D Wasserstein figure (guides/one-d-and-sliced): it computes on view in auto mode
 * with the values of the integration test, reacts to p, the shift slider and the arrow keys, computes nothing
 * in manual mode or while hidden, and fits a 390 px screen.
 */
const FIG = "[data-testid=w1d-figure]";
const PATH = "/guides/one-d-and-sliced/";

const visitWith = (mode: "auto" | "manual", collapsed = false) =>
  cy.visit(PATH, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", mode);
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", collapsed ? "1" : "0");
    },
  });

const ready = () => cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");

/** Sets a range input as a user would (React listens to the input event). */
const setRange = (selector: string, value: number) =>
  cy.get(selector).then(($el) => {
    const el = $el[0] as HTMLInputElement;
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(el, String(value));
    el.dispatchEvent(new Event("input", { bubbles: true }));
  });

describe("1-D Wasserstein figure", () => {
  it("computes in auto mode and reacts to the arrow keys, p and the shift", () => {
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=w1d-value]", { timeout: 30000 }).should("have.text", "0.2610");
    cy.get("[data-testid=w1d-pieces]").should("have.text", "8");
    cy.get(`${FIG} .ot-w1d__piece`).should("have.length", 8);
    cy.get("[data-testid=w1d-marker]").should("exist");

    cy.get(`${FIG} [aria-label^="x value 1 at"]`).focus().type("{rightarrow}{rightarrow}{rightarrow}");
    cy.get(`${FIG} [aria-label^="x value 1 at 0.11"]`).should("exist");
    cy.get("[data-testid=w1d-value]").should("have.text", "0.2550");
    cy.get(FIG).contains("button", "Reset values").click();
    cy.get("[data-testid=w1d-value]").should("have.text", "0.2610");

    cy.get("[data-testid=w1d-p-2]").click().should("have.attr", "aria-pressed", "true");
    cy.get("[data-testid=w1d-value]").should("have.text", "0.0743");
    cy.get("[data-testid=w1d-root]").should("have.text", "0.2727");

    setRange("[data-testid=w1d-shift-range]", -0.26);
    cy.get("[data-testid=w1d-shift]").should("have.text", "-0.26");
    cy.get("[data-testid=w1d-value]").should("have.text", "0.0062");
  });

  it("loads no WebAssembly in manual mode until the compute button", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("manual");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=w1d-value]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Compute the curve").click();
    cy.get("[data-testid=w1d-value]", { timeout: 30000 }).should("have.text", "0.2610");
    cy.get(FIG).contains("button", "Compute again");
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", true);
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=w1d-value]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=w1d-value]", { timeout: 30000 }).should("have.text", "0.2610");
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    cy.get("[data-testid=w1d-value]", { timeout: 30000 }).should("have.text", "0.2610");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
