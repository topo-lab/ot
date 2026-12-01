/**
 * End-to-end test of the Sinkhorn figure (guides/sinkhorn-cpu): it computes on view in auto mode with the
 * values of the integration test, reacts to the ε slider, computes nothing in manual mode or while hidden,
 * and fits a 390 px screen.
 */
const FIG = "[data-testid=sinkhorn-figure]";
const PATH = "/guides/sinkhorn-cpu/";

const visitWith = (mode: "auto" | "manual", collapsed = false) =>
  cy.visit(PATH, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", mode);
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", collapsed ? "1" : "0");
    },
  });

const ready = () => cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");

/** Sets a range input's value as a user's drag does, firing React's change handler. */
const setRange = (sel: string, value: number) =>
  cy.get(sel).then(($el) => {
    const el = $el[0] as HTMLInputElement;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
    setter.call(el, String(value));
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  });

describe("Sinkhorn figure", () => {
  it("computes in auto mode and reacts to the ε slider", () => {
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=sinkhorn-cost]", { timeout: 30000 }).should("have.text", "0.3580");
    cy.get("[data-testid=sinkhorn-eps]").should("have.text", "0.05");
    cy.get("[data-testid=sinkhorn-iterations]").should("have.text", "17");
    cy.get("[data-testid=sinkhorn-marginal-error]").should("have.text", "1.05e-10");
    cy.get("[data-testid=sinkhorn-converged]").should("have.text", "true");
    cy.get(`${FIG} .ot-sk__ring`).should("have.length", 5);

    setRange("[data-testid=sinkhorn-eps-range]", 0);
    cy.get("[data-testid=sinkhorn-eps]").should("have.text", "0.003");
    cy.get("[data-testid=sinkhorn-cost]").should("have.text", "0.3390");
    cy.get("[data-testid=sinkhorn-iterations]").should("have.text", "783");

    setRange("[data-testid=sinkhorn-eps-range]", 15);
    cy.get("[data-testid=sinkhorn-eps]").should("have.text", "1");
    cy.get("[data-testid=sinkhorn-cost]").should("have.text", "0.3917");
    cy.get("[data-testid=sinkhorn-iterations]").should("have.text", "4");
  });

  it("loads no WebAssembly in manual mode until the compute button", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("manual");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=sinkhorn-cost]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Compute the plans").click();
    cy.get("[data-testid=sinkhorn-cost]", { timeout: 30000 }).should("have.text", "0.3580");
    cy.get(FIG).contains("button", "Compute again");
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", true);
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=sinkhorn-cost]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=sinkhorn-cost]", { timeout: 30000 }).should("have.text", "0.3580");
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    cy.get("[data-testid=sinkhorn-cost]", { timeout: 30000 }).should("have.text", "0.3580");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
