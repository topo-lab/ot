/**
 * End-to-end test of the unbalanced figure (guides/unbalanced): it computes on view in auto mode with the
 * values of the integration test, reacts to the ρ slider, computes nothing in manual mode or while hidden,
 * and fits a 390 px screen.
 */
const FIG = "[data-testid=unbalanced-figure]";
const PATH = "/guides/unbalanced/";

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

describe("unbalanced figure", () => {
  it("computes in auto mode and reacts to the ρ slider", () => {
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=unbalanced-mass]", { timeout: 30000 }).should("have.text", "0.9948");
    cy.get("[data-testid=unbalanced-rho]").should("have.text", "0.1");
    cy.get("[data-testid=unbalanced-cost]").should("have.text", "0.0183");
    cy.get("[data-testid=unbalanced-far]").should("have.text", "0.0546");
    cy.get("[data-testid=unbalanced-converged]").should("have.text", "true");
    cy.get("[data-testid=unbalanced-rows]").should("exist");

    setRange("[data-testid=unbalanced-rho-range]", 12);
    cy.get("[data-testid=unbalanced-rho]").should("have.text", "10");
    cy.get("[data-testid=unbalanced-mass]").should("have.text", "1.2193");
    cy.get("[data-testid=unbalanced-far]").should("have.text", "0.3586");
    cy.get("[data-testid=unbalanced-cost]").should("have.text", "0.1039");

    setRange("[data-testid=unbalanced-rho-range]", 0);
    cy.get("[data-testid=unbalanced-mass]").should("have.text", "0.4169");
    cy.get("[data-testid=unbalanced-far]").should("have.text", "0.0000");
  });

  it("loads no WebAssembly in manual mode until the compute button", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("manual");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=unbalanced-mass]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Compute the plan").click();
    cy.get("[data-testid=unbalanced-mass]", { timeout: 30000 }).should("have.text", "0.9948");
    cy.get(FIG).contains("button", "Compute again");
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", true);
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=unbalanced-mass]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=unbalanced-mass]", { timeout: 30000 }).should("have.text", "0.9948");
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    cy.get("[data-testid=unbalanced-mass]", { timeout: 30000 }).should("have.text", "0.9948");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
