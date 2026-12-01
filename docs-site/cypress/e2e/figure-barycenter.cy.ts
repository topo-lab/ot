/**
 * End-to-end test of the Barycenters figure (guides/barycenters): it computes on view in auto mode with the
 * values of the integration test, reacts to ε, the method and λ, computes nothing in manual mode or while
 * hidden, and fits a 390 px screen.
 */
const FIG = "[data-testid=barycenter-figure]";
const PATH = "/guides/barycenters/";

const visitWith = (mode: "auto" | "manual", collapsed = false) =>
  cy.visit(PATH, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", mode);
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", collapsed ? "1" : "0");
    },
  });

const ready = () => cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");

/** Sets a React-controlled range input as a user would, firing input and change. */
function setRange(selector: string, value: number) {
  cy.get(selector).then(($el) => {
    const input = $el[0] as HTMLInputElement;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
    setter.call(input, String(value));
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
}

describe("Barycenters figure", () => {
  it("computes in auto mode and reacts to ε, the method and λ", () => {
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=bary-sd]", { timeout: 30000 }).should("have.text", "0.093 (exact 0.060)");
    cy.get("[data-testid=bary-iterations]").should("have.text", "11");
    cy.get("[data-testid=bary-converged]").should("have.text", "true");
    cy.get("[data-testid=bary-residual]").should("have.text", "2.1e-6");
    cy.get(`${FIG} [data-testid=bary-curve]`).should("exist");

    cy.get('[data-testid="bary-reg-0.02"]').click().should("have.attr", "aria-pressed", "true");
    cy.get("[data-testid=bary-sd]").should("have.text", "0.117 (exact 0.060)");
    cy.get('[data-testid="bary-reg-0.01"]').click();

    cy.get("[data-testid=bary-method-debiased]").click().should("have.attr", "aria-pressed", "true");
    cy.get("[data-testid=bary-sd]").should("have.text", "0.061 (exact 0.060)");
    cy.get("[data-testid=bary-iterations]").should("have.text", "83");

    setRange("[data-testid=bary-lambda]", 0.25);
    cy.get("[data-testid=bary-lambda-value]").should("have.text", "0.25");
    cy.get("[data-testid=bary-sd]").should("have.text", "0.052 (exact 0.050)");
    cy.get("[data-testid=bary-iterations]").should("have.text", "63");
  });

  it("loads no WebAssembly in manual mode until the compute button", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("manual");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=bary-iterations]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Compute the barycenter").click();
    cy.get("[data-testid=bary-sd]", { timeout: 30000 }).should("have.text", "0.093 (exact 0.060)");
    cy.get(FIG).contains("button", "Compute again");
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", true);
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=bary-sd]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=bary-sd]", { timeout: 30000 }).should("have.text", "0.093 (exact 0.060)");
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    cy.get("[data-testid=bary-sd]", { timeout: 30000 }).should("have.text", "0.093 (exact 0.060)");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
