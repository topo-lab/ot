/**
 * End-to-end test of the Gromov–Wasserstein figure (guides/gromov-wasserstein): it computes on view in auto mode
 * with the values of the integration test, reacts to the stretch and to ε, computes nothing in manual mode or
 * while hidden, and fits a 390 px screen.
 */
const FIG = "[data-testid=gromov-figure]";
const PATH = "/guides/gromov-wasserstein/";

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

describe("Gromov–Wasserstein figure", () => {
  it("computes in auto mode and reacts to the stretch and to ε", () => {
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=gw-cost]", { timeout: 30000 }).should("have.text", "6.20e-4");
    cy.get("[data-testid=gw-converged]").should("have.text", "true");
    cy.get("[data-testid=gw-iterations]").should("have.text", "19");
    cy.get("[data-testid=gw-own]").should("have.text", "10 of 10");
    cy.get(`${FIG} [data-sender]`).should("have.length", 10);

    setRange("[data-testid=gw-stretch]", 2);
    cy.get("[data-testid=gw-stretch-value]").should("have.text", "2.00");
    cy.get("[data-testid=gw-cost]").should("have.text", "5.99e-2");
    cy.get("[data-testid=gw-own]").should("have.text", "10 of 10");

    cy.get('[data-testid="gw-reg-0.002"]').click().should("have.attr", "aria-pressed", "true");
    cy.get("[data-testid=gw-cost]").should("have.text", "6.16e-2");
    cy.get("[data-testid=gw-iterations]").should("have.text", "67");
    cy.get("[data-testid=gw-own]").should("have.text", "7 of 10");
    // Target 7 (index 6) now gets the most mass from source 8.
    cy.get(`${FIG} [data-sender="6"]`).should("have.text", "8");
  });

  it("loads no WebAssembly in manual mode until the compute button", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("manual");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=gw-cost]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Compute the coupling").click();
    cy.get("[data-testid=gw-cost]", { timeout: 30000 }).should("have.text", "6.20e-4");
    cy.get(FIG).contains("button", "Compute again");
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", true);
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=gw-cost]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=gw-cost]", { timeout: 30000 }).should("have.text", "6.20e-4");
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    cy.get("[data-testid=gw-cost]", { timeout: 30000 }).should("have.text", "6.20e-4");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
