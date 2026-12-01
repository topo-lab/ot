/**
 * End-to-end test of the certificate figure (guides/certificates): it computes on view in auto mode with the
 * values of the integration test, reacts to the tol buttons and the δ slider, computes nothing in manual mode
 * or while hidden, and fits a 390 px screen.
 */
const FIG = "[data-testid=certificate-figure]";
const PATH = "/guides/certificates/";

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

describe("certificate figure", () => {
  it("computes in auto mode and reacts to tol and δ", () => {
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=certificate-g]", { timeout: 30000 }).should("have.text", "2.64e-9");
    cy.get("[data-testid=certificate-delta]").should("have.text", "1.0e-8");
    cy.get("[data-testid=certificate-s]").should("have.text", "0.302480");
    cy.get("[data-testid=certificate-v]").should("have.text", "0");
    cy.get("[data-testid=certificate-bound]").should("have.text", "3.02e-10");
    cy.get("[data-testid=certificate-verify]").should("have.text", "fails");
    cy.get("[data-testid=certificate-reason]").should("contain.text", "duality gap: slackness 2.64");
    cy.get("[data-testid=certificate-crossing]").should("have.text", "δ = 1.1e-9");

    cy.get("[data-testid=certificate-tol-1e-6]").click().should("have.attr", "aria-pressed", "true");
    cy.get("[data-testid=certificate-verify]").should("have.text", "ok");
    cy.get("[data-testid=certificate-bound]").should("have.text", "3.02e-7");
    cy.get("[data-testid=certificate-crossing]").should("have.text", "δ = 1.1e-6");

    // δ = 1e-12 at the slider's start: ok at tol 1e-9 too
    cy.get("[data-testid=certificate-tol-1e-9]").click();
    cy.get("[data-testid=certificate-verify]").should("have.text", "fails");
    setRange("[data-testid=certificate-delta-range]", 0);
    cy.get("[data-testid=certificate-delta]").should("have.text", "1.0e-12");
    cy.get("[data-testid=certificate-verify]").should("have.text", "ok");
  });

  it("loads no WebAssembly in manual mode until the compute button", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("manual");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=certificate-g]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Check the certificate").click();
    cy.get("[data-testid=certificate-g]", { timeout: 30000 }).should("have.text", "2.64e-9");
    cy.get(FIG).contains("button", "Compute again");
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", true);
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=certificate-g]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=certificate-g]", { timeout: 30000 }).should("have.text", "2.64e-9");
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    cy.get("[data-testid=certificate-g]", { timeout: 30000 }).should("have.text", "2.64e-9");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
