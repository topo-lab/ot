/**
 * End-to-end test of the sliced Wasserstein figure (guides/one-d-and-sliced): it computes on view in auto mode
 * with the values of the integration test, reacts to the count and the seed, computes nothing in manual mode
 * or while hidden, and fits a 390 px screen.
 */
const FIG = "[data-testid=sliced-figure]";
const PATH = "/guides/one-d-and-sliced/";

const visitWith = (mode: "auto" | "manual", collapsed = false) =>
  cy.visit(PATH, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", mode);
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", collapsed ? "1" : "0");
    },
  });

const ready = () => cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");

const setRange = (selector: string, value: number) =>
  cy.get(selector).then(($el) => {
    const el = $el[0] as HTMLInputElement;
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(el, String(value));
    el.dispatchEvent(new Event("input", { bubbles: true }));
  });

describe("Sliced Wasserstein figure", () => {
  it("computes in auto mode and reacts to the count and the seed", () => {
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=sliced-sw]", { timeout: 30000 }).should("have.text", "0.2924");
    cy.get("[data-testid=sliced-reference]").should("have.text", "0.3017");
    cy.get("[data-testid=sliced-count]").should("have.text", "16");
    cy.get(`${FIG} .ot-sliced__spoke`).should("have.length", 16);

    setRange("[data-testid=sliced-count-range]", 8);
    cy.get("[data-testid=sliced-count]").should("have.text", "256");
    cy.get("[data-testid=sliced-sw]").should("have.text", "0.2953");
    cy.get(`${FIG} .ot-sliced__spoke`).should("have.length", 256);

    setRange("[data-testid=sliced-count-range]", 4);
    setRange("[data-testid=sliced-seed-range]", 3);
    cy.get("[data-testid=sliced-sw]").should("have.text", "0.2594");
    cy.get("[data-testid=sliced-reference]").should("have.text", "0.3017");
  });

  it("loads no WebAssembly in manual mode until the compute button", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("manual");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=sliced-sw]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Compute SW").click();
    cy.get("[data-testid=sliced-sw]", { timeout: 30000 }).should("have.text", "0.2924");
    cy.get(FIG).contains("button", "Compute again");
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", true);
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=sliced-sw]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=sliced-sw]", { timeout: 30000 }).should("have.text", "0.2924");
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    cy.get("[data-testid=sliced-sw]", { timeout: 30000 }).should("have.text", "0.2924");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
