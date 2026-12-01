/**
 * End-to-end test of the Reproducible directions figure (guides/random-directions): it computes on view in auto
 * mode with the values of the integration test, gives the same numbers on Draw again and for the same seed,
 * reacts to the seed, the count and the dimension, computes nothing in manual mode or while hidden, and fits a
 * 390 px screen.
 */
const FIG = "[data-testid=directions-figure]";
const PATH = "/guides/random-directions/";
const FIRST = " 0.490384";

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

const firstCell = () => cy.get("[data-testid=dir-rows] tr").first().find("td").first();

describe("Reproducible directions figure", () => {
  it("computes in auto mode, repeats a seed and reacts to the seed, the count and d", () => {
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    ready();
    firstCell().should("have.text", FIRST);
    cy.get("[data-testid=dir-rows] tr").should("have.length", 3);
    cy.get("[data-testid=dir-rows] tr").eq(1).find("td").last().should("have.text", " 0.403358");
    cy.get("[data-testid=dir-values]").should("have.text", "48 × 3");
    cy.get("[data-testid=dir-unit]").should("have.text", "2.2e-16");
    cy.get(`${FIG} [data-row]`).should("have.length", 48);

    cy.get(FIG).contains("button", "Draw again").click();
    firstCell().should("have.text", FIRST);

    setRange("[data-testid=dir-seed]", 8);
    cy.get("[data-testid=dir-seed-value]").should("have.text", "8");
    firstCell().should("have.text", " 0.221922");
    setRange("[data-testid=dir-seed]", 7);
    firstCell().should("have.text", FIRST);

    setRange("[data-testid=dir-count]", 2);
    cy.get("[data-testid=dir-rows] tr").should("have.length", 2);
    firstCell().should("have.text", FIRST);
    cy.get(`${FIG} [data-row]`).should("have.length", 2);
    setRange("[data-testid=dir-count]", 48);

    cy.get("[data-testid=dir-d-2]").click().should("have.attr", "aria-pressed", "true");
    firstCell().should("have.text", " 0.933307");
    cy.get("[data-testid=dir-values]").should("have.text", "48 × 2");
    cy.get("[data-testid=dir-unit]").should("have.text", "3.3e-16");
    cy.get(`${FIG} .ot-dir__spoke`).should("have.length", 48);
  });

  it("loads no WebAssembly in manual mode until the compute button", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("manual");
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=dir-values]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Draw the directions").click();
    firstCell().should("have.text", FIRST);
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", true);
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=dir-values]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    firstCell().should("have.text", FIRST);
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    firstCell().should("have.text", FIRST);
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
