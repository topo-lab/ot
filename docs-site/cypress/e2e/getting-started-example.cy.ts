/**
 * End-to-end tests of the Getting started live example (#run-example):
 * - auto mode computes when scrolled into view and prints the values established by the integration test;
 * - manual mode loads zero WebAssembly until "Run example" is pressed;
 * - Hide example / Show example by aria-label, including persistence and skipping computation while hidden;
 * - 390 px mobile viewport renders without horizontal overflow before and after running.
 */

const visitWith = (
  path: string,
  mode: "auto" | "manual",
  extra?: (win: Cypress.AUTWindow) => void,
) =>
  cy.visit(path, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", mode);
      extra?.(win);
    },
  });

function assertNoOverflow() {
  cy.window().then((win) => {
    const sw = win.document.documentElement.scrollWidth;
    expect(sw, `scrollWidth at ${win.location.pathname}`).to.be.at.most(
      win.innerWidth + 1,
    );
  });
}

function assertExpectedOutput() {
  cy.get('[data-testid="run-example-output"]', { timeout: 30000 })
    .should("be.visible")
    .and("not.have.class", "run-example__output--error")
    .invoke("text")
    .then((text) => {
      const lines = text.split("\n");
      expect(lines).to.have.length(8);
      expect(lines[0]).to.match(/^version          \d+\.\d+\.\d+/);
      expect(lines[1]).to.eq("emd cost         1.333333");
      expect(lines[2]).to.eq("emd pivots       0");
      expect(lines[3]).to.eq("emdVerify        ok: true");
      expect(lines[4]).to.eq("sinkhorn cost    1.3334");
      expect(lines[5]).to.match(/^marginal error   \d\.\d{2}e[+-]\d+$/);
      expect(lines[6]).to.match(/^iterations       [1-9]\d*$/);
      expect(lines[7]).to.eq("converged        true");
    });
}

describe("Getting started live example (#run-example)", () => {
  it("computes automatically in auto mode and displays every expected value", () => {
    visitWith("/getting-started/", "auto", (win) => {
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", "0");
    });
    cy.get("astro-island").should("not.have.attr", "ssr");
    cy.get("#run-example").scrollIntoView();
    assertExpectedOutput();
    cy.get("#run-example .run-example__status")
      .invoke("text")
      .should("match", /^Ran in this browser in \d+\.\d{1,2} ms$/);
    cy.get("#run-example .run-example__button").should("have.text", "Run again");
    cy.get("#run-example .run-example__bar-top").should(
      "contain.text",
      "@topolab/ot 0.2.0",
    );
  });

  it("loads no WebAssembly in manual mode until Run example is clicked", () => {
    let wasmRequests = 0;
    cy.intercept("**/*.wasm", () => {
      wasmRequests++;
    });

    visitWith("/getting-started/", "manual", (win) => {
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", "0");
    });
    cy.get("astro-island").should("not.have.attr", "ssr");
    cy.get("#run-example").scrollIntoView();
    cy.get("#run-example .run-example__button").should(
      "have.text",
      "Run example",
    );
    cy.get("#run-example .run-example__status").should(
      "have.text",
      "Loads the WebAssembly module on the first run.",
    );
    cy.get('[data-testid="run-example-output"]').should("not.exist");

    cy.wait(500).then(() => {
      expect(wasmRequests, "wasm requests before clicking Run").to.eq(0);
    });

    cy.get("#run-example .run-example__button").click();
    assertExpectedOutput();
    cy.then(() => {
      expect(wasmRequests, "wasm requests after clicking Run").to.be.at.least(1);
    });
    cy.get("#run-example .run-example__button").should("have.text", "Run again");
  });

  it("toggles visibility with Hide example / Show example aria-labels and persists the choice", () => {
    visitWith("/getting-started/", "manual", (win) => {
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", "0");
    });
    cy.get("astro-island").should("not.have.attr", "ssr");
    cy.get("#run-example").scrollIntoView();

    cy.get('#run-example button[aria-label="Hide example"]')
      .should("have.attr", "aria-expanded", "true")
      .click();
    cy.get("#run-example .run-example__body").should("not.be.visible");
    cy.get('#run-example button[aria-label="Show example"]').should(
      "have.attr",
      "aria-expanded",
      "false",
    );
    cy.window().then((win) => {
      expect(
        win.localStorage.getItem("topolab-docs:live-figures-collapsed"),
      ).to.eq("1");
    });

    cy.get('#run-example button[aria-label="Show example"]').click();
    cy.get("#run-example .run-example__body").should("be.visible");
    cy.get('#run-example button[aria-label="Hide example"]').should(
      "have.attr",
      "aria-expanded",
      "true",
    );
    cy.window().then((win) => {
      expect(
        win.localStorage.getItem("topolab-docs:live-figures-collapsed"),
      ).to.eq("0");
    });
  });

  it("computes nothing while hidden in auto mode until Show example is clicked", () => {
    visitWith("/getting-started/", "auto", (win) => {
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", "1");
    });
    cy.get("astro-island").should("not.have.attr", "ssr");
    cy.get("#run-example").scrollIntoView();
    cy.get('#run-example button[aria-label="Show example"]').should(
      "have.attr",
      "aria-expanded",
      "false",
    );
    cy.get("#run-example .run-example__body").should("not.be.visible");
    cy.wait(500);
    cy.get('[data-testid="run-example-output"]').should("not.exist");

    cy.get('#run-example button[aria-label="Show example"]').click();
    cy.get('#run-example button[aria-label="Hide example"]').should(
      "have.attr",
      "aria-expanded",
      "true",
    );
    assertExpectedOutput();
  });

  it("has no horizontal overflow at 390 px before and after running", () => {
    cy.viewport(390, 844);
    visitWith("/getting-started/", "manual", (win) => {
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", "0");
    });
    cy.get("astro-island").should("not.have.attr", "ssr");
    cy.get("#run-example").scrollIntoView();
    assertNoOverflow();

    cy.get("#run-example .run-example__button").click();
    assertExpectedOutput();
    assertNoOverflow();

    cy.get('#run-example button[aria-label="Hide example"]').click();
    assertNoOverflow();
    cy.get('#run-example button[aria-label="Show example"]').click();
    assertNoOverflow();
  });
});
