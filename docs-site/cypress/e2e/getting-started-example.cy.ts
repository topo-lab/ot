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

  it("syncs the auto-run switch across figure and code bars, computes when toggled on, and persists across navigation", () => {
    let wasmRequests = 0;
    cy.intercept("**/*.wasm", () => {
      wasmRequests++;
    });

    visitWith("/getting-started/", "manual", (win) => {
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", "0");
    });
    cy.get("astro-island").should("not.have.attr", "ssr");
    cy.get("header [role='switch']").should("not.exist");
    cy.get("#run-example").scrollIntoView();

    // The page has both runnable code blocks (.live-ex) and the figure (#run-example).
    cy.get('.live-ex button[role="switch"]').should("have.length.at.least", 2);
    cy.get('#run-example button[role="switch"]').should("have.length", 1);

    // Switch sits immediately before Hide/Show on the figure and before the output toggle on code bars.
    cy.get('#run-example button[role="switch"]').then(($sw) => {
      expect($sw[0]!.nextElementSibling?.classList.contains("run-example__toggle")).to.eq(true);
    });
    cy.get('.live-ex button[role="switch"]').each(($sw) => {
      expect($sw[0]!.nextElementSibling?.classList.contains("live-ex__toggle")).to.eq(true);
    });

    // All switches start off in manual mode with the expected role, aria-checked, aria-label, and title.
    cy.get('button[role="switch"]').each(($sw) => {
      cy.wrap($sw)
        .should("be.visible")
        .and("have.attr", "aria-checked", "false")
        .and("have.attr", "aria-label", "Run examples automatically")
        .and("have.attr", "title", "Run examples automatically: off");
    });

    // Manual mode loads no WebAssembly.
    cy.wait(500).then(() => {
      expect(wasmRequests, "wasm requests in manual mode").to.eq(0);
    });

    // Turning on the figure's switch flips every switch on the page and computes the visible figure.
    cy.get('#run-example button[role="switch"]').click();
    cy.get('button[role="switch"]').each(($sw) => {
      cy.wrap($sw)
        .should("have.attr", "aria-checked", "true")
        .and("have.attr", "title", "Run examples automatically: on");
    });
    assertExpectedOutput();

    // Flipping off again from the figure flips every switch on the page back to off.
    cy.get('#run-example button[role="switch"]').click();
    cy.get('button[role="switch"]').each(($sw) => {
      cy.wrap($sw)
        .should("have.attr", "aria-checked", "false")
        .and("have.attr", "title", "Run examples automatically: off");
    });

    // The choice survives navigation to another page, where manual mode loads no WebAssembly.
    let wasmAfterNav = 0;
    cy.intercept("**/*.wasm", () => {
      wasmAfterNav++;
    });
    cy.get('a[href$="/guides/exact-ot/"]').first().click();
    cy.location("pathname").should("include", "/guides/exact-ot/");
    cy.get('.live-ex button[role="switch"]')
      .should("have.length.at.least", 1)
      .each(($sw) => {
        cy.wrap($sw)
          .should("be.visible")
          .and("have.attr", "aria-checked", "false")
          .and("have.attr", "title", "Run examples automatically: off");
      });
    cy.get(".live-ex").first().scrollIntoView();
    cy.wait(500).then(() => {
      expect(wasmAfterNav, "wasm requests after navigating in manual mode").to.eq(0);
    });
    cy.get(".live-ex__out").first().should("not.be.visible");
  });

  it("has no horizontal overflow at 390 px on code-bar pages with switches on and off", () => {
    cy.viewport(390, 844);
    visitWith("/guides/sinkhorn-cpu/", "manual");
    cy.get('.live-ex button[role="switch"]')
      .should("have.length", 2)
      .first()
      .should("have.attr", "aria-checked", "false");
    assertNoOverflow();

    cy.get('.live-ex button[role="switch"]').first().click();
    cy.get('.live-ex button[role="switch"]').each(($sw) => {
      cy.wrap($sw).should("have.attr", "aria-checked", "true");
    });
    cy.get(".live-ex__out", { timeout: 30000 }).first().should("be.visible");
    assertNoOverflow();
  });
});
