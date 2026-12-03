// The same smoke checks as ot-site's docs journeys: every page renders, search finds "sinkhorn", the live
// example produces output, and nothing overflows horizontally at 390px.
const VIEWPORTS = [
  { name: "desktop", width: 1440, height: 900 },
  { name: "phone", width: 390, height: 844 },
] as const;

const PAGES: string[] = [];
before(() => {
  cy.request("/sitemap-0.xml").then((r) => {
    const locs = [
      ...String(r.body).matchAll(
        /<loc>https:\/\/topolab\.ai\/ot\/docs(\/[^<]*)<\/loc>/g,
      ),
    ];
    PAGES.splice(0, PAGES.length, ...locs.map((m) => m[1]));
    expect(PAGES.length, "pages in the sitemap").to.be.greaterThan(20);
  });
});

function assertNoOverflow() {
  cy.window().then((win) => {
    const sw = win.document.documentElement.scrollWidth;
    expect(sw, `scrollWidth at ${win.location.pathname}`).to.be.at.most(
      win.innerWidth + 1,
    );
  });
}

/** Visit with the reader's live-examples choice already made (src/scripts/live-setting.ts). */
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

for (const vp of VIEWPORTS) {
  describe(`docs at ${vp.width}×${vp.height}`, () => {
    beforeEach(() => cy.viewport(vp.width, vp.height));

    it("renders every page without horizontal overflow", () => {
      cy.wrap(null).then(() => {
        for (const page of PAGES) {
          cy.visit(page);
          cy.get("h1").should("not.be.empty");
          cy.get(".sl-markdown-content")
            .find("p, li, table, pre")
            .should("exist");
          assertNoOverflow();
          cy.get("body")
            .invoke("prop", "innerText")
            .should(
              "not.match",
              // The repositories are public since 2026-12-03: a page may link them.
              /PLACEHOLDER|lorem ipsum/,
            );
        }
      });
    });

    it("runs the live example with the real wasm", () => {
      visitWith("/getting-started/", "manual");
      cy.get("astro-island").should("not.have.attr", "ssr"); // hydrated
      cy.get("#run-example")
        .scrollIntoView()
        .contains("button", "Run example")
        .click();
      cy.get('[data-testid="run-example-output"]', { timeout: 30000 })
        .should("contain.text", "emd cost         1.333333")
        .and("contain.text", "emdVerify        ok: true")
        .and("contain.text", "sinkhorn cost    1.3334")
        .and("contain.text", "converged        true");
      cy.screenshot(`${vp.name}-run-example`, {
        capture: "viewport",
        overwrite: true,
      });
    });

    it("finds sinkhorn in the search and opens a result", () => {
      cy.visit("/");
      cy.get("button[data-open-modal]").filter(":visible").first().click();
      cy.get("dialog[open] input").type("sinkhorn");
      cy.get("dialog[open] .pagefind-ui__result-link", {
        timeout: 20000,
      }).should("have.length.at.least", 3);
      cy.screenshot(`${vp.name}-search`, {
        capture: "viewport",
        overwrite: true,
      });
      cy.get("dialog[open] .pagefind-ui__result-link").first().click();
      cy.get("h1").should("not.be.empty");
      cy.location("pathname").should("match", /^\/ot\/docs\/.+/);
    });
  });
}

describe("live examples", () => {
  it("run by themselves when they scroll into view, and print what the comments say", () => {
    visitWith("/getting-started/", "auto");
    cy.get("#run-example").scrollIntoView();
    cy.get('[data-testid="run-example-output"]', { timeout: 30000 })
      .should("contain.text", "emd cost         1.333333")
      .and("contain.text", "converged        true");

    visitWith("/guides/sinkhorn-cpu/", "auto");
    cy.get(".live-ex").should("have.length", 2).first().scrollIntoView();
    cy.get(".live-ex__out", { timeout: 30000 })
      .first()
      .should("contain.text", "true 1.3333")
      .and("contain.text", "9");
    cy.get(".live-ex__status")
      .first()
      .should("contain.text", "Ran in this browser in");
    cy.get(".live-ex__toggle")
      .first()
      .should("have.attr", "aria-label", "Hide output")
      .click();
    cy.get(".live-ex__out").first().should("not.be.visible");
    cy.get(".live-ex__toggle")
      .first()
      .should("have.attr", "aria-label", "Show output")
      .click();
    cy.get(".live-ex__out").first().should("be.visible");

    // the code block, which the auto-run watches: with a Python block below it, scrolling the output bar
    // to the top can leave the code block just above the viewport
    cy.get(".live-ex").eq(1).prev(".expressive-code").scrollIntoView();
    cy.get(".live-ex__out", { timeout: 30000 })
      .eq(1)
      .should("contain.text", "true 1.3333");
  });

  it("load no WebAssembly with the switch off until a Run button is pressed", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("/guides/sinkhorn-cpu/", "manual");
    cy.get("header [data-live-switch]").should("not.exist");
    cy.get("header [role='switch']").should("not.exist");
    cy.get('.live-ex button[role="switch"]')
      .should("have.length", 2)
      .each(($btn) => {
        cy.wrap($btn)
          .should("be.visible")
          .and("have.attr", "aria-checked", "false")
          .and("have.attr", "aria-label", "Run examples automatically")
          .and("have.attr", "title", "Run examples automatically: off");
      });
    cy.get(".live-ex").first().scrollIntoView();
    cy.get(".live-ex").eq(1).scrollIntoView();
    cy.wait(1000).then(() => expect(wasm).to.eq(0));
    cy.get(".live-ex__out").first().should("not.be.visible");
    cy.get(".live-ex__run").first().click();
    cy.get(".live-ex__out", { timeout: 30000 })
      .first()
      .should("contain.text", "true 1.3333");
    cy.get(".live-ex__run").first().should("have.text", "Run again");
  });

  it("toggles auto-run from a code-block switch and saves the choice", () => {
    visitWith("/guides/exact-ot/", "manual");
    cy.get(".live-ex__out").first().should("not.be.visible");
    cy.get('.live-ex button[role="switch"]')
      .first()
      .should("be.visible")
      .and("have.attr", "aria-checked", "false")
      .and("have.attr", "aria-label", "Run examples automatically")
      .and("have.attr", "title", "Run examples automatically: off")
      .click();
    cy.get('.live-ex button[role="switch"]')
      .first()
      .should("have.attr", "aria-checked", "true")
      .and("have.attr", "title", "Run examples automatically: on");
    cy.window().then((win) => {
      expect(win.localStorage.getItem("topolab-docs:live-examples")).to.eq(
        "auto",
      );
    });
    cy.get(".live-ex__out", { timeout: 30000 })
      .first()
      .should("contain.text", "1.333333 0")
      .and("contain.text", "[0, 4, 8]");
  });

  it("collapses the Getting started live example and computes nothing while hidden", () => {
    visitWith("/getting-started/", "auto", (win) => {
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", "1");
    });
    cy.get("astro-island").should("not.have.attr", "ssr");
    cy.get("#run-example").scrollIntoView();
    cy.get("#run-example .run-example__toggle")
      .should("have.attr", "aria-label", "Show example")
      .and("have.attr", "aria-expanded", "false");
    cy.get("#run-example .run-example__body").should("not.be.visible");
    cy.wait(500);
    cy.get('[data-testid="run-example-output"]').should("not.exist");
    cy.get("#run-example .run-example__toggle").click();
    cy.get("#run-example .run-example__toggle")
      .should("have.attr", "aria-label", "Hide example")
      .and("have.attr", "aria-expanded", "true");
    cy.get('[data-testid="run-example-output"]', { timeout: 30000 }).should(
      "contain.text",
      "emd cost         1.333333",
    );
  });

  it("shows the package's WebGPU error without failing when WebGPU is unavailable", () => {
    visitWith("/guides/sinkhorn-webgpu/", "manual");
    cy.get(".live-ex")
      .should("have.length", 1)
      .and("have.attr", "data-gpu", "true");
    cy.get(".live-ex__status").first().should("have.text", "Needs WebGPU");
    cy.get(".live-ex__run").first().click();
    cy.window()
      .then(async (win) => {
        const gpu = (
          win.navigator as Navigator & {
            gpu?: { requestAdapter?: () => Promise<unknown> };
          }
        ).gpu;
        const adapter = gpu?.requestAdapter ? await gpu.requestAdapter() : null;
        return Boolean(adapter);
      })
      .then((hasAdapter) => {
        if (!hasAdapter) {
          cy.get(".live-ex__out", { timeout: 30000 })
            .first()
            .should("be.visible")
            .and("contain.text", "WebGPU adapter not available")
            .and("not.have.class", "live-ex__out--error");
          cy.get(".live-ex__status")
            .first()
            .should(
              "have.text",
              "Needs WebGPU (not available in this browser)",
            );
        } else {
          cy.get(".live-ex__out", { timeout: 30000 })
            .first()
            .should("be.visible")
            .and("contain.text", "true")
            .and("not.have.class", "live-ex__out--error");
        }
      });
  });
});

describe("chrome", () => {
  it("draws no divider after the empty social-icons slot of the header", () => {
    cy.visit("/");
    cy.get("header .social-icons").then(($el) => {
      expect(getComputedStyle($el[0]!, "::after").display).to.eq("none");
    });
  });

  it("keeps the footer out of the search index", () => {
    cy.visit("/");
    cy.get(".topolab-footer").should("have.attr", "data-pagefind-ignore");
    cy.get("button[data-open-modal]").filter(":visible").first().click();
    cy.get("dialog[open] input").type("optimal transport");
    cy.get("dialog[open] .pagefind-ui__result-link", { timeout: 20000 }).should(
      "have.length.at.least",
      1,
    );
    cy.get("dialog[open] .pagefind-ui__results").should(
      "not.contain.text",
      "© 2026 topolab",
    );
  });

  it("scrolls the sidebar to the current page on a deep link to a page low in the sidebar", () => {
    cy.viewport(1440, 600);
    cy.visit("/changelog/");
    cy.get("#starlight__sidebar").then(($pane) => {
      const box = $pane[0]!.getBoundingClientRect();
      const link = $pane[0]!
        .querySelector('[aria-current="page"]')!
        .getBoundingClientRect();
      expect(link.top, "link top").to.be.at.least(box.top);
      expect(link.bottom, "link bottom").to.be.at.most(box.bottom);
    });
  });
});

/** Indices of the characters of `el`'s text that start a new line box. */
function lineStarts(el: HTMLElement): number[] {
  const starts: number[] = [];
  const range = document.createRange();
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  let index = 0;
  let lastTop: number | null = null;
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    for (let i = 0; i < (node as Text).length; i++, index++) {
      range.setStart(node, i);
      range.setEnd(node, i + 1);
      const rect = range.getClientRects()[0];
      if (!rect) continue;
      if (lastTop !== null && rect.top > lastTop + 2) starts.push(index);
      lastTop = rect.top;
    }
  }
  return starts;
}

/** Types a query into the open search dialog and checks the first result's link. */
function firstResult(query: string, href: RegExp) {
  cy.get("dialog[open] input").clear().type(query);
  cy.get("dialog[open] .pagefind-ui__result-link", { timeout: 20000 }).should(
    ($links) => {
      expect(
        $links.first().attr("href"),
        `first result for "${query}"`,
      ).to.match(href);
    },
  );
}

/** Types a query and checks that the API reference is one of the first three pages listed (not their sub-results). */
function referenceInFirstThree(query: string) {
  cy.get("dialog[open] input").clear().type(query);
  cy.get("dialog[open] .pagefind-ui__result", { timeout: 20000 }).should(($results) => {
    const pages = [...$results].slice(0, 3).map((r) => r.querySelector(".pagefind-ui__result-link")?.getAttribute("href") ?? "");
    expect(pages.some((h) => /\/ot\/docs\/api\/(#[A-Za-z_0-9:]+)?$/.test(h)), `the first three pages for "${query}": ${pages.join(", ")}`).to.be.true;
  });
}

describe("search ranking", () => {
  it("lists the guide first for a concept and the API reference among the first pages for a function's name", () => {
    cy.visit("/");
    cy.get("button[data-open-modal]").filter(":visible").first().click();
    firstResult("sinkhorn", /\/ot\/docs\/guides\/sinkhorn-cpu\/$/);
    firstResult(
      "gromov wasserstein",
      /\/ot\/docs\/guides\/gromov-wasserstein\/$/,
    );
    firstResult("barycenter", /\/ot\/docs\/guides\/barycenters\/$/);
    // A function's name: its guide and the reference, whichever the counts put first.
    referenceInFirstThree("sinkhornDivergence");
    referenceInFirstThree("emdVerify");
    // The ranking fields are not listed under the results.
    cy.get("dialog[open] .pagefind-ui__result-tag").should("not.be.visible");
  });
});

describe("sidebar", () => {
  for (const width of [1440, 320]) {
    it(`breaks a camelCase name in a sidebar label only between its words at ${width}px`, () => {
      cy.viewport(width, 800);
      cy.visit("/guides/random-directions/");
      if (width < 800) cy.get("button.sl-menu-button").click();
      cy.get('#starlight__sidebar a[href$="/guides/random-directions/"] > span').then(($span) => {
        const span = $span[0]!;
        expect(span.textContent).to.eq("Reproducible directions (randomDirections)");
        expect(span.innerHTML).to.eq("Reproducible directions (random<wbr>Directions)");
        // A line starts after a space or at the camelCase boundary, never inside a word.
        for (const i of lineStarts(span)) expect([13, 24, 31], `a line starts at character ${i}`).to.include(i);
      });
    });
  }
});

describe("API reference", () => {
  it("writes a union in a table cell without a bar before its first member", () => {
    cy.visit("/api/");
    cy.contains(".sl-markdown-content td code", /^a: Float32Array \| Float64Array/).should("exist");
    cy.get(".sl-markdown-content td").each(($td) => expect($td.text().trim()).not.to.match(/^\|/));
  });
});
