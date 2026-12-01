/**
 * End-to-end tests of every runnable code block across the OT docs site:
 * - run-bar count per content page equals the number of runnable blocks;
 * - every CPU runnable block on every page in manual mode matches its value comments;
 * - Hide output / Show output toggle by aria-label;
 * - WebGPU blocks show the package's own WebGPU error with no uncaught error;
 * - auto mode on a long multi-block page runs every block exactly once.
 */

interface RunnableBlockSpec {
  id: string;
  line: number;
  gpu: boolean;
  expectedLines: (string | null)[];
}

interface PageBlocksSpec {
  file: string;
  route: string;
  blocks: RunnableBlockSpec[];
}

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

let pages: PageBlocksSpec[] = [];

before(() => {
  cy.task<PageBlocksSpec[]>("docsBlocks").then((list) => {
    pages = list;
    expect(pages.length, "content pages discovered").to.be.greaterThan(10);
    const totalBlocks = pages.reduce((sum, p) => sum + p.blocks.length, 0);
    expect(totalBlocks, "total runnable blocks").to.be.greaterThan(0);
  });
});

describe("runnable code blocks across all pages", () => {
  it("attaches a run bar to every runnable block on every content page (and none where there are zero)", () => {
    cy.wrap(null).then(() => {
      for (const page of pages) {
        visitWith(page.route, "manual");
        cy.get("h1").should("not.be.empty");
        cy.get(".live-ex").should("have.length", page.blocks.length);
        page.blocks.forEach((block, idx) => {
          if (block.gpu) {
            cy.get(".live-ex").eq(idx).should("have.attr", "data-gpu", "true");
            cy.get(".live-ex")
              .eq(idx)
              .find(".live-ex__status")
              .should("have.text", "Needs WebGPU");
          } else {
            cy.get(".live-ex").eq(idx).should("not.have.attr", "data-gpu");
          }
        });
      }
    });
  });

  it("runs every CPU runnable block on every page in manual mode and matches its value comments", () => {
    cy.wrap(null).then(() => {
      const cpuPages = pages.filter((p) => p.blocks.some((b) => !b.gpu));
      expect(cpuPages.length, "pages with CPU runnable blocks").to.be.greaterThan(0);

      for (const page of cpuPages) {
        visitWith(page.route, "manual");
        page.blocks.forEach((block, idx) => {
          if (block.gpu) return;
          cy.get(".live-ex")
            .eq(idx)
            .scrollIntoView()
            .within(() => {
              cy.get(".live-ex__out").should("not.be.visible");
              cy.get(".live-ex__run").should("have.text", "Run").click();
              cy.get(".live-ex__out", { timeout: 30000 })
                .should("be.visible")
                .and("not.have.class", "live-ex__out--error")
                .invoke("text")
                .then((text) => {
                  const lines = text.split("\n");
                  expect(
                    lines.length,
                    `${page.file}:${block.line} (${block.id}) line count`,
                  ).to.eq(block.expectedLines.length);
                  block.expectedLines.forEach((expected, k) => {
                    if (expected !== null) {
                      expect(
                        lines[k],
                        `${page.file}:${block.line} (${block.id}) print ${k + 1}`,
                      ).to.eq(expected);
                    }
                  });
                });
              cy.get(".live-ex__status").should(
                "contain.text",
                "Ran in this browser in",
              );
              cy.get(".live-ex__run").should("have.text", "Run again");
            });
        });
      }
    });
  });

  it("toggles block output with Hide output / Show output aria-labels", () => {
    visitWith("/guides/exact-ot/", "manual");
    cy.get(".live-ex").should("have.length", 1).first().scrollIntoView();
    cy.get(".live-ex__run").first().click();
    cy.get(".live-ex__out", { timeout: 30000 })
      .first()
      .should("be.visible")
      .and("contain.text", "1.333333 0");

    cy.get('.live-ex button[aria-label="Hide output"]')
      .should("have.attr", "aria-expanded", "true")
      .click();
    cy.get(".live-ex__out").first().should("not.be.visible");
    cy.get('.live-ex button[aria-label="Show output"]')
      .should("have.attr", "aria-expanded", "false")
      .click();
    cy.get(".live-ex__out")
      .first()
      .should("be.visible")
      .and("contain.text", "1.333333 0");
    cy.get('.live-ex button[aria-label="Hide output"]').should(
      "have.attr",
      "aria-expanded",
      "true",
    );
  });
});

describe("WebGPU runnable blocks", () => {
  it("shows the package's WebGPU error with no uncaught error when WebGPU is unavailable", () => {
    cy.wrap(null).then(() => {
      const gpuPages = pages.filter((p) => p.blocks.some((b) => b.gpu));
      expect(
        gpuPages.map((p) => p.file),
        "WebGPU guide pages",
      ).to.deep.equal(["guides/gpu-matmul.mdx", "guides/sinkhorn-webgpu.mdx"]);

      for (const page of gpuPages) {
        visitWith(page.route, "manual", (win) => {
          Object.defineProperty(win.navigator, "gpu", {
            value: undefined,
            configurable: true,
          });
        });
        page.blocks.forEach((block, idx) => {
          if (!block.gpu) return;
          cy.get(".live-ex")
            .eq(idx)
            .should("have.attr", "data-gpu", "true")
            .scrollIntoView()
            .within(() => {
              cy.get(".live-ex__status").should("have.text", "Needs WebGPU");
              cy.get(".live-ex__run").click();
              cy.get(".live-ex__out", { timeout: 30000 })
                .should("be.visible")
                .and("contain.text", "WebGPU adapter not available")
                .and("not.have.class", "live-ex__out--error");
              cy.get(".live-ex__status").should(
                "have.text",
                "Needs WebGPU (not available in this browser)",
              );
              cy.get(".live-ex__run").should("have.text", "Run again");
            });
        });
      }
    });
  });

  it("handles WebGPU blocks cleanly under the browser's own WebGPU capability", () => {
    cy.wrap(null).then(() => {
      const gpuPages = pages.filter((p) => p.blocks.some((b) => b.gpu));
      for (const page of gpuPages) {
        visitWith(page.route, "manual");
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
            page.blocks.forEach((block, idx) => {
              if (!block.gpu) return;
              cy.get(".live-ex")
                .eq(idx)
                .scrollIntoView()
                .within(() => {
                  cy.get(".live-ex__run").click();
                  cy.get(".live-ex__out", { timeout: 30000 })
                    .should("be.visible")
                    .and("not.have.class", "live-ex__out--error")
                    .invoke("text")
                    .then((text) => {
                      if (!hasAdapter) {
                        expect(text).to.include("WebGPU adapter not available");
                      } else {
                        const lines = text.split("\n");
                        expect(lines.length).to.eq(block.expectedLines.length);
                        block.expectedLines.forEach((expected, k) => {
                          if (expected !== null) expect(lines[k]).to.eq(expected);
                        });
                      }
                    });
                });
            });
          });
      }
    });
  });
});

describe("auto mode on a long multi-block page", () => {
  it("runs every runnable block on /guides/sinkhorn-cpu/ exactly once as it scrolls into view", () => {
    cy.viewport(1440, 500);
    const runCounts = new WeakMap<Element, number>();

    visitWith("/guides/sinkhorn-cpu/", "auto", (win) => {
      const observer = new win.MutationObserver((mutations) => {
        for (const m of mutations) {
          const target =
            m.target.nodeType === win.Node.ELEMENT_NODE
              ? (m.target as Element)
              : m.target.parentElement;
          const status = target?.closest?.(".live-ex__status");
          const ex = status?.closest?.(".live-ex");
          if (ex && status && status.textContent === "Running…") {
            runCounts.set(ex, (runCounts.get(ex) ?? 0) + 1);
          }
        }
      });
      observer.observe(win.document, {
        childList: true,
        subtree: true,
        characterData: true,
      });
    });

    const pageSpec = () => pages.find((p) => p.route === "/guides/sinkhorn-cpu/")!;

    cy.get(".live-ex").should("have.length", 2);
    cy.get(".live-ex").eq(0).scrollIntoView();
    cy.get(".live-ex__out", { timeout: 30000 }).eq(0).should("be.visible");

    cy.get(".live-ex").eq(1).scrollIntoView();
    cy.get(".live-ex__out", { timeout: 30000 }).eq(1).should("be.visible");

    // Scroll back to the top and down again; neither block may re-run.
    cy.scrollTo("top");
    cy.get(".live-ex").eq(0).scrollIntoView();
    cy.get(".live-ex").eq(1).scrollIntoView();
    cy.wait(300);

    cy.get(".live-ex").each(($el, idx) => {
      const block = pageSpec().blocks[idx]!;
      const text = $el.find(".live-ex__out").text();
      const lines = text.split("\n");
      expect(lines.length).to.eq(block.expectedLines.length);
      block.expectedLines.forEach((expected, k) => {
        if (expected !== null) expect(lines[k]).to.eq(expected);
      });
      expect(
        runCounts.get($el[0]!),
        `block ${idx} (${block.id}) run count`,
      ).to.eq(1);
    });
  });

  it("runs every runnable block on /concepts/errors-and-limits/ exactly once in auto mode", () => {
    cy.viewport(1440, 500);
    const runCounts = new WeakMap<Element, number>();

    visitWith("/concepts/errors-and-limits/", "auto", (win) => {
      const observer = new win.MutationObserver((mutations) => {
        for (const m of mutations) {
          const target =
            m.target.nodeType === win.Node.ELEMENT_NODE
              ? (m.target as Element)
              : m.target.parentElement;
          const status = target?.closest?.(".live-ex__status");
          const ex = status?.closest?.(".live-ex");
          if (ex && status && status.textContent === "Running…") {
            runCounts.set(ex, (runCounts.get(ex) ?? 0) + 1);
          }
        }
      });
      observer.observe(win.document, {
        childList: true,
        subtree: true,
        characterData: true,
      });
    });

    const pageSpec = () => pages.find((p) => p.route === "/concepts/errors-and-limits/")!;

    cy.get(".live-ex").should("have.length", 2);
    cy.get(".live-ex").eq(0).scrollIntoView();
    cy.get(".live-ex__out", { timeout: 30000 }).eq(0).should("be.visible");

    cy.get(".live-ex").eq(1).scrollIntoView();
    cy.get(".live-ex__out", { timeout: 30000 }).eq(1).should("be.visible");

    cy.scrollTo("top");
    cy.get(".live-ex").eq(0).scrollIntoView();
    cy.get(".live-ex").eq(1).scrollIntoView();
    cy.wait(300);

    cy.get(".live-ex").each(($el, idx) => {
      const block = pageSpec().blocks[idx]!;
      const lines = $el.find(".live-ex__out").text().split("\n");
      expect(lines.length).to.eq(block.expectedLines.length);
      block.expectedLines.forEach((expected, k) => {
        if (expected !== null) expect(lines[k]).to.eq(expected);
      });
      expect(
        runCounts.get($el[0]!),
        `block ${idx} (${block.id}) run count`,
      ).to.eq(1);
    });
  });
});
