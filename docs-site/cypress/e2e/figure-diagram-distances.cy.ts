/**
 * End-to-end test of the Persistence-diagram distances figure (guides/persistence-diagrams), ported from the tda
 * docs: it computes on view in auto mode with the values of the integration test, reacts to the order, the
 * point editor, Reset and a drag, computes nothing in manual mode or while hidden, and fits a 390 px screen.
 */

/** Visit with the reader's live-examples choice already made (src/scripts/live-setting.ts). */
const visitWith = (path: string, mode: "auto" | "manual", collapsed?: boolean) =>
  cy.visit(path, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", mode);
      if (collapsed !== undefined) {
        win.localStorage.setItem("topolab-docs:live-figures-collapsed", collapsed ? "1" : "0");
      }
    },
  });

/** Sets a React-controlled range input as a user would, firing input and change. */
function setRange(selector: string, value: number | string) {
  cy.get(selector).then(($el) => {
    const input = $el[0] as HTMLInputElement;
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
    setter.call(input, String(value));
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
}

const FIG = "[data-testid=diagram-distances-figure]";
const PATH = "/guides/persistence-diagrams/";

describe("Diagram distances figure", () => {
  it("computes in auto mode when scrolled into view and shows exact default values and data table", () => {
    visitWith(PATH, "auto");
    cy.get(FIG).scrollIntoView();

    cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");
    cy.get("[data-testid=dd-bottleneck-distance]", { timeout: 30000 }).should("contain.text", "0.850");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "2.200");

    // Left panel highlights the unique attaining bottleneck edge (D2 -> diagonal).
    cy.get(`${FIG} svg.ot-fig__svg`).first().find(".ot-dd__seg--attaining").should("have.length", 1);
    cy.get(`${FIG} svg.ot-fig__svg`).first().find(".ot-dd__seg").should("have.length", 4);
    cy.get(`${FIG} svg.ot-fig__svg`).eq(1).find(".ot-dd__seg").should("have.length", 4);

    // Numeric data table lists the optimal matchings and distances.
    cy.get(`${FIG} details.ot-fig__data summary`).click();
    cy.get(`${FIG} details.ot-fig__data table`)
      .should("contain.text", "D2 ↔ diagonal")
      .and("contain.text", "0.850")
      .and("contain.text", "2.200");
  });

  it("loads no WebAssembly in manual mode until the Compute distances button is pressed", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith(PATH, "manual");
    cy.get(FIG).scrollIntoView();

    cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");
    cy.get("[data-testid=dd-bottleneck-distance]").should("contain.text", "—");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "—");
    cy.get(FIG).should("contain.text", "Matchings appear after computation.");
    cy.wait(800).then(() => expect(wasm, "wasm requests before click").to.eq(0));

    cy.get(FIG).contains("button", "Compute distances").click();
    cy.get("[data-testid=dd-bottleneck-distance]", { timeout: 30000 }).should("contain.text", "0.850");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "2.200");
    cy.get(FIG).contains("button", "Compute again").should("be.visible");
  });

  it("switches Wasserstein order q across 1, 2, and 4 and updates distance and matching", () => {
    visitWith(PATH, "auto");
    cy.get(FIG).scrollIntoView();

    cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");
    cy.get("[data-testid=dd-wasserstein-distance]", { timeout: 30000 }).should("contain.text", "2.200");
    cy.get("[data-testid=dd-order-1]").should("have.attr", "aria-pressed", "true");

    cy.get("[data-testid=dd-order-2]").click().should("have.attr", "aria-pressed", "true");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "1.242");

    cy.get("[data-testid=dd-order-4]").click().should("have.attr", "aria-pressed", "true");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "0.987");

    cy.get("[data-testid=dd-order-1]").click().should("have.attr", "aria-pressed", "true");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "2.200");
  });

  it("updates distances via selected-point dropdown, birth/death sliders, and Reset points", () => {
    visitWith(PATH, "auto");
    cy.get(FIG).scrollIntoView();

    cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");
    cy.get("[data-testid=dd-bottleneck-distance]", { timeout: 30000 }).should("contain.text", "0.850");

    // Default selected point is D2 (index 1, value "D-1").
    cy.get(`${FIG} [data-testid=dd-point]`).should("have.value", "D-1");

    // Move D2 birth from 0.8 to 0.2 -> dB = 1.150, W1 = 2.550 (matches integration test).
    setRange(`${FIG} [data-testid=dd-birth]`, 0.2);
    cy.get("[data-testid=dd-bottleneck-distance]").should("contain.text", "1.150");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "2.550");

    // Reset restores initial coordinates and distances.
    cy.get(FIG).contains("button", "Reset points").click();
    cy.get("[data-testid=dd-bottleneck-distance]").should("contain.text", "0.850");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "2.200");

    // Move D2 death from 2.5 to 4.0 -> dB = 1.200 (matches integration test).
    setRange(`${FIG} [data-testid=dd-death]`, 4.0);
    cy.get("[data-testid=dd-bottleneck-distance]").should("contain.text", "1.200");

    // Reset, switch to E3 ("E-2"), and raise E3 death to 4.0 -> dB = 0.850, W1 = 2.500.
    cy.get(FIG).contains("button", "Reset points").click();
    cy.get("[data-testid=dd-bottleneck-distance]").should("contain.text", "0.850");
    cy.get(`${FIG} [data-testid=dd-point]`).select("E-2");
    setRange(`${FIG} [data-testid=dd-death]`, 4.0);
    cy.get("[data-testid=dd-bottleneck-distance]").should("contain.text", "0.850");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "2.500");

    // Reset also restores order to q = 1.
    cy.get("[data-testid=dd-order-4]").click();
    cy.get(FIG).contains("button", "Reset points").click();
    cy.get("[data-testid=dd-order-1]").should("have.attr", "aria-pressed", "true");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "2.200");
  });

  it("drags a diagram point with pointer events and recomputes live", () => {
    visitWith(PATH, "auto");
    cy.get(FIG).scrollIntoView();

    cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");
    cy.get("[data-testid=dd-bottleneck-distance]", { timeout: 30000 }).should("contain.text", "0.850");

    // Drag D2 from (0.8, 2.5) to (0.2, 2.5) on the left SVG panel using pointer events.
    cy.get(`${FIG} svg.ot-fig__svg`)
      .first()
      .then(($svg) => {
        const svg = $svg[0] as unknown as SVGSVGElement;
        const rect = svg.getBoundingClientRect();
        // Synthetic PointerEvents have no active browser pointerId for setPointerCapture; track capture locally.
        const captured = new Set<number>();
        svg.setPointerCapture = (id: number) => {
          captured.add(id);
        };
        svg.hasPointerCapture = (id: number) => captured.has(id);

        const toClient = (birth: number, death: number) => {
          const sx = 38 + (birth / 4) * (360 - 38 - 16);
          const sy = 300 - 38 - (death / 4) * (300 - 18 - 38);
          return {
            clientX: rect.left + (sx / 360) * rect.width,
            clientY: rect.top + (sy / 300) * rect.height,
          };
        };

        const start = toClient(0.8, 2.5);
        const end = toClient(0.2, 2.5);
        const win = svg.ownerDocument.defaultView!;
        svg.dispatchEvent(
          new win.PointerEvent("pointerdown", {
            bubbles: true,
            button: 0,
            pointerId: 1,
            clientX: start.clientX,
            clientY: start.clientY,
          }),
        );
        svg.dispatchEvent(
          new win.PointerEvent("pointermove", {
            bubbles: true,
            button: 0,
            pointerId: 1,
            clientX: end.clientX,
            clientY: end.clientY,
          }),
        );
        svg.dispatchEvent(
          new win.PointerEvent("pointerup", {
            bubbles: true,
            button: 0,
            pointerId: 1,
            clientX: end.clientX,
            clientY: end.clientY,
          }),
        );
      });

    cy.get("[data-testid=dd-bottleneck-distance]").should("contain.text", "1.150");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "2.550");
  });

  it("hides without computing when collapsed and restores on Show", () => {
    // Visit in auto mode with figures collapsed: the figure must not compute while hidden.
    // (The separate runnable code block further down the page runs independently in auto mode,
    // so we prove the figure itself did not compute by switching to manual right before clicking Show.)
    visitWith(PATH, "auto", true);
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    cy.get("[data-testid=dd-bottleneck-distance]").should("not.exist");
    cy.wait(500);
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "manual"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=dd-bottleneck-distance]").should("contain.text", "—");

    // Hide again, re-enable auto mode, and click Show: now the figure computes and displays results.
    cy.get(FIG).find('button[aria-label="Hide figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "true");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=dd-bottleneck-distance]", { timeout: 30000 }).should("contain.text", "0.850");
    cy.get("[data-testid=dd-wasserstein-distance]").should("contain.text", "2.200");

    // Hiding an already-computed figure collapses it and Show restores the computed view.
    cy.get(FIG).find('button[aria-label="Hide figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "true");
    cy.get("[data-testid=dd-bottleneck-distance]").should("not.exist");
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=dd-bottleneck-distance]").should("be.visible").and("contain.text", "0.850");
  });

  it("has no horizontal overflow at 390 px after computing", () => {
    cy.viewport(390, 844);
    visitWith(PATH, "auto");
    cy.get(FIG).scrollIntoView();

    cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");
    cy.get("[data-testid=dd-bottleneck-distance]", { timeout: 30000 }).should("contain.text", "0.850");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth, "document scrollWidth").to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($fig) => {
      expect($fig[0]!.scrollWidth, "figure scrollWidth").to.be.at.most($fig[0]!.clientWidth);
    });
  });
});
