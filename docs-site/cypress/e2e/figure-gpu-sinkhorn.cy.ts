/**
 * End-to-end test of the WebGPU Sinkhorn figure (guides/sinkhorn-webgpu). Without WebGPU (navigator.gpu
 * removed) it says so and shows the CPU solver's numbers, those of the integration test; under the test
 * browser's own WebGPU it solves with GpuSinkhorn when an adapter exists (its cost within 2e-3 relative of the
 * f64 CPU cost) and falls back otherwise. Manual mode loads nothing until the button, a hidden figure computes
 * nothing, and it fits a 390 px screen.
 */
const FIG = "[data-testid=gpu-sinkhorn-figure]";
const PATH = "/guides/sinkhorn-webgpu/";

const visitWith = (mode: "auto" | "manual", opts: { collapsed?: boolean; noGpu?: boolean } = {}) =>
  cy.visit(PATH, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", mode);
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", opts.collapsed ? "1" : "0");
      if (opts.noGpu) Object.defineProperty(win.navigator, "gpu", { value: undefined, configurable: true });
    },
  });

const ready = () => cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");

const setRange = (selector: string, value: number) =>
  cy.get(selector).then(($el) => {
    const el = $el[0] as HTMLInputElement;
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(el, String(value));
    el.dispatchEvent(new Event("input", { bubbles: true }));
  });

describe("WebGPU Sinkhorn figure", () => {
  it("without WebGPU says so and shows the CPU solver's numbers, and reacts to ε", () => {
    visitWith("auto", { noGpu: true });
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=gpu-sinkhorn-solver]", { timeout: 30000 }).should("have.attr", "data-solver", "cpu-no-gpu");
    cy.get("[data-testid=gpu-sinkhorn-solver]").should("have.text", "sinkhorn, CPU f64");
    cy.get("[data-testid=gpu-sinkhorn-note]").should("contain.text", "This browser has no WebGPU");
    cy.get("[data-testid=gpu-sinkhorn-cost]").should("have.text", "0.1713");
    cy.get("[data-testid=gpu-sinkhorn-iterations]").should("have.text", "14");
    cy.get("[data-testid=gpu-sinkhorn-converged]").should("have.text", "true");
    cy.get("[data-testid=gpu-sinkhorn-mass]").should("have.text", "1.0000");
    cy.get(`${FIG} .ot-gs__arrow`).should("have.length", 256);

    setRange("[data-testid=gpu-sinkhorn-eps]", 40);
    cy.get(FIG).should("contain.text", "ε = 0.1");
    cy.get("[data-testid=gpu-sinkhorn-cost]").should("have.text", "0.1957");
    cy.get("[data-testid=gpu-sinkhorn-iterations]").should("have.text", "4");
  });

  it("under the browser's own WebGPU solves with GpuSinkhorn when there is an adapter, else falls back", () => {
    visitWith("auto");
    cy.window()
      .then(async (win) => {
        const gpu = (win.navigator as Navigator & { gpu?: { requestAdapter?: () => Promise<unknown> } }).gpu;
        return Boolean(gpu?.requestAdapter ? await gpu.requestAdapter() : null);
      })
      .then((hasAdapter) => {
        cy.get(FIG).scrollIntoView();
        ready();
        cy.get(`${FIG}[data-status="done"]`, { timeout: 30000 }).should("exist");
        if (hasAdapter) {
          cy.get("[data-testid=gpu-sinkhorn-solver]").should("have.attr", "data-solver", "webgpu");
          cy.get("[data-testid=gpu-sinkhorn-note]").should("not.exist");
          cy.get("[data-testid=gpu-sinkhorn-converged]").should("have.text", "true");
          cy.get("[data-testid=gpu-sinkhorn-cost]")
            .invoke("text")
            .then((t) => expect(Math.abs(Number(t) - 0.1713) / 0.1713).to.be.below(2e-3));
          cy.get("[data-testid=gpu-sinkhorn-mass]")
            .invoke("text")
            .then((t) => expect(Math.abs(Number(t) - 1)).to.be.below(2e-3));
        } else {
          cy.get("[data-testid=gpu-sinkhorn-solver]")
            .invoke("attr", "data-solver")
            .should("match", /^cpu-no-(gpu|adapter)$/);
          cy.get("[data-testid=gpu-sinkhorn-note]").should("contain.text", "so the figure runs the CPU solver sinkhorn");
          cy.get("[data-testid=gpu-sinkhorn-cost]").should("have.text", "0.1713");
        }
        cy.get(`${FIG} .ot-gs__arrow`).should("have.length", 256);
      });
  });

  it("loads no WebAssembly in manual mode until the compute button", () => {
    let wasm = 0;
    cy.intercept("**/*.wasm", () => {
      wasm++;
    });
    visitWith("manual", { noGpu: true });
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get("[data-testid=gpu-sinkhorn-cost]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Solve").click();
    cy.get("[data-testid=gpu-sinkhorn-cost]", { timeout: 30000 }).should("have.text", "0.1713");
    cy.get(FIG).contains("button", "Solve again");
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", { collapsed: true, noGpu: true });
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=gpu-sinkhorn-cost]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=gpu-sinkhorn-cost]", { timeout: 30000 }).should("have.text", "0.1713");
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto", { noGpu: true });
    cy.get(FIG).scrollIntoView();
    cy.get("[data-testid=gpu-sinkhorn-cost]", { timeout: 30000 }).should("have.text", "0.1713");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
