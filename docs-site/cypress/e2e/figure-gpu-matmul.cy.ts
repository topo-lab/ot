/**
 * End-to-end test of the GPU matrix product figure (guides/gpu-matmul). Without WebGPU (navigator.gpu
 * removed) it says so and computes nothing; under the test browser's own WebGPU, when an adapter exists, it
 * multiplies, reports the path the size and cpuMaxFlops select, and both results stay within 1e-6 of the f64
 * product. Manual mode loads nothing until the button, a hidden figure computes nothing, and it fits a 390 px
 * screen.
 */
const FIG = "[data-testid=gpu-matmul-figure]";
const PATH = "/guides/gpu-matmul/";

const visitWith = (mode: "auto" | "manual", opts: { collapsed?: boolean; noGpu?: boolean } = {}) =>
  cy.visit(PATH, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", mode);
      win.localStorage.setItem("topolab-docs:live-figures-collapsed", opts.collapsed ? "1" : "0");
      if (opts.noGpu) Object.defineProperty(win.navigator, "gpu", { value: undefined, configurable: true });
    },
  });

const ready = () => cy.get(`${FIG} [data-auto-run][data-ready="true"]`, { timeout: 30000 }).should("exist");

const below = (testId: string, bound: number) =>
  cy
    .get(`[data-testid=${testId}]`)
    .invoke("text")
    .then((t) => expect(Number(t), testId).to.be.below(bound));

describe("GPU matrix product figure", () => {
  it("without WebGPU says so and computes nothing", () => {
    visitWith("auto", { noGpu: true });
    cy.get(FIG).scrollIntoView();
    ready();
    cy.get(`${FIG}[data-status="error"]`, { timeout: 30000 }).should("exist");
    cy.get("[data-testid=gpu-matmul-note]").should(
      "contain.text",
      "This browser has no WebGPU, and the npm package has no CPU counterpart of GpuMatmul",
    );
    cy.get(FIG).should("contain.text", "WebGPU adapter not available");
    cy.get("[data-testid=gpu-matmul-heatmap]").should("not.exist");
    cy.get("[data-testid=gpu-matmul-path]").should("have.text", "—");
    cy.get("[data-testid=gpu-matmul-err-multiply]").should("have.text", "—");
  });

  it("under the browser's own WebGPU multiplies on the path the size and cpuMaxFlops select", () => {
    visitWith("auto");
    cy.window()
      .then(async (win) => {
        const gpu = (win.navigator as Navigator & { gpu?: { requestAdapter?: () => Promise<unknown> } }).gpu;
        return Boolean(gpu?.requestAdapter ? await gpu.requestAdapter() : null);
      })
      .then((hasAdapter) => {
        cy.get(FIG).scrollIntoView();
        ready();
        if (!hasAdapter) {
          cy.get("[data-testid=gpu-matmul-note]", { timeout: 30000 }).should("contain.text", "this figure computes nothing");
          cy.get("[data-testid=gpu-matmul-heatmap]").should("not.exist");
          return;
        }
        cy.get("[data-testid=gpu-matmul-path]", { timeout: 30000 }).should("have.attr", "data-path", "webgpu");
        cy.get("[data-testid=gpu-matmul-heatmap]").should("have.attr", "width", "256");
        below("gpu-matmul-err-multiply", 1e-6);
        below("gpu-matmul-err-product", 1e-6);
        below("gpu-matmul-agree", 1e-6);

        cy.get("[data-testid=gpu-matmul-size-64]").click();
        cy.get("[data-testid=gpu-matmul-path]").should("have.attr", "data-path", "wasm");
        cy.get("[data-testid=gpu-matmul-heatmap]").should("have.attr", "width", "64");
        below("gpu-matmul-err-multiply", 1e-6);
        below("gpu-matmul-err-product", 1e-6);

        cy.get("[data-testid=gpu-matmul-mode-zero]").click();
        cy.get("[data-testid=gpu-matmul-path]").should("have.attr", "data-path", "webgpu");
        cy.get("[data-testid=gpu-matmul-size-256]").click();
        cy.get("[data-testid=gpu-matmul-mode-infinity]").click();
        cy.get("[data-testid=gpu-matmul-path]").should("have.attr", "data-path", "wasm");
        cy.get("[data-testid=gpu-matmul-path]").should("contain.text", "≤ Infinity");
        below("gpu-matmul-err-multiply", 1e-6);
        cy.get(`${FIG}[data-status="done"]`).should("exist");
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
    cy.get("[data-testid=gpu-matmul-path]").should("have.text", "—");
    cy.wait(800).then(() => expect(wasm, "wasm requests before the click").to.eq(0));
    cy.get(FIG).contains("button", "Multiply").click();
    cy.get("[data-testid=gpu-matmul-note]", { timeout: 30000 }).should("exist");
  });

  it("computes nothing while hidden and restores on Show", () => {
    visitWith("manual", { collapsed: true, noGpu: true });
    cy.get(FIG).scrollIntoView().should("have.attr", "data-collapsed", "true");
    ready();
    cy.get("[data-testid=gpu-matmul-path]").should("not.exist");
    cy.window().then((win) => win.localStorage.setItem("topolab-docs:live-examples", "auto"));
    cy.get(FIG).find('button[aria-label="Show figure"]').click();
    cy.get(FIG).should("have.attr", "data-collapsed", "false");
    cy.get("[data-testid=gpu-matmul-note]", { timeout: 30000 }).should("exist");
  });

  it("has no horizontal overflow at 390 px", () => {
    cy.viewport(390, 844);
    visitWith("auto");
    cy.get(FIG).scrollIntoView();
    cy.get(`${FIG}[data-status="done"], ${FIG}[data-status="error"]`, { timeout: 30000 }).should("exist");
    cy.document().then((doc) => {
      expect(doc.documentElement.scrollWidth).to.be.at.most(doc.documentElement.clientWidth);
    });
    cy.get(FIG).then(($f) => expect($f[0]!.scrollWidth).to.be.at.most($f[0]!.clientWidth));
  });
});
