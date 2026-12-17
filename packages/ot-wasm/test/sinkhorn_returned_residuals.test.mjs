import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { load, sinkhorn, sinkhornPlan } from "../dist/src/index.js";
await load(readFileSync(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));

test("convergence certifies independently summed sinkhornPlan marginals", () => {
  const cases = [
    [[0.3, 0.7], [0.6, 0.4], [0, 0.2, 0.8, 0.1], 0.05],
    [[0.1, 0.2, 0.7], [0.1, 0.2, 0.7], [0, 0.4, 0.8, 0.4, 0, 0.3, 0.8, 0.3, 0], 0.2],
    [[0.5, 0.5], [0.3, 0.7], [5000, 5000, 0, 1], 1],
    [[0, 0.3, 0.7], [0.6, 0.4], [0.7, 0.2, 0, 0.2, 0.8, 0.1], 0.05],
  ];
  for (const [a, b, M, reg] of cases) {
    for (const method of ["sinkhornStabilized", "sinkhornKnopp"]) for (const overrelaxation of [false, true]) {
      for (const tol of [0, Number.EPSILON, 1e-12, 1e-6]) for (const maxIter of [0, 1, 1000]) {
        const options = { reg, method, overrelaxation, tol, maxIter, epsilonScaling: 0 };
        const r = sinkhorn(a, b, M, options);
        const plan = sinkhornPlan(a, b, M, r.f, r.g, reg);
        const col = Array(b.length).fill(0);
        let residual = 0;
        for (let i = 0; i < a.length; i++) {
          let row = 0;
          for (let j = 0; j < b.length; j++) {
            row += plan[i*b.length+j];
            col[j] += plan[i*b.length+j];
          }
          residual += Math.abs(row - a[i]);
        }
        for (let j = 0; j < b.length; j++) residual += Math.abs(col[j] - b[j]);
        assert.equal(r.converged, Number.isFinite(residual) && residual <= tol, JSON.stringify({options, r, residual}));
        assert.equal(r.marginalError, residual);
        if (!r.converged) assert.equal(r.iterations, maxIter);
      }
    }
  }
});
