/**
 * Integration tests of the Getting started live example: its own input (src/components/run-example.ts)
 * through the vendored @topolab/ot package, checked against independent computations and invariants.
 * Run by `npm run test:integration`.
 */
import { describe, test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import * as ot from "@topolab/ot";
import {
  EXAMPLE_A,
  EXAMPLE_B,
  EXAMPLE_SINKHORN_REG,
  EXAMPLE_X,
  EXAMPLE_Y,
  formatExampleOutput,
} from "../../src/components/run-example.ts";

await ot.load();

const pkgVersion = (
  JSON.parse(
    fs.readFileSync(
      new URL("../../node_modules/@topolab/ot/package.json", import.meta.url),
      "utf8",
    ),
  ) as { version: string }
).version;

const n = EXAMPLE_X.length;
const m = EXAMPLE_Y.length;
const x = ot.pointCloud(EXAMPLE_X);
const y = ot.pointCloud(EXAMPLE_Y);
const M = ot.pairwiseCost(x, y);
const exact = ot.emd(EXAMPLE_A, EXAMPLE_B, M);
const certificate = ot.emdVerify(EXAMPLE_A, EXAMPLE_B, M, exact);
const soft = ot.sinkhorn(EXAMPLE_A, EXAMPLE_B, M, { reg: EXAMPLE_SINKHORN_REG });

/** All permutations of [0, ..., k - 1]. */
function permutations(k: number): number[][] {
  if (k === 0) return [[]];
  const out: number[][] = [];
  const rest = permutations(k - 1);
  for (const p of rest) {
    for (let i = 0; i <= p.length; i++) {
      out.push([...p.slice(0, i), k - 1, ...p.slice(i)]);
    }
  }
  return out;
}

/** Row and column sums of an n × m row-major plan. */
function marginals(plan: ArrayLike<number>, rows: number, cols: number): {
  rowSums: number[];
  colSums: number[];
} {
  const rowSums = new Array<number>(rows).fill(0);
  const colSums = new Array<number>(cols).fill(0);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const p = plan[i * cols + j]!;
      rowSums[i]! += p;
      colSums[j]! += p;
    }
  }
  return { rowSums, colSums };
}

describe("Getting started live example (vendored @topolab/ot)", () => {
  test("loads the WebAssembly module and reports the vendored package version", () => {
    assert.equal(ot.isLoaded(), true);
    assert.equal(ot.version(), pkgVersion);
  });

  test("pairwiseCost matches independent squared Euclidean distances", () => {
    assert.equal(M.length, n * m);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < m; j++) {
        const dx = EXAMPLE_X[i]![0] - EXAMPLE_Y[j]![0];
        const dy = EXAMPLE_X[i]![1] - EXAMPLE_Y[j]![1];
        const expected = dx * dx + dy * dy;
        assert.ok(
          Math.abs(M[i * m + j]! - expected) < 1e-12,
          `M[${i},${j}] = ${M[i * m + j]}, expected ${expected}`,
        );
      }
    }
  });

  test("exact emd cost and support match brute-force assignment over all 3! permutations", () => {
    const perms = permutations(n);
    assert.equal(perms.length, 6);
    let bestCost = Infinity;
    let bestPerm: number[] = [];
    for (const perm of perms) {
      let cost = 0;
      for (let i = 0; i < n; i++) cost += M[i * m + perm[i]!]! / n;
      if (cost < bestCost) {
        bestCost = cost;
        bestPerm = perm;
      }
    }

    assert.ok(
      Math.abs(exact.cost - bestCost) < 1e-12,
      `emd cost ${exact.cost} != brute-force minimum ${bestCost}`,
    );
    assert.equal(exact.cost.toFixed(6), "1.333333");
    assert.equal(exact.pivots, 0);
    assert.deepEqual(
      Array.from(exact.support),
      bestPerm.map((j, i) => i * m + j),
    );
  });

  test("exact plan marginals equal the weights and satisfy LP duality independently", () => {
    assert.equal(exact.plan.length, n * m);
    for (let k = 0; k < exact.plan.length; k++) {
      assert.ok(exact.plan[k]! >= 0, `negative plan entry at ${k}: ${exact.plan[k]}`);
    }

    const { rowSums, colSums } = marginals(exact.plan, n, m);
    for (let i = 0; i < n; i++) {
      assert.ok(Math.abs(rowSums[i]! - EXAMPLE_A[i]!) < 1e-12, `row ${i} marginal ${rowSums[i]}`);
    }
    for (let j = 0; j < m; j++) {
      assert.ok(Math.abs(colSums[j]! - EXAMPLE_B[j]!) < 1e-12, `col ${j} marginal ${colSums[j]}`);
    }

    let primal = 0;
    for (let k = 0; k < exact.plan.length; k++) primal += exact.plan[k]! * M[k]!;
    assert.ok(Math.abs(primal - exact.cost) < 1e-12);

    // Dual feasibility u_i + v_j <= M_ij and complementary slackness where P_ij > 0.
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < m; j++) {
        const slack = M[i * m + j]! - (exact.u[i]! + exact.v[j]!);
        assert.ok(slack >= -1e-12, `dual infeasible at (${i},${j}): slack ${slack}`);
        if (exact.plan[i * m + j]! > 0) {
          assert.ok(Math.abs(slack) < 1e-12, `complementary slackness violated at (${i},${j}): ${slack}`);
        }
      }
    }

    let dual = 0;
    for (let i = 0; i < n; i++) dual += EXAMPLE_A[i]! * exact.u[i]!;
    for (let j = 0; j < m; j++) dual += EXAMPLE_B[j]! * exact.v[j]!;
    assert.ok(Math.abs(dual - exact.cost) < 1e-12, `strong duality gap: ${dual} vs ${exact.cost}`);
    assert.equal(certificate.ok, true);
  });

  test("Sinkhorn plan at reg = 0.1 has valid marginals and matches <P, M>", () => {
    assert.equal(soft.converged, true);
    assert.ok(soft.marginalError <= 1e-9);
    assert.ok(soft.iterations > 0);
    assert.equal(soft.cost.toFixed(4), "1.3334");
    assert.ok(soft.cost >= exact.cost - 1e-12);

    const plan = ot.sinkhornPlan(EXAMPLE_A, EXAMPLE_B, M, soft.f, soft.g, EXAMPLE_SINKHORN_REG);
    assert.equal(plan.length, n * m);

    // Reconstruct P_ij = a_i b_j exp((f_i + g_j - M_ij) / reg) directly from the dual potentials.
    let directCost = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < m; j++) {
        const idx = i * m + j;
        const pDirect =
          EXAMPLE_A[i]! *
          EXAMPLE_B[j]! *
          Math.exp((soft.f[i]! + soft.g[j]! - M[idx]!) / EXAMPLE_SINKHORN_REG);
        assert.ok(Math.abs(plan[idx]! - pDirect) < 1e-12);
        assert.ok(plan[idx]! >= 0);
        directCost += plan[idx]! * M[idx]!;
      }
    }
    assert.ok(Math.abs(directCost - soft.cost) < 1e-12);

    const { rowSums, colSums } = marginals(plan, n, m);
    for (let i = 0; i < n; i++) {
      assert.ok(Math.abs(rowSums[i]! - EXAMPLE_A[i]!) <= 1e-9, `row ${i} marginal error`);
    }
    for (let j = 0; j < m; j++) {
      assert.ok(Math.abs(colSums[j]! - EXAMPLE_B[j]!) <= 1e-9, `col ${j} marginal error`);
    }
  });

  test("Sinkhorn transport cost approaches the exact emd cost as reg decreases", () => {
    const regs = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02];
    const gaps: number[] = [];
    for (const reg of regs) {
      const r = ot.sinkhorn(EXAMPLE_A, EXAMPLE_B, M, { reg });
      assert.equal(r.converged, true, `sinkhorn did not converge at reg=${reg}`);
      const gap = r.cost - exact.cost;
      assert.ok(gap >= -1e-12, `sinkhorn cost below exact at reg=${reg}: gap ${gap}`);
      gaps.push(gap);
    }

    for (let i = 1; i < gaps.length; i++) {
      assert.ok(
        gaps[i]! <= gaps[i - 1]! + 1e-12,
        `gap did not decrease from reg=${regs[i - 1]} (${gaps[i - 1]}) to reg=${regs[i]} (${gaps[i]})`,
      );
    }
    assert.ok(gaps[0]! > 0.1, `expected noticeable entropic bias at reg=1.0, got ${gaps[0]}`);
    assert.ok(gaps.at(-1)! < 1e-6, `expected Sinkhorn at reg=0.02 within 1e-6 of exact, got ${gaps.at(-1)}`);
  });

  test("formatExampleOutput produces the exact lines the Getting started component displays", () => {
    const text = formatExampleOutput({
      version: ot.version(),
      exact,
      certificate,
      soft,
    });
    const lines = text.split("\n");
    assert.equal(lines.length, 8);
    assert.equal(lines[0], `version          ${pkgVersion}`);
    assert.equal(lines[1], "emd cost         1.333333");
    assert.equal(lines[2], "emd pivots       0");
    assert.equal(lines[3], "emdVerify        ok: true");
    assert.equal(lines[4], "sinkhorn cost    1.3334");
    assert.match(lines[5]!, /^marginal error   \d\.\d{2}e[+-]\d+$/);
    assert.equal(lines[6], `iterations       ${soft.iterations}`);
    assert.equal(lines[7], "converged        true");
  });
});
