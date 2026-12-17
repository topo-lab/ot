// Every CPU export of @topolab/ot, called as a user would once load() has
// resolved, with the package's own types in the annotations. Shared by the Node
// entry (node.ts) and the browser entry (browser.ts), so it uses no Node or DOM
// API. The expected values are the ones the README and the package's tests
// state (README "Quick start", "Persistence diagrams" and "TOO_LARGE").
import {
  barycenter,
  diagramBottleneck,
  diagramWasserstein,
  emd,
  emdVerify,
  entropicGromovWasserstein,
  isLoaded,
  load,
  unload,
  pairwiseCost,
  pointCloud,
  randomDirections,
  sinkhorn,
  sinkhornDivergence,
  sinkhornPlan,
  sinkhornUnbalanced,
  slicedWasserstein,
  version,
  wasserstein1d,
} from "@topolab/ot";
import type {
  BarycenterOptions,
  BarycenterResult,
  CapacityDetails,
  CapacityError,
  DiagramMatching,
  DiagramWassersteinOptions,
  EmdOptions,
  EmdPlan,
  EmdResult,
  EmdVerification,
  EmdVerifyOptions,
  EntropicOptions,
  EntropicGromovWassersteinOptions,
  EntropicGromovWassersteinResult,
  MetricName,
  PairwiseCostOptions,
  PointCloud,
  RandomDirectionsOptions,
  SinkhornDivergenceResult,
  SinkhornOptions,
  SinkhornResult,
  SlicedWassersteinOptions,
  UnbalancedOptions,
  UnbalancedResult,
  Vec,
  Wasserstein1dOptions,
} from "@topolab/ot";

/** Throw unless `cond` holds. */
export function check(cond: boolean, what: string): asserts cond {
  if (!cond) throw new Error(`consumer check failed: ${what}`);
}

/** Throw unless `|actual − expected| ≤ tol`. */
export function near(actual: number, expected: number, tol: number, what: string): void {
  check(Math.abs(actual - expected) <= tol, `${what}: ${actual} is not within ${tol} of ${expected}`);
}

/** Entry `i` of an array, which must exist (noUncheckedIndexedAccess makes `a[i]` possibly undefined). */
export function at(a: ArrayLike<number>, i: number, what: string): number {
  const v = a[i];
  check(v !== undefined, `${what}[${i}] exists`);
  return v;
}

const sum = (a: ArrayLike<number>): number => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += at(a, i, "sum");
  return s;
};

/** The documented way to recognise a capacity refusal: test `code`, not the message. */
export function isCapacityError(e: unknown): e is CapacityError {
  return e instanceof RangeError && (e as Partial<CapacityError>).code === "TOO_LARGE";
}

export interface CpuReport {
  emdCost: string;
  sinkhornCost: string;
  diagramWasserstein: string;
  diagramBottleneck: string;
  tooLarge: Pick<CapacityDetails, "function" | "phase" | "estimateUnit">;
  calls: number;
}

/** Run every CPU export once (the module must be loaded); returns what it saw. */
export function runCpu(expectedVersion: string): CpuReport {
  let calls = 0;
  const call = <T>(f: () => T): T => {
    calls++;
    return f();
  };

  check(call(isLoaded), "isLoaded() after load");
  check(call(version) === expectedVersion, `version() is ${expectedVersion}`);

  // pointCloud and pairwiseCost (README quick start)
  const x: PointCloud = call(() => pointCloud([[0, 0], [1, 0], [0, 1]]));
  const y: PointCloud = call(() => pointCloud([[1, 1], [2, 0], [0, 2]]));
  check(x.d === 2 && x.coords instanceof Float64Array && x.coords.length === 6, "pointCloud shape");
  const a: Vec = [1 / 3, 1 / 3, 1 / 3];
  const b: Vec = new Float64Array([1 / 3, 1 / 3, 1 / 3]);
  const sq: PairwiseCostOptions = { metric: "sqeuclidean" };
  const M: Float64Array = call(() => pairwiseCost(x, y, sq));
  check(M.length === 9, "M is 3 × 3");
  check(at(M, 0, "M") === 2, "M[0] = |(0,0) − (1,1)|² = 2");
  const origin = pointCloud([[0, 0]]), p34 = pointCloud([[3, 4]]);
  const metrics: Record<MetricName, number> = { sqeuclidean: 25, euclidean: 5, minkowski: 7 };
  for (const metric of Object.keys(metrics) as MetricName[]) {
    const opts: PairwiseCostOptions = metric === "minkowski" ? { metric, p: 1 } : { metric };
    check(at(call(() => pairwiseCost(origin, p34, opts)), 0, metric) === metrics[metric], `pairwiseCost ${metric}`);
  }

  // exact OT and its certificate
  const emdOpts: EmdOptions = { maxPivots: 100_000 };
  const exact: EmdResult = call(() => emd(a, b, M, emdOpts));
  check(exact.cost.toFixed(6) === "1.333333", `emd cost ${exact.cost}`);
  check(exact.support instanceof Uint32Array && exact.support.length <= 5, "support has at most n + m − 1 entries");
  near(sum(exact.plan), 1, 1e-15, "emd plan mass");
  near(sum(exact.mass), 1, 1e-15, "emd sparse mass");
  check(exact.u.length === 3 && exact.v.length === 3, "potentials");
  const copy = structuredClone(exact);
  check(copy.plan instanceof Float64Array && copy.cost === exact.cost, "results survive structuredClone");
  const verifyOpts: EmdVerifyOptions = { tol: 1e-9 };
  const verdict: EmdVerification = call(() => emdVerify(a, b, M, exact, verifyOpts));
  check(verdict.ok && verdict.reason === "", `emdVerify ok: ${verdict.reason}`);
  const byHand: EmdPlan = { plan: Array.from(exact.plan), cost: exact.cost + 0.5, u: exact.u, v: exact.v };
  const wrong = call(() => emdVerify(a, b, M, byHand));
  check(!wrong.ok && wrong.reason.length > 0, "emdVerify rejects a wrong cost");

  // entropic OT (README: converged, '1.3334')
  const sOpts: SinkhornOptions = { reg: 0.1, method: "sinkhornStabilized", overrelaxation: true };
  const soft: SinkhornResult = call(() => sinkhorn(a, b, M, sOpts));
  check(soft.converged, "sinkhorn converged");
  check(soft.transportCost.toFixed(4) === "1.3334", `sinkhorn cost ${soft.transportCost}`);
  check(soft.f.length === 3 && soft.g.length === 3 && Number.isFinite(soft.dualValue), "sinkhorn potentials");
  const P: Float64Array = call(() => sinkhornPlan(a, b, M, soft.f, soft.g, 0.1));
  check(P.length === 9, "plan is 3 × 3");
  for (let i = 0; i < 3; i++) near(at(P, 3 * i, "P") + at(P, 3 * i + 1, "P") + at(P, 3 * i + 2, "P"), 1 / 3, 1e-8, `row ${i} of the plan`);

  const MXX = call(() => pairwiseCost(x, x)), MYY = call(() => pairwiseCost(y, y));
  const eOpts: EntropicOptions = { reg: 0.1, tol: 1e-9 };
  const div: SinkhornDivergenceResult = call(() => sinkhornDivergence(a, b, M, MXX, MYY, eOpts));
  check(div.converged && div.divergence > 0, `sinkhornDivergence ${div.divergence}`);
  near(div.divergence, div.costXY - div.costXX / 2 - div.costYY / 2, 1e-12, "S_ε in transport-cost form");
  const self = call(() => sinkhornDivergence(a, a, MXX, MXX, MXX, eOpts));
  near(self.divergence, 0, 1e-12, "S_ε(α, α)");

  const uOpts: UnbalancedOptions = { reg: 0.1, regM: 1 };
  const unb: UnbalancedResult = call(() => sinkhornUnbalanced(a, b, M, uOpts));
  check(unb.converged && unb.mass > 0 && unb.mass < 1, `unbalanced mass ${unb.mass}`);
  const bal = call(() => sinkhornUnbalanced(a, b, M, { reg: 0.1, regM: Infinity }));
  near(bal.mass, 1, 1e-8, "regM: Infinity is balanced");

  // one-dimensional and sliced
  const w1Opts: Wasserstein1dOptions = { p: 2 };
  check(call(() => wasserstein1d([0, 1], [2, 3])) === 2, "W_1 on the line");
  near(call(() => wasserstein1d(new Float64Array([0, 1]), [2, 3], w1Opts)), 4, 1e-15, "W_2² on the line");
  const rOpts: RandomDirectionsOptions = { seed: 7 };
  const dirs = call(() => randomDirections(16, 2, rOpts));
  check(dirs.length === 32, "16 directions of 2 coordinates");
  for (let i = 0; i < 16; i++) near(Math.hypot(at(dirs, 2 * i, "dirs"), at(dirs, 2 * i + 1, "dirs")), 1, 1e-12, `direction ${i} is a unit vector`);
  check(call(() => randomDirections(16, 2, rOpts)).every((v, i) => v === dirs[i]), "randomDirections is reproducible");
  const left = pointCloud([[0, 0], [0, 1]]), right = pointCloud([[1, 0], [1, 1]]);
  const swOpts: SlicedWassersteinOptions = { projections: [1, 0, 0, 1], p: 2 };
  near(call(() => slicedWasserstein(left, right, swOpts)), Math.SQRT1_2, 1e-15, "SW₂ over the two axes");
  check(call(() => slicedWasserstein(left, right, { projections: dirs })) > 0, "SW₂ over random directions");

  // barycenter on three points of a line, between two mirrored histograms
  const line = pointCloud([[0], [1], [2]]);
  const ML = call(() => pairwiseCost(line, line));
  const bOpts: BarycenterOptions = { reg: 0.1, maxIter: 10000, debiased: false };
  const bary: BarycenterResult = call(() => barycenter([0.5, 0.5, 0, 0, 0.5, 0.5], 3, ML, [0.5, 0.5], bOpts));
  check(bary.converged && bary.barycenter.length === 3, "barycenter converged");
  near(sum(bary.barycenter), 1, 1e-9, "barycenter mass");
  near(at(bary.barycenter, 0, "bary"), at(bary.barycenter, 2, "bary"), 1e-9, "barycenter is symmetric");

  // Gromov–Wasserstein between a triangle and a translated copy (the same distances)
  const shifted = pointCloud([[5, 5], [6, 5], [5, 6]]);
  const gOpts: EntropicGromovWassersteinOptions = { reg: 0.05, maxIter: 1000, innerMaxIter: 1000 };
  const gw: EntropicGromovWassersteinResult = call(() => entropicGromovWasserstein(MXX, pairwiseCost(shifted, shifted), a, b, gOpts));
  check(gw.plan.length === 9 && Number.isFinite(gw.cost) && gw.cost >= 0, `entropicGromovWasserstein cost ${gw.cost}`);
  near(sum(gw.plan), 1, 1e-6, "GW plan mass");
  check(gw.marginalError < 1e-6, `GW marginal error ${gw.marginalError}`);

  // Closed forms through the installed archive, in Node and a browser.
  const split = { a: [1, 1, 1, 2], b: [3, 2], p: 2 };
  check(call(() => wasserstein1d([0, 0, 0, 1e8], [0, 1e8], split)) === 0, "split atom");
  const norm = call(() => pairwiseCost(pointCloud([[0]]), pointCloud([[1e-200]]), { metric: "euclidean" }));
  check(norm.length === 1 && norm[0] === 1e-200, "representable Euclidean distance");
  const tiny = call(() => emd([1e-315], [1e-315], [1]));
  check(tiny.plan.length === 1 && tiny.plan[0] === 1e-315, "equal subnormal totals");
  for (const solve of [() => emd([1e-315], [2e-315], [1]),
    () => emdVerify([1e-315], [2e-315], [1], tiny, { tol: 10 })]) {
    let rejected = false;
    try { solve(); } catch (e) { rejected = e instanceof RangeError && /mass/.test(e.message); }
    check(rejected, "unequal subnormal totals");
  }
  const metric = [0, 1, 1, 0];
  const two = call(() => entropicGromovWasserstein(metric, metric, [0.4, 0.6], [0.40001, 0.59999], { reg: 0.05, tol: 1e-4 }));
  const diagonal = at(two.plan, 0, "P00") + at(two.plan, 3, "P11");
  const offDiagonal = at(two.plan, 1, "P01") + at(two.plan, 2, "P10");
  check(two.plan.length === 4 && two.cost >= 0, "two-point GW plan and cost");
  near(two.cost, 2 * diagonal * offDiagonal, 1e-14, "GW loss on the returned plan");

  // persistence diagrams (README)
  const D: Vec = [0, 1, 0.2, 0.5], E: Vec = [0, 0.8, 0.3, 0.6];
  const dOpts: DiagramWassersteinOptions = { order: 2, internalP: Infinity };
  const dw: DiagramMatching = call(() => diagramWasserstein(D, E, dOpts));
  const db: DiagramMatching = call(() => diagramBottleneck(D, E));
  check(dw.distance.toFixed(6) === "0.223607", `diagramWasserstein ${dw.distance}`);
  check(db.distance.toFixed(6) === "0.200000", `diagramBottleneck ${db.distance}`);
  check(dw.matching instanceof Int32Array && dw.matching.length % 2 === 0, "matching pairs");
  check(call(() => diagramBottleneck([0, Infinity], [])).distance === Infinity, "an unmatched essential point");

  // TOO_LARGE, handled as the README documents
  const n = 100_000;
  const big: PointCloud = { coords: new Float64Array(2 * n), d: 2 };
  let details: CapacityDetails | undefined;
  try {
    call(() => pairwiseCost(big, big));
  } catch (error) {
    if (!isCapacityError(error)) throw error;
    details = error.details;
  }
  check(details !== undefined, "a 100,000 × 100,000 cost matrix is TOO_LARGE");
  check(details.function === "pairwiseCost" && details.phase === "cost matrix", `details ${details.function} ${details.phase}`);
  check(typeof details.estimatedMaxInput === "number" && details.estimateUnit === "points per side", "estimate");
  check(details.limitBytes > 0 && details.allocationLimitBytes === 2147483647, "limits");
  // the next call works without load()
  check(at(call(() => pairwiseCost(origin, p34)), 0, "after recovery") === 25, "the call after TOO_LARGE");

  return {
    emdCost: exact.cost.toFixed(6),
    sinkhornCost: soft.transportCost.toFixed(4),
    diagramWasserstein: dw.distance.toFixed(6),
    diagramBottleneck: db.distance.toFixed(6),
    tooLarge: { function: details.function, phase: details.phase, ...(details.estimateUnit === undefined ? {} : { estimateUnit: details.estimateUnit }) },
    calls,
  };
}

// Valid Wasm modules which fail after instantiation, once the glue starts
// looking for the OT exports. Neither may prevent the real load that follows.
export async function retryAfterWrongModule(bytes: Uint8Array, expectedVersion: string): Promise<void> {
  const empty = [0, 97, 115, 109, 1, 0, 0, 0];
  const memoryOnly = [...empty, 5, 3, 1, 0, 1, 7, 10, 1, 6, 109, 101, 109, 111, 114, 121, 2, 0];
  for (const module of [empty, memoryOnly]) {
    unload();
    const rejected = await load(Uint8Array.from(module)).then(() => false, () => true);
    check(rejected && !isLoaded(), "incomplete module rejected");
    await load(bytes);
    check(isLoaded() && version() === expectedVersion, "retry after wrong module");
    check(emd([1], [1], [2]).cost === 2, "real solve after wrong module");
  }
  unload();
}
