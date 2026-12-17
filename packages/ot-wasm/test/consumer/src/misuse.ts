// Wrong usage the declarations must reject. Every line under a
// `@ts-expect-error` has to be a type error, or tsc reports the directive as
// unused. Type-checked only: nothing calls misuse().
import {
  GpuSinkhorn,
  barycenter,
  diagramWasserstein,
  emd,
  emdVerify,
  entropicGromovWasserstein,
  load,
  pairwiseCost,
  pointCloud,
  randomDirections,
  sinkhorn,
  sinkhornUnbalanced,
  slicedWasserstein,
  wasserstein1d,
} from "@topolab/ot";
import type { CapacityError, PointCloud, SinkhornOptions, Vec } from "@topolab/ot";
import { GpuMatmul } from "@topolab/ot/experimental";

export async function misuse(): Promise<void> {
  const a = [0.5, 0.5], b = [0.5, 0.5], M = [0, 1, 1, 0];
  const x = pointCloud([[0, 0], [1, 1]]);

  // wrong argument types
  // @ts-expect-error a string is not a Vec
  emd("0.5,0.5", b, M);
  // @ts-expect-error a Float32Array is not a Vec (the CPU solvers take f64; the run-time check throws the same)
  emd(new Float32Array([0.5, 0.5]), b, M);
  // @ts-expect-error nor is any other typed array
  sinkhorn(a, b, new Int32Array([0, 1, 1, 0]), { reg: 0.1 });
  // @ts-expect-error a Vec is a number[] or a Float64Array, as in @topolab/tda
  const f32: Vec = new Float32Array(2);
  // @ts-expect-error a point cloud's coords are a Float64Array, not number[]
  const bad: PointCloud = { coords: [0, 1], d: 2 };
  // @ts-expect-error pairwiseCost takes point clouds, not rows
  pairwiseCost([[0, 0]], [[1, 1]]);
  // @ts-expect-error not a metric
  pairwiseCost(x, x, { metric: "cosine" });
  // @ts-expect-error the seed is a number
  randomDirections(4, 2, { seed: "7" });
  // @ts-expect-error debiased is a boolean
  barycenter([1, 0, 0, 1], 2, M, [0.5, 0.5], { reg: 0.1, debiased: "yes" });

  // misspelled options
  // @ts-expect-error maxiter (POT spelling is maxIter)
  sinkhorn(a, b, M, { reg: 0.1, maxiter: 5 });
  // @ts-expect-error reg_m (the option is regM)
  sinkhornUnbalanced(a, b, M, { reg: 0.1, regM: 1, reg_m: 1 });
  // @ts-expect-error epsilon (the option is reg)
  emdVerify(a, b, M, emd(a, b, M), { epsilon: 1e-9 });
  // @ts-expect-error cpuMaxFlop (the option is cpuMaxFlops)
  await GpuMatmul.create(undefined, { cpuMaxFlop: 0 });

  // missing required arguments and fields
  // @ts-expect-error sinkhorn needs its options (reg)
  sinkhorn(a, b, M);
  // @ts-expect-error reg is required
  sinkhorn(a, b, M, {});
  // @ts-expect-error regM is required
  sinkhornUnbalanced(a, b, M, { reg: 0.1 });
  // @ts-expect-error order is required
  diagramWasserstein([0, 1], [0, 2], {});
  // @ts-expect-error projections are required
  slicedWasserstein(x, x, { p: 2 });
  // @ts-expect-error entropicGromovWasserstein needs a, b and its options
  entropicGromovWasserstein(M, M);
  // @ts-expect-error an EmdPlan needs u and v
  emdVerify(a, b, M, { plan: [0.5, 0, 0, 0.5], cost: 0 });

  // exactOptionalPropertyTypes: an option is left out, not set to undefined
  // @ts-expect-error maxIter?: number does not take undefined
  const opts: SinkhornOptions = { reg: 0.1, maxIter: undefined };

  // results and errors are read-only or typed
  // @ts-expect-error wasserstein1d returns a number, not a result object
  wasserstein1d([0], [1]).distance;
  // @ts-expect-error EmdResult has cost, not costs
  emd(a, b, M).costs;
  // @ts-expect-error TOO_LARGE is the only code
  const code: "OTHER" = ({} as CapacityError).code;
  // @ts-expect-error details are read-only
  ({} as CapacityError).details.function = "emd";
  // @ts-expect-error the constructor is private: use GpuSinkhorn.create()
  new GpuSinkhorn();
  // @ts-expect-error the constructor is private: use GpuMatmul.create()
  new GpuMatmul();
  // @ts-expect-error available is a getter without a setter
  GpuSinkhorn.available = true;

  void bad;
  void f32;
  void opts;
  void code;
}

// @ts-expect-error a number is not a module source
void load(42);
