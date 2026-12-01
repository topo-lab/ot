import { useEffect, useRef, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import { hasWebGpu, type OtModule } from "./engine";
import {
  DEFAULT_STEP,
  EPS,
  N,
  PLANE,
  WEIGHTS,
  X,
  Y,
  barycentricMap,
  epsAt,
  pickSolver,
  planTotals,
  px,
  py,
  rows,
  solveOptions,
  type Pt,
  type Solver,
} from "./gpu-sinkhorn-figure";
import { fixed } from "./plot";
import "./gpu-sinkhorn-figure.css";

type GpuSinkhornInstance = Awaited<ReturnType<OtModule["GpuSinkhorn"]["create"]>>;

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "GpuSinkhorn · sinkhorn · pairwiseCost · sinkhornPlan",
  labels: { idle: "Solve", running: "Solving…", done: "Solve again" },
  title: "Sources, targets and the barycentric map",
  label: (eps: string, solver: string) =>
    `${N} sources in a disc (circles) and ${N} targets in a ring (diamonds), with a line from each source to its barycentric image under the entropic plan at ε = ${eps}, solved by ${solver}.`,
  notComputed: "The map appears after the solve.",
  eps: "ε",
  solver: "solver",
  solverName: { webgpu: "GpuSinkhorn, WebGPU f32", "cpu-no-gpu": "sinkhorn, CPU f64", "cpu-no-adapter": "sinkhorn, CPU f64" } as Record<Solver, string>,
  cost: "cost ⟨P, C⟩",
  mass: "mass",
  iterations: "iterations",
  converged: "converged",
  time: "timeMs",
  legendSource: "source",
  legendTarget: "target",
  legendMap: "source → barycentric image",
  notes: {
    "cpu-no-gpu": "This browser has no WebGPU (navigator.gpu is missing), so the figure runs the CPU solver sinkhorn (f64) on the same input; the numbers are sinkhorn's.",
    "cpu-no-adapter": "This browser has no WebGPU adapter (GpuSinkhorn.create() rejected), so the figure runs the CPU solver sinkhorn (f64) on the same input; the numbers are sinkhorn's.",
    webgpu: null,
  } as Record<Solver, string | null>,
  caption: `GpuSinkhorn solves entropic OT between ${N} points in a disc and ${N} in a ring, with uniform weights, the squared Euclidean cost, tol 1e-4 and at most 1000 sweeps. From its potentials f and g, sinkhornPlan rebuilds the plan P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε) on the CPU, with C from pairwiseCost; each line runs from a source to its barycentric image Σ_j P_ij y_j / Σ_j P_ij. At ε = 0.001 the images spread over the ring like the targets; as ε grows the plan blurs and the images draw in toward the ring's centre. Without WebGPU the figure solves the same problem with the CPU solver sinkhorn (f64, same options) and says so; the solver readout names the solver behind the numbers, and timeMs is then the time of the sinkhorn call.`,
} as const;

interface Solved {
  reg: number;
  solver: Solver;
  cost: number;
  mass: number;
  iterations: number;
  converged: boolean;
  timeMs: number;
  map: Pt[];
}

/** The solver of this page, decided once: GpuSinkhorn when create() succeeds, else the CPU fallback. */
let probe: Promise<{ solver: Solver; gpu: GpuSinkhornInstance | null }> | null = null;
function probeSolver(ot: OtModule) {
  probe ??= (async () => {
    if (!hasWebGpu()) return { solver: pickSolver(false, false), gpu: null };
    try {
      const gpu = await ot.GpuSinkhorn.create();
      return { solver: pickSolver(true, true), gpu };
    } catch {
      return { solver: pickSolver(true, false), gpu: null };
    }
  })();
  return probe;
}

let costMatrix: Float64Array | null = null;

async function solve(ot: OtModule, reg: number): Promise<Solved> {
  const { solver, gpu } = await probeSolver(ot);
  const x = ot.pointCloud(rows(X));
  const y = ot.pointCloud(rows(Y));
  const a = WEIGHTS as number[];
  costMatrix ??= ot.pairwiseCost(x, y, { metric: "sqeuclidean" });
  const M = costMatrix;
  if (gpu) {
    const r = await gpu.solve({ x, y, a, b: a }, solveOptions(reg));
    const P = ot.sinkhornPlan(a, a, M, Float64Array.from(r.f), Float64Array.from(r.g), reg);
    return {
      reg,
      solver,
      cost: r.cost,
      mass: r.mass,
      iterations: r.iterations,
      converged: r.converged,
      timeMs: r.timeMs,
      map: barycentricMap(P, N, N, Y),
    };
  }
  const t0 = performance.now();
  const r = ot.sinkhorn(a, a, M, solveOptions(reg));
  const timeMs = performance.now() - t0;
  const P = ot.sinkhornPlan(a, a, M, r.f, r.g, reg);
  return {
    reg,
    solver,
    cost: r.cost,
    mass: planTotals(P, M).mass,
    iterations: r.iterations,
    converged: r.converged,
    timeMs,
    map: barycentricMap(P, N, N, Y),
  };
}

function diamond(cx: number, cy: number, r: number): string {
  return `M${cx},${cy - r}L${cx + r},${cy}L${cx},${cy + r}L${cx - r},${cy}Z`;
}

export default function GpuSinkhornFigure() {
  const live = useLiveFigure();
  const [step, setStep] = useState(DEFAULT_STEP);
  const [result, setResult] = useState<Solved | null>(null);
  const seq = useRef(0);
  const reg = epsAt(step);

  useEffect(() => {
    const ot = live.ot;
    if (!ot) return;
    const k = ++seq.current;
    live.measure(async () => {
      const r = await solve(ot, reg);
      if (k === seq.current) setResult(r);
    });
  }, [live.ot, live.token, reg]);

  const note = result ? STRINGS.notes[result.solver] : null;

  return (
    <LiveFigure
      live={live}
      testId="gpu-sinkhorn-figure"
      ids={STRINGS.ids}
      labels={STRINGS.labels}
      caption={STRINGS.caption}
      note={note ? <span data-testid="gpu-sinkhorn-note">{note}</span> : undefined}
    >
      <div className="ot-fig__panel">
        <p className="ot-fig__panel-title">{STRINGS.title}</p>
        <svg
          viewBox={`0 0 ${PLANE.W} ${PLANE.H}`}
          className="ot-fig__svg"
          role="img"
          aria-label={STRINGS.label(String(result?.reg ?? reg), result ? STRINGS.solverName[result.solver] : "—")}
        >
          <rect x={PLANE.pad} y={PLANE.pad} width={PLANE.W - 2 * PLANE.pad} height={PLANE.H - 2 * PLANE.pad} className="ot-fig__frame" />
          {Y.map((p, j) => (
            <path key={`y${j}`} d={diamond(px(p.x), py(p.y), 2.6)} className="ot-gs__target" />
          ))}
          {X.map((p, i) => (
            <circle key={`x${i}`} cx={px(p.x)} cy={py(p.y)} r={2.2} className="ot-gs__source" />
          ))}
          {result ? (
            <g data-testid="gpu-sinkhorn-map">
              {result.map.map((q, i) => (
                <line key={`l${i}`} className="ot-gs__arrow" x1={px(X[i]!.x)} y1={py(X[i]!.y)} x2={px(q.x)} y2={py(q.y)} />
              ))}
              {result.map.map((q, i) => (
                <circle key={`t${i}`} className="ot-gs__image" cx={px(q.x)} cy={py(q.y)} r={1.3} />
              ))}
            </g>
          ) : (
            <text x={PLANE.W / 2} y={PLANE.pad + 18} textAnchor="middle" className="ot-fig__pending">
              {STRINGS.notComputed}
            </text>
          )}
        </svg>
      </div>

      <ul className="ot-fig__legend" role="list">
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--source" aria-hidden="true" />
          {STRINGS.legendSource}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--target" aria-hidden="true" />
          {STRINGS.legendTarget}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--line" aria-hidden="true" />
          {STRINGS.legendMap}
        </li>
      </ul>

      <dl className="ot-fig__readouts">
        <div>
          <dt>{STRINGS.solver}</dt>
          <dd data-testid="gpu-sinkhorn-solver" data-solver={result?.solver ?? ""}>
            {result ? STRINGS.solverName[result.solver] : "—"}
          </dd>
        </div>
        <div>
          <dt>{STRINGS.cost}</dt>
          <dd data-testid="gpu-sinkhorn-cost">{result ? fixed(result.cost, 4) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.mass}</dt>
          <dd data-testid="gpu-sinkhorn-mass">{result ? fixed(result.mass, 4) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.iterations}</dt>
          <dd data-testid="gpu-sinkhorn-iterations">{result ? result.iterations : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.converged}</dt>
          <dd data-testid="gpu-sinkhorn-converged" className={result && !result.converged ? "ot-fig__bad" : undefined}>
            {result ? String(result.converged) : "—"}
          </dd>
        </div>
        <div>
          <dt>{STRINGS.time}</dt>
          <dd data-testid="gpu-sinkhorn-time">{result ? fixed(result.timeMs, 1) : "—"}</dd>
        </div>
      </dl>

      <div className="ot-fig__controls">
        <label className="ot-fig__slider">
          <span className="ot-fig__control-label">
            {STRINGS.eps} = {reg}
          </span>
          <input
            type="range"
            className="ot-fig__range"
            data-testid="gpu-sinkhorn-eps"
            min={0}
            max={EPS.steps}
            step={1}
            value={step}
            aria-valuetext={`ε = ${reg}`}
            onChange={(e) => setStep(Number(e.currentTarget.value))}
          />
        </label>
      </div>
    </LiveFigure>
  );
}
