import { useEffect, useMemo, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  EPSILONS,
  EPS_TICKS,
  INITIAL_EPS_INDEX,
  MATRIX,
  PLOT,
  PROBLEM,
  SWEEP,
  costScale,
  epsLabel,
  planOpacity,
  plotX,
  productCost,
} from "./sinkhorn-figure";
import { rows } from "./exact-ot-figure";
import { polyline } from "./svg-path";
import { fixed, sci } from "./plot";
import "./sinkhorn-figure.css";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "sinkhorn · sinkhornPlan · emd",
  labels: { idle: "Compute the plans", running: "Computing…", done: "Compute again" },
  matrixTitle: "The entropic plan P",
  plotTitle: "Its cost ⟨P, M⟩ against",
  matrixLabel: (eps: string) =>
    `The 5 × 5 plan from sinkhornPlan at ε = ${eps}, each cell shaded by its mass; ringed cells are the entries of emd's plan.`,
  plotLabel: "The cost of Sinkhorn's plan against ε on a log axis, with emd's cost and the cost of the independent plan a bᵀ as reference lines; the current ε is marked.",
  notComputed: "The plan appears after computation.",
  eps: "ε (reg)",
  cost: "cost ⟨P, M⟩",
  iterations: "iterations",
  marginalError: "marginalError",
  converged: "converged",
  emd: "emd",
  product: "a bᵀ",
  xAxis: "ε",
  legendCell: "more opaque cell = more mass",
  legendRing: "entry of emd's plan",
  legendCurve: "Sinkhorn's cost",
  legendEmd: "emd's cost",
  legendProduct: "cost of a bᵀ",
  caption:
    "sinkhorn solves entropic OT between the Exact OT figure's clouds with uniform weights 1/5 and the squared euclidean cost; sinkhornPlan rebuilds the dense plan from its potentials. Small ε gives a plan close to emd's permutation (the ringed cells) and needs more iterations; large ε spreads every row toward the independent plan a bᵀ, whose entries are all 1/25. The cost of the plan, computed by sinkhorn at 41 values of ε, rises from emd's cost toward that of a bᵀ.",
} as const;

interface Base {
  M: Float64Array;
  emdSupport: Set<number>;
  emdCost: number;
  product: number;
  sweep: { eps: number; cost: number; converged: boolean }[];
}

interface Solved {
  P: Float64Array;
  cost: number;
  iterations: number;
  marginalError: number;
  converged: boolean;
}

const a = PROBLEM.a as number[];
const b = PROBLEM.b as number[];

function solveBase(ot: OtModule): Base {
  const M = ot.pairwiseCost(ot.pointCloud(rows(PROBLEM.X)), ot.pointCloud(rows(PROBLEM.Y)));
  const e = ot.emd(a, b, M);
  const sweep = SWEEP.map((eps) => {
    const r = ot.sinkhorn(a, b, M, { reg: eps });
    return { eps, cost: r.cost, converged: r.converged };
  });
  return { M, emdSupport: new Set(e.support), emdCost: e.cost, product: productCost(a, b, M), sweep };
}

function solve(ot: OtModule, M: Float64Array, eps: number): Solved {
  const r = ot.sinkhorn(a, b, M, { reg: eps });
  const P = ot.sinkhornPlan(a, b, M, r.f, r.g, eps);
  return { P, cost: r.cost, iterations: r.iterations, marginalError: r.marginalError, converged: r.converged };
}

export default function SinkhornFigure() {
  const live = useLiveFigure();
  const [index, setIndex] = useState(INITIAL_EPS_INDEX);
  const [base, setBase] = useState<Base | null>(null);
  const [result, setResult] = useState<Solved | null>(null);
  const eps = EPSILONS[index]!;

  useEffect(() => {
    const ot = live.ot;
    if (ot) live.measure(() => setBase(solveBase(ot)));
  }, [live.ot, live.token]);

  useEffect(() => {
    const ot = live.ot;
    if (ot && base) live.measure(() => setResult(solve(ot, base.M, eps)));
  }, [live.ot, base, eps]);

  const n = PROBLEM.X.length;
  const m = PROBLEM.Y.length;
  const cell = { w: (MATRIX.W - MATRIX.left - MATRIX.right) / m, h: (MATRIX.H - MATRIX.top - MATRIX.bottom) / n };
  const full = 1 / n;

  const plot = useMemo(() => {
    if (!base) return null;
    const y = costScale(base.emdCost, base.product);
    const path = polyline(base.sweep.map((s) => ({ x: plotX(Math.log10(s.eps)), y: y(s.cost) })));
    return { y, path };
  }, [base]);

  const epsText = epsLabel(eps);

  return (
    <LiveFigure live={live} testId="sinkhorn-figure" ids={STRINGS.ids} labels={STRINGS.labels} caption={STRINGS.caption}>
      <div className="ot-fig__panels">
        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">{STRINGS.matrixTitle}</p>
          <svg viewBox={`0 0 ${MATRIX.W} ${MATRIX.H}`} className="ot-fig__svg" role="img" aria-label={STRINGS.matrixLabel(epsText)}>
            {Array.from({ length: m }, (_, j) => (
              <text key={`c${j}`} x={MATRIX.left + (j + 0.5) * cell.w} y={MATRIX.top - 8} textAnchor="middle" className="ot-fig__tick">
                t{j + 1}
              </text>
            ))}
            {Array.from({ length: n }, (_, i) => (
              <text key={`r${i}`} x={MATRIX.left - 8} y={MATRIX.top + (i + 0.5) * cell.h} textAnchor="end" dominantBaseline="middle" className="ot-fig__tick">
                s{i + 1}
              </text>
            ))}
            {Array.from({ length: n * m }, (_, t) => (
              <rect
                key={`p${t}`}
                data-cell={t}
                x={MATRIX.left + (t % m) * cell.w}
                y={MATRIX.top + Math.floor(t / m) * cell.h}
                width={cell.w}
                height={cell.h}
                className="ot-fig__cell"
                fillOpacity={result ? planOpacity(result.P[t]!, full) : 0.03}
              />
            ))}
            {base
              ? [...base.emdSupport].map((t) => (
                  <circle
                    key={`e${t}`}
                    cx={MATRIX.left + ((t % m) + 0.5) * cell.w}
                    cy={MATRIX.top + (Math.floor(t / m) + 0.5) * cell.h}
                    r={Math.min(cell.w, cell.h) * 0.2}
                    className="ot-sk__ring"
                  />
                ))
              : null}
            {result ? null : (
              <text x={MATRIX.W / 2} y={MATRIX.H / 2} textAnchor="middle" className="ot-fig__pending">
                {STRINGS.notComputed}
              </text>
            )}
          </svg>
        </div>

        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">
            {STRINGS.plotTitle} <span className="ot-fig__math">ε</span>
          </p>
          <svg viewBox={`0 0 ${PLOT.W} ${PLOT.H}`} className="ot-fig__svg" role="img" aria-label={STRINGS.plotLabel}>
            {EPS_TICKS.map((e) => (
              <g key={`x${e}`}>
                <line x1={plotX(Math.log10(e))} x2={plotX(Math.log10(e))} y1={PLOT.top} y2={PLOT.H - PLOT.bottom} className="ot-fig__grid" />
                <text x={plotX(Math.log10(e))} y={PLOT.H - PLOT.bottom + 14} textAnchor="middle" className="ot-fig__tick">
                  {epsLabel(e)}
                </text>
              </g>
            ))}
            <line x1={PLOT.left} x2={PLOT.W - PLOT.right} y1={PLOT.H - PLOT.bottom} y2={PLOT.H - PLOT.bottom} className="ot-fig__axis" />
            <text x={PLOT.W - PLOT.right} y={PLOT.H - 4} textAnchor="end" className="ot-fig__label">
              {STRINGS.xAxis}
            </text>
            {base && plot ? (
              <>
                {[base.emdCost, base.product].map((c, k) => (
                  <g key={`ref${k}`}>
                    <line
                      x1={PLOT.left}
                      x2={PLOT.W - PLOT.right}
                      y1={plot.y(c)}
                      y2={plot.y(c)}
                      className={k === 0 ? "ot-fig__curve ot-fig__curve--muted" : "ot-sk__product"}
                    />
                    <text x={PLOT.left - 6} y={plot.y(c)} textAnchor="end" dominantBaseline="middle" className="ot-fig__tick">
                      {fixed(c, 4)}
                    </text>
                  </g>
                ))}
                <text x={PLOT.W - PLOT.right} y={plot.y(base.emdCost) + 13} textAnchor="end" className="ot-fig__tick">
                  {STRINGS.emd}
                </text>
                <text x={PLOT.left + 12} y={plot.y(base.product) - 5} className="ot-fig__tick">
                  {STRINGS.product}
                </text>
                <path d={plot.path} className="ot-fig__curve" />
                {result ? (
                  <circle cx={plotX(Math.log10(eps))} cy={plot.y(result.cost)} r={5} className="ot-fig__marker" />
                ) : null}
              </>
            ) : null}
          </svg>
        </div>
      </div>

      <ul className="ot-fig__legend" role="list">
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--cell" aria-hidden="true" />
          {STRINGS.legendCell}
        </li>
        <li>
          <span className="ot-sk__swatch-ring" aria-hidden="true" />
          {STRINGS.legendRing}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--line" aria-hidden="true" />
          {STRINGS.legendCurve}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--dashed" aria-hidden="true" />
          {STRINGS.legendEmd}
        </li>
        <li>
          <span className="ot-sk__swatch-dotted" aria-hidden="true" />
          {STRINGS.legendProduct}
        </li>
      </ul>

      <dl className="ot-fig__readouts">
        <div>
          <dt>ε</dt>
          <dd data-testid="sinkhorn-eps">{epsText}</dd>
        </div>
        <div>
          <dt>{STRINGS.cost}</dt>
          <dd data-testid="sinkhorn-cost">{result ? fixed(result.cost, 4) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.iterations}</dt>
          <dd data-testid="sinkhorn-iterations">{result ? result.iterations : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.marginalError}</dt>
          <dd data-testid="sinkhorn-marginal-error">{result ? sci(result.marginalError) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.converged}</dt>
          <dd data-testid="sinkhorn-converged" className={result && !result.converged ? "ot-fig__bad" : undefined}>
            {result ? String(result.converged) : "—"}
          </dd>
        </div>
      </dl>

      <div className="ot-fig__controls">
        <label className="ot-fig__slider">
          <span className="ot-fig__control-label">
            {STRINGS.eps}: <span data-testid="sinkhorn-eps-value">{epsText}</span>
          </span>
          <input
            type="range"
            className="ot-fig__range"
            min={0}
            max={EPSILONS.length - 1}
            step={1}
            value={index}
            aria-valuetext={`ε = ${epsText}`}
            data-testid="sinkhorn-eps-range"
            onChange={(e) => setIndex(Number(e.target.value))}
          />
        </label>
      </div>
    </LiveFigure>
  );
}
