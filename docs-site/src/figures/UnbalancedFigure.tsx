import { useEffect, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  A,
  B,
  BINS,
  XS,
  XS_A,
  CELL,
  FAR_FROM,
  INITIAL_RHO_INDEX,
  LAYOUT,
  MAT,
  REG,
  RHOS,
  bar,
  binRows,
  cellOpacity,
  readPlan,
  rhoLabel,
  stepPath,
} from "./unbalanced-figure";
import { fixed } from "./plot";
import "./unbalanced-figure.css";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "sinkhornUnbalanced · sinkhornPlan",
  labels: { idle: "Compute the plan", running: "Computing…", done: "Compute again" },
  title: "The plan, with a and b and its marginals",
  label: (rho: string, mass: string) =>
    `The 18 × 30 plan at ρ = ${rho}, sources down and targets across, shaded by mass; a's histogram on its left and b's above, each with the plan's marginal as an outline. Total mass of the plan ${mass}.`,
  notComputed: "The plan appears after computation.",
  rho: "ρ (regM)",
  cost: "cost ⟨P, M⟩",
  mass: "mass",
  far: "mass to x > 0.6",
  iterations: "iterations",
  converged: "converged",
  a: "a, total 1",
  b: "b, total 1.5",
  legendA: "a",
  legendB: "b",
  legendMarginal: "the plan's row and column sums",
  legendCell: "more opaque cell = more mass",
  caption:
    "sinkhornUnbalanced solves entropic transport with ε = 0.005 and the squared distance as cost between a, one bump of total mass 1 on bins of [0, 0.6], and b, a bump next to it and a second one far away at x ≈ 0.82, total 1.5, on bins of [0, 1]; sinkhornPlan rebuilds the plan. The outlines are the plan's row and column sums: where they differ from a and b, mass is destroyed or created instead of moved. For ρ up to 0.01 almost nothing goes beyond x = 0.6 and the plan's total mass stays below 0.75; as ρ grows the plan sends mass to the far bump, and its total mass and its cost rise.",
} as const;

interface Solved {
  P: Float64Array;
  rows: Float64Array;
  cols: Float64Array;
  far: number;
  cost: number;
  mass: number;
  iterations: number;
  converged: boolean;
}

let costMatrix: Float64Array | null = null;

function solve(ot: OtModule, rho: number): Solved {
  costMatrix ??= ot.pairwiseCost(ot.pointCloud(binRows(XS_A)), ot.pointCloud(binRows(XS)));
  const r = ot.sinkhornUnbalanced(A as number[], B as number[], costMatrix, { reg: REG, regM: rho });
  const P = ot.sinkhornPlan(A as number[], B as number[], costMatrix, r.f, r.g, REG);
  const read = readPlan(P);
  return { P, rows: read.rows, cols: read.cols, far: read.far, cost: r.cost, mass: r.mass, iterations: r.iterations, converged: r.converged };
}

export default function UnbalancedFigure() {
  const live = useLiveFigure();
  const [index, setIndex] = useState(INITIAL_RHO_INDEX);
  const [result, setResult] = useState<Solved | null>(null);
  const rho = RHOS[index]!;

  useEffect(() => {
    const ot = live.ot;
    if (ot) live.measure(() => setResult(solve(ot, rho)));
  }, [live.ot, live.token, rho]);

  const rhoText = rhoLabel(rho);
  const farX = MAT.x0 + FAR_FROM * MAT.w;

  return (
    <LiveFigure live={live} testId="unbalanced-figure" ids={STRINGS.ids} labels={STRINGS.labels} caption={STRINGS.caption}>
      <div className="ot-ub__panel">
        <p className="ot-fig__panel-title">{STRINGS.title}</p>
        <svg
          viewBox={`0 0 ${LAYOUT.W} ${LAYOUT.H}`}
          className="ot-fig__svg"
          role="img"
          aria-label={STRINGS.label(rhoText, result ? fixed(result.mass, 4) : "not computed")}
        >
          {/* a, bars pointing left from the matrix */}
          {A.map((v, i) => (
            <rect
              key={`a${i}`}
              x={MAT.x0 - LAYOUT.gap - bar(v)}
              y={MAT.y0 + i * CELL + 0.5}
              width={bar(v)}
              height={CELL - 1}
              className="ot-ub__bar-a"
            />
          ))}
          {/* b, bars pointing up from the matrix */}
          {B.map((v, j) => (
            <rect
              key={`b${j}`}
              x={MAT.x0 + j * CELL + 0.5}
              y={MAT.y0 - LAYOUT.gap - bar(v)}
              width={CELL - 1}
              height={bar(v)}
              className="ot-ub__bar-b"
            />
          ))}
          <text x={2} y={MAT.y0 - LAYOUT.gap - 4} className="ot-fig__tick">
            {STRINGS.a}
          </text>
          <text x={MAT.x0 + MAT.w} y={10} textAnchor="end" className="ot-fig__tick">
            {STRINGS.b}
          </text>
          <rect x={MAT.x0} y={MAT.y0} width={MAT.w} height={MAT.h} className="ot-fig__frame" />
          {result
            ? Array.from(result.P, (p, t) => {
                const o = cellOpacity(p);
                return o > 0.004 ? (
                  <rect
                    key={`p${t}`}
                    x={MAT.x0 + (t % BINS) * CELL}
                    y={MAT.y0 + Math.floor(t / BINS) * CELL}
                    data-cell={t}
                    width={CELL}
                    height={CELL}
                    className="ot-ub__cell"
                    fillOpacity={o}
                  />
                ) : null;
              })
            : (
              <text x={MAT.x0 + MAT.w / 2} y={MAT.y0 + MAT.h / 2} textAnchor="middle" className="ot-fig__pending">
                {STRINGS.notComputed}
              </text>
            )}
          <line x1={farX} x2={farX} y1={MAT.y0 - LAYOUT.hist} y2={MAT.y0 + MAT.h} className="ot-ub__far" />
          {result ? (
            <>
              <path d={stepPath(result.rows, "left")} className="ot-ub__marginal" data-testid="unbalanced-rows" />
              <path d={stepPath(result.cols, "top")} className="ot-ub__marginal" data-testid="unbalanced-cols" />
            </>
          ) : null}
          {[0, FAR_FROM, 1].map((v) => (
            <text key={`x${v}`} x={MAT.x0 + v * MAT.w} y={MAT.y0 + MAT.h + 14} textAnchor="middle" className="ot-fig__tick">
              {v}
            </text>
          ))}
        </svg>
      </div>

      <ul className="ot-fig__legend" role="list">
        <li>
          <span className="ot-ub__swatch-a" aria-hidden="true" />
          {STRINGS.legendA}
        </li>
        <li>
          <span className="ot-ub__swatch-b" aria-hidden="true" />
          {STRINGS.legendB}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--line" aria-hidden="true" />
          {STRINGS.legendMarginal}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--cell" aria-hidden="true" />
          {STRINGS.legendCell}
        </li>
      </ul>

      <dl className="ot-fig__readouts">
        <div>
          <dt>ρ</dt>
          <dd data-testid="unbalanced-rho">{rhoText}</dd>
        </div>
        <div>
          <dt>{STRINGS.cost}</dt>
          <dd data-testid="unbalanced-cost">{result ? fixed(result.cost, 4) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.mass}</dt>
          <dd data-testid="unbalanced-mass">{result ? fixed(result.mass, 4) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.far}</dt>
          <dd data-testid="unbalanced-far">{result ? fixed(result.far, 4) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.iterations}</dt>
          <dd data-testid="unbalanced-iterations">{result ? result.iterations : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.converged}</dt>
          <dd data-testid="unbalanced-converged" className={result && !result.converged ? "ot-fig__bad" : undefined}>
            {result ? String(result.converged) : "—"}
          </dd>
        </div>
      </dl>

      <div className="ot-fig__controls">
        <label className="ot-fig__slider">
          <span className="ot-fig__control-label">
            {STRINGS.rho}: <span data-testid="unbalanced-rho-value">{rhoText}</span>
          </span>
          <input
            type="range"
            className="ot-fig__range"
            min={0}
            max={RHOS.length - 1}
            step={1}
            value={index}
            aria-valuetext={`ρ = ${rhoText}`}
            data-testid="unbalanced-rho-range"
            onChange={(e) => setIndex(Number(e.target.value))}
          />
        </label>
      </div>
    </LiveFigure>
  );
}
