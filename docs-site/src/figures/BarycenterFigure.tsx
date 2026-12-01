import { useEffect, useMemo, useRef, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  B1,
  B2,
  DEFAULT_LAMBDA,
  DEFAULT_REG,
  MAX_ITER,
  N,
  PLOT,
  REGS,
  SUPPORT,
  TOL,
  areaPath,
  curvePath,
  exactBarycenter,
  histograms,
  onGrid,
  plotScales,
  stepSd,
  supportRows,
  weights,
  type Reg,
} from "./barycenter-figure";
import { fixed, sci, ticks } from "./plot";
import { usePlotWidth } from "./use-plot-width";
import "./barycenter-figure.css";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "pairwiseCost · barycenter",
  labels: { idle: "Compute the barycenter", running: "Computing…", done: "Compute again" },
  title: "Inputs and their barycenter on 48 points of [0, 1]",
  plotLabel: (lambda: string, sd: string, exact: string) =>
    `Two input histograms, a narrow bump b1 near 0.22 and a wider bump b2 near 0.72, their entropic barycenter with weight ${lambda} on b2 (standard deviation ${sd}) and the exact barycenter (standard deviation ${exact}).`,
  notComputed: "The barycenter appears after computation.",
  legendB1: "b₁, weight 1 − λ",
  legendB2: "b₂, weight λ",
  legendBar: "barycenter",
  legendExact: "exact W₂ barycenter (no entropy)",
  iterations: "iterations",
  converged: "converged",
  residual: "residual",
  sd: "sd",
  sdOf: (sd: string, exact: string) => `${sd} (exact ${exact})`,
  lambda: "Weight λ of b₂",
  reg: "ε",
  method: "Method",
  plain: "plain IBP",
  debiased: "debiased",
  caption:
    "barycenter computes the entropic barycenter of b₁ and b₂ with weights [1 − λ, λ], the cost being the squared distance between the 48 support points (tol 1e-5; every setting converges within 1,000 iterations). The dashed curve is the exact W₂ barycenter, computed here from the inputs' quantile functions. Plain IBP spreads the barycenter wider than the exact one, more so as ε grows; debiased brings its standard deviation (sd) to within 0.003 of the exact one, in more iterations. Move λ to slide the barycenter between the inputs.",
} as const;

interface Solved {
  bar: Float64Array;
  iterations: number;
  converged: boolean;
  residual: number;
}

function solve(ot: OtModule, lambda: number, reg: number, debiased: boolean): Solved {
  const S = ot.pointCloud(supportRows());
  const M = ot.pairwiseCost(S, S);
  const r = ot.barycenter(histograms(), N, M, weights(lambda), { reg, tol: TOL, maxIter: MAX_ITER, debiased });
  return { bar: r.barycenter, iterations: r.iterations, converged: r.converged, residual: r.residual };
}

const X_TICKS = ticks(0, 1, 4);

export default function BarycenterFigure() {
  const live = useLiveFigure();
  const [lambda, setLambda] = useState(DEFAULT_LAMBDA);
  const [reg, setReg] = useState<Reg>(DEFAULT_REG);
  const [debiased, setDebiased] = useState(false);
  const [result, setResult] = useState<Solved | null>(null);
  const plotRef = useRef<HTMLDivElement>(null);
  const w = usePlotWidth(plotRef, 640);
  const sc = useMemo(() => plotScales(w), [w]);

  useEffect(() => {
    const ot = live.ot;
    if (ot) live.measure(() => setResult(solve(ot, lambda, reg, debiased)));
  }, [live.ot, live.token, lambda, reg, debiased]);

  const exact = useMemo(() => exactBarycenter(SUPPORT, B1, B2, lambda), [lambda]);
  const exactPath = useMemo(() => curvePath(sc, SUPPORT, onGrid(SUPPORT, exact.pieces)), [sc, exact]);
  const sdText = result ? fixed(stepSd(SUPPORT, result.bar), 3) : "—";
  const exactText = fixed(exact.sd, 3);

  return (
    <LiveFigure
      live={live}
      testId="barycenter-figure"
      ids={STRINGS.ids}
      labels={STRINGS.labels}
      caption={STRINGS.caption}
    >
      <p className="ot-fig__panel-title">{STRINGS.title}</p>
      <div ref={plotRef}>
        <svg
          viewBox={`0 0 ${w} ${PLOT.H}`}
          className="ot-fig__svg"
          role="img"
          aria-label={STRINGS.plotLabel(lambda.toFixed(2), sdText, exactText)}
        >
          <line x1={PLOT.l} x2={w - PLOT.r} y1={sc.by(0)} y2={sc.by(0)} className="ot-fig__axis" />
          {X_TICKS.map((t) => (
            <text
              key={t}
              x={sc.bx(t)}
              y={PLOT.H - 8}
              textAnchor={t === 0 ? "start" : t === 1 ? "end" : "middle"}
              className="ot-fig__tick"
            >
              {t}
            </text>
          ))}
          <path d={areaPath(sc, SUPPORT, B1)} className="ot-bary__area ot-bary__area--1" />
          <path d={areaPath(sc, SUPPORT, B2)} className="ot-bary__area ot-bary__area--2" />
          <path d={exactPath} className="ot-fig__curve ot-fig__curve--muted" data-testid="bary-exact" />
          {result ? (
            <path
              d={curvePath(sc, SUPPORT, result.bar)}
              className="ot-fig__curve ot-bary__bar"
              data-testid="bary-curve"
            />
          ) : (
            <text x={w / 2} y={PLOT.t + 14} textAnchor="middle" className="ot-fig__pending">
              {STRINGS.notComputed}
            </text>
          )}
        </svg>
      </div>

      <ul className="ot-fig__legend" role="list">
        <li>
          <span className="ot-bary__swatch ot-bary__swatch--1" aria-hidden="true" />
          {STRINGS.legendB1}
        </li>
        <li>
          <span className="ot-bary__swatch ot-bary__swatch--2" aria-hidden="true" />
          {STRINGS.legendB2}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--line" aria-hidden="true" />
          {STRINGS.legendBar}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--dashed" aria-hidden="true" />
          {STRINGS.legendExact}
        </li>
      </ul>

      <dl className="ot-fig__readouts">
        <div>
          <dt>{STRINGS.iterations}</dt>
          <dd data-testid="bary-iterations">{result ? result.iterations : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.converged}</dt>
          <dd data-testid="bary-converged" className={result && !result.converged ? "ot-fig__bad" : undefined}>
            {result ? String(result.converged) : "—"}
          </dd>
        </div>
        <div>
          <dt>{STRINGS.residual}</dt>
          <dd data-testid="bary-residual">{result ? sci(result.residual, 1) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.sd}</dt>
          <dd data-testid="bary-sd">{STRINGS.sdOf(sdText, exactText)}</dd>
        </div>
      </dl>

      <div className="ot-fig__controls">
        <div className="ot-fig__control-row">
          <label className="ot-fig__slider">
            <span className="ot-fig__control-label">
              {STRINGS.lambda} = <span data-testid="bary-lambda-value">{lambda.toFixed(2)}</span>
            </span>
            <input
              type="range"
              className="ot-fig__range"
              min={0}
              max={1}
              step={0.05}
              value={lambda}
              data-testid="bary-lambda"
              onChange={(e) => setLambda(Math.round(Number(e.target.value) * 20) / 20)}
            />
          </label>
        </div>
        <div className="ot-fig__control-row" role="group" aria-label={STRINGS.reg}>
          <span className="ot-fig__control-label">{STRINGS.reg}</span>
          <div className="ot-fig__buttons">
            {REGS.map((r) => (
              <button
                key={r}
                type="button"
                className="ot-fig__btn"
                aria-pressed={reg === r}
                data-testid={`bary-reg-${r}`}
                onClick={() => setReg(r)}
              >
                {r}
              </button>
            ))}
          </div>
        </div>
        <div className="ot-fig__control-row" role="group" aria-label={STRINGS.method}>
          <span className="ot-fig__control-label">{STRINGS.method}</span>
          <div className="ot-fig__buttons">
            {([false, true] as const).map((d) => (
              <button
                key={String(d)}
                type="button"
                className="ot-fig__btn"
                aria-pressed={debiased === d}
                data-testid={`bary-method-${d ? "debiased" : "plain"}`}
                onClick={() => setDebiased(d)}
              >
                {d ? STRINGS.debiased : STRINGS.plain}
              </button>
            ))}
          </div>
        </div>
      </div>
    </LiveFigure>
  );
}
