import { useEffect, useMemo, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  DEFAULT_REG,
  MAX_ITER,
  N,
  PANEL,
  REGS,
  SOURCE,
  STRETCH,
  TOL,
  gx,
  gy,
  hueColor,
  labelOffsets,
  largestSender,
  ownCopies,
  polyline,
  rows,
  snapStretch,
  sourceHue,
  target,
  targetHues,
  uniform,
  type Reg,
} from "./gromov-figure";
import { sci } from "./plot";
import "./gromov-figure.css";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "pairwiseCost · gromovWasserstein",
  labels: { idle: "Compute the coupling", running: "Computing…", done: "Compute again" },
  sourceTitle: "Source, distances C1",
  targetTitle: (s: string) => `Target: reflected, rotated, stretched ×${s}`,
  sourceLabel: "Ten source points along a hook, numbered 1 to 10, each in its own colour.",
  targetLabel: (s: string, own: string) =>
    `The target, a reflected and rotated copy of the source stretched by ${s} along one axis; each point coloured by the plan and numbered by the source point that sends it the most mass. ${own} source points reach their own copy.`,
  notComputed: "Colours appear after computation.",
  legendSource: "source point, its own colour",
  legendTarget: "target point: plan-weighted colour, number of its largest sender",
  cost: "cost",
  converged: "converged",
  iterations: "iterations",
  own: "own copy",
  ownOf: (k: number, n: number) => `${k} of ${n}`,
  stretch: "Stretch of the target",
  reg: "ε",
  caption:
    "gromovWasserstein sees only the two distance matrices from pairwiseCost. The target is the source reflected and rotated, then stretched along one axis by the slider. Each source point has its own colour; each target point takes the plan-weighted mean of the colours sent to it, and the number of the source point that sends it the most mass. At stretch 1 the target is isometric to the source and every point reaches its own copy. The problem is non-convex; starting from the product plan a bᵀ, every point reaches its own copy at ε ≥ 0.005 for every stretch, while at ε = 0.002 and stretch 1.9 or more the solver stops at a stationary point that matches the three points at the hook's tip to one another's copies.",
} as const;

interface Solved {
  hues: number[];
  senders: number[];
  own: number;
  cost: number;
  converged: boolean;
  iterations: number;
}

function solve(ot: OtModule, stretch: number, reg: number): Solved {
  const X = ot.pointCloud(rows(SOURCE));
  const Y = ot.pointCloud(rows(target(stretch)));
  const C1 = ot.pairwiseCost(X, X, { metric: "euclidean" });
  const C2 = ot.pairwiseCost(Y, Y, { metric: "euclidean" });
  const w = uniform(N);
  const g = ot.gromovWasserstein(C1, C2, w, w, { reg, tol: TOL, maxIter: MAX_ITER });
  return {
    hues: targetHues(g.plan, N, N),
    senders: largestSender(g.plan, N, N),
    own: ownCopies(g.plan, N),
    cost: g.cost,
    converged: g.converged,
    iterations: g.iterations,
  };
}

function diamond(cx: number, cy: number, r: number): string {
  return `M${cx},${cy - r}L${cx + r},${cy}L${cx},${cy + r}L${cx - r},${cy}Z`;
}

/** A text anchor for a label offset: start when the label lies to the right, end to the left. */
function anchor(dx: number): "start" | "middle" | "end" {
  return dx > 4 ? "start" : dx < -4 ? "end" : "middle";
}

const SOURCE_LABELS = labelOffsets(SOURCE);

export default function GromovFigure() {
  const live = useLiveFigure();
  const [stretch, setStretch] = useState(1);
  const [reg, setReg] = useState<Reg>(DEFAULT_REG);
  const [result, setResult] = useState<Solved | null>(null);

  useEffect(() => {
    const ot = live.ot;
    if (ot) live.measure(() => setResult(solve(ot, stretch, reg)));
  }, [live.ot, live.token, stretch, reg]);

  const T = useMemo(() => target(stretch), [stretch]);
  const targetLabels = useMemo(() => labelOffsets(T), [T]);
  const sText = stretch.toFixed(2);

  return (
    <LiveFigure live={live} testId="gromov-figure" ids={STRINGS.ids} labels={STRINGS.labels} caption={STRINGS.caption}>
      <div className="ot-fig__panels">
        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">{STRINGS.sourceTitle}</p>
          <svg
            viewBox={`0 0 ${PANEL.W} ${PANEL.H}`}
            className="ot-fig__svg"
            role="img"
            aria-label={STRINGS.sourceLabel}
          >
            <path d={polyline(SOURCE)} className="ot-gw__path" />
            {SOURCE.map((p, i) => {
              const o = SOURCE_LABELS[i]!;
              return (
                <g key={i}>
                  <circle
                    cx={gx(p.x)}
                    cy={gy(p.y)}
                    r={7}
                    className="ot-gw__point"
                    style={{ fill: hueColor(sourceHue(i)) }}
                  />
                  <text
                    x={gx(p.x) + o.dx}
                    y={gy(p.y) + o.dy + 4}
                    textAnchor={anchor(o.dx)}
                    className="ot-fig__point-label"
                  >
                    {i + 1}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">{STRINGS.targetTitle(sText)}</p>
          <svg
            viewBox={`0 0 ${PANEL.W} ${PANEL.H}`}
            className="ot-fig__svg"
            role="img"
            aria-label={STRINGS.targetLabel(sText, result ? String(result.own) : "—")}
          >
            <path d={polyline(T)} className="ot-gw__path" />
            {T.map((p, j) => {
              const o = targetLabels[j]!;
              return (
                <g key={j} data-target={j}>
                  <path
                    d={diamond(gx(p.x), gy(p.y), 8.5)}
                    className={result ? "ot-gw__point" : "ot-gw__point ot-gw__point--pending"}
                    style={result ? { fill: hueColor(result.hues[j]!) } : undefined}
                  />
                  {result ? (
                    <text
                      x={gx(p.x) + o.dx}
                      y={gy(p.y) + o.dy + 4}
                      textAnchor={anchor(o.dx)}
                      className="ot-fig__point-label"
                      data-sender={j}
                    >
                      {result.senders[j]! + 1}
                    </text>
                  ) : null}
                </g>
              );
            })}
            {result ? null : (
              <text x={PANEL.W / 2} y={PANEL.pad + 18} textAnchor="middle" className="ot-fig__pending">
                {STRINGS.notComputed}
              </text>
            )}
          </svg>
        </div>
      </div>

      <ul className="ot-fig__legend" role="list">
        <li>
          <span className="ot-gw__swatch" aria-hidden="true" />
          {STRINGS.legendSource}
        </li>
        <li>
          <span className="ot-gw__swatch ot-gw__swatch--target" aria-hidden="true" />
          {STRINGS.legendTarget}
        </li>
      </ul>

      <dl className="ot-fig__readouts">
        <div>
          <dt>{STRINGS.cost}</dt>
          <dd data-testid="gw-cost">{result ? sci(result.cost, 2) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.converged}</dt>
          <dd data-testid="gw-converged" className={result && !result.converged ? "ot-fig__bad" : undefined}>
            {result ? String(result.converged) : "—"}
          </dd>
        </div>
        <div>
          <dt>{STRINGS.iterations}</dt>
          <dd data-testid="gw-iterations">{result ? result.iterations : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.own}</dt>
          <dd data-testid="gw-own" className={result && result.own < N ? "ot-fig__bad" : undefined}>
            {result ? STRINGS.ownOf(result.own, N) : "—"}
          </dd>
        </div>
      </dl>

      <div className="ot-fig__controls">
        <div className="ot-fig__control-row">
          <label className="ot-fig__slider">
            <span className="ot-fig__control-label">
              {STRINGS.stretch} = <span data-testid="gw-stretch-value">{sText}</span>
            </span>
            <input
              type="range"
              className="ot-fig__range"
              min={STRETCH.min}
              max={STRETCH.max}
              step={STRETCH.step}
              value={stretch}
              data-testid="gw-stretch"
              onChange={(e) => setStretch(snapStretch(Number(e.target.value)))}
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
                data-testid={`gw-reg-${r}`}
                onClick={() => setReg(r)}
              >
                {r}
              </button>
            ))}
          </div>
        </div>
      </div>
    </LiveFigure>
  );
}
