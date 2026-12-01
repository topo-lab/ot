import { useEffect, useId, useRef, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  INITIAL_X,
  INITIAL_Y,
  MATRIX,
  METRICS,
  PLANE,
  WEIGHTS,
  cellOpacity,
  cellSize,
  clampPt,
  clonePoints,
  flowWidth,
  flows,
  metricOptions,
  nearest,
  px,
  py,
  rows,
  visibleFlow,
  weightRadius,
  type Flow,
  type MetricId,
  type Pt,
  type WeightsId,
} from "./exact-ot-figure";
import { fixed, sci } from "./plot";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "pairwiseCost · emd · emdVerify",
  labels: { idle: "Compute the plan", running: "Computing…", done: "Compute again" },
  planeTitle: "Points and the optimal plan",
  matrixTitle: "Cost matrix M and the plan's entries",
  planeLabel: (cost: string) =>
    `Five sources (circles) and five targets (diamonds) in the unit square, with the optimal plan as lines whose width is the mass moved. Cost ${cost}.`,
  matrixLabel: "The 5 × 5 cost matrix from pairwiseCost, shaded by cost, with a dot in every entry of the plan's support, its area the mass.",
  notComputed: "The plan appears after computation.",
  metric: "Metric",
  weights: "Weights",
  uniform: "uniform",
  unequal: "unequal",
  reset: "Reset points",
  cost: "cost ⟨P, M⟩",
  pivots: "pivots",
  support: "support",
  supportOf: (k: number, n: number, m: number) => `${k} of at most ${n + m - 1}`,
  verify: "emdVerify",
  legendSource: "source, area = weight",
  legendTarget: "target",
  legendFlow: "plan entry, width = mass",
  legendCell: "more opaque cell = higher cost",
  tableSummary: "Plan entries",
  tableCaption: "The entries of emd's support: source, target, mass moved and its cost M_ij.",
  colSource: "Source",
  colTarget: "Target",
  colMass: "Mass",
  colCost: "M_ij",
  handleLabel: (side: string, i: number, p: Pt) =>
    `${side} ${i + 1} at (${p.x.toFixed(2)}, ${p.y.toFixed(2)}); arrow keys move it`,
  caption:
    "pairwiseCost computes the cost matrix M between the two clouds; emd returns the plan of least total cost, drawn as lines between the points and as dots on the entries of M it uses. Drag a point, or focus it and use the arrow keys. With uniform weights and n = m the problem is an assignment and pivots is 0; unequal weights run the network simplex and the plan splits mass, with at most n + m − 1 entries. With the euclidean metric no two lines of a plan cross. emdVerify checks the plan's LP-duality certificate.",
} as const;

interface Solved {
  M: Float64Array;
  flows: Flow[];
  cost: number;
  pivots: number;
  ok: boolean;
  reason: string;
}

function solve(ot: OtModule, X: readonly Pt[], Y: readonly Pt[], metric: MetricId, weights: WeightsId): Solved {
  const x = ot.pointCloud(rows(X));
  const y = ot.pointCloud(rows(Y));
  const M = ot.pairwiseCost(x, y, metricOptions(metric));
  const { a, b } = WEIGHTS[weights];
  const r = ot.emd(a as number[], b as number[], M);
  const v = ot.emdVerify(a as number[], b as number[], M, r);
  return { M, flows: flows(r.support, r.mass, Y.length), cost: r.cost, pivots: r.pivots, ok: v.ok, reason: v.reason };
}

function diamond(cx: number, cy: number, r: number): string {
  return `M${cx},${cy - r}L${cx + r},${cy}L${cx},${cy + r}L${cx - r},${cy}Z`;
}

export default function ExactOtFigure() {
  const live = useLiveFigure();
  const idPrefix = useId();
  const [X, setX] = useState<Pt[]>(() => clonePoints(INITIAL_X));
  const [Y, setY] = useState<Pt[]>(() => clonePoints(INITIAL_Y));
  const [metric, setMetric] = useState<MetricId>("sqeuclidean");
  const [weights, setWeights] = useState<WeightsId>("uniform");
  const [result, setResult] = useState<Solved | null>(null);
  const [focus, setFocus] = useState<{ side: "x" | "y"; index: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragRef = useRef<{ side: "x" | "y"; index: number } | null>(null);

  useEffect(() => {
    const ot = live.ot;
    if (ot) live.measure(() => setResult(solve(ot, X, Y, metric, weights)));
  }, [live.ot, live.token, X, Y, metric, weights]);

  const { a, b } = WEIGHTS[weights];
  const n = X.length;
  const m = Y.length;

  function move(side: "x" | "y", index: number, p: Pt) {
    if (side === "x") setX((prev) => prev.map((q, i) => (i === index ? p : q)));
    else setY((prev) => prev.map((q, i) => (i === index ? p : q)));
  }

  function toView(e: React.PointerEvent<SVGSVGElement>): { x: number; y: number } {
    const rect = svgRef.current!.getBoundingClientRect();
    return { x: ((e.clientX - rect.left) / rect.width) * PLANE.W, y: ((e.clientY - rect.top) / rect.height) * PLANE.H };
  }

  function onPointerDown(e: React.PointerEvent<SVGSVGElement>) {
    if (e.button !== 0 || !svgRef.current) return;
    const v = toView(e);
    const hit = nearest(X, Y, v.x, v.y);
    if (!hit) return;
    e.preventDefault();
    dragRef.current = hit;
    setFocus(hit);
    setDragging(true);
    svgRef.current.setPointerCapture(e.pointerId);
  }

  function onPointerMove(e: React.PointerEvent<SVGSVGElement>) {
    const hit = dragRef.current;
    if (!hit || !svgRef.current?.hasPointerCapture(e.pointerId)) return;
    const v = toView(e);
    move(hit.side, hit.index, clampPt(px.invert(v.x), py.invert(v.y)));
  }

  function onPointerEnd() {
    dragRef.current = null;
    setDragging(false);
  }

  function onKeyDown(side: "x" | "y", index: number, e: React.KeyboardEvent) {
    const step = e.shiftKey ? 0.1 : 0.02;
    const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
    if (!d) return;
    e.preventDefault();
    const p = (side === "x" ? X : Y)[index]!;
    move(side, index, clampPt(p.x + d[0]!, p.y + d[1]!));
  }

  const costText = result ? fixed(result.cost, 4) : "—";
  let mMin = Infinity;
  let mMax = -Infinity;
  if (result) for (const c of result.M) (mMin = Math.min(mMin, c)), (mMax = Math.max(mMax, c));
  const cell = cellSize(n, m);
  const tableId = `${idPrefix}-table`;

  return (
    <LiveFigure live={live} testId="exact-ot-figure" ids={STRINGS.ids} labels={STRINGS.labels} caption={STRINGS.caption}>
      <div className="ot-fig__panels">
        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">{STRINGS.planeTitle}</p>
          <svg
            ref={svgRef}
            viewBox={`0 0 ${PLANE.W} ${PLANE.H}`}
            className={`ot-fig__svg ot-fig__svg--drag${dragging ? " ot-fig__svg--dragging" : ""}`}
            role="group"
            aria-label={STRINGS.planeLabel(costText)}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerEnd}
            onLostPointerCapture={onPointerEnd}
          >
            <rect x={PLANE.pad} y={PLANE.pad} width={PLANE.W - 2 * PLANE.pad} height={PLANE.H - 2 * PLANE.pad} className="ot-fig__frame" />
            {result
              ? result.flows
                  .filter((f) => visibleFlow(f.mass, 1, n))
                  .map((f) => (
                    <line
                      key={`${f.i}-${f.j}`}
                      className="ot-fig__flow"
                      data-flow={`${f.i}-${f.j}`}
                      x1={px(X[f.i]!.x)}
                      y1={py(X[f.i]!.y)}
                      x2={px(Y[f.j]!.x)}
                      y2={py(Y[f.j]!.y)}
                      strokeWidth={flowWidth(f.mass, 1, n)}
                    />
                  ))
              : (
                <text x={PLANE.W / 2} y={PLANE.pad + 18} textAnchor="middle" className="ot-fig__pending">
                  {STRINGS.notComputed}
                </text>
              )}
            {X.map((p, i) => {
              const on = focus?.side === "x" && focus.index === i;
              return (
                <g
                  key={`x${i}`}
                  className="ot-fig__handle"
                  tabIndex={0}
                  role="button"
                  aria-label={STRINGS.handleLabel("Source", i, p)}
                  onKeyDown={(e) => onKeyDown("x", i, e)}
                  onFocus={() => setFocus({ side: "x", index: i })}
                >
                  <circle cx={px(p.x)} cy={py(p.y)} r={weightRadius(a[i]!, 1, n) + 5} className={`ot-fig__ring${on ? " ot-fig__ring--on" : ""}`} />
                  <circle cx={px(p.x)} cy={py(p.y)} r={weightRadius(a[i]!, 1, n)} className="ot-fig__source" />
                  <text x={px(p.x) - weightRadius(a[i]!, 1, n) - 3} y={py(p.y) - 6} textAnchor="end" className="ot-fig__point-label">
                    s{i + 1}
                  </text>
                </g>
              );
            })}
            {Y.map((p, j) => {
              const on = focus?.side === "y" && focus.index === j;
              const r = weightRadius(b[j]!, 1, m) * 1.25;
              return (
                <g
                  key={`y${j}`}
                  className="ot-fig__handle"
                  tabIndex={0}
                  role="button"
                  aria-label={STRINGS.handleLabel("Target", j, p)}
                  onKeyDown={(e) => onKeyDown("y", j, e)}
                  onFocus={() => setFocus({ side: "y", index: j })}
                >
                  <circle cx={px(p.x)} cy={py(p.y)} r={r + 4} className={`ot-fig__ring${on ? " ot-fig__ring--on" : ""}`} />
                  <path d={diamond(px(p.x), py(p.y), r)} className="ot-fig__target" />
                  <text x={px(p.x) + r + 3} y={py(p.y) - 6} textAnchor="start" className="ot-fig__point-label">
                    t{j + 1}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">{STRINGS.matrixTitle}</p>
          <svg viewBox={`0 0 ${MATRIX.W} ${MATRIX.H}`} className="ot-fig__svg" role="img" aria-label={STRINGS.matrixLabel}>
            {Y.map((_, j) => (
              <text key={`c${j}`} x={MATRIX.left + (j + 0.5) * cell.w} y={MATRIX.top - 8} textAnchor="middle" className="ot-fig__tick">
                t{j + 1}
              </text>
            ))}
            {X.map((_, i) => (
              <text key={`r${i}`} x={MATRIX.left - 8} y={MATRIX.top + (i + 0.5) * cell.h} textAnchor="end" dominantBaseline="middle" className="ot-fig__tick">
                s{i + 1}
              </text>
            ))}
            {X.map((_, i) =>
              Y.map((__, j) => (
                <rect
                  key={`m${i}-${j}`}
                  x={MATRIX.left + j * cell.w}
                  y={MATRIX.top + i * cell.h}
                  width={cell.w}
                  height={cell.h}
                  className="ot-fig__cell"
                  fillOpacity={result ? cellOpacity(result.M[i * m + j]!, mMin, mMax) : 0.04}
                />
              )),
            )}
            {result
              ? result.flows
                  .filter((f) => visibleFlow(f.mass, 1, n))
                  .map((f) => (
                    <circle
                      key={`d${f.i}-${f.j}`}
                      data-entry={`${f.i}-${f.j}`}
                      cx={MATRIX.left + (f.j + 0.5) * cell.w}
                      cy={MATRIX.top + (f.i + 0.5) * cell.h}
                      r={Math.sqrt(f.mass * n) * Math.min(cell.w, cell.h) * 0.24}
                      className="ot-fig__entry"
                    />
                  ))
              : null}
          </svg>
        </div>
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
          {STRINGS.legendFlow}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--cell" aria-hidden="true" />
          {STRINGS.legendCell}
        </li>
      </ul>

      <dl className="ot-fig__readouts">
        <div>
          <dt>{STRINGS.cost}</dt>
          <dd data-testid="exact-cost">{costText}</dd>
        </div>
        <div>
          <dt>{STRINGS.pivots}</dt>
          <dd data-testid="exact-pivots">{result ? result.pivots : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.support}</dt>
          <dd data-testid="exact-support">{result ? STRINGS.supportOf(result.flows.length, n, m) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.verify}</dt>
          <dd data-testid="exact-verify" className={result && !result.ok ? "ot-fig__bad" : undefined}>
            {result ? (result.ok ? "ok" : `fails: ${result.reason}`) : "—"}
          </dd>
        </div>
      </dl>

      <div className="ot-fig__controls">
        <div className="ot-fig__control-row" role="group" aria-label={STRINGS.metric}>
          <span className="ot-fig__control-label">{STRINGS.metric}</span>
          <div className="ot-fig__buttons">
            {METRICS.map((mt) => (
              <button
                key={mt.id}
                type="button"
                className="ot-fig__btn"
                aria-pressed={metric === mt.id}
                data-testid={`exact-metric-${mt.id}`}
                onClick={() => setMetric(mt.id)}
              >
                {mt.label}
              </button>
            ))}
          </div>
        </div>
        <div className="ot-fig__control-row" role="group" aria-label={STRINGS.weights}>
          <span className="ot-fig__control-label">{STRINGS.weights}</span>
          <div className="ot-fig__buttons">
            {(["uniform", "unequal"] as const).map((w) => (
              <button
                key={w}
                type="button"
                className="ot-fig__btn"
                aria-pressed={weights === w}
                data-testid={`exact-weights-${w}`}
                onClick={() => setWeights(w)}
              >
                {STRINGS[w]}
              </button>
            ))}
            <button
              type="button"
              className="ot-fig__btn"
              onClick={() => {
                setX(clonePoints(INITIAL_X));
                setY(clonePoints(INITIAL_Y));
              }}
            >
              {STRINGS.reset}
            </button>
          </div>
        </div>
      </div>

      <details className="ot-fig__data">
        <summary>{STRINGS.tableSummary}</summary>
        <div className="ot-fig__table-wrap" tabIndex={0} role="region" aria-labelledby={tableId}>
          <table>
            <caption id={tableId}>{STRINGS.tableCaption}</caption>
            <thead>
              <tr>
                <th scope="col">{STRINGS.colSource}</th>
                <th scope="col">{STRINGS.colTarget}</th>
                <th scope="col">{STRINGS.colMass}</th>
                <th scope="col">{STRINGS.colCost}</th>
              </tr>
            </thead>
            <tbody>
              {result ? (
                result.flows.map((f) => (
                  <tr key={`t${f.i}-${f.j}`}>
                    <td>s{f.i + 1}</td>
                    <td>t{f.j + 1}</td>
                    <td className="num">{f.mass < 1e-9 ? sci(f.mass) : fixed(f.mass, 4)}</td>
                    <td className="num">{fixed(result.M[f.i * m + f.j]!, 4)}</td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={4}>{STRINGS.notComputed}</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </details>
    </LiveFigure>
  );
}
