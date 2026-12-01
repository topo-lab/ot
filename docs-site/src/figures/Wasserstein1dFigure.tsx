import { useEffect, useRef, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  CURVE,
  INITIAL_X,
  INITIAL_Y,
  LINE,
  PS,
  SHIFT,
  clampValue,
  cx,
  cy,
  lx,
  monotoneCoupling,
  nearestValue,
  niceMax,
  pathOf,
  pieceWidth,
  shifted,
  sweep,
  type P,
  type Piece,
} from "./wasserstein-1d-figure";
import { fixed, ticks } from "./plot";
import "./wasserstein-1d-figure.css";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "wasserstein1d",
  labels: { idle: "Compute the curve", running: "Computing…", done: "Compute again" },
  lineTitle: "x, y + t and the monotone coupling",
  curveTitle: (p: number) => `${p === 1 ? "W₁¹" : "W₂²"} of x and y + t, against t`,
  lineLabel: (v: string) =>
    `Five values of x on the upper line and four of y shifted by t on the lower line, joined by the monotone coupling, line width the mass. W_p^p ${v}.`,
  curveLabel: "The curve of W_p^p over 101 shifts t from −0.5 to 0.5, computed by wasserstein1d, with a marker at the current t.",
  notComputed: "The coupling appears after computation.",
  p: "p",
  shift: "Shift t of y",
  reset: "Reset values",
  value: (p: number) => (p === 1 ? "W₁¹" : "W₂²"),
  root: (p: number) => (p === 1 ? "W₁" : "W₂"),
  pieces: "coupling pieces",
  legendX: "x",
  legendY: "y + t",
  legendPiece: "coupling, width = mass",
  legendMarker: "current t",
  handleLabel: (side: string, i: number, v: number) => `${side} value ${i + 1} at ${v.toFixed(2)}; left and right arrow keys move it`,
  caption:
    "wasserstein1d returns W_p^p of the five values of x (upper line) and the four values of y shifted by t (lower line), each sample with uniform weights. The lines between them are the monotone coupling, computed here by merging the sorted samples' cumulative weights; its cost Σ mass · |x − y|^p equals wasserstein1d's value. The curve is wasserstein1d at 101 shifts, the marker the current one. A shift keeps both samples' order, so the coupling stays the same along the curve: for p = 2 the curve is the parabola W(t*) + (t − t*)², lowest at t* = mean x − mean y; for p = 1 it is convex and piecewise linear. Drag a value, or focus it and use the arrow keys.",
} as const;

interface Solved {
  value: number;
  curve: number[];
  pieces: Piece[];
}

const TS = sweep();

function solve(ot: OtModule, x: readonly number[], y: readonly number[], t: number, p: P): Solved {
  const ys = shifted(y, t);
  const value = ot.wasserstein1d(x as number[], ys, { p });
  const curve = TS.map((s) => ot.wasserstein1d(x as number[], shifted(y, s), { p }));
  return { value, curve, pieces: monotoneCoupling(x, ys) };
}

function diamond(x: number, y: number, r: number): string {
  return `M${x},${y - r}L${x + r},${y}L${x},${y + r}L${x - r},${y}Z`;
}

export default function Wasserstein1dFigure() {
  const live = useLiveFigure();
  const [x, setX] = useState<number[]>(() => [...INITIAL_X]);
  const [y, setY] = useState<number[]>(() => [...INITIAL_Y]);
  const [t, setT] = useState(0);
  const [p, setP] = useState<P>(1);
  const [result, setResult] = useState<Solved | null>(null);
  const [focus, setFocus] = useState<{ side: "x" | "y"; index: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragRef = useRef<{ side: "x" | "y"; index: number } | null>(null);

  useEffect(() => {
    const ot = live.ot;
    if (ot) live.measure(() => setResult(solve(ot, x, y, t, p)));
  }, [live.ot, live.token, x, y, t, p]);

  const ys = shifted(y, t);

  function move(side: "x" | "y", index: number, v: number) {
    if (side === "x") setX((prev) => prev.map((q, i) => (i === index ? clampValue(v) : q)));
    else setY((prev) => prev.map((q, i) => (i === index ? clampValue(v) : q)));
  }

  function toView(e: React.PointerEvent<SVGSVGElement>) {
    const rect = svgRef.current!.getBoundingClientRect();
    return { x: ((e.clientX - rect.left) / rect.width) * LINE.W, y: ((e.clientY - rect.top) / rect.height) * LINE.H };
  }

  function onPointerDown(e: React.PointerEvent<SVGSVGElement>) {
    if (e.button !== 0 || !svgRef.current) return;
    const v = toView(e);
    const hit = nearestValue(x, y, t, v.x, v.y);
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
    const at = lx.invert(toView(e).x);
    move(hit.side, hit.index, hit.side === "x" ? at : at - t);
  }

  function onPointerEnd() {
    dragRef.current = null;
    setDragging(false);
  }

  function onKeyDown(side: "x" | "y", index: number, e: React.KeyboardEvent) {
    const step = e.shiftKey ? 0.05 : 0.01;
    const d = { ArrowLeft: -step, ArrowRight: step, ArrowDown: -step, ArrowUp: step }[e.key];
    if (d === undefined) return;
    e.preventDefault();
    move(side, index, (side === "x" ? x : y)[index]! + d);
  }

  const valueText = result ? fixed(result.value, 4) : "—";
  const yMax = result ? niceMax(Math.max(...result.curve)) : 1;
  const sy = cy(yMax);
  const drawn = result ? result.pieces.filter((c) => pieceWidth(c.mass) >= 0.2) : [];

  return (
    <LiveFigure live={live} testId="w1d-figure" ids={STRINGS.ids} labels={STRINGS.labels} caption={STRINGS.caption}>
      <div className="ot-fig__panels">
        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">
            <span className="ot-fig__math">{STRINGS.lineTitle}</span>
          </p>
          <svg
            ref={svgRef}
            viewBox={`0 0 ${LINE.W} ${LINE.H}`}
            className={`ot-fig__svg ot-fig__svg--drag${dragging ? " ot-fig__svg--dragging" : ""}`}
            role="group"
            aria-label={STRINGS.lineLabel(valueText)}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerEnd}
            onLostPointerCapture={onPointerEnd}
          >
            <line x1={lx(-0.5)} x2={lx(1.5)} y1={LINE.top} y2={LINE.top} className="ot-fig__grid" />
            <line x1={lx(-0.5)} x2={lx(1.5)} y1={LINE.bottom} y2={LINE.bottom} className="ot-fig__grid" />
            {[-0.5, 0, 0.5, 1, 1.5].map((v) => (
              <g key={v}>
                <line x1={lx(v)} x2={lx(v)} y1={LINE.bottom + 4} y2={LINE.bottom + 8} className="ot-fig__axis" />
                <text x={lx(v)} y={LINE.bottom + 22} textAnchor="middle" className="ot-fig__tick">
                  {v}
                </text>
              </g>
            ))}
            <text x={LINE.pad} y={LINE.top - 22} className="ot-fig__label">
              x
            </text>
            <text x={LINE.pad} y={LINE.bottom - 14} className="ot-fig__label">
              y + t
            </text>
            {result ? (
              drawn.map((c) => (
                <line
                  key={`${c.i}-${c.j}`}
                  data-piece={`${c.i}-${c.j}`}
                  className="ot-fig__flow ot-w1d__piece"
                  x1={lx(x[c.i]!)}
                  y1={LINE.top}
                  x2={lx(ys[c.j]!)}
                  y2={LINE.bottom}
                  strokeWidth={pieceWidth(c.mass)}
                />
              ))
            ) : (
              <text x={LINE.W / 2} y={(LINE.top + LINE.bottom) / 2 + 4} textAnchor="middle" className="ot-fig__pending">
                {STRINGS.notComputed}
              </text>
            )}
            {x.map((v, i) => {
              const on = focus?.side === "x" && focus.index === i;
              return (
                <g
                  key={`x${i}`}
                  className="ot-fig__handle"
                  tabIndex={0}
                  role="button"
                  aria-label={STRINGS.handleLabel("x", i, v)}
                  onKeyDown={(e) => onKeyDown("x", i, e)}
                  onFocus={() => setFocus({ side: "x", index: i })}
                >
                  <circle cx={lx(v)} cy={LINE.top} r={11} className={`ot-fig__ring${on ? " ot-fig__ring--on" : ""}`} />
                  <circle cx={lx(v)} cy={LINE.top} r={6.5} className="ot-fig__source" />
                </g>
              );
            })}
            {y.map((v, j) => {
              const on = focus?.side === "y" && focus.index === j;
              return (
                <g
                  key={`y${j}`}
                  className="ot-fig__handle"
                  tabIndex={0}
                  role="button"
                  aria-label={STRINGS.handleLabel("y", j, v)}
                  onKeyDown={(e) => onKeyDown("y", j, e)}
                  onFocus={() => setFocus({ side: "y", index: j })}
                >
                  <circle cx={lx(v + t)} cy={LINE.bottom} r={11} className={`ot-fig__ring${on ? " ot-fig__ring--on" : ""}`} />
                  <path d={diamond(lx(v + t), LINE.bottom, 8)} className="ot-fig__target" />
                </g>
              );
            })}
          </svg>
        </div>

        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">
            <span className="ot-fig__math">{STRINGS.curveTitle(p)}</span>
          </p>
          <svg viewBox={`0 0 ${CURVE.W} ${CURVE.H}`} className="ot-fig__svg" role="img" aria-label={STRINGS.curveLabel}>
            {ticks(0, yMax, 4).map((v) => (
              <g key={`h${v}`}>
                <line x1={CURVE.left} x2={CURVE.W - CURVE.right} y1={sy(v)} y2={sy(v)} className="ot-fig__grid" />
                <text x={CURVE.left - 6} y={sy(v)} textAnchor="end" dominantBaseline="middle" className="ot-fig__tick">
                  {+v.toFixed(3)}
                </text>
              </g>
            ))}
            {ticks(SHIFT.min, SHIFT.max, 4).map((v) => (
              <text key={`v${v}`} x={cx(v)} y={CURVE.H - CURVE.bottom + 16} textAnchor="middle" className="ot-fig__tick">
                {+v.toFixed(2)}
              </text>
            ))}
            <text x={CURVE.W - CURVE.right} y={CURVE.H - 2} textAnchor="end" className="ot-fig__label">
              t
            </text>
            {result ? (
              <>
                <path d={pathOf(TS, result.curve, cx, sy)} className="ot-fig__curve" />
                <line x1={cx(t)} x2={cx(t)} y1={CURVE.top} y2={CURVE.H - CURVE.bottom} className="ot-w1d__now" />
                <circle cx={cx(t)} cy={sy(result.value)} r={5} className="ot-fig__marker" data-testid="w1d-marker" />
              </>
            ) : null}
          </svg>
        </div>
      </div>

      <ul className="ot-fig__legend" role="list">
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--source" aria-hidden="true" />
          {STRINGS.legendX}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--target" aria-hidden="true" />
          {STRINGS.legendY}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--line" aria-hidden="true" />
          {STRINGS.legendPiece}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--signal" aria-hidden="true" />
          {STRINGS.legendMarker}
        </li>
      </ul>

      <dl className="ot-fig__readouts">
        <div>
          <dt>{STRINGS.value(p)}</dt>
          <dd data-testid="w1d-value">{valueText}</dd>
        </div>
        <div>
          <dt>{STRINGS.root(p)}</dt>
          <dd data-testid="w1d-root">{result ? fixed(result.value ** (1 / p), 4) : "—"}</dd>
        </div>
        <div>
          <dt>t</dt>
          <dd data-testid="w1d-shift">{fixed(t, 2)}</dd>
        </div>
        <div>
          <dt>{STRINGS.pieces}</dt>
          <dd data-testid="w1d-pieces">{result ? drawn.length : "—"}</dd>
        </div>
      </dl>

      <div className="ot-fig__controls">
        <div className="ot-fig__control-row" role="group" aria-label={STRINGS.p}>
          <span className="ot-fig__control-label">{STRINGS.p}</span>
          <div className="ot-fig__buttons">
            {PS.map((q) => (
              <button
                key={q}
                type="button"
                className="ot-fig__btn"
                aria-pressed={p === q}
                data-testid={`w1d-p-${q}`}
                onClick={() => setP(q)}
              >
                {q}
              </button>
            ))}
            <button
              type="button"
              className="ot-fig__btn"
              onClick={() => {
                setX([...INITIAL_X]);
                setY([...INITIAL_Y]);
                setT(0);
              }}
            >
              {STRINGS.reset}
            </button>
          </div>
        </div>
        <label className="ot-fig__slider">
          <span className="ot-fig__control-label">
            {STRINGS.shift} = {fixed(t, 2)}
          </span>
          <input
            type="range"
            className="ot-fig__range"
            data-testid="w1d-shift-range"
            min={SHIFT.min}
            max={SHIFT.max}
            step={SHIFT.step}
            value={t}
            onChange={(e) => setT(Number(e.currentTarget.value))}
          />
        </label>
      </div>
    </LiveFigure>
  );
}
