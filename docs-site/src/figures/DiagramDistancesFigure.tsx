import { useEffect, useId, useRef, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  DOMAIN_MAX,
  DOMAIN_MIN,
  H,
  INITIAL_D,
  INITIAL_E,
  PAD,
  TICKS,
  W,
  WASSERSTEIN_ORDERS,
  clampPoint,
  clonePoints,
  diamondPath,
  findNearestPoint,
  flattenDiagram,
  formatFixed,
  invX,
  invY,
  isAttainingSegment,
  matchingSegments,
  pointLabel,
  sx,
  sy,
  type DiagramPoint,
  type MatchedSegment,
  type PointRef,
  type WassersteinOrder,
} from "./diagram-distances-figure";
import "./diagram-distances-figure.css";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "diagramBottleneck · diagramWasserstein",
  labels: { idle: "Compute distances", running: "Computing…", done: "Compute again" },
  bottleneckTitle: "Bottleneck",
  wassersteinTitle: "Wasserstein",
  pending: "—",
  notComputed: "Matchings appear after computation.",
  axisBirth: "birth",
  axisDeath: "death",
  bottleneckSvgLabel: (distance: string) =>
    `Persistence diagrams D and E with the optimal bottleneck matching. Bottleneck distance ${distance}.`,
  wassersteinSvgLabel: (order: number, distance: string) =>
    `Persistence diagrams D and E with the optimal order-${order} Wasserstein matching. Distance ${distance}.`,
  legendD: "diagram D (circle)",
  legendE: "diagram E (diamond)",
  legendMatched: "point match",
  legendDiagonal: "diagonal match",
  legendAttaining: "bottleneck edge",
  orderLabel: "Wasserstein order q",
  pointSelectLabel: "Selected point",
  birthSliderLabel: "Birth",
  deathSliderLabel: "Death",
  reset: "Reset points",
  tableSummary: "Matchings",
  tableCaption: (order: number) =>
    `The optimal matchings returned by diagramBottleneck and diagramWasserstein (order ${order}, L∞ ground metric), with each segment's L∞ length. Values rounded to 3 decimals.`,
  colMatcher: "Matcher",
  colPair: "Matched pair",
  colCost: "Segment L∞",
  colDistance: "Distance",
  diagonal: "diagonal",
  caption:
    "Drag points of D (circles) or E (diamonds), or select one below to edit its birth and death. Both panels show the same two diagrams with the optimal matchings returned by diagramBottleneck and diagramWasserstein under the L∞ ground metric (distances rounded to 3 decimals). Dashed segments match a point to the nearest point of the diagonal. The highlighted edge in the bottleneck panel attains the bottleneck distance. On the initial diagrams, order q = 1 chooses a different matching from the bottleneck one; raising q to 2 or 4 switches to the bottleneck matching as the Wasserstein distance decreases toward the bottleneck distance.",
} as const;

interface Distances {
  bottleneck: { distance: number; matching: number[] };
  wasserstein: { distance: number; matching: number[] };
}

function solve(ot: OtModule, D: readonly DiagramPoint[], E: readonly DiagramPoint[], order: number): Distances {
  const d = flattenDiagram(D);
  const e = flattenDiagram(E);
  const b = ot.diagramBottleneck(d, e);
  const w = ot.diagramWasserstein(d, e, { order });
  return {
    bottleneck: { distance: b.distance, matching: Array.from(b.matching) },
    wasserstein: { distance: w.distance, matching: Array.from(w.matching) },
  };
}

function DiagramSvg({
  D,
  E,
  segments,
  attainingDistance,
  selected,
  dragging,
  ariaLabel,
  hasResult,
  onSelect,
  onDragStart,
  onDragMove,
  onDragEnd,
}: {
  D: readonly DiagramPoint[];
  E: readonly DiagramPoint[];
  segments: readonly MatchedSegment[];
  attainingDistance: number | null;
  selected: PointRef;
  dragging: PointRef | null;
  ariaLabel: string;
  hasResult: boolean;
  onSelect: (ref: PointRef) => void;
  onDragStart: (ref: PointRef) => void;
  onDragMove: (ref: PointRef, next: DiagramPoint) => void;
  onDragEnd: () => void;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const activeDrag = useRef<PointRef | null>(null);

  function toView(e: React.PointerEvent<SVGSVGElement>): { x: number; y: number } {
    const rect = svgRef.current!.getBoundingClientRect();
    return { x: ((e.clientX - rect.left) / rect.width) * W, y: ((e.clientY - rect.top) / rect.height) * H };
  }

  function onPointerDown(e: React.PointerEvent<SVGSVGElement>) {
    if (e.button !== 0 || !svgRef.current) return;
    const v = toView(e);
    const hit = findNearestPoint(D, E, v.x, v.y);
    if (!hit) return;
    e.preventDefault();
    activeDrag.current = hit;
    onSelect(hit);
    onDragStart(hit);
    svgRef.current.setPointerCapture(e.pointerId);
  }

  function onPointerMove(e: React.PointerEvent<SVGSVGElement>) {
    const target = activeDrag.current;
    if (!target || !svgRef.current?.hasPointerCapture(e.pointerId)) return;
    const v = toView(e);
    onDragMove(target, clampPoint(invX(v.x), invY(v.y)));
  }

  function onPointerEnd() {
    if (!activeDrag.current) return;
    activeDrag.current = null;
    onDragEnd();
  }

  return (
    <svg
      ref={svgRef}
      viewBox={`0 0 ${W} ${H}`}
      className={`ot-fig__svg ot-fig__svg--drag${dragging ? " ot-fig__svg--dragging" : ""}`}
      role="img"
      aria-label={ariaLabel}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerEnd}
      onLostPointerCapture={onPointerEnd}
    >
      {/* The region below the diagonal, where no point of a diagram lies. */}
      <polygon
        points={`${sx(DOMAIN_MIN)},${sy(DOMAIN_MIN)} ${sx(DOMAIN_MAX)},${sy(DOMAIN_MIN)} ${sx(DOMAIN_MAX)},${sy(DOMAIN_MAX)}`}
        className="ot-dd__below"
      />
      {TICKS.map((v) => (
        <g key={v}>
          <line x1={PAD.l} x2={W - PAD.r} y1={sy(v)} y2={sy(v)} className="ot-fig__grid" />
          <line x1={sx(v)} x2={sx(v)} y1={PAD.t} y2={H - PAD.b} className="ot-fig__grid" />
          <text x={PAD.l - 8} y={sy(v)} className="ot-fig__tick" textAnchor="end" dominantBaseline="middle">
            {v}
          </text>
          <text x={sx(v)} y={H - PAD.b + 15} className="ot-fig__tick" textAnchor="middle">
            {v}
          </text>
        </g>
      ))}
      <line x1={sx(DOMAIN_MIN)} y1={sy(DOMAIN_MIN)} x2={sx(DOMAIN_MAX)} y2={sy(DOMAIN_MAX)} className="ot-dd__diag" />
      <text x={(PAD.l + W - PAD.r) / 2} y={H - 4} className="ot-fig__label" textAnchor="middle">
        {STRINGS.axisBirth}
      </text>
      <text x={PAD.l} y={10} className="ot-fig__label" textAnchor="start">
        {STRINGS.axisDeath}
      </text>

      {!hasResult ? (
        <text x={(PAD.l + W - PAD.r) / 2} y={PAD.t + 16} className="ot-fig__pending" textAnchor="middle">
          {STRINGS.notComputed}
        </text>
      ) : null}

      {segments.map((seg, idx) => {
        const attaining = isAttainingSegment(seg, attainingDistance);
        const cls = [
          "ot-dd__seg",
          seg.toDiagonal ? "ot-dd__seg--diag" : "ot-dd__seg--pair",
          attaining ? "ot-dd__seg--attaining" : "",
        ]
          .filter(Boolean)
          .join(" ");
        return (
          <g key={idx}>
            <line
              x1={sx(seg.from.birth)}
              y1={sy(seg.from.death)}
              x2={sx(seg.to.birth)}
              y2={sy(seg.to.death)}
              className={cls}
            />
            {seg.toDiagonal ? (
              <circle
                cx={sx(seg.to.birth)}
                cy={sy(seg.to.death)}
                r={2.5}
                className={attaining ? "ot-dd__proj ot-dd__proj--attaining" : "ot-dd__proj"}
              />
            ) : null}
          </g>
        );
      })}

      {D.map((p, i) => {
        const cx = sx(p.birth);
        const cy = sy(p.death);
        const on = selected.side === "D" && selected.index === i;
        return (
          <g key={`D-${i}`} className="ot-fig__handle">
            {on ? <circle cx={cx} cy={cy} r={11} className="ot-fig__ring ot-fig__ring--on" /> : null}
            <circle cx={cx} cy={cy} r={6} className="ot-fig__source" />
            <text x={cx - 8} y={cy + 14} className="ot-fig__point-label" textAnchor="end">
              D{i + 1}
            </text>
          </g>
        );
      })}

      {E.map((p, i) => {
        const cx = sx(p.birth);
        const cy = sy(p.death);
        const on = selected.side === "E" && selected.index === i;
        return (
          <g key={`E-${i}`} className="ot-fig__handle">
            {on ? <circle cx={cx} cy={cy} r={11} className="ot-fig__ring ot-fig__ring--on" /> : null}
            <path d={diamondPath(cx, cy, 7)} className="ot-fig__target" />
            <text x={cx + 9} y={cy - 7} className="ot-fig__point-label" textAnchor="start">
              E{i + 1}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export default function DiagramDistancesFigure() {
  const live = useLiveFigure();
  const idPrefix = useId();
  const [D, setD] = useState<DiagramPoint[]>(() => clonePoints(INITIAL_D));
  const [E, setE] = useState<DiagramPoint[]>(() => clonePoints(INITIAL_E));
  const [order, setOrder] = useState<WassersteinOrder>(1);
  const [selected, setSelected] = useState<PointRef>({ side: "D", index: 1 });
  const [dragging, setDragging] = useState<PointRef | null>(null);
  const [result, setResult] = useState<Distances | null>(null);

  useEffect(() => {
    const ot = live.ot;
    if (ot) live.measure(() => setResult(solve(ot, D, E, order)));
  }, [live.ot, live.token, D, E, order]);

  function updatePoint(ref: PointRef, next: DiagramPoint) {
    if (ref.side === "D") setD((prev) => prev.map((p, i) => (i === ref.index ? next : p)));
    else setE((prev) => prev.map((p, i) => (i === ref.index ? next : p)));
  }

  function reset() {
    setD(clonePoints(INITIAL_D));
    setE(clonePoints(INITIAL_E));
    setOrder(1);
  }

  const bottleneckSegs = result ? matchingSegments(D, E, result.bottleneck.matching) : [];
  const wassersteinSegs = result ? matchingSegments(D, E, result.wasserstein.matching) : [];
  const bText = result ? formatFixed(result.bottleneck.distance) : STRINGS.pending;
  const wText = result ? formatFixed(result.wasserstein.distance) : STRINGS.pending;
  const active = selected.side === "D" ? D[selected.index]! : E[selected.index]!;
  const refs: PointRef[] = [
    ...D.map((_, index) => ({ side: "D" as const, index })),
    ...E.map((_, index) => ({ side: "E" as const, index })),
  ];
  const selectId = `${idPrefix}-point`;
  const birthId = `${idPrefix}-birth`;
  const deathId = `${idPrefix}-death`;
  const tableId = `${idPrefix}-table`;

  const svgProps = {
    D,
    E,
    selected,
    dragging,
    hasResult: result !== null,
    onSelect: setSelected,
    onDragStart: setDragging,
    onDragMove: updatePoint,
    onDragEnd: () => setDragging(null),
  };

  const pairName = (seg: MatchedSegment) =>
    `${seg.dIndex >= 0 ? `D${seg.dIndex + 1}` : STRINGS.diagonal} ↔ ${seg.eIndex >= 0 ? `E${seg.eIndex + 1}` : STRINGS.diagonal}`;

  return (
    <LiveFigure
      live={live}
      testId="diagram-distances-figure"
      ids={STRINGS.ids}
      labels={STRINGS.labels}
      caption={STRINGS.caption}
    >
      <div className="ot-fig__panels">
        <div className="ot-fig__panel">
          <div className="ot-dd__panel-head">
            <p className="ot-fig__panel-title">
              {STRINGS.bottleneckTitle} <span className="ot-fig__math">(L∞)</span>
            </p>
            <span className="ot-dd__metric" data-testid="dd-bottleneck-distance">
              d<sub>B</sub> = {bText}
            </span>
          </div>
          <DiagramSvg
            {...svgProps}
            segments={bottleneckSegs}
            attainingDistance={result ? result.bottleneck.distance : null}
            ariaLabel={STRINGS.bottleneckSvgLabel(bText)}
          />
        </div>
        <div className="ot-fig__panel">
          <div className="ot-dd__panel-head">
            <p className="ot-fig__panel-title">
              {STRINGS.wassersteinTitle} <span className="ot-fig__math">(q = {order})</span>
            </p>
            <span className="ot-dd__metric" data-testid="dd-wasserstein-distance">
              W<sub>{order}</sub> = {wText}
            </span>
          </div>
          <DiagramSvg
            {...svgProps}
            segments={wassersteinSegs}
            attainingDistance={null}
            ariaLabel={STRINGS.wassersteinSvgLabel(order, wText)}
          />
        </div>
      </div>

      <ul className="ot-fig__legend" role="list">
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--source" aria-hidden="true" />
          {STRINGS.legendD}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--target" aria-hidden="true" />
          {STRINGS.legendE}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--line" aria-hidden="true" />
          {STRINGS.legendMatched}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--dashed" aria-hidden="true" />
          {STRINGS.legendDiagonal}
        </li>
        <li>
          <span className="ot-dd__swatch-attaining" aria-hidden="true" />
          {STRINGS.legendAttaining}
        </li>
      </ul>

      <div className="ot-fig__controls">
        <div className="ot-fig__control-row" role="group" aria-label={STRINGS.orderLabel}>
          <span className="ot-fig__control-label">{STRINGS.orderLabel}</span>
          <div className="ot-fig__buttons">
            {WASSERSTEIN_ORDERS.map((q) => (
              <button
                key={q}
                type="button"
                className="ot-fig__btn"
                aria-pressed={order === q}
                data-testid={`dd-order-${q}`}
                onClick={() => setOrder(q)}
              >
                q = {q}
              </button>
            ))}
            <button type="button" className="ot-fig__btn" onClick={reset}>
              {STRINGS.reset}
            </button>
          </div>
        </div>

        <div className="ot-dd__editor">
          <div className="ot-dd__field">
            <label htmlFor={selectId} className="ot-fig__control-label">
              {STRINGS.pointSelectLabel}
            </label>
            <select
              id={selectId}
              className="ot-fig__select"
              data-testid="dd-point"
              value={`${selected.side}-${selected.index}`}
              onChange={(e) => {
                const [side, idx] = e.target.value.split("-");
                setSelected({ side: side as "D" | "E", index: Number(idx) });
              }}
            >
              {refs.map((ref) => {
                const pt = ref.side === "D" ? D[ref.index]! : E[ref.index]!;
                return (
                  <option key={`${ref.side}-${ref.index}`} value={`${ref.side}-${ref.index}`}>
                    {pointLabel(ref)} ({formatFixed(pt.birth, 2)}, {formatFixed(pt.death, 2)})
                  </option>
                );
              })}
            </select>
          </div>
          <div className="ot-dd__field">
            <label htmlFor={birthId} className="ot-fig__control-label">
              {STRINGS.birthSliderLabel} = {formatFixed(active.birth, 2)}
            </label>
            <input
              id={birthId}
              type="range"
              className="ot-fig__range"
              data-testid="dd-birth"
              min={DOMAIN_MIN}
              max={active.death}
              step={0.05}
              value={active.birth}
              onChange={(e) => updatePoint(selected, clampPoint(Number(e.target.value), active.death))}
            />
          </div>
          <div className="ot-dd__field">
            <label htmlFor={deathId} className="ot-fig__control-label">
              {STRINGS.deathSliderLabel} = {formatFixed(active.death, 2)}
            </label>
            <input
              id={deathId}
              type="range"
              className="ot-fig__range"
              data-testid="dd-death"
              min={active.birth}
              max={DOMAIN_MAX}
              step={0.05}
              value={active.death}
              onChange={(e) => updatePoint(selected, clampPoint(active.birth, Number(e.target.value)))}
            />
          </div>
        </div>
      </div>

      <details className="ot-fig__data">
        <summary>{STRINGS.tableSummary}</summary>
        <div className="ot-fig__table-wrap" tabIndex={0} role="region" aria-labelledby={tableId}>
          <table>
            <caption id={tableId}>{STRINGS.tableCaption(order)}</caption>
            <thead>
              <tr>
                <th scope="col">{STRINGS.colMatcher}</th>
                <th scope="col">{STRINGS.colPair}</th>
                <th scope="col">{STRINGS.colCost}</th>
                <th scope="col">{STRINGS.colDistance}</th>
              </tr>
            </thead>
            <tbody>
              {result ? (
                <>
                  {bottleneckSegs.map((seg, idx) => (
                    <tr key={`b-${idx}`}>
                      <th scope="row">{idx === 0 ? STRINGS.bottleneckTitle : ""}</th>
                      <td>{pairName(seg)}</td>
                      <td className="num">{formatFixed(seg.linfCost)}</td>
                      <td className="num">{idx === 0 ? formatFixed(result.bottleneck.distance) : ""}</td>
                    </tr>
                  ))}
                  {wassersteinSegs.map((seg, idx) => (
                    <tr key={`w-${idx}`}>
                      <th scope="row">{idx === 0 ? `${STRINGS.wassersteinTitle} (q = ${order})` : ""}</th>
                      <td>{pairName(seg)}</td>
                      <td className="num">{formatFixed(seg.linfCost)}</td>
                      <td className="num">{idx === 0 ? formatFixed(result.wasserstein.distance) : ""}</td>
                    </tr>
                  ))}
                </>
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
