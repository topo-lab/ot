import { useEffect, useId, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  COUNT,
  DEFAULT_DIM,
  DIMS,
  EQUATOR_RY,
  PLOT,
  SEED,
  SHOWN_ROWS,
  cell,
  cx,
  cy,
  project,
  toRows,
  toView,
  unitError,
  type Dim,
} from "./directions-figure";
import { sci } from "./plot";
import "./directions-figure.css";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "randomDirections",
  labels: { idle: "Draw the directions", running: "Computing…", done: "Draw again" },
  title2: "Directions on the unit circle",
  title3: "Directions on the unit sphere, seen from above the equator",
  plotLabel: (count: number, d: number, seed: number) =>
    `${count} unit directions in ${d} dimensions from seed ${seed}${d === 3 ? ", drawn on a sphere seen from above the equator; filled points face the viewer, hollow ones are on the back" : ", drawn as spokes of the unit circle"}. The first rows are numbered.`,
  notComputed: "The directions appear after computation.",
  legendDir: "direction",
  legendFront: "front of the sphere",
  legendBack: "back of the sphere",
  legendFirst: "first rows, in the table",
  dim: "Dimension",
  count: "count",
  seed: "seed",
  values: "values",
  unit: "largest | |u| − 1 |",
  tableCaption: (count: number, d: number, seed: number) =>
    `The first rows of randomDirections(${count}, ${d}, { seed: ${seed} }).`,
  row: "row",
  axes: ["x", "y", "z"],
  caption:
    "randomDirections draws count unit directions in d dimensions from a seed. The first rows are numbered in the plot and listed in the table. A seed gives the same numbers on every draw: press Draw again, or move the seed away and back. A larger count keeps the first rows, so with one seed a longer draw extends a shorter one. For d = 3, filled points face the viewer and hollow ones are on the back of the sphere.",
} as const;

function solve(ot: OtModule, count: number, d: Dim, seed: number): number[][] {
  return toRows(ot.randomDirections(count, d, { seed }), d);
}

/** The equator's front (lower) or back (upper) half as an SVG arc. */
function equatorArc(front: boolean): string {
  const rx = PLOT.r;
  const ry = EQUATOR_RY * PLOT.r;
  return `M${cx - rx},${cy}A${rx},${ry} 0 0 ${front ? 0 : 1} ${cx + rx},${cy}`;
}

export default function DirectionsFigure() {
  const live = useLiveFigure();
  const idPrefix = useId();
  const [d, setD] = useState<Dim>(DEFAULT_DIM);
  const [count, setCount] = useState<number>(COUNT.default);
  const [seed, setSeed] = useState<number>(SEED.default);
  const [rows, setRows] = useState<number[][] | null>(null);

  useEffect(() => {
    const ot = live.ot;
    if (ot) live.measure(() => setRows(solve(ot, count, d, seed)));
  }, [live.ot, live.token, count, d, seed]);

  const shown = rows ? rows.slice(0, SHOWN_ROWS) : [];
  const tableId = `${idPrefix}-table`;
  // For d = 3: back points first, so front points are drawn over them.
  const marks = rows
    ? rows
        .map((r, k) => {
          const p = d === 3 ? project(r) : { x: r[0]!, y: r[1]!, depth: 1 };
          return { k, ...toView(p.x, p.y), front: p.depth >= 0 };
        })
        .sort((a, b) => Number(a.front) - Number(b.front))
    : [];

  return (
    <LiveFigure
      live={live}
      testId="directions-figure"
      ids={STRINGS.ids}
      labels={STRINGS.labels}
      caption={STRINGS.caption}
    >
      <div className="ot-dir">
        <div className="ot-dir__plot">
          <p className="ot-fig__panel-title">{d === 2 ? STRINGS.title2 : STRINGS.title3}</p>
          <svg
            viewBox={`0 0 ${PLOT.W} ${PLOT.H}`}
            className="ot-fig__svg"
            role="img"
            aria-label={STRINGS.plotLabel(count, d, seed)}
          >
            <circle cx={cx} cy={cy} r={PLOT.r} className="ot-dir__outline" />
            {d === 3 ? (
              <>
                <path d={equatorArc(false)} className="ot-dir__equator ot-dir__equator--back" />
                <path d={equatorArc(true)} className="ot-dir__equator" />
              </>
            ) : null}
            {rows === null ? (
              <text x={cx} y={cy} textAnchor="middle" className="ot-fig__pending">
                {STRINGS.notComputed}
              </text>
            ) : null}
            {d === 2
              ? marks.map((m) => <line key={`s${m.k}`} x1={cx} y1={cy} x2={m.x} y2={m.y} className="ot-dir__spoke" />)
              : null}
            {marks.map((m) => (
              <circle
                key={m.k}
                cx={m.x}
                cy={m.y}
                r={4}
                data-row={m.k}
                className={m.front ? "ot-dir__point" : "ot-dir__point ot-dir__point--back"}
              />
            ))}
            {marks
              .filter((m) => m.k < SHOWN_ROWS)
              .map((m) => {
                const dx = m.x - cx;
                const dy = m.y - cy;
                const len = Math.hypot(dx, dy) || 1;
                return (
                  <g key={`f${m.k}`}>
                    <circle cx={m.x} cy={m.y} r={7.5} className="ot-dir__first" />
                    <text
                      x={m.x + (dx / len) * 16}
                      y={m.y + (dy / len) * 16 + 4}
                      textAnchor="middle"
                      className="ot-fig__point-label"
                    >
                      {m.k + 1}
                    </text>
                  </g>
                );
              })}
          </svg>
        </div>

        <div className="ot-dir__side">
          <ul className="ot-fig__legend" role="list">
            {d === 3 ? (
              <>
                <li>
                  <span className="ot-fig__swatch ot-fig__swatch--source" aria-hidden="true" />
                  {STRINGS.legendFront}
                </li>
                <li>
                  <span className="ot-dir__swatch-back" aria-hidden="true" />
                  {STRINGS.legendBack}
                </li>
              </>
            ) : (
              <li>
                <span className="ot-fig__swatch ot-fig__swatch--source" aria-hidden="true" />
                {STRINGS.legendDir}
              </li>
            )}
            <li>
              <span className="ot-dir__swatch-first" aria-hidden="true" />
              {STRINGS.legendFirst}
            </li>
          </ul>

          <div className="ot-fig__table-wrap ot-dir__table" tabIndex={0} role="region" aria-labelledby={tableId}>
            <table>
              <caption id={tableId}>{STRINGS.tableCaption(count, d, seed)}</caption>
              <thead>
                <tr>
                  <th scope="col">{STRINGS.row}</th>
                  {STRINGS.axes.slice(0, d).map((a) => (
                    <th scope="col" key={a}>
                      {a}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody data-testid="dir-rows">
                {rows ? (
                  shown.map((r, k) => (
                    <tr key={k}>
                      <th scope="row">{k + 1}</th>
                      {r.map((v, i) => (
                        <td key={i} className="num">
                          {cell(v)}
                        </td>
                      ))}
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={d + 1}>{STRINGS.notComputed}</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          <dl className="ot-fig__readouts">
            <div>
              <dt>{STRINGS.values}</dt>
              <dd data-testid="dir-values">{rows ? `${count} × ${d}` : "—"}</dd>
            </div>
            <div>
              <dt>{STRINGS.unit}</dt>
              <dd data-testid="dir-unit">{rows ? sci(unitError(rows), 1) : "—"}</dd>
            </div>
          </dl>
        </div>
      </div>

      <div className="ot-fig__controls">
        <div className="ot-fig__control-row" role="group" aria-label={STRINGS.dim}>
          <span className="ot-fig__control-label">{STRINGS.dim}</span>
          <div className="ot-fig__buttons">
            {DIMS.map((k) => (
              <button
                key={k}
                type="button"
                className="ot-fig__btn"
                aria-pressed={d === k}
                data-testid={`dir-d-${k}`}
                onClick={() => setD(k)}
              >
                d = {k}
              </button>
            ))}
          </div>
        </div>
        <div className="ot-fig__control-row">
          <label className="ot-fig__slider">
            <span className="ot-fig__control-label">
              {STRINGS.count} = <span data-testid="dir-count-value">{count}</span>
            </span>
            <input
              type="range"
              className="ot-fig__range"
              min={COUNT.min}
              max={COUNT.max}
              step={1}
              value={count}
              data-testid="dir-count"
              onChange={(e) => setCount(Number(e.target.value))}
            />
          </label>
          <label className="ot-fig__slider">
            <span className="ot-fig__control-label">
              {STRINGS.seed} = <span data-testid="dir-seed-value">{seed}</span>
            </span>
            <input
              type="range"
              className="ot-fig__range"
              min={SEED.min}
              max={SEED.max}
              step={1}
              value={seed}
              data-testid="dir-seed"
              onChange={(e) => setSeed(Number(e.target.value))}
            />
          </label>
        </div>
      </div>
    </LiveFigure>
  );
}
