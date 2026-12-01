import { useEffect, useRef, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  COUNTS,
  MAX_COUNT,
  PLANE,
  PLOT,
  REFERENCE_COUNT,
  SEEDS,
  SPOKE,
  X,
  Y,
  axisRange,
  axisTicks,
  countX,
  evenDirections,
  ky,
  px,
  py,
  rows,
  spokeOpacity,
} from "./sliced-figure";
import { fixed } from "./plot";
import "./sliced-figure.css";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "slicedWasserstein · randomDirections",
  labels: { idle: "Compute SW", running: "Computing…", done: "Compute again" },
  planeTitle: "Two clouds and the directions",
  plotTitle: "SW₂ against the number of directions",
  planeLabel: (count: number, sw: string) =>
    `Ten points of x (circles) and ten of y (diamonds) in the unit square, with ${count} random unit directions drawn as spokes from the centre. SW₂ ${sw}.`,
  plotLabel:
    "The estimate of SW₂ with the first k of 256 directions of the current seed, for k from 1 to 256 on a log axis, with a dashed line at the mean over 720 evenly spaced directions and a marker at the current count.",
  notComputed: "The directions appear after computation.",
  count: "Directions",
  seed: "Seed",
  sw: "SW₂",
  reference: "720 even directions",
  legendX: "x",
  legendY: "y",
  legendSpoke: "direction",
  legendCurve: "estimate, first k directions",
  legendRef: "mean over 720 even directions",
  caption:
    "randomDirections draws unit directions in the plane, reproducible from the seed; slicedWasserstein projects both clouds onto each direction, takes W₂² of the projections on the line and returns the square root of their mean. The curve is slicedWasserstein with the first k of the seed's 256 directions, for every k from 1 to 256 (randomDirections with a count k returns those same first k). The dashed line is slicedWasserstein over 720 evenly spaced directions. With one direction the estimate can be off by more than half; across the seeds 1 to 32, 256 directions bring it within 4 % of the dashed line. Change the count to move along the curve, the seed to draw other directions.",
} as const;

/** The curve of one seed and the reference line, computed once per seed. */
interface Curve {
  seed: number;
  curve: number[];
  reference: number;
}

interface Solved extends Curve {
  count: number;
  /** randomDirections(count, 2, { seed }). */
  dirs: Float64Array;
  /** slicedWasserstein over those directions. */
  sw: number;
}

function curveOf(ot: OtModule, seed: number): Curve {
  const x = ot.pointCloud(rows(X));
  const y = ot.pointCloud(rows(Y));
  const dirs = ot.randomDirections(MAX_COUNT, 2, { seed });
  const curve = Array.from({ length: MAX_COUNT }, (_, k) =>
    ot.slicedWasserstein(x, y, { projections: dirs.subarray(0, 2 * (k + 1)) }),
  );
  const reference = ot.slicedWasserstein(x, y, { projections: evenDirections(REFERENCE_COUNT) });
  return { seed, curve, reference };
}

function solve(ot: OtModule, seed: number, count: number, cached: Curve | null): Solved {
  const c = cached?.seed === seed ? cached : curveOf(ot, seed);
  const dirs = ot.randomDirections(count, 2, { seed });
  const sw = ot.slicedWasserstein(ot.pointCloud(rows(X)), ot.pointCloud(rows(Y)), { projections: dirs });
  return { ...c, count, dirs, sw };
}

function diamond(cx: number, cy: number, r: number): string {
  return `M${cx},${cy - r}L${cx + r},${cy}L${cx},${cy + r}L${cx - r},${cy}Z`;
}

export default function SlicedFigure() {
  const live = useLiveFigure();
  const [countIndex, setCountIndex] = useState(4);
  const [seed, setSeed] = useState(1);
  const [result, setResult] = useState<Solved | null>(null);
  const cache = useRef<Curve | null>(null);
  const count = COUNTS[countIndex]!;

  useEffect(() => {
    const ot = live.ot;
    if (ot)
      live.measure(() => {
        const r = solve(ot, seed, count, cache.current);
        cache.current = r;
        setResult(r);
      });
  }, [live.ot, live.token, seed, count]);

  const shown = result?.count ?? count;
  const swText = result ? fixed(result.sw, 4) : "—";
  const [lo, hi] = result ? axisRange([...result.curve, result.reference]) : [0, 0.5];
  const sy = ky(lo, hi);
  const curvePath = result
    ? result.curve.map((v, k) => `${k ? "L" : "M"}${countX(k + 1).toFixed(2)},${sy(v).toFixed(2)}`).join("")
    : "";
  const opacity = spokeOpacity(shown);

  return (
    <LiveFigure live={live} testId="sliced-figure" ids={STRINGS.ids} labels={STRINGS.labels} caption={STRINGS.caption}>
      <div className="ot-fig__panels">
        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">{STRINGS.planeTitle}</p>
          <svg viewBox={`0 0 ${PLANE.W} ${PLANE.H}`} className="ot-fig__svg" role="img" aria-label={STRINGS.planeLabel(shown, swText)}>
            <rect x={PLANE.pad} y={PLANE.pad} width={PLANE.W - 2 * PLANE.pad} height={PLANE.H - 2 * PLANE.pad} className="ot-fig__frame" />
            {result ? (
              <g data-testid="sliced-spokes" data-count={result.count}>
                {Array.from({ length: result.count }, (_, k) => {
                  const ux = result.dirs[2 * k]!;
                  const uy = result.dirs[2 * k + 1]!;
                  return (
                    <line
                      key={k}
                      className="ot-sliced__spoke"
                      strokeOpacity={opacity}
                      x1={px(SPOKE.cx)}
                      y1={py(SPOKE.cy)}
                      x2={px(SPOKE.cx + SPOKE.r * ux)}
                      y2={py(SPOKE.cy + SPOKE.r * uy)}
                    />
                  );
                })}
              </g>
            ) : (
              <text x={PLANE.W / 2} y={PLANE.pad + 18} textAnchor="middle" className="ot-fig__pending">
                {STRINGS.notComputed}
              </text>
            )}
            {X.map((p, i) => (
              <circle key={`x${i}`} cx={px(p.x)} cy={py(p.y)} r={5.5} className="ot-fig__source" />
            ))}
            {Y.map((p, j) => (
              <path key={`y${j}`} d={diamond(px(p.x), py(p.y), 6.5)} className="ot-fig__target" />
            ))}
          </svg>
        </div>

        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">
            <span className="ot-fig__math">{STRINGS.plotTitle}</span>
          </p>
          <svg viewBox={`0 0 ${PLOT.W} ${PLOT.H}`} className="ot-fig__svg" role="img" aria-label={STRINGS.plotLabel}>
            {axisTicks(lo, hi).map((v) => (
              <g key={`h${v}`}>
                <line x1={PLOT.left} x2={PLOT.W - PLOT.right} y1={sy(v)} y2={sy(v)} className="ot-fig__grid" />
                <text x={PLOT.left - 6} y={sy(v)} textAnchor="end" dominantBaseline="middle" className="ot-fig__tick">
                  {v.toFixed(2)}
                </text>
              </g>
            ))}
            {[1, 4, 16, 64, 256].map((k) => (
              <text key={`k${k}`} x={countX(k)} y={PLOT.H - PLOT.bottom + 16} textAnchor="middle" className="ot-fig__tick">
                {k}
              </text>
            ))}
            <text x={PLOT.W - PLOT.right} y={PLOT.H - 2} textAnchor="end" className="ot-fig__label">
              k
            </text>
            {result ? (
              <>
                <line
                  x1={PLOT.left}
                  x2={PLOT.W - PLOT.right}
                  y1={sy(result.reference)}
                  y2={sy(result.reference)}
                  className="ot-fig__curve ot-fig__curve--muted"
                />
                <path d={curvePath} className="ot-fig__curve ot-sliced__curve" />
                <circle cx={countX(result.count)} cy={sy(result.sw)} r={5} className="ot-fig__marker" />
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
          {STRINGS.legendCurve}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--dashed" aria-hidden="true" />
          {STRINGS.legendRef}
        </li>
      </ul>

      <dl className="ot-fig__readouts">
        <div>
          <dt>{STRINGS.sw}</dt>
          <dd data-testid="sliced-sw">{swText}</dd>
        </div>
        <div>
          <dt>{STRINGS.reference}</dt>
          <dd data-testid="sliced-reference">{result ? fixed(result.reference, 4) : "—"}</dd>
        </div>
        <div>
          <dt>k</dt>
          <dd data-testid="sliced-count">{count}</dd>
        </div>
      </dl>

      <div className="ot-fig__controls">
        <div className="ot-fig__control-row">
          <label className="ot-fig__slider">
            <span className="ot-fig__control-label">
              {STRINGS.count} = {count}
            </span>
            <input
              type="range"
              className="ot-fig__range"
              data-testid="sliced-count-range"
              min={0}
              max={COUNTS.length - 1}
              step={1}
              value={countIndex}
              aria-valuetext={`${count} directions`}
              onChange={(e) => setCountIndex(Number(e.currentTarget.value))}
            />
          </label>
          <label className="ot-fig__slider">
            <span className="ot-fig__control-label">
              {STRINGS.seed} = {seed}
            </span>
            <input
              type="range"
              className="ot-fig__range"
              data-testid="sliced-seed-range"
              min={SEEDS.min}
              max={SEEDS.max}
              step={1}
              value={seed}
              onChange={(e) => setSeed(Number(e.currentTarget.value))}
            />
          </label>
        </div>
      </div>
    </LiveFigure>
  );
}
