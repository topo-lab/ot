import { useEffect, useMemo, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  CLOUD,
  EPSILONS,
  INITIAL_EPS,
  INITIAL_SHIFT_INDEX,
  PLANE,
  PLOT,
  SHIFTS,
  T_TICKS,
  V_TICKS,
  WEIGHTS,
  plotX,
  plotY,
  px,
  py,
  rows,
  shiftLabel,
  shifted,
} from "./divergence-figure";
import { polyline } from "./svg-path";
import { fixed } from "./plot";
import "./divergence-figure.css";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "sinkhornDivergence",
  labels: { idle: "Compute the divergence", running: "Computing…", done: "Compute again" },
  planeTitle: ["α", "and", "β = α", "shifted by", "t"],
  plotTitle: ["S_ε", "and", "OT_ε(α, β)", "against", "t"],
  planeLabel: (t: string) => `Six source points α (circles) and the same points shifted by t = ${t} along x, β (diamonds).`,
  plotLabel: (eps: string) =>
    `S_ε and OT_ε(α, β) at ε = ${eps} for 41 shifts t from −0.4 to 0.4, with the current shift marked on both curves.`,
  notComputed: "The curves appear after computation.",
  shift: "shift t",
  eps: "ε (reg)",
  divergence: "S_ε",
  costXY: "OT_ε(α, β)",
  costXX: "OT_ε(α, α)",
  costYY: "OT_ε(β, β)",
  converged: "converged",
  xAxis: "t",
  legendSource: "α",
  legendTarget: "β",
  legendS: "S_ε(α, β)",
  legendOT: "OT_ε(α, β)",
  caption:
    "sinkhornDivergence computes S_ε(α, β) = OT_ε(α, β) − ½ OT_ε(α, α) − ½ OT_ε(β, β) between six points α with uniform weights and the same points shifted by t along x, β, for the squared euclidean cost, at each of 41 shifts. S_ε is 0 when the clouds coincide; OT_ε(α, β), the cost of the entropic plan, is OT_ε(α, α) > 0 there, and that offset grows with ε. For a shift under this cost the two curves differ by OT_ε(α, α) at every t, and S_ε = t² for each ε.",
} as const;

interface Row {
  t: number;
  divergence: number;
  costXY: number;
  costXX: number;
  costYY: number;
  converged: boolean;
}

function divergenceAt(ot: OtModule, MXX: Float64Array, t: number, eps: number): Row {
  const x = ot.pointCloud(rows(CLOUD));
  const y = ot.pointCloud(rows(shifted(CLOUD, t)));
  const d = ot.sinkhornDivergence(WEIGHTS as number[], WEIGHTS as number[], ot.pairwiseCost(x, y), MXX, ot.pairwiseCost(y, y), { reg: eps });
  return { t, divergence: d.divergence, costXY: d.costXY, costXX: d.costXX, costYY: d.costYY, converged: d.converged };
}

function selfCost(ot: OtModule): Float64Array {
  const x = ot.pointCloud(rows(CLOUD));
  return ot.pairwiseCost(x, x);
}

function diamond(cx: number, cy: number, r: number): string {
  return `M${cx},${cy - r}L${cx + r},${cy}L${cx},${cy + r}L${cx - r},${cy}Z`;
}

export default function SinkhornDivergenceFigure() {
  const live = useLiveFigure();
  const [index, setIndex] = useState(INITIAL_SHIFT_INDEX);
  const [eps, setEps] = useState<number>(INITIAL_EPS);
  const [sweep, setSweep] = useState<Row[] | null>(null);
  const [current, setCurrent] = useState<Row | null>(null);
  const t = SHIFTS[index]!;

  useEffect(() => {
    const ot = live.ot;
    if (ot)
      live.measure(() => {
        const MXX = selfCost(ot);
        setSweep(SHIFTS.map((s) => divergenceAt(ot, MXX, s, eps)));
      });
  }, [live.ot, live.token, eps]);

  useEffect(() => {
    const ot = live.ot;
    if (ot) live.measure(() => setCurrent(divergenceAt(ot, selfCost(ot), t, eps)));
  }, [live.ot, live.token, t, eps]);

  const paths = useMemo(() => {
    if (!sweep) return null;
    return {
      S: polyline(sweep.map((r) => ({ x: plotX(r.t), y: plotY(r.divergence) }))),
      OT: polyline(sweep.map((r) => ({ x: plotX(r.t), y: plotY(r.costXY) }))),
    };
  }, [sweep]);

  const tText = shiftLabel(t);
  const beta = shifted(CLOUD, t);

  return (
    <LiveFigure live={live} testId="divergence-figure" ids={STRINGS.ids} labels={STRINGS.labels} caption={STRINGS.caption}>
      <div className="ot-fig__panels">
        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">
            <span className="ot-fig__math">{STRINGS.planeTitle[0]}</span> {STRINGS.planeTitle[1]}{" "}
            <span className="ot-fig__math">{STRINGS.planeTitle[2]}</span> {STRINGS.planeTitle[3]}{" "}
            <span className="ot-fig__math">{STRINGS.planeTitle[4]}</span>
          </p>
          <svg viewBox={`0 0 ${PLANE.W} ${PLANE.H}`} className="ot-fig__svg" role="img" aria-label={STRINGS.planeLabel(tText)}>
            <rect x={PLANE.pad} y={PLANE.pad} width={PLANE.W - 2 * PLANE.pad} height={PLANE.H - 2 * PLANE.pad} className="ot-fig__frame" />
            {CLOUD.map((p, k) => (
              <line key={`s${k}`} x1={px(p.x)} y1={py(p.y)} x2={px(beta[k]!.x)} y2={py(beta[k]!.y)} className="ot-div__shift" />
            ))}
            {CLOUD.map((p, k) => (
              <circle key={`a${k}`} cx={px(p.x)} cy={py(p.y)} r={5.5} className="ot-fig__source" />
            ))}
            {beta.map((p, k) => (
              <path key={`b${k}`} d={diamond(px(p.x), py(p.y), 6.5)} className="ot-fig__target" />
            ))}
          </svg>
        </div>

        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">
            <span className="ot-fig__math">{STRINGS.plotTitle[0]}</span> {STRINGS.plotTitle[1]}{" "}
            <span className="ot-fig__math">{STRINGS.plotTitle[2]}</span> {STRINGS.plotTitle[3]}{" "}
            <span className="ot-fig__math">{STRINGS.plotTitle[4]}</span>
          </p>
          <svg viewBox={`0 0 ${PLOT.W} ${PLOT.H}`} className="ot-fig__svg" role="img" aria-label={STRINGS.plotLabel(String(eps))}>
            {V_TICKS.map((v) => (
              <g key={`y${v}`}>
                <line x1={PLOT.left} x2={PLOT.W - PLOT.right} y1={plotY(v)} y2={plotY(v)} className="ot-fig__grid" />
                <text x={PLOT.left - 6} y={plotY(v)} textAnchor="end" dominantBaseline="middle" className="ot-fig__tick">
                  {v === 0 ? "0" : v.toFixed(2)}
                </text>
              </g>
            ))}
            {T_TICKS.map((v) => (
              <text key={`x${v}`} x={plotX(v)} y={PLOT.H - PLOT.bottom + 14} textAnchor="middle" className="ot-fig__tick">
                {v === 0 ? "0" : v.toFixed(1).replace("-", "−")}
              </text>
            ))}
            <line x1={PLOT.left} x2={PLOT.W - PLOT.right} y1={plotY(0)} y2={plotY(0)} className="ot-fig__axis" />
            <text x={PLOT.W - PLOT.right} y={PLOT.H - 4} textAnchor="end" className="ot-fig__label">
              {STRINGS.xAxis}
            </text>
            {paths ? (
              <>
                <path d={paths.OT} className="ot-fig__curve ot-fig__curve--2" />
                <path d={paths.S} className="ot-fig__curve" />
              </>
            ) : (
              <text x={PLOT.W / 2} y={PLOT.H / 2} textAnchor="middle" className="ot-fig__pending">
                {STRINGS.notComputed}
              </text>
            )}
            {current ? (
              <>
                <line x1={plotX(t)} x2={plotX(t)} y1={plotY(current.divergence)} y2={plotY(current.costXY)} className="ot-div__gap" />
                <circle cx={plotX(t)} cy={plotY(current.costXY)} r={4.5} className="ot-fig__marker" />
                <circle cx={plotX(t)} cy={plotY(current.divergence)} r={4.5} className="ot-fig__marker" />
              </>
            ) : null}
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
          {STRINGS.legendS}
        </li>
        <li>
          <span className="ot-div__swatch-ot" aria-hidden="true" />
          {STRINGS.legendOT}
        </li>
      </ul>

      <dl className="ot-fig__readouts">
        <div>
          <dt>t</dt>
          <dd data-testid="divergence-t">{tText}</dd>
        </div>
        <div>
          <dt>{STRINGS.divergence}</dt>
          <dd data-testid="divergence-s">{current ? fixed(current.divergence, 4) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.costXY}</dt>
          <dd data-testid="divergence-xy">{current ? fixed(current.costXY, 4) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.costXX}</dt>
          <dd data-testid="divergence-xx">{current ? fixed(current.costXX, 4) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.costYY}</dt>
          <dd data-testid="divergence-yy">{current ? fixed(current.costYY, 4) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.converged}</dt>
          <dd data-testid="divergence-converged" className={current && !current.converged ? "ot-fig__bad" : undefined}>
            {current ? String(current.converged) : "—"}
          </dd>
        </div>
      </dl>

      <div className="ot-fig__controls">
        <label className="ot-fig__slider">
          <span className="ot-fig__control-label">
            {STRINGS.shift}: <span data-testid="divergence-t-value">{tText}</span>
          </span>
          <input
            type="range"
            className="ot-fig__range"
            min={0}
            max={SHIFTS.length - 1}
            step={1}
            value={index}
            aria-valuetext={`t = ${tText}`}
            data-testid="divergence-t-range"
            onChange={(e) => setIndex(Number(e.target.value))}
          />
        </label>
        <div className="ot-fig__control-row" role="group" aria-label={STRINGS.eps}>
          <span className="ot-fig__control-label">{STRINGS.eps}</span>
          <div className="ot-fig__buttons">
            {EPSILONS.map((e) => (
              <button
                key={e}
                type="button"
                className="ot-fig__btn"
                aria-pressed={eps === e}
                data-testid={`divergence-eps-${e}`}
                onClick={() => setEps(e)}
              >
                {e}
              </button>
            ))}
          </div>
        </div>
      </div>
    </LiveFigure>
  );
}
