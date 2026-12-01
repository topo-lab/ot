import { useEffect, useMemo, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import type { OtModule } from "./engine";
import {
  CYCLE,
  DELTA,
  GRID,
  PLOT,
  PROBLEM,
  TOLS,
  crossing,
  cycleEntries,
  decadeLabel,
  deltaAt,
  logY,
  perturb,
  plotX,
  quantities,
  reducedCosts,
  reducedOpacity,
  type Quantities,
} from "./certificate-figure";
import { rows } from "./exact-ot-figure";
import { polyline } from "./svg-path";
import { fixed, sci, ticks } from "./plot";
import "./certificate-figure.css";

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "emd · emdVerify",
  labels: { idle: "Check the certificate", running: "Computing…", done: "Compute again" },
  gridTitle: "The plan and its reduced costs",
  plotTitle: ["G + V and", "tol·S", "against", "δ"],
  gridLabel: (delta: string) =>
    `The 5 × 5 plan, a dot per entry with its area the mass, on cells shaded by the reduced cost M − u − v. Outlined: the 2-cycle, δ = ${delta} moved.`,
  plotLabel: (ok: string) =>
    `Log–log plot of G + V against δ, with the bound tol·S as a dashed line; the current δ is marked. emdVerify: ${ok}.`,
  notComputed: "The plan appears after computation.",
  delta: "δ moved around the cycle",
  tol: "tol",
  S: "S",
  G: "G",
  V: "V",
  bound: "tol·S",
  verify: "emdVerify",
  crossing: (d: string) => `δ = ${d}`,
  xAxis: "δ",
  legendDot: "plan entry, area = mass",
  legendCell: "more opaque cell = larger M − u − v",
  legendCycle: "2-cycle: −δ, +δ",
  legendCurve: "G + V",
  legendBound: "tol·S",
  caption:
    "emd solves the Exact OT figure's problem with unequal weights and the squared euclidean cost. The slider moves mass δ around a 2-cycle of its plan: s1 → t5 and s3 → t2 lose δ, s1 → t2 and s3 → t5 gain it. Every row and column sum stays the same and the reported cost is ⟨P, M⟩ of the new plan, so conditions 1 to 4 hold, and u, v are emd's potentials. The two entries that gain mass have positive reduced costs, so G = δ · (R(s1, t2) + R(s3, t5)) grows with δ while V stays 0; emdVerify fails, naming the duality gap, once G + V exceeds tol·S. Each tol moves that crossing by the same factor.",
} as const;

interface Base {
  M: Float64Array;
  plan: Float64Array;
  u: Float64Array;
  v: Float64Array;
  R: Float64Array;
  cost: number;
}

interface Checked {
  plan: Float64Array;
  q: Quantities;
  ok: boolean;
  reason: string;
}

function solveBase(ot: OtModule): Base {
  const M = ot.pairwiseCost(ot.pointCloud(rows(PROBLEM.X)), ot.pointCloud(rows(PROBLEM.Y)));
  const r = ot.emd(PROBLEM.a as number[], PROBLEM.b as number[], M);
  return { M, plan: r.plan, u: r.u, v: r.v, R: reducedCosts(M, r.u, r.v), cost: r.cost };
}

function check(ot: OtModule, base: Base, delta: number, tol: number): Checked {
  const m = PROBLEM.Y.length;
  const plan = perturb(base.plan, m, CYCLE, delta);
  const q = quantities(plan, base.M, base.u, base.v, tol);
  const v = ot.emdVerify(PROBLEM.a as number[], PROBLEM.b as number[], base.M, { plan, cost: q.cost, u: base.u, v: base.v }, { tol });
  return { plan, q, ok: v.ok, reason: v.reason };
}

export default function CertificateFigure() {
  const live = useLiveFigure();
  const [step, setStep] = useState<number>(DELTA.initial);
  const [tol, setTol] = useState<number>(TOLS[0]);
  const [base, setBase] = useState<Base | null>(null);
  const [checked, setChecked] = useState<Checked | null>(null);

  useEffect(() => {
    const ot = live.ot;
    if (ot) live.measure(() => setBase(solveBase(ot)));
  }, [live.ot, live.token]);

  const delta = deltaAt(step);
  useEffect(() => {
    const ot = live.ot;
    if (ot && base) live.measure(() => setChecked(check(ot, base, delta, tol)));
  }, [live.ot, base, delta, tol]);

  const n = PROBLEM.X.length;
  const m = PROBLEM.Y.length;
  const entries = cycleEntries(CYCLE, m);
  const cell = { w: (GRID.W - GRID.left - GRID.right) / m, h: (GRID.H - GRID.top - GRID.bottom) / n };

  // The curves of the plot: G + V and tol·S along the slider's δ values, from the guide's formulas.
  const curves = useMemo(() => {
    if (!base) return null;
    const gv: { x: number; y: number }[] = [];
    const bound: { x: number; y: number }[] = [];
    for (let s = 0; s <= DELTA.steps; s++) {
      const d = deltaAt(s);
      const q = quantities(perturb(base.plan, m, CYCLE, d), base.M, base.u, base.v, tol);
      gv.push({ x: plotX(Math.log10(d)), y: logY(q.G + q.V) });
      bound.push({ x: plotX(Math.log10(d)), y: logY(tol * q.S) });
    }
    const rise = base.R[entries[2]!.index]! + base.R[entries[3]!.index]!;
    return { gv: polyline(gv), bound: polyline(bound), cross: crossing(tol, base.cost, rise) };
  }, [base, tol]);

  let rMax = 0;
  if (base) for (const r of base.R) rMax = Math.max(rMax, r);
  const deltaText = sci(delta, 1);
  const verifyText = checked ? (checked.ok ? "ok" : "fails") : "—";
  const xTicks = ticks(PLOT.xLo, PLOT.xHi, 11).filter((e) => e % 2 === 0);
  const yTicks = ticks(PLOT.yLo, PLOT.yHi, 7);

  return (
    <LiveFigure live={live} testId="certificate-figure" ids={STRINGS.ids} labels={STRINGS.labels} caption={STRINGS.caption}>
      <div className="ot-fig__panels">
        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">{STRINGS.gridTitle}</p>
          <svg viewBox={`0 0 ${GRID.W} ${GRID.H}`} className="ot-fig__svg" role="img" aria-label={STRINGS.gridLabel(deltaText)}>
            {Array.from({ length: m }, (_, j) => (
              <text key={`c${j}`} x={GRID.left + (j + 0.5) * cell.w} y={GRID.top - 8} textAnchor="middle" className="ot-fig__tick">
                t{j + 1}
              </text>
            ))}
            {Array.from({ length: n }, (_, i) => (
              <text key={`r${i}`} x={GRID.left - 8} y={GRID.top + (i + 0.5) * cell.h} textAnchor="end" dominantBaseline="middle" className="ot-fig__tick">
                s{i + 1}
              </text>
            ))}
            {Array.from({ length: n * m }, (_, t) => (
              <rect
                key={`m${t}`}
                x={GRID.left + (t % m) * cell.w}
                y={GRID.top + Math.floor(t / m) * cell.h}
                width={cell.w}
                height={cell.h}
                className="ot-fig__cell"
                fillOpacity={base ? reducedOpacity(base.R[t]!, rMax) : 0.03}
              />
            ))}
            {entries.map((e) => (
              <g key={`e${e.index}`}>
                <rect
                  x={GRID.left + (e.index % m) * cell.w + 1.5}
                  y={GRID.top + Math.floor(e.index / m) * cell.h + 1.5}
                  width={cell.w - 3}
                  height={cell.h - 3}
                  className="ot-cert__cycle"
                />
                <text
                  x={GRID.left + (e.index % m) * cell.w + 5}
                  y={GRID.top + Math.floor(e.index / m) * cell.h + 13}
                  className="ot-cert__sign"
                >
                  {e.sign < 0 ? "−δ" : "+δ"}
                </text>
              </g>
            ))}
            {checked
              ? Array.from(checked.plan, (p, t) =>
                  p > 1e-12 ? (
                    <circle
                      key={`d${t}`}
                      data-entry={t}
                      cx={GRID.left + ((t % m) + 0.5) * cell.w}
                      cy={GRID.top + (Math.floor(t / m) + 0.5) * cell.h}
                      r={Math.sqrt(p * n) * Math.min(cell.w, cell.h) * 0.22}
                      className="ot-fig__entry"
                    />
                  ) : null,
                )
              : (
                <text x={GRID.W / 2} y={GRID.H / 2} textAnchor="middle" className="ot-fig__pending">
                  {STRINGS.notComputed}
                </text>
              )}
          </svg>
        </div>

        <div className="ot-fig__panel">
          <p className="ot-fig__panel-title">
            {STRINGS.plotTitle[0]} <span className="ot-fig__math">{STRINGS.plotTitle[1]}</span> {STRINGS.plotTitle[2]}{" "}
            <span className="ot-fig__math">{STRINGS.plotTitle[3]}</span>
          </p>
          <svg viewBox={`0 0 ${PLOT.W} ${PLOT.H}`} className="ot-fig__svg" role="img" aria-label={STRINGS.plotLabel(verifyText)}>
            {yTicks.map((e) => (
              <g key={`y${e}`}>
                <line x1={PLOT.left} x2={PLOT.W - PLOT.right} y1={logY(10 ** e)} y2={logY(10 ** e)} className="ot-fig__grid" />
                <text x={PLOT.left - 6} y={logY(10 ** e)} textAnchor="end" dominantBaseline="middle" className="ot-fig__tick">
                  {decadeLabel(e)}
                </text>
              </g>
            ))}
            {xTicks.map((e) => (
              <text key={`x${e}`} x={plotX(e)} y={PLOT.H - PLOT.bottom + 14} textAnchor="middle" className="ot-fig__tick">
                {decadeLabel(e)}
              </text>
            ))}
            <text x={PLOT.W - PLOT.right} y={PLOT.H - 4} textAnchor="end" className="ot-fig__label">
              {STRINGS.xAxis}
            </text>
            <line x1={PLOT.left} x2={PLOT.W - PLOT.right} y1={PLOT.H - PLOT.bottom} y2={PLOT.H - PLOT.bottom} className="ot-fig__axis" />
            {curves ? (
              <>
                <line
                  x1={plotX(Math.log10(curves.cross))}
                  x2={plotX(Math.log10(curves.cross))}
                  y1={PLOT.top}
                  y2={PLOT.H - PLOT.bottom}
                  className="ot-cert__crossing"
                />
                <text
                  x={plotX(Math.log10(curves.cross)) + 4}
                  y={PLOT.top + 10}
                  className="ot-fig__tick"
                  data-testid="certificate-crossing"
                >
                  {STRINGS.crossing(sci(curves.cross, 1))}
                </text>
                <path d={curves.bound} className="ot-fig__curve ot-fig__curve--muted" />
                <path d={curves.gv} className="ot-fig__curve" />
              </>
            ) : null}
            {checked ? (
              <circle
                cx={plotX(Math.log10(delta))}
                cy={logY(checked.q.G + checked.q.V)}
                r={5}
                className={checked.ok ? "ot-cert__dot" : "ot-fig__marker"}
              />
            ) : null}
          </svg>
        </div>
      </div>

      <ul className="ot-fig__legend" role="list">
        <li>
          <span className="ot-cert__swatch-dot" aria-hidden="true" />
          {STRINGS.legendDot}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--cell" aria-hidden="true" />
          {STRINGS.legendCell}
        </li>
        <li>
          <span className="ot-cert__swatch-cycle" aria-hidden="true" />
          {STRINGS.legendCycle}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--line" aria-hidden="true" />
          {STRINGS.legendCurve}
        </li>
        <li>
          <span className="ot-fig__swatch ot-fig__swatch--dashed" aria-hidden="true" />
          {STRINGS.legendBound}
        </li>
      </ul>

      <dl className="ot-fig__readouts">
        <div>
          <dt>δ</dt>
          <dd data-testid="certificate-delta">{deltaText}</dd>
        </div>
        <div>
          <dt>{STRINGS.S}</dt>
          <dd data-testid="certificate-s">{checked ? fixed(checked.q.S, 6) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.G}</dt>
          <dd data-testid="certificate-g">{checked ? sci(checked.q.G) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.V}</dt>
          <dd data-testid="certificate-v">{checked ? sci(checked.q.V) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.bound}</dt>
          <dd data-testid="certificate-bound">{checked ? sci(tol * checked.q.S) : "—"}</dd>
        </div>
        <div>
          <dt>{STRINGS.verify}</dt>
          <dd data-testid="certificate-verify" className={checked && !checked.ok ? "ot-fig__bad" : undefined}>
            {verifyText}
          </dd>
        </div>
      </dl>
      <p className="ot-cert__reason" data-testid="certificate-reason">
        {checked ? (checked.ok ? "reason: \"\"" : `reason: ${checked.reason}`) : " "}
      </p>

      <div className="ot-fig__controls">
        <label className="ot-fig__slider">
          <span className="ot-fig__control-label">
            {STRINGS.delta}: <span data-testid="certificate-delta-value">{deltaText}</span>
          </span>
          <input
            type="range"
            className="ot-fig__range"
            min={0}
            max={DELTA.steps}
            step={1}
            value={step}
            aria-valuetext={`δ = ${deltaText}`}
            data-testid="certificate-delta-range"
            onChange={(e) => setStep(Number(e.target.value))}
          />
        </label>
        <div className="ot-fig__control-row" role="group" aria-label={STRINGS.tol}>
          <span className="ot-fig__control-label">{STRINGS.tol}</span>
          <div className="ot-fig__buttons">
            {TOLS.map((t) => (
              <button
                key={t}
                type="button"
                className="ot-fig__btn"
                aria-pressed={tol === t}
                data-testid={`certificate-tol-${sci(t, 0)}`}
                onClick={() => setTol(t)}
              >
                {sci(t, 0)}
              </button>
            ))}
          </div>
        </div>
      </div>
    </LiveFigure>
  );
}
