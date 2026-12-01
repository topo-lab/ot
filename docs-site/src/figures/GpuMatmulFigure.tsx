import { useEffect, useRef, useState } from "react";
import LiveFigure, { useLiveFigure } from "./LiveFigure";
import {
  DEFAULT_SIZE,
  MODES,
  SIZES,
  cpuMaxFlopsOf,
  createOptions,
  f32Scale,
  flops,
  grouped,
  multiplyPath,
  productF64,
  randomMatrix,
  range,
  relDiff,
  shade,
  type Mode,
  type Size,
} from "./gpu-matmul-figure";
import { sci } from "./plot";
import "./gpu-matmul-figure.css";

type Experimental = typeof import("@topolab/ot/experimental");
type Matmul = Awaited<ReturnType<Experimental["GpuMatmul"]["create"]>>;

/** All user-visible copy in one object. */
const STRINGS = {
  ids: "GpuMatmul · GpuMatrix",
  labels: { idle: "Multiply", running: "Multiplying…", done: "Multiply again" },
  title: (n: number) => `C = A · B, ${n} × ${n}`,
  label: (n: number) => `Heatmap of the ${n} × ${n} product C = A · B from multiply, in the text colour, more opaque for larger entries.`,
  notComputed: "The product appears after computation.",
  noGpu:
    "This browser has no WebGPU, and the npm package has no CPU counterpart of GpuMatmul (create() needs a device), so this figure computes nothing.",
  size: "n = k = m",
  mode: "cpuMaxFlops",
  modeLabel: { default: "default, 2·200³", zero: "0, always GPU", infinity: "Infinity, always wasm" } as Record<Mode, string>,
  multiplyPath: "multiply ran in",
  productPath: "upload · product · read ran in",
  pathText: (path: "wasm" | "webgpu", f: number, max: number) =>
    path === "wasm" ? `wasm (2·n·k·m = ${grouped(f)} ≤ ${grouped(max)})` : `WebGPU (2·n·k·m = ${grouped(f)} > ${grouped(max)})`,
  errMultiply: "multiply: error / max C",
  errProduct: "product: error / max C",
  agree: "multiply vs product: max |Δ| / max C",
  scale: "√k · 2^-24",
  caption:
    "GpuMatmul multiplies a random n × k matrix A by a random k × m matrix B, with n = k = m and entries uniform in [0, 1) stored as f32; the heatmap is C = A · B from multiply. multiply runs in wasm when 2·n·k·m is at most cpuMaxFlops and on the GPU otherwise; upload, product and read keep A, B and C on the GPU. Both results are compared with an f64 product computed in JavaScript from the same entries: the largest error, relative to the largest entry of C, is of the order √k · 2⁻²⁴ and below 1e-6 on these sizes; the readout multiply vs product compares the two results with each other. Every GpuMatrix is disposed after its read, and the GpuMatmul when the setting changes or the page closes.",
} as const;

interface Solved {
  n: number;
  mode: Mode;
  C: Float32Array;
  path: "wasm" | "webgpu";
  errMultiply: number;
  errProduct: number;
  agree: number;
}

/** The figure's GpuMatmul and the setting it was created with; one at a time, disposed on a new setting. */
interface Held {
  mode: Mode;
  mm: Matmul;
}

async function compute(held: { current: Held | null }, n: Size, mode: Mode): Promise<Solved> {
  if (!held.current || held.current.mode !== mode) {
    held.current?.mm.dispose();
    held.current = null;
    const { GpuMatmul } = await import("@topolab/ot/experimental");
    held.current = { mode, mm: await GpuMatmul.create(undefined, createOptions(mode)) };
  }
  const { mm } = held.current;
  const A = randomMatrix(1, n, n);
  const B = randomMatrix(2, n, n);
  const C = await mm.multiply(A, B, n, n, n);
  const a = mm.upload(A, n, n);
  const b = mm.upload(B, n, n);
  const c = mm.product(a, b);
  let D: Float32Array;
  try {
    D = await mm.read(c);
  } finally {
    a.dispose();
    b.dispose();
    c.dispose();
  }
  const ref = productF64(A, B, n, n, n);
  return {
    n,
    mode,
    C,
    path: multiplyPath(n, n, n, cpuMaxFlopsOf(mode)),
    errMultiply: relDiff(C, ref, ref),
    errProduct: relDiff(D, ref, ref),
    agree: relDiff(C, D, ref),
  };
}

/** The theme's --foreground as r, g, b (a 1 × 1 canvas resolves any CSS colour). */
function foregroundRgb(el: HTMLElement): [number, number, number] {
  const probe = document.createElement("canvas");
  probe.width = probe.height = 1;
  const ctx = probe.getContext("2d")!;
  ctx.fillStyle = getComputedStyle(el).getPropertyValue("--foreground").trim() || "currentColor";
  ctx.fillRect(0, 0, 1, 1);
  const d = ctx.getImageData(0, 0, 1, 1).data;
  return [d[0]!, d[1]!, d[2]!];
}

/**
 * The page's theme, live: the `dark` class on <html> (ThemeProvider.astro, src/scripts/theme.ts). The heatmap is
 * painted in --foreground, so it is painted again when the theme changes.
 */
function useDarkTheme(): boolean {
  const [dark, setDark] = useState(false);
  useEffect(() => {
    const root = document.documentElement;
    setDark(root.classList.contains("dark"));
    const observer = new MutationObserver(() => setDark(root.classList.contains("dark")));
    observer.observe(root, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
  }, []);
  return dark;
}

function Heatmap({ C, n }: { C: Float32Array; n: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const dark = useDarkTheme();
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    canvas.width = n;
    canvas.height = n;
    const ctx = canvas.getContext("2d")!;
    const [r, g, b] = foregroundRgb(canvas);
    const [lo, hi] = range(C);
    const img = ctx.createImageData(n, n);
    for (let i = 0; i < n * n; i++) {
      img.data[4 * i] = r;
      img.data[4 * i + 1] = g;
      img.data[4 * i + 2] = b;
      img.data[4 * i + 3] = Math.round(255 * shade(C[i]!, lo, hi));
    }
    ctx.putImageData(img, 0, 0);
  }, [C, n, dark]);
  return <canvas ref={ref} className="ot-mm__heatmap" role="img" aria-label={STRINGS.label(n)} data-testid="gpu-matmul-heatmap" />;
}

export default function GpuMatmulFigure() {
  const live = useLiveFigure();
  const [size, setSize] = useState<Size>(DEFAULT_SIZE);
  const [mode, setMode] = useState<Mode>("default");
  const [result, setResult] = useState<Solved | null>(null);
  const [failed, setFailed] = useState(false);
  const held = useRef<Held | null>(null);
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  const seq = useRef(0);

  useEffect(() => {
    if (!live.ot) return;
    const k = ++seq.current;
    live.measure(() => {
      // one computation at a time: they share the GpuMatmul
      const run = queue.current.then(() => compute(held, size, mode));
      queue.current = run.catch(() => undefined);
      return run.then(
        (r) => {
          if (k === seq.current) {
            setResult(r);
            setFailed(false);
          }
        },
        (e: unknown) => {
          if (k === seq.current) setFailed(true);
          throw e;
        },
      );
    });
  }, [live.ot, live.token, size, mode]);

  useEffect(
    () => () => {
      queue.current.then(() => {
        held.current?.mm.dispose();
        held.current = null;
      });
    },
    [],
  );

  const shown = result && !failed ? result : null;
  const n = shown?.n ?? size;

  return (
    <LiveFigure
      live={live}
      testId="gpu-matmul-figure"
      ids={STRINGS.ids}
      labels={STRINGS.labels}
      caption={STRINGS.caption}
      note={failed ? <span data-testid="gpu-matmul-note">{STRINGS.noGpu}</span> : undefined}
      quietError={failed}
    >
      {failed ? null : (
        <>
          <div className="ot-mm__layout">
            <div className="ot-fig__panel ot-mm__map">
              <p className="ot-fig__panel-title">
                <span className="ot-fig__math">{STRINGS.title(n)}</span>
              </p>
              {shown ? (
                <Heatmap C={shown.C} n={shown.n} />
              ) : (
                <div className="ot-mm__empty">
                  <span className="ot-fig__pending">{STRINGS.notComputed}</span>
                </div>
              )}
            </div>
            <dl className="ot-fig__readouts ot-mm__readouts">
              <div>
                <dt>{STRINGS.multiplyPath}</dt>
                <dd data-testid="gpu-matmul-path" data-path={shown?.path ?? ""}>
                  {shown ? STRINGS.pathText(shown.path, flops(shown.n, shown.n, shown.n), cpuMaxFlopsOf(shown.mode)) : "—"}
                </dd>
              </div>
              <div>
                <dt>{STRINGS.productPath}</dt>
                <dd>{shown ? "WebGPU" : "—"}</dd>
              </div>
              <div>
                <dt>{STRINGS.errMultiply}</dt>
                <dd data-testid="gpu-matmul-err-multiply">{shown ? sci(shown.errMultiply) : "—"}</dd>
              </div>
              <div>
                <dt>{STRINGS.errProduct}</dt>
                <dd data-testid="gpu-matmul-err-product">{shown ? sci(shown.errProduct) : "—"}</dd>
              </div>
              <div>
                <dt>{STRINGS.agree}</dt>
                <dd data-testid="gpu-matmul-agree">{shown ? sci(shown.agree) : "—"}</dd>
              </div>
              <div>
                <dt>{STRINGS.scale}</dt>
                <dd>{sci(f32Scale(n))}</dd>
              </div>
            </dl>
          </div>

          <div className="ot-fig__controls">
            <div className="ot-fig__control-row" role="group" aria-label={STRINGS.size}>
              <span className="ot-fig__control-label">{STRINGS.size}</span>
              <div className="ot-fig__buttons">
                {SIZES.map((s) => (
                  <button
                    key={s}
                    type="button"
                    className="ot-fig__btn"
                    aria-pressed={size === s}
                    data-testid={`gpu-matmul-size-${s}`}
                    onClick={() => setSize(s)}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
            <div className="ot-fig__control-row" role="group" aria-label={STRINGS.mode}>
              <span className="ot-fig__control-label">{STRINGS.mode}</span>
              <div className="ot-fig__buttons">
                {MODES.map((m) => (
                  <button
                    key={m}
                    type="button"
                    className="ot-fig__btn"
                    aria-pressed={mode === m}
                    data-testid={`gpu-matmul-mode-${m}`}
                    onClick={() => setMode(m)}
                  >
                    {STRINGS.modeLabel[m]}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </>
      )}
    </LiveFigure>
  );
}
