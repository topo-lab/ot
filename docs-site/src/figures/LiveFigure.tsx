/**
 * The frame every live figure shares, after the tda docs' figures: a header bar ("live:" and the package
 * functions the figure calls, the site-wide auto-run switch, Hide/Show), the figure's own body, its caption,
 * and a compute button with a status line.
 *
 * `useLiveFigure()` holds the run state. The module is loaded on the first run (on view in "auto" mode,
 * or on the compute button); from then on `live.ot` is the loaded module and the figure recomputes in an
 * effect whenever its inputs change:
 *
 *   const live = useLiveFigure();
 *   useEffect(() => {
 *     if (live.ot) live.measure(() => setResult(solve(live.ot!, inputs)));
 *   }, [live.ot, live.token, inputs]);
 *
 * A collapsed figure computes nothing; the collapsed choice is kept for the next page (live-setting.ts).
 */
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import AutoRunSwitch from "../components/AutoRunSwitch";
import { figuresCollapsed, liveMode, onLiveMode, setFiguresCollapsed, whenVisible } from "../scripts/live-setting";
import { loadOt, type OtModule } from "./engine";
import {
  FIGURE_STRINGS,
  computeLabel,
  errorMessage,
  shouldAutoRun,
  statusText,
  type FigureStatus,
} from "./live-figure";
import "./live-figure.css";

export interface LiveFigureState {
  ref: React.RefObject<HTMLElement | null>;
  /** The loaded package, or null before the first run. */
  ot: OtModule | null;
  /** Changes on every press of the compute button, so an effect that lists it runs again. */
  token: number;
  status: FigureStatus;
  ms: number | null;
  error: string;
  collapsed: boolean;
  /** Loads the module if needed and asks for a computation (the compute button). */
  run: () => void;
  /** Runs `fn` (sync or async), timing it and setting the status; a throw becomes the error status. */
  measure: (fn: () => void | Promise<void>) => void;
  toggle: () => void;
}

export function useLiveFigure(): LiveFigureState {
  const ref = useRef<HTMLElement | null>(null);
  const [ot, setOt] = useState<OtModule | null>(null);
  const [token, setToken] = useState(0);
  const [status, setStatus] = useState<FigureStatus>("idle");
  const [ms, setMs] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [collapsed, setCollapsed] = useState(false);
  const loadedRef = useRef(false);
  const cancelRef = useRef<() => void>(() => {});
  const seqRef = useRef(0);

  const run = useCallback(() => {
    cancelRef.current();
    setStatus("running");
    loadOt().then(
      (mod) => {
        loadedRef.current = true;
        setOt(() => mod);
        setToken((t) => t + 1);
      },
      (e: unknown) => {
        setError(errorMessage(e));
        setStatus("error");
      },
    );
  }, []);

  const measure = useCallback((fn: () => void | Promise<void>) => {
    const seq = ++seqRef.current;
    const start = performance.now();
    const fail = (e: unknown) => {
      if (seq !== seqRef.current) return;
      setError(errorMessage(e));
      setStatus("error");
    };
    const finish = () => {
      if (seq !== seqRef.current) return;
      setMs(performance.now() - start);
      setStatus("done");
    };
    try {
      const out = fn();
      if (out && typeof (out as Promise<void>).then === "function") {
        setStatus("running");
        (out as Promise<void>).then(finish, fail);
      } else finish();
    } catch (e) {
      fail(e);
    }
  }, []);

  useEffect(() => {
    setCollapsed(figuresCollapsed());
    const arm = (mode: string) => {
      cancelRef.current();
      cancelRef.current =
        ref.current && shouldAutoRun(mode, figuresCollapsed(), loadedRef.current)
          ? whenVisible(ref.current, run)
          : () => {};
    };
    arm(liveMode());
    const off = onLiveMode(arm);
    return () => {
      cancelRef.current();
      off();
    };
  }, [run]);

  const collapsedRef = useRef(false);
  collapsedRef.current = collapsed;
  const toggle = useCallback(() => {
    const next = !collapsedRef.current;
    setCollapsed(next);
    setFiguresCollapsed(next);
    if (next) cancelRef.current();
    else if (!loadedRef.current && liveMode() === "auto") run();
  }, [run]);

  return { ref, ot, token, status, ms, error, collapsed, run, measure, toggle };
}

export interface LiveFigureProps {
  live: LiveFigureState;
  /** `data-testid` of the figure element. */
  testId: string;
  /** The package functions the figure calls, as the header shows them. */
  ids: string;
  /** Compute button labels. */
  labels: { idle: string; running: string; done: string };
  caption: ReactNode;
  /** A line under the status, for example the WebGPU fallback notice. */
  note?: ReactNode;
  /** Show an error status in the plain status colour: the note explains it (no WebGPU in this browser). */
  quietError?: boolean;
  children: ReactNode;
}

/** Lucide square-minus while open (the button hides the figure), square-plus while hidden. */
function ToggleIcon({ collapsed }: { collapsed: boolean }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="ot-fig__toggle-icon">
      <rect width="18" height="18" x="3" y="3" rx="2" />
      <path d="M8 12h8" />
      {collapsed ? <path d="M12 8v8" /> : null}
    </svg>
  );
}

export function LiveFigure({ live, testId, ids, labels, caption, note, quietError, children }: LiveFigureProps) {
  const label = live.collapsed ? FIGURE_STRINGS.show : FIGURE_STRINGS.hide;
  return (
    <figure
      className="ot-fig not-content"
      data-testid={testId}
      data-collapsed={live.collapsed}
      data-status={live.status}
      ref={live.ref}
    >
      <div className="ot-fig__head">
        <span className="ot-fig__head-label">
          {FIGURE_STRINGS.headerPrefix} <span className="ot-fig__id">{ids}</span>
        </span>
        <span className="ot-fig__head-controls">
          <AutoRunSwitch />
          <button
            type="button"
            className="ot-fig__toggle"
            aria-expanded={!live.collapsed}
            aria-label={label}
            title={label}
            onClick={live.toggle}
          >
            <ToggleIcon collapsed={live.collapsed} />
          </button>
        </span>
      </div>
      {live.collapsed ? null : (
        <>
          <div className="ot-fig__body">{children}</div>
          <figcaption className="ot-fig__caption">{caption}</figcaption>
          <div className="ot-fig__run">
            <button type="button" className="ot-fig__compute" onClick={live.run} disabled={live.status === "running"}>
              {computeLabel(live.status, labels)}
            </button>
            <span
              role="status"
              className={live.status === "error" && !quietError ? "ot-fig__status ot-fig__status--error" : "ot-fig__status"}
            >
              {statusText(live.status, live.ms, live.error)}
            </span>
          </div>
          {note ? <p className="ot-fig__note">{note}</p> : null}
        </>
      )}
    </figure>
  );
}

export default LiveFigure;
