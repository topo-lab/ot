import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import {
  figuresCollapsed,
  liveMode,
  onLiveMode,
  setFiguresCollapsed,
  whenVisible,
} from "../scripts/live-setting";
import "./run-example.css";

const STRINGS = {
  regionLabel: "Run the example",
  headerPrefix: "live:",
  headerFn: "emd & sinkhorn",
  pkgName: "@topolab/ot",
  hideLabel: "Hide example",
  showLabel: "Show example",
  run: "Run example",
  runAgain: "Run again",
  running: "Running…",
  tryAgain: "Try again",
  statusRunning: "Loading the module and computing…",
  statusDone: (ms: number) =>
    `Ran in this browser in ${ms < 1 ? ms.toFixed(2) : ms.toFixed(1)} ms`,
  statusError: "Threw an error",
  statusIdle: "Loads the WebAssembly module on the first run.",
  exploreLink: "Explore with your own points",
  outputLabel: "Example output",
} as const;

const noSubscribe = () => () => {};

/** False in the server's HTML and until the island hydrates; a click before that would be lost. */
function useHydrated(): boolean {
  return useSyncExternalStore(
    noSubscribe,
    () => true,
    () => false,
  );
}

/**
 * Runs the "First computation" sample of Getting started with the real package: the module is imported
 * and loaded on the first run (the wasm binary resolves through the package's own
 * `new URL(…, import.meta.url)`, as on ot-site), then the same calls run on the same input. Follows the
 * header switch (live-setting.ts): runs when scrolled into view in "auto" mode unless collapsed.
 */
export default function RunExample() {
  const hydrated = useHydrated();
  const [status, setStatus] = useState<"idle" | "running" | "done" | "error">(
    "idle",
  );
  const [output, setOutput] = useState("");
  const [version, setVersion] = useState("");
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [collapsed, setCollapsed] = useState(false);
  const root = useRef<HTMLElement>(null);
  const runningRef = useRef(false);
  const hasRunRef = useRef(false);
  const cancelRef = useRef<() => void>(() => {});

  useEffect(() => {
    setCollapsed(figuresCollapsed());
  }, []);

  useEffect(() => {
    const arm = (mode: string) => {
      cancelRef.current();
      cancelRef.current =
        mode === "auto" &&
        root.current &&
        !figuresCollapsed() &&
        !hasRunRef.current
          ? whenVisible(root.current, () => void run())
          : () => {};
    };
    arm(liveMode());
    const off = onLiveMode(arm);
    return () => {
      cancelRef.current();
      off();
    };
  }, []);

  async function run() {
    if (runningRef.current) return;
    runningRef.current = true;
    hasRunRef.current = true;
    cancelRef.current();
    setStatus("running");
    setOutput("");
    setElapsedMs(null);
    try {
      const ot = await import("@topolab/ot");
      await ot.load();
      const start = performance.now();
      const x = ot.pointCloud([
        [0, 0],
        [1, 0],
        [0, 1],
      ]);
      const y = ot.pointCloud([
        [1, 1],
        [2, 0],
        [0, 2],
      ]);
      const a = [1 / 3, 1 / 3, 1 / 3];
      const b = [1 / 3, 1 / 3, 1 / 3];
      const M = ot.pairwiseCost(x, y);
      const exact = ot.emd(a, b, M);
      const certificate = ot.emdVerify(a, b, M, exact);
      const soft = ot.sinkhorn(a, b, M, { reg: 0.1 });
      const ms = performance.now() - start;
      const ver = ot.version();
      setVersion(ver);
      setElapsedMs(ms);
      setOutput(
        [
          `version          ${ver}`,
          `emd cost         ${exact.cost.toFixed(6)}`,
          `emd pivots       ${exact.pivots}`,
          `emdVerify        ok: ${certificate.ok}`,
          `sinkhorn cost    ${soft.cost.toFixed(4)}`,
          `marginal error   ${soft.marginalError.toExponential(2)}`,
          `iterations       ${soft.iterations}`,
          `converged        ${soft.converged}`,
        ].join("\n"),
      );
      setStatus("done");
    } catch (error) {
      setOutput(error instanceof Error ? error.message : String(error));
      setStatus("error");
    } finally {
      runningRef.current = false;
    }
  }

  const label =
    status === "running"
      ? STRINGS.running
      : status === "done"
        ? STRINGS.runAgain
        : status === "error"
          ? STRINGS.tryAgain
          : STRINGS.run;
  const message =
    status === "running"
      ? STRINGS.statusRunning
      : status === "done" && elapsedMs !== null
        ? STRINGS.statusDone(elapsedMs)
        : status === "error"
          ? STRINGS.statusError
          : STRINGS.statusIdle;

  return (
    <section
      id="run-example"
      aria-label={STRINGS.regionLabel}
      className="not-content run-example"
      ref={root}
    >
      <div className="run-example__bar-top">
        <span>
          {STRINGS.headerPrefix}{" "}
          <span className="run-example__id">{STRINGS.headerFn}</span>
        </span>
        <span className="run-example__right">
          <span className="run-example__id">
            {version ? `${STRINGS.pkgName} ${version}` : STRINGS.pkgName}
          </span>
          <button
            type="button"
            className="run-example__toggle"
            aria-expanded={!collapsed}
            aria-label={collapsed ? STRINGS.showLabel : STRINGS.hideLabel}
            title={collapsed ? STRINGS.showLabel : STRINGS.hideLabel}
            onClick={() => {
              const next = !collapsed;
              setCollapsed(next);
              setFiguresCollapsed(next);
              if (next) {
                cancelRef.current();
              } else if (!hasRunRef.current && liveMode() === "auto") {
                void run();
              }
            }}
          >
            <svg
              viewBox="0 0 24 24"
              aria-hidden="true"
              style={{
                width: 18,
                height: 18,
                fill: "none",
                stroke: "currentColor",
                strokeWidth: 2,
                strokeLinecap: "round",
                strokeLinejoin: "round",
              }}
            >
              <rect width="18" height="18" x="3" y="3" rx="2" />
              <path d="M8 12h8" />
              {collapsed ? <path d="M12 8v8" /> : null}
            </svg>
          </button>
        </span>
      </div>
      <div className="run-example__body" hidden={collapsed}>
        <div className="run-example__row">
          <button
            type="button"
            disabled={!hydrated || status === "running"}
            onClick={run}
            className="run-example__button"
          >
            {label}
          </button>
          <a href="https://topolab.ai/ot/play" className="run-example__link">
            {STRINGS.exploreLink}
          </a>
        </div>
        <p className="run-example__status" role="status">
          {message}
        </p>
        {output ? (
          <pre
            data-testid="run-example-output"
            className={
              status === "error"
                ? "run-example__output run-example__output--error"
                : "run-example__output"
            }
            tabIndex={0}
            role={status === "error" ? "alert" : "region"}
            aria-label={STRINGS.outputLabel}
          >
            <code>{output}</code>
          </pre>
        ) : null}
      </div>
    </section>
  );
}
