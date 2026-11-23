import { useState } from "react";

/**
 * Runs the "First computation" sample of Getting started with the real package: the module is imported
 * and loaded on the first click (the wasm binary resolves through the package's own
 * `new URL(…, import.meta.url)`, as on ot-site), then the same calls run on the same input.
 */
export default function RunExample() {
  const [status, setStatus] = useState<"idle" | "running" | "done" | "error">("idle");
  const [output, setOutput] = useState("");

  async function run() {
    setStatus("running");
    setOutput("");
    try {
      const ot = await import("@topolab/ot");
      await ot.load();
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
      setOutput(
        [
          `version          ${ot.version()}`,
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
    }
  }

  const label =
    status === "running" ? "Running…" : status === "done" ? "Run again" : status === "error" ? "Try again" : "Run example";
  const message =
    status === "running"
      ? "Loading the module and computing…"
      : status === "done"
        ? "Example complete. Output:"
        : status === "error"
          ? "The example could not run."
          : "";

  return (
    <section id="run-example" aria-label="Run the example" className="not-content run-example">
      <div className="run-example__row">
        <button type="button" disabled={status === "running"} onClick={run} className="run-example__button">
          {label}
        </button>
        <a href="https://topolab.ai/ot/play" className="run-example__link">
          Explore with your own points
        </a>
      </div>
      <p className={status === "idle" ? "sr-only" : "run-example__status"} role="status">
        {message}
      </p>
      {output ? (
        <pre
          data-testid="run-example-output"
          className="run-example__output"
          tabIndex={0}
          role={status === "error" ? "alert" : "region"}
          aria-label="Example output"
        >
          <code>{output}</code>
        </pre>
      ) : null}
      <style>{`
        .run-example { margin-top: 1.5rem; padding: 1.25rem; border: 0.5px solid var(--border); border-radius: var(--radius); }
        .run-example__row { display: flex; flex-wrap: wrap; align-items: center; gap: 1rem; }
        .run-example__button { min-height: 2.75rem; padding: 0 1rem; border: 0; border-radius: var(--radius);
          background: var(--primary); color: var(--primary-foreground); font: inherit; cursor: pointer; transition: background-color .15s; }
        .run-example__button:hover { background: color-mix(in oklab, var(--primary) 86%, var(--foreground)); }
        .run-example__button:disabled { cursor: wait; opacity: .6; }
        .run-example__button:focus-visible { outline: 2px solid var(--primary); outline-offset: 3px; }
        .run-example__link { color: var(--foreground); text-underline-offset: 4px; }
        .run-example__status { margin: .75rem 0 0; color: var(--muted-foreground); }
        .run-example__output { margin: .75rem 0 0; padding: 1rem; overflow-x: auto; background: var(--muted);
          border-radius: var(--radius); font-family: var(--font-mono); font-size: var(--text-label); color: var(--foreground); }
      `}</style>
    </section>
  );
}
