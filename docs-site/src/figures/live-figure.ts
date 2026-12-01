/**
 * Pure helpers shared by every live figure (LiveFigure.tsx and the figures in this folder): the run states,
 * their status lines and the rule for running on view. No DOM, no package.
 */

export type FigureStatus = "idle" | "running" | "done" | "error";

export const FIGURE_STRINGS = {
  /** Header kicker before the package function names. */
  headerPrefix: "live:",
  /** The Hide/Show button's name and tooltip. */
  hide: "Hide figure",
  show: "Show figure",
  /** Status line before the first computation. */
  idle: "The first computation loads the WebAssembly module; the browser keeps it for every page.",
  /** Status line while the module loads or a computation runs. */
  running: "Computing…",
  /** Prefix of the readout values before the first computation. */
  pending: "—",
} as const;

/** "Computed in this browser in 1.23 ms": two decimals below 1 ms, one above. */
export function formatMs(ms: number): string {
  return `Computed in this browser in ${ms < 1 ? ms.toFixed(2) : ms.toFixed(1)} ms.`;
}

/** The status line of a run state; `ms` is the last computation's time, `error` the last error's message. */
export function statusText(status: FigureStatus, ms: number | null, error = ""): string {
  if (status === "running") return FIGURE_STRINGS.running;
  if (status === "done" && ms !== null) return formatMs(ms);
  if (status === "error") return error;
  return FIGURE_STRINGS.idle;
}

/** The compute button's label for a run state, from the figure's own three labels. */
export function computeLabel(
  status: FigureStatus,
  labels: { idle: string; running: string; done: string },
): string {
  if (status === "running") return labels.running;
  if (status === "done" || status === "error") return labels.done;
  return labels.idle;
}

/** A figure runs on view only in "auto" mode, while open and before it has loaded the module. */
export function shouldAutoRun(mode: string, collapsed: boolean, loaded: boolean): boolean {
  return mode === "auto" && !collapsed && !loaded;
}

/** An error's message, as the status line shows it. */
export function errorMessage(e: unknown): string {
  return e instanceof Error ? `${e.name}: ${e.message}` : String(e);
}
