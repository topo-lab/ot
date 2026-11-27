/**
 * Pure data and formatting helpers for the Getting started live example (RunExample.tsx).
 * Shared with the unit and integration tests so the component and its tests use the exact same input
 * and output format.
 */

export type RunStatus = "idle" | "running" | "done" | "error";

export const EXAMPLE_X: [number, number][] = [
  [0, 0],
  [1, 0],
  [0, 1],
];

export const EXAMPLE_Y: [number, number][] = [
  [1, 1],
  [2, 0],
  [0, 2],
];

export const EXAMPLE_A: number[] = [1 / 3, 1 / 3, 1 / 3];
export const EXAMPLE_B: number[] = [1 / 3, 1 / 3, 1 / 3];
export const EXAMPLE_SINKHORN_REG = 0.1;

export const RUN_EXAMPLE_STRINGS = {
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
  statusError: "Threw an error",
  statusIdle: "Loads the WebAssembly module on the first run.",
  exploreLink: "Explore with your own points",
  outputLabel: "Example output",
} as const;

export interface ExampleOutputValues {
  version: string;
  exact: { cost: number; pivots: number };
  certificate: { ok: boolean };
  soft: {
    cost: number;
    marginalError: number;
    iterations: number;
    converged: boolean;
  };
}

export function formatElapsedMs(ms: number): string {
  return `Ran in this browser in ${ms < 1 ? ms.toFixed(2) : ms.toFixed(1)} ms`;
}

export function formatExampleOutput(values: ExampleOutputValues): string {
  return [
    `version          ${values.version}`,
    `emd cost         ${values.exact.cost.toFixed(6)}`,
    `emd pivots       ${values.exact.pivots}`,
    `emdVerify        ok: ${values.certificate.ok}`,
    `sinkhorn cost    ${values.soft.cost.toFixed(4)}`,
    `marginal error   ${values.soft.marginalError.toExponential(2)}`,
    `iterations       ${values.soft.iterations}`,
    `converged        ${values.soft.converged}`,
  ].join("\n");
}

export function buttonLabel(status: RunStatus): string {
  switch (status) {
    case "running":
      return RUN_EXAMPLE_STRINGS.running;
    case "done":
      return RUN_EXAMPLE_STRINGS.runAgain;
    case "error":
      return RUN_EXAMPLE_STRINGS.tryAgain;
    case "idle":
      return RUN_EXAMPLE_STRINGS.run;
  }
}

export function statusMessage(
  status: RunStatus,
  elapsedMs: number | null,
): string {
  if (status === "running") return RUN_EXAMPLE_STRINGS.statusRunning;
  if (status === "done" && elapsedMs !== null)
    return formatElapsedMs(elapsedMs);
  if (status === "error") return RUN_EXAMPLE_STRINGS.statusError;
  return RUN_EXAMPLE_STRINGS.statusIdle;
}

export function formatErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function headerPackageLabel(version: string): string {
  return version
    ? `${RUN_EXAMPLE_STRINGS.pkgName} ${version}`
    : RUN_EXAMPLE_STRINGS.pkgName;
}

export function shouldAutoRun(
  mode: string,
  collapsed: boolean,
  hasRun: boolean,
): boolean {
  return mode === "auto" && !collapsed && !hasRun;
}
