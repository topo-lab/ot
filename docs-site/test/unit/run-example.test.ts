/**
 * Unit tests of the Getting started live example's pure helpers (src/components/run-example.ts).
 * Run by `npm run test:unit`.
 */
import { describe, test } from "node:test";
import assert from "node:assert/strict";
import {
  EXAMPLE_A,
  EXAMPLE_B,
  EXAMPLE_SINKHORN_REG,
  EXAMPLE_X,
  EXAMPLE_Y,
  RUN_EXAMPLE_STRINGS,
  buttonLabel,
  formatElapsedMs,
  formatErrorMessage,
  formatExampleOutput,
  headerPackageLabel,
  shouldAutoRun,
  statusMessage,
} from "../../src/components/run-example.ts";

describe("Getting started example input constants", () => {
  test("defines three 2-D points on each side with uniform probability weights", () => {
    assert.equal(EXAMPLE_X.length, 3);
    assert.equal(EXAMPLE_Y.length, 3);
    for (const p of [...EXAMPLE_X, ...EXAMPLE_Y]) assert.equal(p.length, 2);
    assert.equal(EXAMPLE_A.length, 3);
    assert.equal(EXAMPLE_B.length, 3);
    const sumA = EXAMPLE_A.reduce((s, v) => s + v, 0);
    const sumB = EXAMPLE_B.reduce((s, v) => s + v, 0);
    assert.ok(Math.abs(sumA - 1) < 1e-15);
    assert.ok(Math.abs(sumB - 1) < 1e-15);
    assert.equal(EXAMPLE_SINKHORN_REG, 0.1);
  });
});

describe("formatElapsedMs", () => {
  test("uses two decimals below 1 ms and one decimal at or above 1 ms", () => {
    assert.equal(formatElapsedMs(0), "Ran in this browser in 0.00 ms");
    assert.equal(formatElapsedMs(0.056), "Ran in this browser in 0.06 ms");
    assert.equal(formatElapsedMs(0.994), "Ran in this browser in 0.99 ms");
    assert.equal(formatElapsedMs(1), "Ran in this browser in 1.0 ms");
    assert.equal(formatElapsedMs(12.34), "Ran in this browser in 12.3 ms");
  });
});

describe("formatExampleOutput", () => {
  test("formats the eight aligned lines of the Getting started example", () => {
    const out = formatExampleOutput({
      version: "0.2.0",
      exact: { cost: 4 / 3, pivots: 0 },
      certificate: { ok: true },
      soft: {
        cost: 1.3334123,
        marginalError: 1.234e-10,
        iterations: 18,
        converged: true,
      },
    });
    assert.equal(
      out,
      [
        "version          0.2.0",
        "emd cost         1.333333",
        "emd pivots       0",
        "emdVerify        ok: true",
        "sinkhorn cost    1.3334",
        "marginal error   1.23e-10",
        "iterations       18",
        "converged        true",
      ].join("\n"),
    );
  });

  test("handles non-zero pivots and false booleans cleanly", () => {
    const out = formatExampleOutput({
      version: "0.0.0",
      exact: { cost: 0, pivots: 7 },
      certificate: { ok: false },
      soft: {
        cost: 0,
        marginalError: 0,
        iterations: 0,
        converged: false,
      },
    });
    const lines = out.split("\n");
    assert.equal(lines.length, 8);
    assert.equal(lines[1], "emd cost         0.000000");
    assert.equal(lines[2], "emd pivots       7");
    assert.equal(lines[3], "emdVerify        ok: false");
    assert.equal(lines[4], "sinkhorn cost    0.0000");
    assert.equal(lines[5], "marginal error   0.00e+0");
    assert.equal(lines[6], "iterations       0");
    assert.equal(lines[7], "converged        false");
  });
});

describe("buttonLabel and statusMessage", () => {
  test("maps every RunStatus to its button label", () => {
    assert.equal(buttonLabel("idle"), RUN_EXAMPLE_STRINGS.run);
    assert.equal(buttonLabel("running"), RUN_EXAMPLE_STRINGS.running);
    assert.equal(buttonLabel("done"), RUN_EXAMPLE_STRINGS.runAgain);
    assert.equal(buttonLabel("error"), RUN_EXAMPLE_STRINGS.tryAgain);
  });

  test("maps every RunStatus and elapsedMs combination to its status message", () => {
    assert.equal(statusMessage("idle", null), RUN_EXAMPLE_STRINGS.statusIdle);
    assert.equal(statusMessage("idle", 2.5), RUN_EXAMPLE_STRINGS.statusIdle);
    assert.equal(statusMessage("running", null), RUN_EXAMPLE_STRINGS.statusRunning);
    assert.equal(statusMessage("done", 0.42), "Ran in this browser in 0.42 ms");
    assert.equal(statusMessage("done", 3.5), "Ran in this browser in 3.5 ms");
    assert.equal(statusMessage("done", null), RUN_EXAMPLE_STRINGS.statusIdle);
    assert.equal(statusMessage("error", null), RUN_EXAMPLE_STRINGS.statusError);
  });
});

describe("formatErrorMessage, headerPackageLabel and shouldAutoRun", () => {
  test("formatErrorMessage extracts Error.message and stringifies non-Error throws", () => {
    assert.equal(formatErrorMessage(new RangeError("bad reg")), "bad reg");
    assert.equal(formatErrorMessage("plain string"), "plain string");
    assert.equal(formatErrorMessage(404), "404");
    assert.equal(formatErrorMessage(null), "null");
  });

  test("headerPackageLabel appends version only once known", () => {
    assert.equal(headerPackageLabel(""), "@topolab/ot");
    assert.equal(headerPackageLabel("0.2.0"), "@topolab/ot 0.2.0");
  });

  test("shouldAutoRun is true only in auto mode when expanded and not yet run", () => {
    assert.equal(shouldAutoRun("auto", false, false), true);
    assert.equal(shouldAutoRun("manual", false, false), false);
    assert.equal(shouldAutoRun("auto", true, false), false);
    assert.equal(shouldAutoRun("auto", false, true), false);
    assert.equal(shouldAutoRun("auto", true, true), false);
    assert.equal(shouldAutoRun("unknown", false, false), false);
  });
});
