/**
 * Unit tests of the pure helpers for the auto-run switch (src/components/auto-run-switch.ts).
 * Run by `npm run test:unit`.
 */
import { describe, test } from "node:test";
import assert from "node:assert/strict";
import {
  AUTO_RUN_PAUSE_RECTS,
  AUTO_RUN_PLAY_PATH,
  AUTO_RUN_SWITCH_STRINGS,
  autoRunIconMarkup,
  autoRunSwitchClassName,
  autoRunTitle,
  nextLiveMode,
} from "../../src/components/auto-run-switch.ts";

describe("auto-run switch pure helpers", () => {
  test("autoRunTitle formats the on and off tooltips", () => {
    assert.equal(autoRunTitle(true), "Run examples automatically: on");
    assert.equal(autoRunTitle(false), "Run examples automatically: off");
    assert.equal(autoRunTitle(true), AUTO_RUN_SWITCH_STRINGS.titleOn);
    assert.equal(autoRunTitle(false), AUTO_RUN_SWITCH_STRINGS.titleOff);
  });

  test("nextLiveMode flips between auto and manual", () => {
    assert.equal(nextLiveMode(true), "manual");
    assert.equal(nextLiveMode(false), "auto");
  });

  test("autoRunSwitchClassName selects light and dark classes", () => {
    assert.equal(autoRunSwitchClassName("light"), "auto-run-switch");
    assert.equal(
      autoRunSwitchClassName("dark"),
      "auto-run-switch auto-run-switch--dark",
    );
  });

  test("autoRunIconMarkup renders Lucide play when on and pause when off", () => {
    const onMarkup = autoRunIconMarkup(true);
    assert.ok(onMarkup.includes('viewBox="0 0 24 24"'));
    assert.ok(onMarkup.includes('width="11" height="11"'));
    assert.ok(onMarkup.includes('stroke-width="3"'));
    assert.ok(onMarkup.includes(`d="${AUTO_RUN_PLAY_PATH}"`));
    assert.ok(!onMarkup.includes("<rect"));

    const offMarkup = autoRunIconMarkup(false);
    assert.ok(offMarkup.includes('viewBox="0 0 24 24"'));
    assert.ok(offMarkup.includes('width="11" height="11"'));
    assert.ok(offMarkup.includes('stroke-width="3"'));
    assert.ok(!offMarkup.includes("<path"));
    for (const r of AUTO_RUN_PAUSE_RECTS) {
      assert.ok(
        offMarkup.includes(
          `<rect x="${r.x}" y="${r.y}" width="${r.width}" height="${r.height}" rx="${r.rx}"/>`,
        ),
      );
    }
  });
});
