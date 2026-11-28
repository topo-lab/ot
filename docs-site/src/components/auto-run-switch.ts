/**
 * Pure helpers and shared icon/label definitions for the auto-run switch
 * (AutoRunSwitch.tsx on figures, live-examples.ts on runnable code blocks).
 */
import type { LiveMode } from "../scripts/live-setting";

export type AutoRunSwitchVariant = "light" | "dark";

export const AUTO_RUN_SWITCH_STRINGS = {
  label: "Run examples automatically",
  titleOn: "Run examples automatically: on",
  titleOff: "Run examples automatically: off",
} as const;

export const AUTO_RUN_PLAY_PATH =
  "M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 20z";

export const AUTO_RUN_PAUSE_RECTS = [
  { x: 14, y: 3, width: 5, height: 18, rx: 1 },
  { x: 5, y: 3, width: 5, height: 18, rx: 1 },
] as const;

export function autoRunTitle(checked: boolean): string {
  return checked
    ? AUTO_RUN_SWITCH_STRINGS.titleOn
    : AUTO_RUN_SWITCH_STRINGS.titleOff;
}

export function nextLiveMode(checked: boolean): LiveMode {
  return checked ? "manual" : "auto";
}

export function autoRunSwitchClassName(variant: AutoRunSwitchVariant): string {
  return variant === "dark"
    ? "auto-run-switch auto-run-switch--dark"
    : "auto-run-switch";
}

export function autoRunIconMarkup(checked: boolean): string {
  const inner = checked
    ? `<path d="${AUTO_RUN_PLAY_PATH}"/>`
    : AUTO_RUN_PAUSE_RECTS.map(
        (r) =>
          `<rect x="${r.x}" y="${r.y}" width="${r.width}" height="${r.height}" rx="${r.rx}"/>`,
      ).join("");
  return `<svg class="auto-run-switch__icon" viewBox="0 0 24 24" aria-hidden="true" width="11" height="11" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">${inner}</svg>`;
}
