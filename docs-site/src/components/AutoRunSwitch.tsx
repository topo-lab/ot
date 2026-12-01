import { useEffect, useState } from "react";
import { liveMode, onLiveMode, setLiveMode } from "../scripts/live-setting";
import {
  AUTO_RUN_PAUSE_RECTS,
  AUTO_RUN_PLAY_PATH,
  AUTO_RUN_SWITCH_STRINGS,
  autoRunSwitchClassName,
  autoRunTitle,
  nextLiveMode,
  type AutoRunSwitchVariant,
} from "./auto-run-switch";
import "./auto-run-switch.css";

export interface AutoRunSwitchProps {
  variant?: AutoRunSwitchVariant;
}

/**
 * Global auto-run toggle placed immediately before the Hide/Show control on every live figure.
 * The server renders it on; after hydration it reads liveMode(), subscribes with onLiveMode(),
 * and updates every switch on the site (and in other tabs) through setLiveMode().
 */
export default function AutoRunSwitch({
  variant = "light",
}: AutoRunSwitchProps) {
  const [checked, setChecked] = useState(true);
  // True once this island has hydrated: React attaches its event listeners before effects run, so a test
  // waiting for data-ready="true" knows the figure's controls now respond.
  const [ready, setReady] = useState(false);

  useEffect(() => {
    setChecked(liveMode() === "auto");
    setReady(true);
    return onLiveMode((mode) => setChecked(mode === "auto"));
  }, []);

  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={AUTO_RUN_SWITCH_STRINGS.label}
      title={autoRunTitle(checked)}
      className={autoRunSwitchClassName(variant)}
      data-auto-run=""
      data-ready={ready ? "true" : undefined}
      onClick={() => setLiveMode(nextLiveMode(checked))}
    >
      <span className="auto-run-switch__track" aria-hidden="true">
        <span className="auto-run-switch__knob">
          <svg
            className="auto-run-switch__icon"
            viewBox="0 0 24 24"
            aria-hidden="true"
            width="11"
            height="11"
            fill="none"
            stroke="currentColor"
            strokeWidth={3}
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            {checked ? (
              <path d={AUTO_RUN_PLAY_PATH} />
            ) : (
              AUTO_RUN_PAUSE_RECTS.map((rect, i) => (
                <rect
                  key={i}
                  x={rect.x}
                  y={rect.y}
                  width={rect.width}
                  height={rect.height}
                  rx={rect.rx}
                />
              ))
            )}
          </svg>
        </span>
      </span>
    </button>
  );
}
