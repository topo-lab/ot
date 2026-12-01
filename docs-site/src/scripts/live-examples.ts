/**
 * Runs the code blocks of the page in this browser. A block is runnable when the build made a module of
 * it (src/integrations/live-examples.mjs); it is found by the id of its code, which Expressive Code's copy
 * button carries (newlines as U+007F). Under each runnable block: a Run button, then what the block
 * printed, one line per console.log, and the time it took. In "auto" mode a block runs when it scrolls into
 * view; the first run loads the WebAssembly module, which the browser then keeps for every page.
 */
import registry, { type LiveExampleEntry } from "virtual:live-examples";
import { beforeLeaving, onEveryPage } from "./page-load.ts";
import {
  AUTO_RUN_SWITCH_STRINGS,
  autoRunIconMarkup,
  autoRunSwitchClassName,
  autoRunTitle,
  nextLiveMode,
} from "../components/auto-run-switch";
import "../components/auto-run-switch.css";
import {
  liveMode,
  onLiveMode,
  setLiveMode,
  whenVisible,
  type LiveMode,
} from "./live-setting";

const STRINGS = {
  run: "Run",
  runAgain: "Run again",
  running: "Running…",
  ran: (ms: number) =>
    `Ran in this browser in ${ms < 1 ? ms.toFixed(2) : ms.toFixed(1)} ms`,
  error: "Threw an error",
  empty: "(nothing printed)",
  hideOutput: "Hide output",
  showOutput: "Show output",
  outputLabel: "Output",
  needsWebGpu: "Needs WebGPU",
  webGpuUnavailable: "Needs WebGPU (not available in this browser)",
} as const;

/** Square-minus while the output shows (the button hides it), square-plus while it is hidden. */
function setToggle(toggle: HTMLButtonElement, open: boolean): void {
  const label = open ? STRINGS.hideOutput : STRINGS.showOutput;
  toggle.setAttribute("aria-expanded", String(open));
  toggle.setAttribute("aria-label", label);
  toggle.title = label;
  toggle.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M8 12h8"/>${open ? "" : '<path d="M12 8v8"/>'}</svg>`;
}

function setAutoRunSwitch(
  el: HTMLButtonElement,
  knob: HTMLSpanElement,
  checked: boolean,
): void {
  el.setAttribute("aria-checked", String(checked));
  el.title = autoRunTitle(checked);
  knob.innerHTML = autoRunIconMarkup(checked);
}

function createAutoRunSwitch(): {
  button: HTMLButtonElement;
  update: (mode: LiveMode) => void;
} {
  const button = document.createElement("button");
  button.type = "button";
  button.className = autoRunSwitchClassName("dark");
  button.setAttribute("role", "switch");
  button.setAttribute("aria-label", AUTO_RUN_SWITCH_STRINGS.label);

  const track = document.createElement("span");
  track.className = "auto-run-switch__track";
  track.setAttribute("aria-hidden", "true");

  const knob = document.createElement("span");
  knob.className = "auto-run-switch__knob";

  track.append(knob);
  button.append(track);

  const update = (mode: LiveMode) =>
    setAutoRunSwitch(button, knob, mode === "auto");
  update(liveMode());

  button.addEventListener("click", () => {
    const checked = button.getAttribute("aria-checked") === "true";
    setLiveMode(nextLiveMode(checked));
  });

  return { button, update };
}

function blockId(code: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < code.length; i++) {
    h ^= code.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}

/** A printed value as the console would show it: typed arrays as arrays, ∞ as Infinity. */
function show(v: unknown): string {
  if (ArrayBuffer.isView(v) && !(v instanceof DataView))
    return show(Array.from(v as unknown as ArrayLike<number>));
  if (Array.isArray(v)) return `[${v.map(show).join(", ")}]`;
  if (typeof v === "string") return v;
  if (typeof v === "number") return Object.is(v, -0) ? "-0" : String(v);
  if (v && typeof v === "object") {
    return `{ ${Object.entries(v)
      .map(([k, x]) => `${k}: ${typeof x === "string" ? `'${x}'` : show(x)}`)
      .join(", ")} }`;
  }
  return String(v);
}

function hasWebGpu(): boolean {
  return (
    typeof navigator !== "undefined" &&
    Boolean((navigator as Navigator & { gpu?: unknown }).gpu)
  );
}

function setUp(figure: HTMLElement, entry: LiveExampleEntry) {
  const wrapper = document.createElement("div");
  wrapper.className = "live-ex not-content";
  if (entry.gpu) wrapper.dataset.gpu = "true";

  const bar = document.createElement("div");
  bar.className = "live-ex__bar";

  const button = document.createElement("button");
  button.type = "button";
  button.className = "live-ex__run";
  button.textContent = STRINGS.run;

  const status = document.createElement("span");
  status.className = "live-ex__status";
  status.setAttribute("role", "status");
  if (entry.gpu) status.textContent = STRINGS.needsWebGpu;

  const autoRun = createAutoRunSwitch();

  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "live-ex__toggle";
  toggle.hidden = true;
  setToggle(toggle, true);

  const actions = document.createElement("span");
  actions.className = "live-ex__actions";
  actions.append(autoRun.button, toggle);

  const out = document.createElement("pre");
  out.className = "live-ex__out";
  out.hidden = true;
  out.tabIndex = 0;
  out.setAttribute("aria-label", STRINGS.outputLabel);

  bar.append(button, status, actions);
  wrapper.append(bar, out);
  figure.after(wrapper);

  toggle.addEventListener("click", () => {
    const open = toggle.getAttribute("aria-expanded") !== "true";
    setToggle(toggle, open);
    out.hidden = !open;
  });

  let running = false;
  let hasRun = false;

  async function run() {
    if (running) return;
    running = true;
    hasRun = true;
    button.disabled = true;
    status.textContent = STRINGS.running;
    const lines: string[] = [];
    try {
      const mod = await entry.load();
      const start = performance.now();
      await mod.default({
        log: (...args: unknown[]) => lines.push(args.map(show).join(" ")),
      });
      const ms = performance.now() - start;
      out.textContent = lines.join("\n") || STRINGS.empty;
      out.hidden = false;
      toggle.hidden = false;
      setToggle(toggle, true);
      out.classList.remove("live-ex__out--error");
      status.textContent = STRINGS.ran(ms);
      button.textContent = STRINGS.runAgain;
    } catch (e) {
      const message = String(
        e instanceof Error ? `${e.name}: ${e.message}` : e,
      );
      const webGpuMissing =
        entry.gpu && (!hasWebGpu() || /WebGPU/i.test(message));
      out.textContent = message;
      out.hidden = false;
      toggle.hidden = false;
      setToggle(toggle, true);
      if (webGpuMissing) {
        out.classList.remove("live-ex__out--error");
        status.textContent = STRINGS.webGpuUnavailable;
        button.textContent = STRINGS.runAgain;
      } else {
        out.classList.add("live-ex__out--error");
        status.textContent = STRINGS.error;
      }
    } finally {
      running = false;
      button.disabled = false;
    }
  }

  button.addEventListener("click", run);
  let cancel = liveMode() === "auto" ? whenVisible(figure, run) : () => {};
  const stop = onLiveMode((mode) => {
    autoRun.update(mode);
    cancel();
    cancel = mode === "auto" && !hasRun ? whenVisible(figure, run) : () => {};
  });
  // The page is replaced: its blocks no longer listen or wait to run.
  beforeLeaving(() => {
    stop();
    cancel();
  });
}

onEveryPage("live-examples", () => {
  for (const copy of document.querySelectorAll<HTMLButtonElement>(
    ".expressive-code .copy button[data-code]",
  )) {
    const code = copy.dataset.code!.replace(/\u007f/g, "\n");
    const entry = registry[blockId(code)];
    const figure = copy.closest<HTMLElement>(".expressive-code");
    if (entry && figure && !figure.closest(".not-runnable"))
      setUp(figure, entry);
  }
});
