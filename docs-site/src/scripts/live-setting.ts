/**
 * The reader's choice for the live examples, shared by the auto-run switches, the code blocks and the figures:
 * "auto" runs each example when it scrolls into view, "manual" only on its Run button. Stored in
 * localStorage; the default is "auto", or "manual" when the browser asks to save data.
 */
export type LiveMode = "auto" | "manual";

const KEY = "topolab-docs:live-examples";
const EVENT = "topolab-live-examples";

export function liveMode(): LiveMode {
  try {
    const v = localStorage.getItem(KEY);
    if (v === "auto" || v === "manual") return v;
  } catch {
    // Storage blocked: fall through to the default.
  }
  const saveData = (
    navigator as Navigator & { connection?: { saveData?: boolean } }
  ).connection?.saveData;
  return saveData ? "manual" : "auto";
}

export function setLiveMode(mode: LiveMode): void {
  try {
    localStorage.setItem(KEY, mode);
  } catch {
    // Storage blocked: the choice lasts for this page only.
  }
  window.dispatchEvent(new CustomEvent(EVENT, { detail: mode }));
}

/** Calls `fn` with the new mode whenever it changes, in this tab or another. Returns the unsubscribe. */
export function onLiveMode(fn: (mode: LiveMode) => void): () => void {
  const local = (e: Event) => fn((e as CustomEvent<LiveMode>).detail);
  const other = (e: StorageEvent) => {
    if (e.key === KEY) fn(liveMode());
  };
  window.addEventListener(EVENT, local);
  window.addEventListener("storage", other);
  return () => {
    window.removeEventListener(EVENT, local);
    window.removeEventListener("storage", other);
  };
}

/** Calls `fn` once `el` is in view and the browser is idle; returns the cancel. */
export function whenVisible(el: Element, fn: () => void): () => void {
  let done = false;
  const io = new IntersectionObserver(
    (entries) => {
      if (done || !entries.some((e) => e.isIntersecting)) return;
      done = true;
      io.disconnect();
      const idle = (
        window as Window & { requestIdleCallback?: (cb: () => void) => number }
      ).requestIdleCallback;
      if (idle) idle(fn);
      else setTimeout(fn, 50);
    },
    { rootMargin: "200px 0px" },
  );
  io.observe(el);
  return () => {
    done = true;
    io.disconnect();
  };
}

const COLLAPSED_KEY = "topolab-docs:live-figures-collapsed";

/**
 * Whether live figures start collapsed. Each figure has its own Hide/Show button; the last choice is kept
 * and becomes how figures open on the next page. A collapsed figure computes nothing.
 */
export function figuresCollapsed(): boolean {
  try {
    return localStorage.getItem(COLLAPSED_KEY) === "1";
  } catch {
    return false;
  }
}

export function setFiguresCollapsed(collapsed: boolean): void {
  try {
    localStorage.setItem(COLLAPSED_KEY, collapsed ? "1" : "0");
  } catch {
    // Storage blocked: the choice lasts for this figure only.
  }
}
