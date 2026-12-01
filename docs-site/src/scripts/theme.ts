/**
 * The theme switch (ThemeToggle.astro), as web-ui's useThemeMode (v0.4.5) without React. The reader's choice is
 * localStorage "topolab-theme": "light", "dark", or absent for the system setting. Pressing the switch makes the
 * other theme the choice. The page follows the system while there is no choice, and a choice made in another tab.
 * ThemeProvider.astro has applied the theme before the first paint; this keeps it, and every switch, current.
 */
import { onEveryPage } from "./page-load.ts";
type Mode = "light" | "dark";
type Choice = Mode | "system";

const KEY = "topolab-theme";
const LABEL: Record<Mode, string> = { light: "Switch to dark theme", dark: "Switch to light theme" };
/** The browser bar: the ground of each theme (slate-1 light, night). */
const GROUND: Record<Mode, string> = { light: "#fcfcfd", dark: "#111113" };

/** A choice the browser refused to store holds for this page. */
let unsaved: Choice | null = null;

function system(): MediaQueryList | null {
  try {
    return matchMedia("(prefers-color-scheme: dark)");
  } catch {
    return null;
  }
}
const query = system();

function choice(): Choice {
  if (unsaved) return unsaved;
  try {
    const value = localStorage.getItem(KEY);
    return value === "light" || value === "dark" ? value : "system";
  } catch {
    return "system";
  }
}

export function themeMode(): Mode {
  const chosen = choice();
  if (chosen !== "system") return chosen;
  return query?.matches ? "dark" : "light";
}

/** Puts the theme on the document, and on every switch its label. */
function apply() {
  const mode = themeMode();
  const root = document.documentElement;
  root.classList.toggle("dark", mode === "dark");
  root.dataset.theme = mode;
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", GROUND[mode]);
  for (const button of document.querySelectorAll<HTMLButtonElement>("[data-theme-toggle]")) {
    button.setAttribute("aria-label", LABEL[mode]);
    button.title = LABEL[mode];
    button.dataset.themeMode = mode;
  }
}

export function setThemeChoice(next: Choice) {
  try {
    if (next === "system") localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, next);
    unsaved = null;
  } catch {
    unsaved = next;
  }
  apply();
}

onEveryPage("theme", () => {
  for (const button of document.querySelectorAll<HTMLButtonElement>("[data-theme-toggle]"))
    button.addEventListener("click", () => setThemeChoice(themeMode() === "dark" ? "light" : "dark"));
  apply();
});

// A page change puts the new page's <html> attributes on the document: the theme goes back on before it paints.
document.addEventListener("astro:after-swap", apply);

// The system setting changed: it decides while there is no choice.
query?.addEventListener?.("change", apply);

// Another tab changed the choice, or cleared the site's storage.
window.addEventListener("storage", (event) => {
  if (event.key !== null && event.key !== KEY) return;
  unsaved = null;
  apply();
});

apply();
