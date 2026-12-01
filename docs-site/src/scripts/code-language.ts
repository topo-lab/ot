/**
 * The reader's code language: JavaScript, Python, Rust, or all three. The page shows the code of every
 * `<Tabs syncKey="language">` block, the language columns of the API reference's tables and the
 * table of contents in that language; "all" shows every panel of a block, stacked and labelled.
 *
 * Where the choice lives:
 *   - `<html data-lang>`, which the CSS reads (src/styles/code-language.css);
 *   - localStorage `topolab-docs:language`, across pages and visits, and Starlight's own synced-tabs key,
 *     so that Starlight's restore script picks the same panel;
 *   - the `?lang=` query, which sets it when a link carries one.
 *
 * Before the first paint, an inline script in Head.astro reads the query or the stored value and sets
 * `data-lang`, and one in Footer.astro selects the panels and marks the table of contents. This module
 * handles what follows: the select in the header (LanguageSelect.astro) and a click on a tab of a block.
 */

export const LANGUAGES = ["javascript", "python", "rust", "all"] as const;
export type Language = (typeof LANGUAGES)[number];

export const STORAGE_KEY = "topolab-docs:language";
/** Starlight's key for `<Tabs syncKey="language">` (its Tabs.astro), which holds a tab's label. */
export const STARLIGHT_KEY = "starlight-synced-tabs__language";

export const LABELS: Record<Exclude<Language, "all">, string> = {
  javascript: "JavaScript",
  python: "Python",
  rust: "Rust",
};

/** The language a `?lang=` value or a stored value names, or null. */
export function parseLanguage(value: string | null | undefined): Language | null {
  const v = (value ?? "").trim().toLowerCase();
  if (v === "js" || v === "javascript" || v === "typescript" || v === "ts") return "javascript";
  if (v === "py" || v === "python") return "python";
  if (v === "rs" || v === "rust") return "rust";
  if (v === "all") return "all";
  return null;
}

/** The language of a tab's label ("Python" → "python"), or null. */
export function languageOfLabel(label: string | null | undefined): Language | null {
  const l = (label ?? "").trim();
  const hit = (Object.keys(LABELS) as (keyof typeof LABELS)[]).find((k) => LABELS[k] === l);
  return hit ?? null;
}

/** The URL with its `lang` query set to `lang`, when it already has one; otherwise null (left alone). */
export function urlWithLanguage(href: string, lang: Language): string | null {
  const url = new URL(href);
  if (!url.searchParams.has("lang") || url.searchParams.get("lang") === lang) return null;
  url.searchParams.set("lang", lang);
  return url.toString();
}

type StarlightTabs = HTMLElement & {
  switchTab?: (tab: HTMLAnchorElement, index: number, shouldSync?: boolean) => void;
};

function current(): Language {
  return parseLanguage(document.documentElement.dataset.lang) ?? "javascript";
}

function store(lang: Language): void {
  try {
    localStorage.setItem(STORAGE_KEY, lang);
    if (lang !== "all") localStorage.setItem(STARLIGHT_KEY, LABELS[lang]);
  } catch {
    // Storage can be unavailable (a private window, blocked site data); the choice then lasts for the page.
  }
}

/** Select the panel of `lang` in every language block of the page (nothing to select for "all"). */
function selectPanels(lang: Language): void {
  if (lang === "all") return;
  for (const block of document.querySelectorAll<StarlightTabs>('starlight-tabs[data-sync-key="language"]')) {
    const tabs = [...block.querySelectorAll<HTMLAnchorElement>('[role="tab"]')];
    const index = tabs.findIndex((t) => t.textContent?.trim() === LABELS[lang]);
    const tab = tabs[index];
    if (!tab || tab.getAttribute("aria-selected") === "true") continue;
    if (typeof block.switchTab === "function") block.switchTab(tab, index, false);
  }
}

function showInSelects(lang: Language): void {
  for (const select of document.querySelectorAll<HTMLSelectElement>("code-language-select select")) {
    select.value = lang;
  }
}

/** Make `lang` the page's language and remember it. */
export function setLanguage(lang: Language): void {
  document.documentElement.dataset.lang = lang;
  store(lang);
  selectPanels(lang);
  showInSelects(lang);
  const next = urlWithLanguage(location.href, lang);
  if (next) history.replaceState(history.state, "", next);
}

function init(): void {
  showInSelects(current());
  document.addEventListener("change", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLSelectElement) || !target.closest("code-language-select")) return;
    const lang = parseLanguage(target.value);
    if (lang) setLanguage(lang);
  });
  // A tab of a block: Starlight has switched it and the page's other blocks; follow its choice.
  const followTab = (event: Event) => {
    const tab = event.target instanceof Element ? event.target.closest('[role="tab"]') : null;
    const block = tab?.closest('starlight-tabs[data-sync-key="language"]');
    if (!block) return;
    const selected = block.querySelector('[role="tab"][aria-selected="true"]');
    const lang = languageOfLabel(selected?.textContent);
    if (lang && lang !== current()) setLanguage(lang);
  };
  document.addEventListener("click", followTab);
  document.addEventListener("keydown", followTab);
}

if (typeof document !== "undefined") init();
