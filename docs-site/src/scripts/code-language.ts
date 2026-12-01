/**
 * The reader's code language: TypeScript, Python or Rust. The page shows the code of every
 * `<Tabs syncKey="language">` block, the API reference (each entry written in each language on its own, one
 * `.lang-text` block per language) and the table of contents in that language.
 *
 * Where the choice lives:
 *   - `<html data-lang>`, which the CSS reads (src/styles/code-language.css);
 *   - localStorage `topolab-docs:language`, across pages and visits, and Starlight's own synced-tabs key,
 *     so that Starlight's restore script picks the same panel;
 *   - the `?lang=` query, which sets it when a link carries one.
 *
 * Before the first paint, an inline script in Head.astro reads the query or the stored value and sets
 * `data-lang`, and one in Footer.astro selects the panels and marks the table of contents. This module
 * handles what follows: the language switch in the header and the mobile menu (LanguageSwitch.astro, which
 * asks with the `topolab-docs:language` event and shows whatever `data-lang` holds), a click on a tab of a
 * block, and a link to an API reference anchor that the language shown does not have: an entry has one heading
 * per language, each with the name in that language as its anchor, so a link to another language's name (or to
 * an entry the language does not have, or to an earlier lowercased anchor) lands on the entry's heading in the
 * language shown, or on its group, which says why the language lacks it.
 */

import { onEveryPage } from "./page-load.ts";

export const LANGUAGES = ["typescript", "python", "rust"] as const;
export type Language = (typeof LANGUAGES)[number];

export const STORAGE_KEY = "topolab-docs:language";
/** Starlight's key for `<Tabs syncKey="language">` (its Tabs.astro), which holds a tab's label. */
export const STARLIGHT_KEY = "starlight-synced-tabs__language";

export const LABELS: Record<Language, string> = {
  typescript: "TypeScript",
  python: "Python",
  rust: "Rust",
};

/**
 * The language a `?lang=` value or a stored value names, or null: javascript and js (the earlier name) and all
 * (an earlier choice that showed every language) are TypeScript.
 */
export function parseLanguage(
  value: string | null | undefined,
): Language | null {
  const v = (value ?? "").trim().toLowerCase();
  if (
    v === "ts" ||
    v === "typescript" ||
    v === "js" ||
    v === "javascript" ||
    v === "all"
  )
    return "typescript";
  if (v === "py" || v === "python") return "python";
  if (v === "rs" || v === "rust") return "rust";
  return null;
}

/** The language of a tab's label ("Python" → "python"), or null. */
export function languageOfLabel(
  label: string | null | undefined,
): Language | null {
  const l = (label ?? "").trim();
  const hit = (Object.keys(LABELS) as (keyof typeof LABELS)[]).find(
    (k) => LABELS[k] === l,
  );
  return hit ?? null;
}

/** The URL with its `lang` query set to `lang`, when it already has one; otherwise null (left alone). */
export function urlWithLanguage(href: string, lang: Language): string | null {
  const url = new URL(href);
  if (!url.searchParams.has("lang") || url.searchParams.get("lang") === lang)
    return null;
  url.searchParams.set("lang", lang);
  return url.toString();
}

type StarlightTabs = HTMLElement & {
  switchTab?: (
    tab: HTMLAnchorElement,
    index: number,
    shouldSync?: boolean,
  ) => void;
};

function current(): Language {
  return parseLanguage(document.documentElement.dataset.lang) ?? "typescript";
}

function store(lang: Language): void {
  try {
    localStorage.setItem(STORAGE_KEY, lang);
    localStorage.setItem(STARLIGHT_KEY, LABELS[lang]);
  } catch {
    // Storage can be unavailable (a private window, blocked site data); the choice then lasts for the page.
  }
}

/** Select the panel of `lang` in every language block of the page. */
function selectPanels(lang: Language): void {
  for (const block of document.querySelectorAll<StarlightTabs>(
    'starlight-tabs[data-sync-key="language"]',
  )) {
    const tabs = [...block.querySelectorAll<HTMLAnchorElement>('[role="tab"]')];
    const index = tabs.findIndex((t) => t.textContent?.trim() === LABELS[lang]);
    const tab = tabs[index];
    if (!tab || tab.getAttribute("aria-selected") === "true") continue;
    if (typeof block.switchTab === "function")
      block.switchTab(tab, index, false);
  }
}

const shown = (el: Element) => el.getClientRects().length > 0;

/**
 * The element a fragment means in the language shown, when the element itself is not shown: in an API reference
 * entry, the entry's heading in this language, or the heading of the entry's group. An id that no element has
 * is matched without case (the anchors of the earlier reference were lowercased names).
 */
export function anchorTarget(
  id: string,
  doc: Document = document,
): Element | null {
  let el: Element | null = id ? doc.getElementById(id) : null;
  if (!el && id)
    el =
      [...doc.querySelectorAll(".ref-entry [id]")].find(
        (e) => e.id.toLowerCase() === id.toLowerCase(),
      ) ?? null;
  if (!el || shown(el)) return el && el.id !== id ? el : null;
  const entry = el.closest(".ref-entry");
  if (!entry) return null;
  const heading = [...entry.querySelectorAll("h3")].find(shown);
  if (heading) return heading;
  for (
    let at = entry.previousElementSibling;
    at;
    at = at.previousElementSibling
  ) {
    const h2 = at.matches("h2") ? at : at.querySelector("h2");
    if (h2 && shown(h2)) return h2;
  }
  return doc.querySelector("h1");
}

function reveal(): void {
  anchorTarget(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView({
    behavior: "instant",
  });
}

/** Make `lang` the page's language and remember it. */
export function setLanguage(lang: Language): void {
  // The entry in view, when the reader is in the API reference: its heading in the new language stays in view.
  const entry = [...document.querySelectorAll(".ref-entry")].find(
    (e) => e.getBoundingClientRect().bottom > 80,
  );
  const top = entry?.getBoundingClientRect().top;
  document.documentElement.dataset.lang = lang;
  store(lang);
  selectPanels(lang);
  const next = urlWithLanguage(location.href, lang);
  if (next) history.replaceState(history.state, "", next);
  if (entry && top !== undefined && top < 0)
    window.scrollBy({
      top: entry.getBoundingClientRect().top - top,
      behavior: "instant",
    });
}

function init(): void {
  // The language switch (LanguageSwitch.astro, src/scripts/language-switch.ts) asks for a language.
  document.addEventListener("topolab-docs:language", (event) => {
    const lang = parseLanguage(
      (event as CustomEvent<{ lang?: string }>).detail?.lang,
    );
    if (lang) setLanguage(lang);
  });
  // A tab of a block: Starlight has switched it and the page's other blocks; follow its choice.
  const followTab = (event: Event) => {
    const tab =
      event.target instanceof Element
        ? event.target.closest('[role="tab"]')
        : null;
    const block = tab?.closest('starlight-tabs[data-sync-key="language"]');
    if (!block) return;
    const selected = block.querySelector('[role="tab"][aria-selected="true"]');
    const lang = languageOfLabel(selected?.textContent);
    if (lang && lang !== current()) setLanguage(lang);
  };
  document.addEventListener("click", followTab);
  document.addEventListener("keydown", followTab);
  // A page change puts the new page's <html> attributes on the document: the language goes back on before it
  // paints, the new address's `?lang=` first, as on a first visit.
  document.addEventListener("astro:after-swap", () => {
    let lang = parseLanguage(new URLSearchParams(location.search).get("lang"));
    if (lang) store(lang);
    else {
      try {
        lang = parseLanguage(localStorage.getItem(STORAGE_KEY));
      } catch {}
    }
    document.documentElement.dataset.lang = lang ?? "typescript";
  });
  onEveryPage("code-language", () => {
    // A `?lang=` of another name (javascript, js, py, all) is written as the language's name.
    const url = new URL(location.href);
    if (
      url.searchParams.has("lang") &&
      url.searchParams.get("lang") !== current()
    ) {
      url.searchParams.set("lang", current());
      history.replaceState(history.state, "", url);
    }
    selectPanels(current());
    reveal();
  });
  window.addEventListener("hashchange", reveal);
}

if (typeof document !== "undefined") init();
