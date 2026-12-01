/**
 * A page change replaces the page's content in place (Astro's ClientRouter, Head.astro), so a module script
 * runs once per visit. `onEveryPage` runs what a page's own elements need for the first page and again after
 * every page change, once for each page's body; `beforeLeaving` runs once before the current page is replaced.
 *
 * The same file is in the TDA docs (tda repository) and the OT docs (ot repository); a change is copied across.
 */
const done = new WeakMap<HTMLElement, Set<string>>();

export function onEveryPage(name: string, init: () => void): void {
  const run = () => {
    const body = document.body;
    let names = done.get(body);
    if (!names) done.set(body, (names = new Set()));
    if (names.has(name)) return;
    names.add(name);
    init();
  };
  run();
  document.addEventListener("astro:page-load", run);
}

export function beforeLeaving(fn: () => void): void {
  document.addEventListener("astro:before-swap", fn, { once: true });
}
