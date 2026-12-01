/**
 * A page change in place (Astro's ClientRouter, Head.astro): the sidebar keeps where it was scrolled to, and
 * focus moves to the new page's content, where a screen reader starts after a page load (the router announces
 * the new title). A link to a heading of the page keeps the browser's own focus on that heading.
 *
 * The same file is in the TDA docs (tda repository) and the OT docs (ot repository); a change is copied across.
 */
let sidebarTop = 0;
let changed = false;

document.addEventListener("astro:before-swap", () => {
  sidebarTop = document.getElementById("starlight__sidebar")?.scrollTop ?? 0;
});

document.addEventListener("astro:after-swap", () => {
  changed = true;
  const pane = document.getElementById("starlight__sidebar");
  if (pane) pane.scrollTop = sidebarTop;
});

document.addEventListener("astro:page-load", () => {
  if (!changed) return;
  changed = false;
  if (location.hash) return;
  const main = document.querySelector("main");
  if (main instanceof HTMLElement) {
    if (!main.hasAttribute("tabindex")) main.setAttribute("tabindex", "-1");
    main.focus({ preventScroll: true });
  }
});
