/**
 * Starlight's menu is a popover. Load the polyfill only when the attribute is
 * missing, and keep the attribute in sync with `setAttribute` (the polyfill
 * does not follow the `popover` IDL property Starlight assigns).
 */
import { onEveryPage } from "./page-load.ts";
const desktop = matchMedia("(min-width: 50em)");

function syncPopover() {
  const pane = document.getElementById("starlight__sidebar");
  if (!pane) return;
  if (desktop.matches) pane.removeAttribute("popover");
  else pane.setAttribute("popover", "auto");
}

desktop.addEventListener("change", syncPopover);

onEveryPage("popover-menu", () => {
  syncPopover();
  const pane = document.getElementById("starlight__sidebar");
  pane?.addEventListener("toggle", (event) => {
    if (event.newState !== "closed" || desktop.matches) return;
    const trigger = document.querySelector("button.sl-menu-button");
    if (!(trigger instanceof HTMLElement)) return;
    const active = document.activeElement;
    if (
      active === document.body ||
      active === pane ||
      (active instanceof Node && pane.contains(active))
    ) {
      trigger.focus();
    }
  });
});

if (!HTMLElement.prototype.hasOwnProperty("popover")) {
  await import("@oddbird/popover-polyfill");
}
