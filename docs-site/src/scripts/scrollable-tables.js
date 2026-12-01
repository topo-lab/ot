/**
 * Markdown tables are `display: block; overflow: auto`. A table with no
 * focusable cell still has to be reachable when it actually scrolls.
 */
import { onEveryPage } from "./page-load.ts";
function update(table) {
  const overflows =
    table.scrollWidth > table.clientWidth + 1 ||
    table.scrollHeight > table.clientHeight + 1;
  const owned = table.dataset.scrollFocus === "1";
  const inner = table.querySelector(
    "a[href], button, input, select, textarea, [tabindex]:not([tabindex='-1'])",
  );
  if (overflows && !inner) {
    table.setAttribute("tabindex", "0");
    table.dataset.scrollFocus = "1";
  } else if (owned && !overflows) {
    table.removeAttribute("tabindex");
    delete table.dataset.scrollFocus;
  }
}

function scan(root) {
  for (const table of root.querySelectorAll("main table")) update(table);
}

const observer = new ResizeObserver((entries) => {
  for (const entry of entries)
    if (entry.target instanceof HTMLTableElement) update(entry.target);
});
onEveryPage("scrollable-tables", () => {
  observer.disconnect();
  scan(document);
  for (const table of document.querySelectorAll("main table"))
    observer.observe(table);
});
window.addEventListener("resize", () => scan(document));
