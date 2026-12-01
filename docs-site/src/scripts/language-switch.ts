/**
 * The language switch (LanguageSwitch.astro): a menu button, as the WAI-ARIA menu button pattern has it. The
 * button opens the menu; the arrow keys, Home and End move in it; Enter, Space or a click chooses; Escape, Tab or a
 * click elsewhere closes it. A choice is asked for with the `topolab-docs:language` event ({ lang }), which the
 * site's language script answers by setting <html data-lang>; the menu's checked item follows that attribute, as
 * the button's label does (in CSS), whoever changed it.
 *
 * The same file is in the TDA docs (tda repository) and the OT docs (ot repository); a change is copied across.
 */
import { onEveryPage } from "./page-load.ts";

const root = document.documentElement;
const current = () => root.dataset.lang ?? "typescript";

function checkOptions() {
  for (const option of document.querySelectorAll<HTMLElement>("[data-lang-option]"))
    option.setAttribute("aria-checked", String(option.dataset.langOption === current()));
}

function setUp(box: HTMLElement) {
  const button = box.querySelector<HTMLButtonElement>("button[aria-haspopup]")!;
  const menu = box.querySelector<HTMLElement>('[role="menu"]')!;
  const options = [...menu.querySelectorAll<HTMLButtonElement>("[data-lang-option]")];
  const isOpen = () => !menu.hidden;
  const close = (focusButton: boolean) => {
    if (!isOpen()) return;
    menu.hidden = true;
    button.setAttribute("aria-expanded", "false");
    if (focusButton) button.focus();
  };
  const open = (focus: "current" | "last") => {
    menu.hidden = false;
    button.setAttribute("aria-expanded", "true");
    const index =
      focus === "last"
        ? options.length - 1
        : Math.max(
            0,
            options.findIndex((o) => o.dataset.langOption === current()),
          );
    options[index]!.focus();
  };
  button.addEventListener("click", () => (isOpen() ? close(false) : open("current")));
  button.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    open(event.key === "ArrowDown" ? "current" : "last");
  });
  menu.addEventListener("keydown", (event) => {
    const at = options.indexOf(document.activeElement as HTMLButtonElement);
    const move = (i: number) => options[(i + options.length) % options.length]!.focus();
    if (event.key === "ArrowDown") move(at + 1);
    else if (event.key === "ArrowUp") move(at - 1);
    else if (event.key === "Home") move(0);
    else if (event.key === "End") move(options.length - 1);
    else if (event.key === "Escape") close(true);
    else if (event.key === "Tab") return close(false);
    else return;
    event.preventDefault();
  });
  for (const option of options)
    option.addEventListener("click", () => {
      close(true);
      document.dispatchEvent(
        new CustomEvent("topolab-docs:language", { detail: { lang: option.dataset.langOption } }),
      );
    });
  document.addEventListener("pointerdown", (event) => {
    if (box.isConnected && isOpen() && !box.contains(event.target as Node)) close(false);
  });
}

onEveryPage("language-switch", () => {
  for (const box of document.querySelectorAll<HTMLElement>("[data-lang-switch]")) setUp(box);
  checkOptions();
});

new MutationObserver(checkOptions).observe(root, { attributes: true, attributeFilter: ["data-lang"] });
