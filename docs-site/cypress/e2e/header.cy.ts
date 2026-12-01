/// <reference types="cypress" />
/**
 * The header's language and theme switches (HeaderControls.astro, MobileMenuFooter.astro, LanguageSwitch.astro,
 * ThemeToggle.astro, ThemeProvider.astro, src/scripts/theme.ts) and the icons of the code tabs, as in the TDA
 * docs (whose copy of this file also tests the page actions, which these docs do not have).
 */

/** The channels of a computed colour, 0 to 1, whether the browser writes it as rgb() or color(display-p3 …). */
function channels(css: string): number[] {
  const n = (css.replace("display-p3", "").match(/[\d.]+/g) ?? []).slice(0, 3).map(Number);
  return css.startsWith("rgb") ? n.map((v) => v / 255) : n;
}

const for_ = (xs: number[], f: (x: number) => void) => {
  expect(xs).to.have.length(3);
  xs.forEach(f);
};

/** Visits a page with the system set to the dark or the light theme, and nothing chosen unless `stored`. */
function visitWith(path: string, system: "light" | "dark", stored?: "light" | "dark") {
  cy.visit(path, {
    onBeforeLoad(win) {
      if (stored) win.localStorage.setItem("topolab-theme", stored);
      else win.localStorage.removeItem("topolab-theme");
      const original = win.matchMedia.bind(win);
      cy.stub(win, "matchMedia").callsFake((query: string) =>
        query.includes("prefers-color-scheme")
          ? {
              matches: query.includes(system),
              media: query,
              onchange: null,
              addEventListener() {},
              removeEventListener() {},
              addListener() {},
              removeListener() {},
              dispatchEvent: () => false,
            }
          : original(query),
      );
      // The theme the first frame is drawn in: requestAnimationFrame runs before the first paint.
      win.requestAnimationFrame(() => {
        (win as unknown as { firstFrameDark: boolean }).firstFrameDark =
          win.document.documentElement.classList.contains("dark");
      });
    },
  });
}

describe("the header at desktop width", () => {
  beforeEach(() => cy.viewport(1440, 900));

  it("holds the language switch, then the theme switch, after search", () => {
    cy.visit("/guides/exact-ot/");
    cy.get("header .header-controls").should("be.visible");
    cy.get("header .header-controls > *").then(($c) => {
      expect($c[0]).to.have.class("lang-switch");
      expect($c[1]).to.have.attr("data-theme-toggle");
    });
    cy.get("header site-search").then(($s) => {
      cy.get("header .lang-switch").should(($l) =>
        expect($l[0]!.getBoundingClientRect().left).to.be.greaterThan($s[0]!.getBoundingClientRect().right),
      );
    });
    // The mobile menu's copies are not shown.
    cy.get(".menu-preferences").should("not.be.visible");
  });

  it("lists the four languages with their icons, and works from the keyboard", () => {
    cy.visit("/getting-started/");
    cy.get("header .lang-switch__button").should("have.attr", "aria-expanded", "false").focus();
    cy.focused().trigger("keydown", { key: "ArrowDown" });
    cy.get("header .lang-switch__button").should("have.attr", "aria-expanded", "true");
    cy.get('header [role="menu"] [role="menuitemradio"]').then(($o) => {
      expect([...$o].map((o) => o.textContent!.trim())).to.deep.eq(["JavaScript", "Python", "Rust", "All"]);
      for (const o of $o) {
        const icons = o.querySelectorAll("svg");
        expect(icons.length).to.be.greaterThan(0);
        for (const svg of icons) expect(svg.getAttribute("aria-hidden")).to.eq("true");
      }
    });
    cy.focused().should("have.attr", "data-lang-option", "javascript");
    cy.focused().trigger("keydown", { key: "ArrowDown" });
    cy.focused().should("have.attr", "data-lang-option", "python");
    cy.focused().trigger("keydown", { key: "Escape" });
    cy.get("header .lang-switch__button").should("have.attr", "aria-expanded", "false");
    cy.focused().should("have.class", "lang-switch__button");
    cy.get("html").should("have.attr", "data-lang", "javascript");
    // A click elsewhere closes it too.
    cy.get("header .lang-switch__button").click();
    cy.get('header [role="menu"]').should("be.visible");
    cy.get("main h1").click();
    cy.get('header [role="menu"]').should("not.be.visible");
  });
});

describe("the mobile menu at phone width", () => {
  beforeEach(() => cy.viewport(390, 844));

  it("holds the two switches, labelled, and the header does not", () => {
    cy.visit("/getting-started/");
    cy.get("header .header-controls").should("not.be.visible");
    cy.get(".sl-menu-button").click();
    cy.get(".menu-preferences").scrollIntoView().should("be.visible");
    cy.get(".menu-preferences .row")
      .eq(0)
      .should("contain.text", "Language")
      .find(".lang-switch__button")
      .should("be.visible");
    cy.get(".menu-preferences .row").eq(1).should("contain.text", "Theme").find("[data-theme-toggle]");
    // Choosing in the menu changes every block, and the header's switch with it.
    cy.get(".menu-preferences .lang-switch__button").click();
    cy.get(".menu-preferences").contains('[role="menuitemradio"]', "Rust").click();
    cy.get("html").should("have.attr", "data-lang", "rust");
    cy.get('header [data-lang-option="rust"]').should("have.attr", "aria-checked", "true");
    cy.window().then((win) => expect(win.localStorage.getItem("topolab-docs:language")).to.eq("rust"));
  });
});

describe("the icons", () => {
  it("are before the name of every language tab, decorative, and leave the tab's name as it was", () => {
    cy.visit("/getting-started/");
    cy.get('starlight-tabs[data-sync-key="language"] [role="tab"]').each(($t) => {
      expect(["JavaScript", "Python", "Rust"]).to.include($t.text().trim());
      const svg = $t[0]!.querySelector("svg.lang-icon")!;
      expect(svg, $t.text()).to.exist;
      expect(svg.getAttribute("aria-hidden")).to.eq("true");
      expect(svg.getAttribute("fill")).to.eq("currentColor");
    });
  });
});

describe("the theme", () => {
  it("follows the system while nothing is chosen", () => {
    visitWith("/", "dark");
    cy.get("html").should("have.class", "dark").and("have.attr", "data-theme", "dark");
    cy.get("header [data-theme-toggle]").should("have.attr", "aria-label", "Switch to light theme");
    visitWith("/", "light");
    cy.get("html").should("not.have.class", "dark").and("have.attr", "data-theme", "light");
    cy.get("header [data-theme-toggle]").should("have.attr", "aria-label", "Switch to dark theme");
  });

  it("is toggled by the button, kept in topolab-theme, and kept on the next page", () => {
    visitWith("/getting-started/", "light");
    cy.get("header [data-theme-toggle]").click();
    cy.get("html").should("have.class", "dark");
    cy.window().then((win) => expect(win.localStorage.getItem("topolab-theme")).to.eq("dark"));
    cy.get("header [data-theme-toggle]")
      .should("have.attr", "aria-label", "Switch to light theme")
      .find("svg.icon--sun")
      .should("be.visible");
    cy.get("nav.sidebar").contains("a", "Unbalanced OT").click();
    cy.location("pathname").should("eq", "/ot/docs/guides/unbalanced/");
    cy.get("html").should("have.class", "dark");
    cy.get("header [data-theme-toggle]").click();
    cy.get("html").should("not.have.class", "dark");
    cy.window().then((win) => expect(win.localStorage.getItem("topolab-theme")).to.eq("light"));
  });

  it("is on <html> before the first paint, and wins over the system", () => {
    visitWith("/guides/exact-ot/", "light", "dark");
    cy.window().its("firstFrameDark").should("eq", true);
    cy.get("html").should("have.class", "dark");
    visitWith("/guides/exact-ot/", "dark", "light");
    cy.window().its("firstFrameDark").should("eq", false);
  });

  it("follows a choice made in another tab", () => {
    visitWith("/", "light");
    cy.window().then((win) => {
      win.localStorage.setItem("topolab-theme", "dark");
      win.dispatchEvent(new win.StorageEvent("storage", { key: "topolab-theme", newValue: "dark" }));
    });
    cy.get("html").should("have.class", "dark");
  });

  it("gives the dark ground and ink in dark, and the reversed wordmark", () => {
    visitWith("/guides/exact-ot/", "light", "dark");
    // The night ground (#111113) and the slate-12 ink (#edeef0); the Radix scales may be written in display-p3.
    cy.get("body").should(($b) =>
      for_(channels(getComputedStyle($b[0]!).backgroundColor), (c) => expect(c).to.be.within(0.05, 0.09)),
    );
    cy.get("main h1").should(($h) =>
      for_(channels(getComputedStyle($h[0]!).color), (c) => expect(c).to.be.within(0.9, 0.96)),
    );
    cy.get("header .ot-title .reversed").should("be.visible");
    cy.get("header .ot-title .paper").should("not.be.visible");
  });
});
