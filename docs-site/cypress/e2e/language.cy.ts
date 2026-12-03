// The code language (src/scripts/code-language.ts): the header's language switch (TypeScript, Python, Rust) and a
// block's tabs switch it, the choice outlives the page and the visit, `?lang=` and its other names set it, a block
// without the chosen language shows its TypeScript under a note, the API reference is written in each language on
// its own, and the moved pages land in their language.

const KEY = "topolab-docs:language";

/** Visit with a stored choice (or none), and the live examples off so that nothing runs. */
const visitWith = (url: string, lang: string | null = null) =>
  cy.visit(url, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", "manual");
      if (lang) win.localStorage.setItem(KEY, lang);
    },
  });

/** The header's language switch (the viewport is 1440 wide: the switch is in the header). */
const switchButton = () => cy.get("header .lang-switch__button");
/** Chooses a language (typescript, python, rust) with the header's switch. */
const choose = (lang: string) => {
  switchButton().click();
  cy.get(`header [data-lang-option="${lang}"]`).click();
};
/** The language the switch shows: its menu's checked item and its button's text. */
const shows = (lang: string) => {
  cy.get(`header [data-lang-option="${lang}"]`).should("have.attr", "aria-checked", "true");
  cy.get(`header [data-lang-current="${lang}"]`).should("be.visible");
};
const blocks = () => cy.get('.sl-markdown-content starlight-tabs[data-sync-key="language"]');
/** The visible panels of the first language block, by their tab's label. */
const shownPanels = (index = 0) =>
  blocks()
    .eq(index)
    .then(($block) =>
      [...$block[0]!.querySelectorAll<HTMLElement>(':scope > [role="tabpanel"]')]
        .filter((p) => getComputedStyle(p).display !== "none")
        .map((p) => $block[0]!.querySelector(`#${p.getAttribute("aria-labelledby")}`)!.textContent!.trim()),
    );

describe("the code language", () => {
  beforeEach(() => cy.viewport(1440, 900));

  it("is TypeScript on a first visit, and the header's switch changes every block", () => {
    visitWith("/getting-started/");
    cy.document().its("documentElement.dataset.lang").should("eq", "typescript");
    shows("typescript");
    shownPanels().should("deep.equal", ["TypeScript"]);
    choose("python");
    cy.document().its("documentElement.dataset.lang").should("eq", "python");
    blocks().each(($block) => {
      cy.wrap($block).find('[role="tab"][aria-selected="true"]').should("have.text", "Python");
    });
    shownPanels(1).should("deep.equal", ["Python"]);
    cy.contains("h3", "Names and options").should("be.visible");
    cy.window().then((win) => expect(win.localStorage.getItem(KEY)).to.eq("python"));
  });

  it("follows a tab clicked in a block, with the mouse or the arrow keys", () => {
    visitWith("/guides/exact-ot/");
    blocks().first().contains('[role="tab"]', "Python").click();
    cy.document().its("documentElement.dataset.lang").should("eq", "python");
    shows("python");
    blocks().first().find('[role="tab"][aria-selected="true"]').should("have.text", "Python").trigger("keydown", { key: "ArrowRight" });
    blocks().first().find('[role="tab"][aria-selected="true"]').should("have.text", "Rust").and("be.focused");
    cy.document().its("documentElement.dataset.lang").should("eq", "rust");
    cy.window().then((win) => expect(win.localStorage.getItem(KEY)).to.eq("rust"));
  });

  it("has three choices; a stored javascript or all, and ?lang=javascript, js, ts or all, are TypeScript", () => {
    visitWith("/getting-started/");
    switchButton().click();
    cy.get('header [role="menu"] [data-lang-option]').should(($o) =>
      expect([...$o].map((o) => o.getAttribute("data-lang-option"))).to.deep.equal(["typescript", "python", "rust"]),
    );
    for (const stored of ["javascript", "all"]) {
      visitWith("/getting-started/", stored);
      cy.document().its("documentElement.dataset.lang").should("eq", "typescript");
      cy.window().then((win) => expect(win.localStorage.getItem(KEY)).to.eq("typescript"));
      shownPanels().should("deep.equal", ["TypeScript"]);
    }
    for (const name of ["javascript", "js", "ts", "all"]) {
      visitWith(`/getting-started/?lang=${name}`, "python");
      cy.document().its("documentElement.dataset.lang").should("eq", "typescript");
      cy.location("search").should("eq", "?lang=typescript");
    }
  });

  it("is remembered across pages and visits, before the first paint", () => {
    visitWith("/guides/sinkhorn-cpu/");
    choose("python");
    cy.visit("/guides/unbalanced/");
    cy.document().its("documentElement.dataset.lang").should("eq", "python");
    shows("python");
    shownPanels().should("deep.equal", ["Python"]);
    // A new visit: the attribute and the open panel are there when the page's HTML has been parsed, before any module runs.
    cy.request("/guides/unbalanced/").its("body").should("include", "topolab-docs:language");
    cy.reload();
    cy.get('starlight-tabs[data-sync-key="language"] [role="tab"][aria-selected="true"]').first().should("have.text", "Python");
  });

  it("is set by ?lang=, which it then remembers", () => {
    visitWith("/getting-started/?lang=rust", "python");
    cy.document().its("documentElement.dataset.lang").should("eq", "rust");
    shows("rust");
    shownPanels().should("deep.equal", ["Rust"]);
    cy.contains("h3", "Error type").should("be.visible");
    cy.window().then((win) => expect(win.localStorage.getItem(KEY)).to.eq("rust"));
    // A change of language keeps the query in step.
    choose("python");
    cy.location("search").should("eq", "?lang=python");
  });

  it("shows the TypeScript of a block without the chosen language, under a note linking the reference", () => {
    visitWith("/guides/gpu-matmul/", "rust");
    blocks().first().find('[role="tab"][aria-selected="true"]').should("have.text", "Rust");
    shownPanels().should("deep.equal", ["TypeScript", "Rust"]);
    blocks()
      .first()
      .find(".language-fallback")
      .should("be.visible")
      .and("contain.text", "No Rust version of this example")
      .find('a[href="/ot/docs/api/?lang=rust#GpuMatmul"]')
      .should("contain.text", "GpuMatmul");
    // The note comes first, the code under it.
    blocks()
      .first()
      .then(($block) => {
        const note = $block[0]!.querySelector(".language-fallback")!.getBoundingClientRect();
        const code = $block[0]!.querySelector(".expressive-code")!.getBoundingClientRect();
        expect(note.bottom).to.be.at.most(code.top);
      });
    cy.screenshot("language-fallback-gpu-matmul", { capture: "viewport", overwrite: true });
  });

  it("lists a language panel's headings in the table of contents in that language only", () => {
    visitWith("/getting-started/", "python");
    cy.get('starlight-toc a[href="#names-and-options"]').should("be.visible");
    cy.get('starlight-toc a[href="#loading-the-module"]').should("not.be.visible");
    cy.get('starlight-toc a[href="#error-type"]').should("not.be.visible");
    choose("rust");
    cy.get('starlight-toc a[href="#error-type"]').should("be.visible");
    cy.get('starlight-toc a[href="#names-and-options"]').should("not.be.visible");
  });

  it("writes each API reference entry in the chosen language only", () => {
    const entry = (id: string) =>
      cy
        .get(`[id="${id}"]`)
        .closest(".ref-entry")
        .invoke("prop", "innerText")
        .then((t) => String(t));
    visitWith("/api/", "python");
    cy.get("#sinkhorn").should("be.visible");
    entry("sinkhorn").should((t) => {
      expect(t).to.contain("max_iter").and.contain("ValueError");
      expect(t).not.to.contain("maxIter").and.not.to.contain("RangeError").and.not.to.contain("sinkhorn::sinkhorn");
    });
    cy.get('starlight-toc a[href="#sinkhorn_divergence"]').should("be.visible");
    cy.get('starlight-toc a[href="#sinkhornDivergence"]').should("not.be.visible");
    cy.get("main").should("contain.text", "so it has no isLoaded, load, pointCloud or unload.");
    cy.get('[id="pointCloud"]').should("not.be.visible");
    choose("typescript");
    entry("sinkhorn").should((t) => {
      expect(t).to.contain("opts.maxIter").and.contain("RangeError");
      expect(t).not.to.contain("max_iter").and.not.to.contain("ValueError");
    });
    choose("rust");
    cy.get('[id="sinkhorn::sinkhorn"]').should("be.visible");
    entry("sinkhorn::sinkhorn").should((t) => {
      expect(t).to.contain("pub fn sinkhorn(").and.contain("max_iter: usize").and.contain("docs.rs");
      expect(t).not.to.contain("opts.maxIter").and.not.to.contain("ValueError");
    });
    entry("persistence::wasserstein").should("contain", "topolab-tda");
  });

  it("lands on the entry in the chosen language from another language's anchor or an earlier lowercased one", () => {
    for (const url of ["/api/#diagramWasserstein", "/api/#diagramwasserstein"]) {
      visitWith(url, "python");
      cy.get("#diagram_wasserstein").should(($h) => expect($h[0]!.getBoundingClientRect().top).to.be.within(0, 200));
    }
    visitWith("/api/#diagramwasserstein");
    cy.get("#diagramWasserstein").should(($h) => expect($h[0]!.getBoundingClientRect().top).to.be.within(0, 200));
  });

  it("is a named control that the keyboard reaches and works", () => {
    visitWith("/");
    switchButton().should("have.attr", "aria-haspopup", "menu").invoke("prop", "innerText").should("contain", "WebAssembly");
    switchButton().focus().should("be.focused").trigger("keydown", { key: "ArrowDown" });
    cy.focused().should("have.attr", "data-lang-option", "typescript").trigger("keydown", { key: "ArrowDown" });
    cy.focused().should("have.attr", "data-lang-option", "python").click();
    cy.document().its("documentElement.dataset.lang").should("eq", "python");
    switchButton().should("be.focused").and("have.attr", "aria-expanded", "false");
  });
});

describe("the moved pages", () => {
  it("land on the merged Getting started in their language, keeping the fragment", () => {
    visitWith("/python/getting-started/#memory");
    cy.location("pathname").should("eq", "/ot/docs/getting-started/");
    cy.location("search").should("eq", "?lang=python");
    cy.location("hash").should("eq", "#memory");
    cy.document().its("documentElement.dataset.lang").should("eq", "python");
    cy.get("#memory").should("be.visible");
    visitWith("/rust/getting-started/");
    cy.location("search").should("eq", "?lang=rust");
    shows("rust");
  });

  it("land on the entry of the one API reference", () => {
    visitWith("/api/js/topolab/ot/functions/emd/");
    cy.location("pathname").should("eq", "/ot/docs/api/");
    cy.location("hash").should("eq", "#emd");
    visitWith("/api/js/topolab/ot/interfaces/sinkhornoptions/");
    cy.location("hash").should("eq", "#sinkhorn");
    visitWith("/api/python/#pairwise_cost");
    cy.location("search").should("eq", "?lang=python");
    cy.location("hash").should("eq", "#pairwise_cost");
    cy.get("#pairwise_cost").should("be.visible");
  });
});

describe("the language choice at phone width", () => {
  it("is in the menu, and the page has no horizontal overflow in any language", () => {
    cy.viewport(390, 844);
    visitWith("/api/");
    cy.get("button.sl-menu-button").click();
    cy.get("#starlight__sidebar .lang-switch__button").scrollIntoView().should("be.visible").click();
    cy.get('#starlight__sidebar [data-lang-option="rust"]').click();
    cy.document().its("documentElement.dataset.lang").should("eq", "rust");
    cy.get("button.sl-menu-button").click();
    for (const lang of ["typescript", "python", "rust"])
      for (const page of ["/api/", "/getting-started/", "/guides/one-d-and-sliced/"]) {
        cy.visit(`${page}?lang=${lang}`);
        cy.window().then((win) => expect(win.document.documentElement.scrollWidth, `${page} in ${lang}`).to.be.at.most(win.innerWidth + 1));
      }
  });
});
