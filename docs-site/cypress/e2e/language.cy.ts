// The code language (src/scripts/code-language.ts): the header's select and a block's tabs switch it, All shows
// every panel stacked and labelled, the choice outlives the page and the visit, `?lang=` sets it, a block without
// the chosen language shows its JavaScript under a note, and the moved pages land in their language.

const KEY = "topolab-docs:language";

/** Visit with a stored choice (or none), and the live examples off so that nothing runs. */
const visitWith = (url: string, lang: string | null = null) =>
  cy.visit(url, {
    onBeforeLoad: (win) => {
      win.localStorage.setItem("topolab-docs:live-examples", "manual");
      if (lang) win.localStorage.setItem(KEY, lang);
    },
  });

const select = () => cy.get("header code-language-select select").filter(":visible");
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

  it("is JavaScript on a first visit, and the header's select switches every block", () => {
    visitWith("/getting-started/");
    cy.document().its("documentElement.dataset.lang").should("eq", "javascript");
    select().should("have.value", "javascript");
    shownPanels().should("deep.equal", ["JavaScript"]);
    select().select("python");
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
    select().should("have.value", "python");
    blocks().first().find('[role="tab"][aria-selected="true"]').should("have.text", "Python").trigger("keydown", { key: "ArrowRight" });
    blocks().first().find('[role="tab"][aria-selected="true"]').should("have.text", "Rust").and("be.focused");
    cy.document().its("documentElement.dataset.lang").should("eq", "rust");
    cy.window().then((win) => expect(win.localStorage.getItem(KEY)).to.eq("rust"));
  });

  it("shows every panel of a block, stacked and labelled, for All languages, and folds them again", () => {
    visitWith("/guides/one-d-and-sliced/");
    select().select("all");
    blocks().first().find(".tablist-wrapper").should("not.be.visible");
    shownPanels().should("deep.equal", ["JavaScript", "Python", "Rust"]);
    blocks()
      .first()
      .find(".language-label")
      .should(($labels) => expect([...$labels].map((l) => l.textContent)).to.deep.equal(["JavaScript", "Python", "Rust"]));
    blocks().first().find(".language-label").each(($label) => cy.wrap($label).should("be.visible"));
    cy.screenshot("language-all-one-d", { capture: "viewport", overwrite: true });
    select().select("rust");
    blocks().first().find(".tablist-wrapper").should("be.visible");
    shownPanels().should("deep.equal", ["Rust"]);
    blocks().first().find(".language-label").should("not.be.visible");
  });

  it("is remembered across pages and visits, before the first paint", () => {
    visitWith("/guides/sinkhorn-cpu/");
    select().select("python");
    cy.visit("/guides/unbalanced/");
    cy.document().its("documentElement.dataset.lang").should("eq", "python");
    select().should("have.value", "python");
    shownPanels().should("deep.equal", ["Python"]);
    // A new visit: the attribute and the open panel are there when the page's HTML has been parsed, before any module runs.
    cy.request("/guides/unbalanced/").its("body").should("include", "topolab-docs:language");
    cy.reload();
    cy.get('starlight-tabs[data-sync-key="language"] [role="tab"][aria-selected="true"]').first().should("have.text", "Python");
  });

  it("is set by ?lang=, which it then remembers", () => {
    visitWith("/getting-started/?lang=rust", "python");
    cy.document().its("documentElement.dataset.lang").should("eq", "rust");
    select().should("have.value", "rust");
    shownPanels().should("deep.equal", ["Rust"]);
    cy.contains("h3", "Error type").should("be.visible");
    cy.window().then((win) => expect(win.localStorage.getItem(KEY)).to.eq("rust"));
    // A change of language keeps the query in step.
    select().select("python");
    cy.location("search").should("eq", "?lang=python");
  });

  it("shows the JavaScript of a block without the chosen language, under a note linking the reference", () => {
    visitWith("/guides/exact-ot/", "rust");
    blocks().first().find('[role="tab"][aria-selected="true"]').should("have.text", "Rust");
    shownPanels().should("deep.equal", ["JavaScript", "Rust"]);
    blocks()
      .first()
      .find(".language-fallback")
      .should("be.visible")
      .and("contain.text", "No Rust version of this example")
      .find('a[href="/ot/docs/api/#emd"]')
      .should("contain.text", "emd::emd");
    // The note comes first, the code under it.
    blocks()
      .first()
      .then(($block) => {
        const note = $block[0]!.querySelector(".language-fallback")!.getBoundingClientRect();
        const code = $block[0]!.querySelector(".expressive-code")!.getBoundingClientRect();
        expect(note.bottom).to.be.at.most(code.top);
      });
    cy.screenshot("language-fallback-exact-ot", { capture: "viewport", overwrite: true });
  });

  it("lists a language panel's headings in the table of contents in that language only", () => {
    visitWith("/getting-started/", "python");
    cy.get('starlight-toc a[href="#names-and-options"]').should("be.visible");
    cy.get('starlight-toc a[href="#loading-the-module"]').should("not.be.visible");
    cy.get('starlight-toc a[href="#error-type"]').should("not.be.visible");
    select().select("all");
    cy.get('starlight-toc a[href="#loading-the-module"]').should("be.visible");
    cy.get('starlight-toc a[href="#error-type"]').should("be.visible");
  });

  it("shows the API reference's names and signatures in the chosen language", () => {
    visitWith("/api/", "python");
    cy.get("#sinkhorn").should("exist");
    cy.get(".lang-table").first().find("th").filter(":visible").first().should("have.text", "Python");
    cy.contains(".lang-table td", "max_iter=10000").should("be.visible");
    cy.contains(".lang-table td", "opts.maxIter = 10000").should("not.be.visible");
    select().select("all");
    cy.get(".lang-table").first().find("th").filter(":visible").should("have.length", 4);
  });

  it("is a labelled control that the keyboard reaches", () => {
    visitWith("/");
    select().should("have.attr", "autocomplete", "off").parent("label").should("contain.text", "Code language");
    select().focus().should("be.focused");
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
    select().should("have.value", "rust");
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
    cy.get("#pairwise_cost").should("exist");
  });
});

describe("the language choice at phone width", () => {
  it("is in the menu, and the page has no horizontal overflow in any language", () => {
    cy.viewport(390, 844);
    visitWith("/api/");
    cy.get("button.sl-menu-button").click();
    cy.get("#starlight__sidebar code-language-select select").scrollIntoView().should("be.visible").select("all");
    cy.document().its("documentElement.dataset.lang").should("eq", "all");
    cy.get("button.sl-menu-button").click();
    for (const page of ["/api/", "/getting-started/", "/guides/one-d-and-sliced/"]) {
      cy.visit(page);
      cy.window().then((win) => expect(win.document.documentElement.scrollWidth).to.be.at.most(win.innerWidth + 1));
    }
  });
});
