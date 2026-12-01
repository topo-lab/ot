/**
 * The API reference (content/api/index.md): the committed page is what scripts/api-reference.mjs makes of its
 * sources now, and the three packages agree on which functions exist, on the parameter names (after case
 * conversion), on whether each is an option, on the defaults and on the result fields, apart from the
 * differences the generator declares. Planted disagreements show that the check sees each kind.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { names, oldUrls, PAGE, problems, readSources, render, rustItem, snake, statedDefault } from "../../scripts/api-reference.mjs";

type Sources = { py: any; rust: any };
const clone = <T>(x: T): T => JSON.parse(JSON.stringify(x));
const base = readSources() as Sources;

test("the committed page is what the generator makes of the sources", () => {
  assert.equal(readFileSync(PAGE, "utf8"), render(), "run node scripts/api-reference.mjs");
});

test("the npm package, the Python package and the crate agree", () => {
  assert.deepEqual(problems(), []);
});

test("a default that differs between npm and Python is found", () => {
  const py = clone(base.py);
  py.functions.sinkhorn.parameters.find((p: any) => p.name === "max_iter").value.value = 999;
  assert.deepEqual(problems({ py }), ["sinkhorn: the default of opts.maxIter is 10000 in npm, 999 in Python"]);
});

test("a function or a parameter that one package lacks is found", () => {
  let py = clone(base.py);
  delete py.functions.emd;
  assert.ok(problems({ py }).includes("npm has emd, Python has no emd"));
  py = clone(base.py);
  py.functions.emd.parameters.find((p: any) => p.name === "max_pivots").name = "pivot_limit";
  assert.ok(problems({ py }).includes("emd: npm parameter opts.maxPivots has no Python parameter max_pivots"));
  py = clone(base.py);
  py.functions.emd.parameters.find((p: any) => p.name === "max_pivots").kind = "positional";
  assert.ok(problems({ py }).includes("emd: opts.maxPivots is an option in npm, positional in Python"));
});

test("a Rust name that is not in the crate, and a crate field nobody maps, are found", () => {
  let rust = clone(base.rust);
  rust.functions.sinkhorn.params["opts.tol"] = "opts.tolerance";
  assert.ok(problems({ rust }).includes("sinkhorn: opts.tolerance is not a field of the Rust options"));
  rust = clone(base.rust);
  delete rust.functions.sinkhorn.extra;
  assert.ok(problems({ rust }).includes("sinkhorn: the Rust field opts.check_every is neither mapped nor listed as extra"));
  rust = clone(base.rust);
  rust.results.GromovResult.fields.cost = "cost";
  assert.ok(problems({ rust }).includes("GromovResult: cost maps to cost, which is not a field"));
});

test("npm names in Python's spelling", () => {
  assert.equal(snake("maxIter"), "max_iter");
  assert.equal(snake("wasserstein1d"), "wasserstein_1d");
  assert.equal(snake("costXY"), "cost_xy");
  assert.equal(snake("regM"), "reg_m");
  assert.equal(snake("MXY"), "MXY");
  assert.equal(snake("C1"), "C1");
});

test("the default a doc comment states", () => {
  assert.equal(statedDefault("Most sweeps at the final ε (an integer ≥ 0). Default 10000."), "10000");
  assert.equal(statedDefault('`"log"` (stabilised, default) or `"dense"`'), '"log"');
  assert.equal(statedDefault("Over-relaxed sweeps (default `true`; the same fixed point)"), "true");
  assert.equal(statedDefault("0 (default): `100 · (n + m) · max(n, m)`."), "0");
  assert.equal(statedDefault("The ground metric, ≥ 1 or `Infinity`. Default `Infinity` (GUDHI's)."), "Infinity");
  assert.equal(statedDefault("Weights of `x` (default uniform); normalised internally."), null);
});

test("the crate items are read from the crate's source, with their docs.rs pages", () => {
  const fn = rustItem("sinkhorn::sinkhorn");
  assert.equal(fn.kind, "fn");
  assert.deepEqual(fn.args, ["a", "b", "cost", "opts"]);
  assert.equal(fn.url, "https://docs.rs/topolab-ot/latest/topolab_ot/sinkhorn/fn.sinkhorn.html");
  const opts = rustItem("sinkhorn::SinkhornOptions");
  assert.equal((opts.defaults as Record<string, string>).max_iter, "10_000");
  assert.equal((rustItem("emd::EmdOptions").defaults as Record<string, string>).max_pivots, "0");
  assert.equal(rustItem("sinkhorn::SinkhornResult::plan").url, "https://docs.rs/topolab-ot/latest/topolab_ot/sinkhorn/struct.SinkhornResult.html#method.plan");
  assert.equal(rustItem("check_reg").url, "https://docs.rs/topolab-ot/latest/topolab_ot/fn.check_reg.html");
  assert.equal(rustItem("OtError").url, "https://docs.rs/topolab-ot/latest/topolab_ot/error/enum.OtError.html");
  assert.throws(() => rustItem("sinkhorn::no_such_function"), /no item/);
});

test("every entry of the page has an anchor in each language it is in, and every page of the old references lands on one", () => {
  const page = readFileSync(PAGE, "utf8");
  const headings = new Set([...page.matchAll(/^#{2,4} .* \{#([^}]+)\}$/gm)].map((m) => m[1]));
  const all = names() as Record<string, Record<string, string | null>>;
  for (const [name, n] of Object.entries(all))
    for (const lang of ["typescript", "python", "rust"]) if (n[lang]) assert.ok(headings.has(n[lang]!), `${name} in ${lang}`);
  assert.deepEqual(all.diagramWasserstein, { typescript: "diagramWasserstein", python: "diagram_wasserstein", rust: "persistence::wasserstein" });
  assert.deepEqual(all.GpuSinkhorn, { typescript: "GpuSinkhorn", python: null, rust: null });
  const moves = oldUrls() as Record<string, string>;
  assert.equal(moves["api/js/"], "api/");
  assert.equal(moves["api/python/"], "api/?lang=python");
  assert.equal(moves["api/js/topolab/ot/functions/emd/"], "api/#emd");
  assert.equal(moves["api/js/topolab/ot/interfaces/sinkhornoptions/"], "api/#sinkhorn");
  assert.equal(moves["api/js/topolab/ot/experimental/classes/gpumatmul/"], "api/#GpuMatmul");
  // Every page the TypeDoc and Python references had (their paths below the base on 2026-12-01).
  const old = readFileSync(new URL("../fixtures/old-reference-pages.txt", import.meta.url), "utf8").trim().split("\n");
  assert.equal(old.length, 57);
  for (const p of old) assert.ok(p in moves, `${p} has no redirect`);
  for (const to of Object.values(moves)) {
    const anchor = to.split("#")[1];
    if (anchor && anchor !== "classes") assert.ok(headings.has(anchor), `${to} has no entry`);
  }
});

test("each entry is written in each language on its own: one heading, no other language's names", () => {
  const page = readFileSync(PAGE, "utf8");
  for (const old of ["(Python:", "Not in the", "lang-table", "api-packages", "<Tabs", "Python reads"]) assert.ok(!page.includes(old), old);
  const ids = [...page.matchAll(/^#{2,4} .* \{#([^}]+)\}$/gm)].map((m) => m[1]);
  assert.equal(new Set(ids).size, ids.length, "an anchor twice");
  for (const rest of page.split('<div class="ref-entry">').slice(1)) {
    const entry = rest.slice(0, rest.indexOf("\n</div>\n\n</div>") + 7);
    const blocks = [...entry.matchAll(/<div class="lang-text" data-lang="([a-z ]+)">\n\n([\s\S]*?)\n\n<\/div>/g)];
    for (const lang of ["typescript", "python", "rust"]) {
      const mine = blocks.filter((b) => b[1]!.split(" ").includes(lang)).map((b) => b[2]!);
      const count = (mine.join("\n").match(/^### /gm) ?? []).length;
      assert.equal(count, mine.length ? 1 : 0, `an entry with ${count} ${lang} headings`);
      if (lang === "python") assert.ok(!/opts\.[a-z]+[A-Z]/.test(mine.join("\n")), "an npm option name in a Python view");
    }
  }
});

test("the error type of a crate function: rust.json's `error`, else the Result's", () => {
  const entry = (page: string, id: string) => page.slice(page.indexOf(`{#${id}}`), page.indexOf('<div class="ref-entry">', page.indexOf(`{#${id}}`)));
  assert.match(entry(render(), "persistence::bottleneck"), /An `Err` of \[`OtError`\]/);
  const rust = clone(base.rust);
  rust.functions.diagramBottleneck.error = "DivergenceError";
  assert.match(entry(render({ rust }), "persistence::bottleneck"), /An `Err` of `DivergenceError`/);
});
