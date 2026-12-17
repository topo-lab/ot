import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { test } from "node:test";
import * as api from "../dist/src/index.js";

export const fixtureRoot = new URL("./fixtures/upstream/", import.meta.url);
await api.load(readFileSync(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));

export function execute(c) {
  const p = c.input;
  const options = { reg: p.reg, tol: 1e-12, maxIter: 100000 };
  switch (c.kind) {
    case "one_d_error": {
      try { api.wasserstein1d(p.x, p.y, { a: p.a, b: p.b }); }
      catch (error) { return { error: error.name }; }
      return { error: null };
    }
    case "emd":
    case "emd_1d": {
      const r = api.emd(p.a, p.b, p.M);
      assert.deepEqual(api.emdVerify(p.a, p.b, p.M, r), { ok: true, reason: "" });
      return { cost: r.cost, plan: Array.from(r.plan) };
    }
    case "one_d": return { value: api.wasserstein1d(p.x, p.y, { a: p.a, b: p.b, p: p.p }) };
    case "projected_one_d": {
      const sliced = JSON.parse(readFileSync(new URL(`pot/${p.sliced_fixture}`, fixtureRoot), "utf8")).input;
      const project = (coords, direction) => Array.from({ length: coords.length / sliced.d }, (_, i) => {
        let value = 0;
        for (let k = 0; k < sliced.d; k++) value += coords[i * sliced.d + k] * direction[k];
        return value;
      });
      const values = [];
      for (let offset = 0; offset < sliced.projections.length; offset += sliced.d) {
        const direction = sliced.projections.slice(offset, offset + sliced.d);
        values.push(api.wasserstein1d(project(sliced.x, direction), project(sliced.y, direction),
          { a: sliced.a, b: sliced.b, p: sliced.p }));
      }
      return { values };
    }
    case "sliced": return { value: api.slicedWasserstein(
      { coords: Float64Array.from(p.x), d: p.d }, { coords: Float64Array.from(p.y), d: p.d },
      { a: p.a, b: p.b, p: p.p, projections: p.projections }) };
    case "sinkhorn":
    case "unbalanced_entropy":
    case "unbalanced": {
      // POT's batched unbalanced branch uses an entropy kernel even with
      // reg_type="kl". This cost shift preserves that original problem.
      const M = c.kind === "unbalanced_entropy"
        ? p.M.map((value, k) => value + p.reg * Math.log(p.a[Math.floor(k / p.b.length)] * p.b[k % p.b.length]))
        : p.M;
      const r = c.kind === "sinkhorn" ? api.sinkhorn(p.a, p.b, M, options)
        : api.sinkhornUnbalanced(p.a, p.b, M, { ...options, regM: p.regM === "Infinity" ? Infinity : p.regM });
      const plan = Array.from(api.sinkhornPlan(p.a, p.b, M, r.f, r.g, p.reg));
      const cost = c.kind === "unbalanced_entropy" ? plan.reduce((sum, value, k) => sum + value * p.M[k], 0) : r.transportCost;
      return { plan, cost, mass: plan.reduce((sum, v) => sum + v, 0), converged: r.converged };
    }
    case "barycenter":
    case "debiased": {
      const r = api.barycenter(p.hists, p.n, p.M, p.weights, { ...options, debiased: c.kind === "debiased" });
      return { barycenter: Array.from(r.barycenter), converged: r.converged };
    }
    case "gromov": {
      const r = api.entropicGromovWasserstein(p.C1, p.C2, p.a, p.b, {
        ...options, maxIter: 1000, innerMaxIter: 100000, initialPlan: p.initialPlan,
      });
      return { plan: Array.from(r.plan), cost: r.cost, converged: r.converged };
    }
    default: throw new Error(`Unknown upstream case kind: ${c.kind}`);
  }
}

function close(actual, expected, tolerance, label) {
  assert.equal(typeof actual, "number", label);
  assert.ok(Number.isFinite(actual), `${label}: nonfinite result`);
  if (tolerance === 0) assert.equal(actual, expected, label);
  else assert.ok(Math.abs(actual - expected) <= tolerance, `${label}: ${actual} vs ${expected}, absolute tolerance ${tolerance}`);
}

export function compare(c, actual, entry) {
  // Every pinned local result is explained in that package's DISAGREEMENTS.md.
  // Keep the upstream expected output alongside it so neither side is erased.
  const expected = c.known_disagreement ? c.ours : c.expected;
  if (c.upstream_expected?.total_cost !== undefined) {
    close(actual.cost + c.offset, c.upstream_expected.total_cost, entry.tolerance.absolute, `${c.id}: original flow objective`);
  }
  assert.ok(expected && !expected.classification, `${c.id}: unresolved reference needs an explicit disagreement record`);
  if (c.reference_unresolved) assert.ok(c.known_disagreement, `${c.id}: unaccepted reference`);
  for (const [field, value] of Object.entries(expected)) {
    if (typeof value === "boolean" || typeof value === "string") assert.equal(actual[field], value, `${c.id}: ${field}`);
    else if (Array.isArray(value)) {
      // Optimal EMD plans need not be unique. Feasibility/duality are checked
      // above, and the optimal objective below, rather than a tied permutation.
      if ((c.kind === "emd" || c.kind === "emd_1d") && !c.known_disagreement) continue;
      assert.equal(actual[field]?.length, value.length, `${c.id}: ${field} length`);
      value.forEach((v, i) => close(actual[field][i], v, entry.tolerance.absolute, `${c.id}: ${field}[${i}]`));
    } else close(actual[field], value, entry.tolerance.absolute, `${c.id}: ${field}`);
  }
  if ("converged" in actual && !c.known_disagreement) assert.equal(actual.converged, true, `${c.id}: solver did not converge`);
}

export function register(packageName) {
  const directory = new URL(`${packageName}/`, fixtureRoot);
  const manifest = JSON.parse(readFileSync(new URL("MANIFEST.json", directory), "utf8"));
  assert.equal(manifest.schema_version, 1);
  const files = manifest.cases.map((entry) => entry.file);
  assert.equal(new Set(files).size, files.length, "Duplicate fixture files");
  const onDisk = readdirSync(directory).filter((file) => file.endsWith(".json") && file !== "MANIFEST.json").sort();
  assert.deepEqual(files.toSorted(), onDisk, "Every case JSON must be listed and run");
  for (const entry of manifest.cases) {
    const c = JSON.parse(readFileSync(new URL(entry.file, directory), "utf8"));
    assert.equal(entry.id, c.id);
    assert.equal(entry.status, "converted");
    assert.ok(entry.sources.length > 0);
    for (const source of entry.sources) {
      assert.match(source.commit, /^[a-f0-9]{40}$/);
      for (const field of ["source_url", "repository_url", "version", "original_path", "test_name", "license"]) assert.ok(source[field]);
    }
    assert.ok(Number.isFinite(entry.tolerance.absolute) && entry.tolerance.absolute >= 0);
    const suffix = c.known_disagreement ? " (known disagreement, see DISAGREEMENTS.md)" : "";
    test(`${packageName}: ${c.id}${suffix}`, () => compare(c, execute(c), entry));
  }
}
