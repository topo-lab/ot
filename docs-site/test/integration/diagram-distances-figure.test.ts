/**
 * Integration test of the Persistence-diagram distances figure, ported from the tda docs: builds the figure's
 * inputs with src/figures/diagram-distances-figure.ts, runs diagramBottleneck and diagramWasserstein from the
 * vendored @topolab/ot, and checks every displayed distance and matching against a brute-force enumeration of
 * all partial bijections. Run by `npm run test:integration`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import { load, diagramBottleneck, diagramWasserstein } from "@topolab/ot";
import {
  DOMAIN_MAX,
  DOMAIN_MIN,
  INITIAL_D,
  INITIAL_E,
  WASSERSTEIN_ORDERS,
  clampPoint,
  clonePoints,
  flattenDiagram,
  formatFixed,
  isAttainingSegment,
  matchingSegments,
  type DiagramPoint,
} from "../../src/figures/diagram-distances-figure.ts";

await load();

/** L-infinity ground distance between two finite diagram points. */
function linf(a: DiagramPoint, b: DiagramPoint): number {
  return Math.max(Math.abs(a.birth - b.birth), Math.abs(a.death - b.death));
}

/** L-infinity distance from a finite diagram point to the diagonal y = x. */
function diagCost(p: DiagramPoint): number {
  return (p.death - p.birth) / 2;
}

/**
 * Independent brute-force solver over all partial bijections between D and E.
 * Exact for small diagrams (for n = m = 3 there are only 34 partial bijections).
 */
function bruteForceDistances(
  D: readonly DiagramPoint[],
  E: readonly DiagramPoint[],
  orders: readonly number[],
): { bottleneck: number; wasserstein: Map<number, number> } {
  const n = D.length;
  const m = E.length;
  const usedE = new Array<boolean>(m).fill(false);
  const pairOfD = new Array<number>(n).fill(-1);

  let bestBottleneck = Infinity;
  const bestW = new Map<number, number>(orders.map((q) => [q, Infinity]));

  function search(i: number) {
    if (i === n) {
      let maxCost = 0;
      const costs: number[] = [];
      for (let a = 0; a < n; a++) {
        const j = pairOfD[a]!;
        const c = j >= 0 ? linf(D[a]!, E[j]!) : diagCost(D[a]!);
        costs.push(c);
        if (c > maxCost) maxCost = c;
      }
      for (let b = 0; b < m; b++) {
        if (!usedE[b]) {
          const c = diagCost(E[b]!);
          costs.push(c);
          if (c > maxCost) maxCost = c;
        }
      }
      if (maxCost < bestBottleneck) bestBottleneck = maxCost;
      for (const q of orders) {
        let sum = 0;
        for (const c of costs) sum += Math.pow(c, q);
        const w = Math.pow(sum, 1 / q);
        if (w < bestW.get(q)!) bestW.set(q, w);
      }
      return;
    }
    // Option 1: match D[i] to the diagonal.
    pairOfD[i] = -1;
    search(i + 1);
    // Option 2: match D[i] to any unused E[j].
    for (let j = 0; j < m; j++) {
      if (usedE[j]) continue;
      usedE[j] = true;
      pairOfD[i] = j;
      search(i + 1);
      usedE[j] = false;
    }
  }

  search(0);
  return { bottleneck: bestBottleneck, wasserstein: bestW };
}

/** Verify that a returned matching is a valid partial bijection covering every off-diagonal point once. */
function assertValidMatching(D: readonly DiagramPoint[], E: readonly DiagramPoint[], matching: ArrayLike<number>) {
  assert.equal(matching.length % 2, 0);
  const seenD = new Set<number>();
  const seenE = new Set<number>();
  for (let k = 0; k < matching.length; k += 2) {
    const i = matching[k]!;
    const j = matching[k + 1]!;
    assert.ok(i >= -1 && i < D.length, `D index out of range: ${i}`);
    assert.ok(j >= -1 && j < E.length, `E index out of range: ${j}`);
    assert.ok(i >= 0 || j >= 0, "matching must not contain [-1, -1]");
    if (i >= 0) {
      assert.ok(!seenD.has(i), `duplicate D index ${i}`);
      seenD.add(i);
    }
    if (j >= 0) {
      assert.ok(!seenE.has(j), `duplicate E index ${j}`);
      seenE.add(j);
    }
  }
  for (let i = 0; i < D.length; i++) {
    if (D[i]!.death > D[i]!.birth) assert.ok(seenD.has(i), `off-diagonal D[${i}] unmatched`);
  }
  for (let j = 0; j < E.length; j++) {
    if (E[j]!.death > E[j]!.birth) assert.ok(seenE.has(j), `off-diagonal E[${j}] unmatched`);
  }
}

/** Canonical set of matched pairs "(i,j)" for comparing two matchings regardless of segment order. */
function matchingKey(matching: ArrayLike<number>): string {
  const pairs: string[] = [];
  for (let k = 0; k + 1 < matching.length; k += 2) pairs.push(`${matching[k]}:${matching[k + 1]}`);
  return pairs.sort().join("|");
}

/** Check bottleneck and all Wasserstein orders on (D, E) against the brute-force oracle. */
function verifyState(label: string, D: readonly DiagramPoint[], E: readonly DiagramPoint[]) {
  const flatD = flattenDiagram(D);
  const flatE = flattenDiagram(E);
  const expected = bruteForceDistances(D, E, WASSERSTEIN_ORDERS);

  const b = diagramBottleneck(flatD, flatE);
  assertValidMatching(D, E, b.matching);
  const bSegs = matchingSegments(D, E, b.matching);
  const bFromSegs = bSegs.reduce((acc, s) => Math.max(acc, s.linfCost), 0);
  assert.ok(
    Math.abs(b.distance - bFromSegs) < 1e-12,
    `${label}: bottleneck distance ${b.distance} != max segment cost ${bFromSegs}`,
  );
  assert.ok(
    Math.abs(b.distance - expected.bottleneck) < 1e-12,
    `${label}: bottleneck ${b.distance} != brute force ${expected.bottleneck}`,
  );
  if (b.distance > 0) {
    assert.ok(
      bSegs.some((s) => isAttainingSegment(s, b.distance)),
      `${label}: at least one segment must attain positive bottleneck distance`,
    );
  }

  let prevW = Infinity;
  for (const q of WASSERSTEIN_ORDERS) {
    const w = diagramWasserstein(flatD, flatE, { order: q });
    assertValidMatching(D, E, w.matching);
    const wSegs = matchingSegments(D, E, w.matching);
    const wFromSegs = Math.pow(
      wSegs.reduce((acc, s) => acc + Math.pow(s.linfCost, q), 0),
      1 / q,
    );
    assert.ok(
      Math.abs(w.distance - wFromSegs) < 1e-12,
      `${label} (q=${q}): W_q ${w.distance} != norm of segment costs ${wFromSegs}`,
    );
    const expW = expected.wasserstein.get(q)!;
    assert.ok(Math.abs(w.distance - expW) < 1e-12, `${label} (q=${q}): W_q ${w.distance} != brute force ${expW}`);
    // For any finite diagrams, W_1 >= W_2 >= W_4 >= d_B.
    assert.ok(w.distance <= prevW + 1e-12, `${label}: W_${q} should not exceed previous order`);
    assert.ok(w.distance >= b.distance - 1e-12, `${label}: W_${q} must be >= d_B`);
    prevW = w.distance;
  }
}

test("default state: exact values, unique attaining segment, and the figure's matching-switch story", () => {
  verifyState("default", INITIAL_D, INITIAL_E);

  const flatD = flattenDiagram(INITIAL_D);
  const flatE = flattenDiagram(INITIAL_E);
  const b = diagramBottleneck(flatD, flatE);
  const w1 = diagramWasserstein(flatD, flatE, { order: 1 });
  const w2 = diagramWasserstein(flatD, flatE, { order: 2 });
  const w4 = diagramWasserstein(flatD, flatE, { order: 4 });

  // Exact displayed numbers on the default diagrams.
  assert.equal(formatFixed(b.distance), "0.850");
  assert.equal(formatFixed(w1.distance), "2.200");
  assert.equal(formatFixed(w2.distance), "1.242");
  assert.equal(formatFixed(w4.distance), "0.987");

  // Unique bottleneck-attaining segment is D2 -> diagonal (0.85).
  const bSegs = matchingSegments(INITIAL_D, INITIAL_E, b.matching);
  const attaining = bSegs.filter((s) => isAttainingSegment(s, b.distance));
  assert.equal(attaining.length, 1);
  assert.equal(attaining[0]!.dIndex, 1);
  assert.equal(attaining[0]!.eIndex, -1);

  // Story: q = 1 chooses a different matching from bottleneck; q = 2 and q = 4 switch to bottleneck.
  assert.notEqual(matchingKey(w1.matching), matchingKey(b.matching));
  assert.equal(matchingKey(w2.matching), matchingKey(b.matching));
  assert.equal(matchingKey(w4.matching), matchingKey(b.matching));

  // Monotone convergence W_1 > W_2 > W_4 > d_B.
  assert.ok(w1.distance > w2.distance);
  assert.ok(w2.distance > w4.distance);
  assert.ok(w4.distance > b.distance);
});

test("interactive states: moving points via sliders or drag matches brute force across all orders", () => {
  // Move default selected point D2 (index 1): birth slider positions (0.2, min 0, max 2.5 on diagonal).
  for (const birth of [DOMAIN_MIN, 0.2, 2.5]) {
    const D = clonePoints(INITIAL_D);
    D[1] = clampPoint(birth, D[1]!.death);
    verifyState(`D2 birth=${birth}`, D, INITIAL_E);
  }

  // Move D2 death slider to extremes (min 0.8 on diagonal, max 4.0).
  for (const death of [0.8, 3.5, DOMAIN_MAX]) {
    const D = clonePoints(INITIAL_D);
    D[1] = clampPoint(D[1]!.birth, death);
    verifyState(`D2 death=${death}`, D, INITIAL_E);
  }

  // Edit an E point (E1 moved close to D1, E3 moved to upper-left).
  const E1Close = clonePoints(INITIAL_E);
  E1Close[0] = clampPoint(0.35, 2.95);
  verifyState("E1 near D1", INITIAL_D, E1Close);

  const E3Moved = clonePoints(INITIAL_E);
  E3Moved[2] = clampPoint(0.5, 3.8);
  verifyState("E3 moved", INITIAL_D, E3Moved);

  // Identical diagrams: all distances are 0.
  verifyState("identical D=E", INITIAL_D, clonePoints(INITIAL_D));
  const zeroB = diagramBottleneck(flattenDiagram(INITIAL_D), flattenDiagram(INITIAL_D));
  assert.equal(zeroB.distance, 0);
  assert.equal(formatFixed(zeroB.distance), "0.000");

  // All points collapsed onto the diagonal: all distances are 0.
  const diagD = INITIAL_D.map((p) => clampPoint(p.birth, p.birth));
  const diagE = INITIAL_E.map((p) => clampPoint(p.death, p.death));
  verifyState("all on diagonal", diagD, diagE);
  assert.equal(diagramBottleneck(flattenDiagram(diagD), flattenDiagram(diagE)).distance, 0);
});

test("specific edited state for e2e cross-check: D2 birth=0.2, D2 death=4.0, and E3 death=4.0", () => {
  // D2 birth = 0.2 -> D2=(0.2, 2.5): D1<->E1 (0.8), D2->diag (1.15), D3<->E2 (0.3), E3->diag (0.3).
  const dBirthMoved = clonePoints(INITIAL_D);
  dBirthMoved[1] = clampPoint(0.2, dBirthMoved[1]!.death);
  const b1 = diagramBottleneck(flattenDiagram(dBirthMoved), flattenDiagram(INITIAL_E));
  const w1 = diagramWasserstein(flattenDiagram(dBirthMoved), flattenDiagram(INITIAL_E), { order: 1 });
  const exp1 = bruteForceDistances(dBirthMoved, INITIAL_E, [1]);
  assert.ok(Math.abs(b1.distance - exp1.bottleneck) < 1e-12);
  assert.ok(Math.abs(w1.distance - exp1.wasserstein.get(1)!) < 1e-12);
  assert.equal(formatFixed(b1.distance), "1.150");
  assert.equal(formatFixed(w1.distance), "2.550");

  // D2 death = 4.0 -> D2=(0.8, 4.0): D1<->E1 (0.8), D2<->E2 (1.2), D3->diag (1.0), E3->diag (0.3).
  const dDeathMoved = clonePoints(INITIAL_D);
  dDeathMoved[1] = clampPoint(dDeathMoved[1]!.birth, 4.0);
  const b2 = diagramBottleneck(flattenDiagram(dDeathMoved), flattenDiagram(INITIAL_E));
  const exp2 = bruteForceDistances(dDeathMoved, INITIAL_E, [1]);
  assert.ok(Math.abs(b2.distance - exp2.bottleneck) < 1e-12);
  assert.equal(formatFixed(b2.distance), "1.200");

  // E3 moved to (2.8, 4.0) (death slider max while E3 selected): E3->diag grows from 0.3 to 0.6.
  const eDeathMoved = clonePoints(INITIAL_E);
  eDeathMoved[2] = clampPoint(eDeathMoved[2]!.birth, 4.0);
  const b3 = diagramBottleneck(flattenDiagram(INITIAL_D), flattenDiagram(eDeathMoved));
  const w3 = diagramWasserstein(flattenDiagram(INITIAL_D), flattenDiagram(eDeathMoved), { order: 1 });
  const exp3 = bruteForceDistances(INITIAL_D, eDeathMoved, [1]);
  assert.ok(Math.abs(b3.distance - exp3.bottleneck) < 1e-12);
  assert.ok(Math.abs(w3.distance - exp3.wasserstein.get(1)!) < 1e-12);
  assert.equal(formatFixed(b3.distance), "0.850");
  assert.equal(formatFixed(w3.distance), "2.500");
});

test("each computation of the figure (both distances) finishes within 2 s", () => {
  for (const q of WASSERSTEIN_ORDERS) {
    const t = performance.now();
    diagramBottleneck(flattenDiagram(INITIAL_D), flattenDiagram(INITIAL_E));
    diagramWasserstein(flattenDiagram(INITIAL_D), flattenDiagram(INITIAL_E), { order: q });
    const ms = performance.now() - t;
    assert.ok(ms < 2000, `q = ${q}: ${ms.toFixed(2)} ms`);
  }
});
