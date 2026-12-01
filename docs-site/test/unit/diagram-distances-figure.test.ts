/**
 * Unit tests of the Persistence-diagram distances figure's pure helpers (src/figures/diagram-distances-figure.ts),
 * ported from the tda docs' figure. Run by `npm run test:unit`.
 */
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  DOMAIN_MAX,
  DOMAIN_MIN,
  H,
  HIT_RADIUS_SVG,
  INITIAL_D,
  INITIAL_E,
  PAD,
  TICKS,
  W,
  WASSERSTEIN_ORDERS,
  clampPoint,
  clonePoints,
  diagonalProjection,
  diamondPath,
  findNearestPoint,
  flattenDiagram,
  formatFixed,
  invX,
  invY,
  isAttainingSegment,
  matchingSegments,
  pointLabel,
  sx,
  sy,
  type DiagramPoint,
} from "../../src/figures/diagram-distances-figure.ts";

test("constants: initial diagrams sit strictly above the diagonal inside the domain, ticks cover [min, max]", () => {
  assert.equal(INITIAL_D.length, 3);
  assert.equal(INITIAL_E.length, 3);
  for (const p of [...INITIAL_D, ...INITIAL_E]) {
    assert.ok(p.birth >= DOMAIN_MIN && p.birth < p.death && p.death <= DOMAIN_MAX);
  }
  assert.deepEqual([...WASSERSTEIN_ORDERS], [1, 2, 4]);
  for (const q of WASSERSTEIN_ORDERS) assert.ok(Number.isFinite(q) && q >= 1);

  assert.equal(TICKS[0], DOMAIN_MIN);
  assert.equal(TICKS[TICKS.length - 1], DOMAIN_MAX);
  for (let i = 0; i < TICKS.length; i++) {
    assert.equal(TICKS[i], Math.round(TICKS[i]!));
    if (i > 0) assert.ok(TICKS[i]! > TICKS[i - 1]!);
  }
});

test("clonePoints: deep-copies arrays of points, including empty and single-point inputs", () => {
  assert.deepEqual(clonePoints([]), []);
  const single = clonePoints([{ birth: 1.2, death: 3.4 }]);
  assert.deepEqual(single, [{ birth: 1.2, death: 3.4 }]);

  const copy = clonePoints(INITIAL_D);
  assert.deepEqual(copy, [...INITIAL_D]);
  assert.notEqual(copy, INITIAL_D);
  copy[0]!.birth = 99;
  assert.equal(INITIAL_D[0]!.birth, 0.3);
});

test("flattenDiagram: interleaves birth and death coordinates", () => {
  assert.deepEqual(flattenDiagram([]), []);
  assert.deepEqual(flattenDiagram([{ birth: 0.5, death: 2.5 }]), [0.5, 2.5]);
  assert.deepEqual(flattenDiagram(INITIAL_D), [0.3, 2.9, 0.8, 2.5, 1.7, 3.7]);
  assert.deepEqual(flattenDiagram([{ birth: 1, death: 1 }]), [1, 1]);
});

test("clampPoint: rounds to two decimals and enforces DOMAIN_MIN <= birth <= death <= DOMAIN_MAX", () => {
  assert.deepEqual(clampPoint(1.234, 2.567), { birth: 1.23, death: 2.57 });
  // Out-of-bounds extremes and slider endpoints.
  assert.deepEqual(clampPoint(-5, -1), { birth: DOMAIN_MIN, death: DOMAIN_MIN });
  assert.deepEqual(clampPoint(10, 20), { birth: DOMAIN_MAX, death: DOMAIN_MAX });
  assert.deepEqual(clampPoint(DOMAIN_MIN, DOMAIN_MIN), { birth: 0, death: 0 });
  assert.deepEqual(clampPoint(DOMAIN_MIN, DOMAIN_MAX), { birth: 0, death: 4 });
  assert.deepEqual(clampPoint(DOMAIN_MAX, DOMAIN_MAX), { birth: 4, death: 4 });
  // Inverted death < birth snaps death up to birth.
  assert.deepEqual(clampPoint(2.5, 1.2), { birth: 2.5, death: 2.5 });
  assert.deepEqual(clampPoint(DOMAIN_MAX, DOMAIN_MIN), { birth: 4, death: 4 });
  // Near-diagonal rounding preserves birth <= death.
  const near = clampPoint(1.006, 1.002);
  assert.deepEqual(near, { birth: 1.01, death: 1.01 });
  assert.ok(near.birth <= near.death);
});

test("diagonalProjection: projects onto y = x at L-infinity distance (death - birth) / 2", () => {
  const p = { birth: 0.3, death: 2.9 };
  const proj = diagonalProjection(p);
  assert.equal(proj.birth, proj.death);
  assert.ok(Math.abs(proj.birth - 1.6) < 1e-12);
  const linf = Math.max(Math.abs(p.birth - proj.birth), Math.abs(p.death - proj.death));
  assert.ok(Math.abs(linf - (p.death - p.birth) / 2) < 1e-12);

  assert.deepEqual(diagonalProjection({ birth: 2, death: 2 }), { birth: 2, death: 2 });
  assert.deepEqual(diagonalProjection({ birth: 0, death: 4 }), { birth: 2, death: 2 });
});

test("matchingSegments: converts point pairs, D-to-diagonal, E-to-diagonal, Int32Array, and edge cases", () => {
  assert.deepEqual(matchingSegments(INITIAL_D, INITIAL_E, []), []);
  assert.deepEqual(matchingSegments([], [], []), []);

  const segs = matchingSegments(INITIAL_D, INITIAL_E, new Int32Array([0, 0, 1, -1, 2, 1, -1, 2, -1, -1]));
  // [-1, -1] is skipped.
  assert.equal(segs.length, 4);

  // D0=(0.3, 2.9) <-> E0=(1.1, 2.8): max(0.8, 0.1) = 0.8
  assert.equal(segs[0]!.dIndex, 0);
  assert.equal(segs[0]!.eIndex, 0);
  assert.equal(segs[0]!.toDiagonal, false);
  assert.deepEqual(segs[0]!.from, INITIAL_D[0]);
  assert.deepEqual(segs[0]!.to, INITIAL_E[0]);
  assert.ok(Math.abs(segs[0]!.linfCost - 0.8) < 1e-12);

  // D1=(0.8, 2.5) -> diagonal: (2.5 - 0.8)/2 = 0.85
  assert.equal(segs[1]!.dIndex, 1);
  assert.equal(segs[1]!.eIndex, -1);
  assert.equal(segs[1]!.toDiagonal, true);
  assert.deepEqual(segs[1]!.from, INITIAL_D[1]);
  assert.deepEqual(segs[1]!.to, diagonalProjection(INITIAL_D[1]!));
  assert.ok(Math.abs(segs[1]!.linfCost - 0.85) < 1e-12);

  // E2=(2.8, 3.4) -> diagonal: (3.4 - 2.8)/2 = 0.3
  assert.equal(segs[3]!.dIndex, -1);
  assert.equal(segs[3]!.eIndex, 2);
  assert.equal(segs[3]!.toDiagonal, true);
  assert.deepEqual(segs[3]!.from, INITIAL_E[2]);
  assert.deepEqual(segs[3]!.to, diagonalProjection(INITIAL_E[2]!));
  assert.ok(Math.abs(segs[3]!.linfCost - 0.3) < 1e-12);

  // Tie between |Δbirth| and |Δdeath|: D1=(0.8, 2.5) <-> E0=(1.1, 2.8) has both = 0.3.
  const tie = matchingSegments(INITIAL_D, INITIAL_E, [1, 0]);
  assert.equal(tie.length, 1);
  assert.ok(Math.abs(tie[0]!.linfCost - 0.3) < 1e-12);

  // Trailing unpaired index is ignored safely.
  const odd = matchingSegments(INITIAL_D, INITIAL_E, [0, 0, 1]);
  assert.equal(odd.length, 1);
});

test("formatFixed: formats finite numbers and signed infinities", () => {
  assert.equal(formatFixed(0), "0.000");
  assert.equal(formatFixed(0.85), "0.850");
  assert.equal(formatFixed(1.24197), "1.242");
  assert.equal(formatFixed(0.3, 2), "0.30");
  assert.equal(formatFixed(3, 0), "3");
  assert.equal(formatFixed(Infinity), "∞");
  assert.equal(formatFixed(-Infinity), "−∞");
});

test("pointLabel: produces 1-based D and E labels", () => {
  assert.equal(pointLabel({ side: "D", index: 0 }), "D1");
  assert.equal(pointLabel({ side: "D", index: 2 }), "D3");
  assert.equal(pointLabel({ side: "E", index: 0 }), "E1");
  assert.equal(pointLabel({ side: "E", index: 2 }), "E3");
});

test("sx, sy, invX, invY: map domain ends to panel ends and round-trip", () => {
  assert.equal(sx(DOMAIN_MIN), PAD.l);
  assert.equal(sx(DOMAIN_MAX), W - PAD.r);
  assert.equal(sy(DOMAIN_MIN), H - PAD.b);
  assert.equal(sy(DOMAIN_MAX), PAD.t);
  assert.ok(sx(1) < sx(2) && sx(2) < sx(3));
  assert.ok(sy(1) > sy(2) && sy(2) > sy(3));

  for (const v of [DOMAIN_MIN, 0.3, 1.5, 2.75, DOMAIN_MAX]) {
    assert.ok(Math.abs(invX(sx(v)) - v) < 1e-12);
    assert.ok(Math.abs(invY(sy(v)) - v) < 1e-12);
  }
  assert.ok(Math.abs(sx(invX(100)) - 100) < 1e-12);
  assert.ok(Math.abs(sy(invY(100)) - 100) < 1e-12);
});

test("diamondPath: draws a closed 4-vertex diamond around (cx, cy)", () => {
  assert.equal(diamondPath(100, 50, 7), "M100.0,43.0L107.0,50.0L100.0,57.0L93.0,50.0Z");
  assert.equal(diamondPath(12.34, 56.78, 0), "M12.3,56.8L12.3,56.8L12.3,56.8L12.3,56.8Z");
});

test("findNearestPoint: hits points inside or on HIT_RADIUS_SVG, misses outside, handles empty and ties", () => {
  assert.equal(findNearestPoint([], [], 100, 100), null);

  // Exact hit on D2 and E1.
  const d1 = INITIAL_D[1]!;
  assert.deepEqual(findNearestPoint(INITIAL_D, INITIAL_E, sx(d1.birth), sy(d1.death)), {
    side: "D",
    index: 1,
  });
  const e0 = INITIAL_E[0]!;
  assert.deepEqual(findNearestPoint(INITIAL_D, INITIAL_E, sx(e0.birth), sy(e0.death)), {
    side: "E",
    index: 0,
  });

  // Boundary at exact HIT_RADIUS_SVG hits; just beyond misses.
  const only: DiagramPoint[] = [{ birth: 2, death: 2 }];
  assert.deepEqual(findNearestPoint(only, [], sx(2) + HIT_RADIUS_SVG, sy(2)), { side: "D", index: 0 });
  assert.equal(findNearestPoint(only, [], sx(2) + HIT_RADIUS_SVG + 0.01, sy(2)), null);

  // Exact tie between overlapping D0 and E0 selects E0 (rendered on top, checked second with <=).
  assert.deepEqual(findNearestPoint(only, only, sx(2), sy(2)), { side: "E", index: 0 });
});

test("isAttainingSegment: identifies segments matching a positive attaining distance within 1e-6", () => {
  const seg = matchingSegments(INITIAL_D, INITIAL_E, [1, -1])[0]!; // linfCost = 0.85
  assert.equal(isAttainingSegment(seg, 0.85), true);
  assert.equal(isAttainingSegment(seg, 0.85 + 5e-7), true);
  assert.equal(isAttainingSegment(seg, 0.85 + 1e-5), false);
  assert.equal(isAttainingSegment(seg, null), false);
  const zeroSeg = matchingSegments([{ birth: 1, death: 1 }], [], [0, -1])[0]!;
  assert.equal(isAttainingSegment(zeroSeg, 0), false);
});
