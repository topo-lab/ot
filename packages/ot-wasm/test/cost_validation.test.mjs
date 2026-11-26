import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { load, pairwiseCost, pointCloud } from "../dist/src/index.js";
await load(readFileSync(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));

const cloud = (coords, d = 1) => ({ coords: Float64Array.from(coords), d });

test("pairwise costs reject nonfinite coordinates and overflow", () => {
  for (const value of [NaN, Infinity, -Infinity]) {
    assert.throws(() => pairwiseCost(cloud([value]), cloud([0])), (e) => e instanceof RangeError && /x/.test(e.message));
    assert.throws(() => pairwiseCost(cloud([0]), cloud([value])), (e) => e instanceof RangeError && /y/.test(e.message));
  }
  assert.throws(() => pairwiseCost(cloud([1e200]), cloud([0])), { name: "RangeError", message: "a squared distance between points of x and y overflows: rescale the points" });
});

test("pairwise costs reject invalid dimensions, metrics and Minkowski exponents", () => {
  for (const d of [1.5, NaN, Infinity, 0, -1]) assert.throws(() => pairwiseCost(cloud([0, 1], d), cloud([0, 1], 1)), { name: "RangeError", message: new RegExp(`^x\\.d must be an integer`) });
  assert.throws(() => pairwiseCost(cloud([0, 1, 2, 3], 2), cloud([0, 1, 2], 3)), { name: "RangeError", message: "y.d must equal x.d (2), got 3" });
  assert.throws(() => pairwiseCost(cloud([0, 1, 2], 2), cloud([0, 1], 2)), { name: "RangeError", message: /^x\.coords must hold a positive whole number of points/ });
  assert.throws(() => pairwiseCost(cloud([]), cloud([0])), { name: "RangeError", message: /^x\.coords/ });
  assert.throws(() => pairwiseCost(cloud([0]), cloud([1]), { metric: "unknown" }), { name: "RangeError", message: 'metric must be "sqeuclidean" or "euclidean" or "minkowski", got "unknown"' });
  for (const p of [NaN, Infinity, 0.5]) assert.throws(() => pairwiseCost(cloud([0]), cloud([1]), { metric: "minkowski", p }), { name: "RangeError", message: /^p must be finite and ≥ 1, got / });
});

test("pairwise costs take point clouds, not bare arrays", () => {
  assert.throws(() => pairwiseCost([0, 1], [0, 1]), { name: "TypeError", message: /^x must be a point cloud \{ coords: Float64Array, d: number \}/ });
  assert.throws(() => pairwiseCost({ coords: [0, 1], d: 1 }, cloud([0])), { name: "TypeError", message: /^x must be a point cloud/ });
  assert.throws(() => pairwiseCost(cloud([0]), cloud([1]), "euclidean"), { name: "TypeError", message: "opts must be an object, got string euclidean" });
  assert.throws(() => pairwiseCost(cloud([0]), cloud([1]), { metric: 1 }), { name: "TypeError", message: "metric must be a string, got number 1" });
  assert.throws(() => pairwiseCost(cloud([0]), cloud([1]), { metric: "minkowski", p: "3" }), { name: "TypeError", message: "p must be a number, got string 3" });
  // a Minkowski exponent is read only for "minkowski"
  assert.deepEqual(Array.from(pairwiseCost(cloud([0]), cloud([3]), { metric: "euclidean", p: 0.5 })), [3]);
});

test('"minkowski" is the p-norm distance of SciPy\'s cdist and POT\'s ot.dist, not its p-th power', () => {
  const o = cloud([0, 0], 2), q = cloud([3, 4], 2);
  // (0,0) to (3,4): cityblock 7, Euclidean 5, p = 3: 91^(1/3)
  assert.deepEqual(Array.from(pairwiseCost(o, q, { metric: "minkowski", p: 1 })), [7]);
  assert.deepEqual(Array.from(pairwiseCost(o, q, { metric: "minkowski" })), [5], "p = 2 by default");
  assert.ok(Math.abs(pairwiseCost(o, q, { metric: "minkowski", p: 3 })[0] - Math.cbrt(91)) < 1e-14);
  // one coordinate: |x − y| for every p (0.1 returned 27 here)
  assert.deepEqual(Array.from(pairwiseCost(cloud([0]), cloud([3]), { metric: "minkowski", p: 3 })), [3]);
  // the W_p ground cost is its p-th power, which the caller takes
  const W3 = pairwiseCost(o, q, { metric: "minkowski", p: 3 }).map((v) => v ** 3);
  assert.ok(Math.abs(W3[0] - 91) < 1e-12);
  // no overflow or underflow of the intermediate powers
  assert.equal(pairwiseCost(cloud([0, 0], 2), cloud([1.1, 0], 2), { metric: "minkowski", p: 1e4 })[0], 1.1);
  assert.equal(pairwiseCost(cloud([1e200], 1), cloud([0], 1), { metric: "minkowski", p: 2.5 })[0], 1e200);
});

test("pointCloud converts rows of coordinates", () => {
  const c = pointCloud([[0, 1], [2, 3], [4, 5]]);
  assert.equal(c.d, 2);
  assert.ok(c.coords instanceof Float64Array);
  assert.deepEqual(Array.from(c.coords), [0, 1, 2, 3, 4, 5]);
  assert.deepEqual(Array.from(pointCloud([Float32Array.of(1.5)]).coords), [1.5]);
  assert.deepEqual(Object.keys(c).sort(), ["coords", "d"]);
  assert.deepEqual(Array.from(pairwiseCost(c, pointCloud([[0, 1]]))), [0, 8, 32]);
  assert.throws(() => pointCloud([]), { name: "RangeError", message: "rows must hold at least one point" });
  assert.throws(() => pointCloud([[]]), { name: "RangeError", message: "rows[0] must have at least one coordinate" });
  assert.throws(() => pointCloud([[0, 1], [2]]), { name: "RangeError", message: "rows[1] has 1 coordinates, rows[0] has 2" });
  assert.throws(() => pointCloud(null), { name: "TypeError", message: "rows must be an array of rows, got null" });
  assert.throws(() => pointCloud([5]), { name: "TypeError", message: "rows[0] must be an array of numbers, got number 5" });
  assert.throws(() => pointCloud([[0], 5]), { name: "TypeError", message: "rows[1] must be an array of numbers, got number 5" });
});
