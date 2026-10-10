#!/usr/bin/env python3
"""Exact optima for the scale and cluster cases of the exact solver:
writes test/fixtures/emd_exact.json.

Each case is n points x and m points y in the plane with the cost
c_ij = d_ij^q * scale, d_ij = sqrt(dx*dx + dy*dy), d^q evaluated as d, d*d or
d*d*d, then multiplied by `scale` (the tests compute the same expressions).
Masses are uniform (1/n) unless `a`/`b` are given.

Oracle: an exact min-cost flow. Every cost and mass is a binary fraction;
scaled to a common denominator they are integers, and networkx's network
simplex on Python integers does not round. The optimal value is written
rounded to the nearest double, with the optimal plan (a permutation for
uniform masses, `assignment[i] = j`). SciPy's linear_sum_assignment is run as
a second oracle on the uniform cases and recorded when it disagrees.

    python3 scripts/gen_exact_fixtures.py      # needs numpy, scipy, networkx
    python3 scripts/gen_exact_fixtures.py --out /tmp/x/emd_exact.json   # elsewhere, fixtures untouched
"""
import argparse
import json
import math
import os
from fractions import Fraction

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", default=os.path.join(HERE, "..", "test", "fixtures", "emd_exact.json"),
                    help="Write here instead (to check live oracles without overwriting the committed fixture)")
OUT = parser.parse_args().out


def cost(x, y, q, scale):
    dx = x[:, None, 0] - y[None, :, 0]
    dy = x[:, None, 1] - y[None, :, 1]
    d = np.sqrt(dx * dx + dy * dy)
    c = d if q == 1 else (d * d if q == 2 else d * d * d)
    return c * scale


def lcm_den(fs):
    den = 1
    for f in fs:
        den = den * f.denominator // math.gcd(den, f.denominator)
    return den


def exact_optimum(a, b, C):
    """Minimum of <P, C> over P >= 0 with P 1 = a, P^T 1 = b, in exact arithmetic."""
    n, m = C.shape
    fa = [Fraction(float(v)) for v in a]
    fb = [Fraction(float(v)) for v in b]
    assert sum(fa) == sum(fb), "masses must balance exactly"
    den = lcm_den(fa + fb)
    fc = [Fraction(float(v)) for v in C.ravel()]
    cden = lcm_den(fc)
    G = nx.DiGraph()
    for i in range(n):
        G.add_node(("x", i), demand=-int(fa[i] * den))
    for j in range(m):
        G.add_node(("y", j), demand=int(fb[j] * den))
    for i in range(n):
        for j in range(m):
            G.add_edge(("x", i), ("y", j), weight=int(fc[i * m + j] * cden))
    total, flow = nx.network_simplex(G)
    plan = {}
    for i in range(n):
        for (_, j), f in flow[("x", i)].items():
            if f:
                plan[(i, j)] = Fraction(f, den)
    return Fraction(total, den * cden), plan


def unit_square(rng, k):
    return rng.random((k, 2))


def far(pts, shift):
    pts = pts.copy()
    pts[:, 0] += shift
    return pts


cases = []


def add(name, x, y, q, scale, a=None, b=None):
    n, m = len(x), len(y)
    C = cost(x, y, q, scale)
    wa = np.full(n, 1.0 / n) if a is None else a
    wb = np.full(m, 1.0 / m) if b is None else b
    opt, plan = exact_optimum(wa, wb, C)
    case = {"name": name, "q": q, "scale": scale, "x": x.ravel().tolist(), "y": y.ravel().tolist(),
            "optimum": float(opt)}
    if a is not None:
        case["a"] = a.tolist()
        case["b"] = b.tolist()
    else:
        assert n == m and len(plan) == n, "uniform masses: the exact plan is a permutation"
        assign = [None] * n
        for (i, j) in plan:
            assign[i] = j
        case["assignment"] = assign
        r, c = linear_sum_assignment(C)
        lsa = sum(Fraction(float(C[i, j])) for i, j in zip(r, c)) / n
        if list(c) != assign or lsa != sum(Fraction(float(C[i, j])) for i, j in enumerate(assign)) / n:
            case["scipy_lsa_relative_excess"] = float((lsa - opt) / opt)
    cases.append(case)
    print(name, n, m, "optimum", float(opt), "lsa" if "scipy_lsa_relative_excess" not in case else
          f"lsa differs by {case['scipy_lsa_relative_excess']:.3e}", flush=True)


rng = np.random.default_rng(20261005)
# costs far below 1: the old artificial cost (max C + 1)(n + m + 1) was absolute
for q in (1, 2, 3):
    for n in (100, 250):
        add(f"tiny_q{q}_n{n}", unit_square(rng, n), unit_square(rng, n), q, 1e-150)
# two equal clusters 1e6 apart at q = 3: the pricing tolerance followed the cross costs
x = np.concatenate([unit_square(rng, 80), far(unit_square(rng, 80), 1e6)])
y = np.concatenate([unit_square(rng, 80), far(unit_square(rng, 80), 1e6)])
add("clusters_q3_n160_D1e6", x, y, 3, 1.0)
# weighted clusters 1e3 apart at q = 3 (3/4 and 1/4 of the points), the same masses on both sides
x = np.concatenate([unit_square(rng, 120), far(unit_square(rng, 40), 1e3)])
y = np.concatenate([unit_square(rng, 120), far(unit_square(rng, 40), 1e3)])
w = rng.random(160) + 0.05
w = w / w.sum()
add("weighted_clusters_q3_n160_D1e3", x, y, 3, 1.0, w, w.copy())
# clusters of different sizes on the two sides: 24 of 120 units must cross 1e6 at q = 3, so
# the potentials of one cluster sit near 1e18 while its own costs are below 1
x = np.concatenate([unit_square(rng, 72), far(unit_square(rng, 48), 1e6)])
y = np.concatenate([unit_square(rng, 48), far(unit_square(rng, 72), 1e6)])
add("forced_crossing_q3_n120_D1e6", x, y, 3, 1.0)

doc = ("Exact optima (networkx network_simplex on integers: costs and masses are binary fractions, "
       "scaled exactly to integers) for cost d^q * scale, d = sqrt(dx*dx + dy*dy), d^q as d, d*d or d*d*d; "
       "masses 1/n unless a and b are given. 'assignment' is the exact optimal permutation for uniform "
       "masses. Generated by scripts/gen_exact_fixtures.py; SciPy linear_sum_assignment agrees unless "
       "'scipy_lsa_relative_excess' is present.")
with open(OUT, "w") as f:
    json.dump({"oracle": doc, "cases": cases}, f, separators=(",", ":"))
print("wrote", OUT, os.path.getsize(OUT), "bytes")
