"""The repository's committed bit fixtures, which the npm package's tests also read.

``random_directions.json`` (every case's SHA-256, first and last row, and the
argument errors) and ``diagram_wasserstein_bits.json`` (the distance's bits and
the matching of ``@topolab/tda``'s ``diagramWasserstein``) hold the bits the npm
docs say do not depend on the host; they are compared exactly.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

import topolab_ot as ot

FIXTURES = Path(__file__).resolve().parents[2] / "test" / "fixtures"
pytestmark = pytest.mark.skipif(not FIXTURES.is_dir(), reason="needs the repository's test/fixtures")


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def hexbits(x: float) -> str:
    return np.float64(x).view(np.uint64).item().to_bytes(8, "big").hex()


def test_random_directions_bit_for_bit():
    fx = load("random_directions")
    assert len(fx["cases"]) == 468
    for c in fx["cases"]:
        out = ot.random_directions(c["count"], c["d"]) if c["seed"] is None else ot.random_directions(c["count"], c["d"], seed=c["seed"])
        what = f"count={c['count']} d={c['d']} seed={c['seed']}"
        assert out.shape == (c["count"], c["d"]), what
        assert [hexbits(v) for v in out[0]] == c["first"], what
        assert [hexbits(v) for v in out[-1]] == c["last"], what
        assert hashlib.sha256(out.astype("<f8").tobytes()).hexdigest() == c["sha256"], what


# the fixture's argument errors that Python can pass the same way (no strings, None or options objects)
BAD = {
    "count 0": (0, 3), "count -1": (-1, 3), "count 1.5": (1.5, 3), "count 2^32": (2**32, 1), "count NaN": (math.nan, 3),
    "d 0": (4, 0), "d 2.5": (4, 2.5), "count · d over 2^31 − 1": (46341, 46341), "count · d = 2^31": (65536, 32768),
    "seed 1.5": (4, 3, 1.5), "seed 2^53": (4, 3, 2**53), "seed -2^53": (4, 3, -(2**53)), "seed NaN": (4, 3, math.nan),
    "seed Infinity": (4, 3, math.inf), "count and d bad": (0, 0),
}


def test_random_directions_errors():
    errors = {e["label"]: e for e in load("random_directions")["errors"]}
    for label, args in BAD.items():
        e = errors[label]
        assert e["throws"] == "RangeError", label
        with pytest.raises(ValueError) as info:
            ot.random_directions(*args[:2], **({"seed": args[2]} if len(args) > 2 else {}))
        assert str(info.value) == e["message"], label


def num(v):
    return math.inf if v == "inf" else -math.inf if v == "-inf" else v


def test_diagram_wasserstein_has_tda_bits():
    compared = 0
    for c in load("diagram_wasserstein_bits")["cases"]:
        x = np.array([num(v) for v in c["x"]], dtype=np.float64)
        y = np.array([num(v) for v in c["y"]], dtype=np.float64)
        for e in c["results"]:
            r = ot.diagram_wasserstein(x, y, order=e["order"], internal_p=num(e["internal_p"]))
            what = f"{c['name']} order={e['order']} internal_p={e['internal_p']}"
            assert hexbits(r.distance) == e["bits"], what
            assert r.matching.reshape(-1).tolist() == e["matching"], what
            compared += 1
    assert compared >= 1300
