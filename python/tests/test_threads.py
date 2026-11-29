"""The engine runs without the GIL: Python keeps running while a solve is in progress."""

from __future__ import annotations

import threading
import time

import numpy as np

import topolab_ot as ot


def test_engine_calls_release_the_gil():
    rng = np.random.default_rng(3)
    x, y = rng.random((300, 2)), rng.random((300, 2))
    M = ot.pairwise_cost(x, y)
    w = np.full(300, 1 / 300)
    # a solve of most of a second, with plain sweeps and a tolerance it does not reach
    kwargs = dict(reg=1e-3, tol=0.0, max_iter=20000, epsilon_scaling=0, overrelaxation=False)
    started = time.perf_counter()
    ot.sinkhorn(w, w, M, **kwargs)
    alone = time.perf_counter() - started

    done = threading.Event()
    result = {}

    def solve():
        result["r"] = ot.sinkhorn(w, w, M, **kwargs)
        done.set()

    t = threading.Thread(target=solve)
    ticks = 0
    t.start()
    began = time.perf_counter()
    while not done.is_set():
        ticks += 1  # pure Python, which needs the GIL
        time.perf_counter()
    elapsed = time.perf_counter() - began
    t.join()
    assert result["r"].iterations == 20000
    assert elapsed > 0.5 * alone
    # the same loop with nothing else running, for as long
    rate, end = 0, time.perf_counter() + elapsed
    while time.perf_counter() < end:
        rate += 1
    # with the GIL held through the solve, the loop would run only until the
    # interpreter's first switch request (5 ms by default), a few per cent of
    # the solve's time; without it, it runs throughout
    assert ticks > 0.2 * rate, (ticks, rate, elapsed)


def test_concurrent_solves_agree_with_serial_ones():
    rng = np.random.default_rng(4)
    problems = [(rng.random((40, 2)), rng.random((50, 2))) for _ in range(8)]
    serial = [ot.emd(np.full(40, 1 / 40), np.full(50, 1 / 50), ot.pairwise_cost(x, y)).cost for x, y in problems]
    out = [None] * len(problems)

    def run(i):
        x, y = problems[i]
        out[i] = ot.emd(np.full(40, 1 / 40), np.full(50, 1 / 50), ot.pairwise_cost(x, y)).cost

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(problems))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert out == serial
