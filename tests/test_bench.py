"""Benchmark statistics and a tiny end-to-end run."""

import numpy as np
from simfire.rl import bench


def test_iqm_and_bootstrap():
    x = np.array([0, 1, 2, 3, 4, 5, 6, 100.0])
    assert bench.iqm(x) == np.mean([2, 3, 4, 5])  # the outlier does not move it
    lo, hi = bench.bootstrap_ci(np.full(20, 7.0))
    assert lo == hi == 7.0
    lo, hi = bench.bootstrap_ci(np.arange(40.0))
    assert lo < bench.iqm(np.arange(40.0)) < hi


def test_run_normalizes_to_random_and_best_planner():
    scores = bench.run({}, tracks=("dozer-64",), seeds=range(10_000, 10_004))
    by = {s.policy: s for s in scores}
    assert by["random"].normalized == 0.0
    assert max(by["direct attack"].normalized, by["min cut (MPC)"].normalized) == 1.0
    assert "| dozer-64 | random |" in bench.table(scores)
