"""A fixed benchmark for firefighting policies, with robust, gradable metrics.

Tracks are fixed task configurations, scored on fixed seeds: ``TEST_SEEDS`` for the
benchmark and ``VALIDATION_SEEDS`` for model selection during training. Training draws
episode seeds at random from [0, 2^31), so the chance it meets one of these is negligible.

Per track we report, following Agarwal et al. (2021), "Deep RL at the Edge of the
Statistical Precipice":

* the **IQM** (interquartile mean) of hectares saved per episode, which is robust to outliers
  but uses more data than the median, with a 95% percentile-bootstrap confidence interval;
* the mean, and the **burnover rate** (fraction of episodes losing a resource);
* a **normalized score**: 0 is the random policy, 1 is the best classical planner (direct
  attack or min cut with replanning) on the same seeds.

``simfire rl-bench`` prints a markdown table and writes JSON.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simfire.rl.mincut import MinCutPolicy
from simfire.rl.policies import PerimeterPolicy, RandomPolicy, evaluate
from simfire.rl.task import TaskConfig

TEST_SEEDS = range(10_000, 10_040)
VALIDATION_SEEDS = range(20_000, 20_016)

TRACKS: dict[str, TaskConfig] = {
    "dozer-64": TaskConfig(size=64, resource="dozer", n_agents=1),
    "crews-64": TaskConfig(size=64, resource="crew", n_agents=3),
    # Generalization: a larger map than the 64² used for training by default.
    "dozer-96": TaskConfig(size=96, resource="dozer", n_agents=1),
}


def iqm(x: np.ndarray) -> float:
    """Mean of the middle 50% of values."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def bootstrap_ci(
    x: np.ndarray, stat=iqm, n: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    stats = [stat(x[rng.integers(len(x), size=len(x))]) for _ in range(n)]
    a = (1 - level) / 2
    return float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))


@dataclass
class Score:
    policy: str
    track: str
    iqm: float
    ci: tuple[float, float]
    mean: float
    burnover_rate: float
    normalized: float = float("nan")

    def row(self) -> str:
        return (
            f"| {self.track} | {self.policy} | {self.iqm:.1f} [{self.ci[0]:.1f}, {self.ci[1]:.1f}]"
            f" | {self.mean:.1f} | {self.burnover_rate:.0%} | {self.normalized:.2f} |"
        )


def score(policy, name: str, track: str, seeds=TEST_SEEDS) -> Score:
    results = evaluate(policy, TRACKS[track], seeds)
    saved = np.array([r["saved_ha"] for r in results])
    burned = np.array([r["burned_over"] > 0 for r in results])
    return Score(name, track, iqm(saved), bootstrap_ci(saved), float(saved.mean()), burned.mean())


def baselines() -> dict[str, object]:
    return {
        "random": RandomPolicy(0),
        "direct attack": PerimeterPolicy(),
        "min cut (MPC)": MinCutPolicy(),
    }


def run(policies: dict[str, object], tracks=tuple(TRACKS), seeds=TEST_SEEDS) -> list[Score]:
    """Score ``policies`` and the baselines on ``tracks``, normalizing each track to
    random (0) and the best planner (1)."""
    out: list[Score] = []
    for track in tracks:
        scores = [score(p, n, track, seeds) for n, p in {**baselines(), **policies}.items()]
        lo = next(s.iqm for s in scores if s.policy == "random")
        hi = max(s.iqm for s in scores if s.policy in ("direct attack", "min cut (MPC)"))
        for s in scores:
            s.normalized = (s.iqm - lo) / (hi - lo) if hi > lo else float("nan")
        out.extend(scores)
    return out


def table(scores: list[Score]) -> str:
    head = (
        "| Track | Policy | IQM ha saved [95% CI] | Mean | Burnovers | Normalized |\n"
        "|---|---|---|---|---|---|"
    )
    return "\n".join([head, *(s.row() for s in scores)])
