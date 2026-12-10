"""Minimum-cut fireline planning on the fire forecast.

Given forecast arrival times, the cells the fire reaches before time ``T`` must stay on
one side of the line and the map edge on the other. The cheapest such line is a minimum
*node* cut between them on the grid:

* a burnable cell the fire reaches at or after ``T`` costs one cell of line,
* a cell that is already line or does not burn (rock, water, roads) costs nothing: it is a
  barrier already, so the planner uses natural barriers for free,
* a cell the fire reaches before ``T`` cannot be part of the line.

Cells connect to their 8 neighbors, so the cut is a 4-connected line that fire cannot slip
through diagonally. Roads, and a built line one cell thick, are treated as holding. In the
engine, though, the stencil's 2-cell jumps breach a barrier whose width is under
``breach_factor`` x flame length: with the defaults a one-cell hand line falls to flames of
about 0.7 m, a dozer line to about 2.7 m. Burnable cells with zero spread rate also count as
free barriers here, while the engine's knight moves can cross them. So the planner's lines can
leak, which makes this baseline weaker than a breach-aware planner (PLAN §10, N10).

The planner tries the earliest ``T`` whose line the resources can walk to and build with
``margin`` of the remaining time to spare. This is the classical baseline that RL
policies should be compared with (IDEAS.md §3.3).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

_NEIGHBORS = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx, dy) != (0, 0)]


def min_cut_line(
    arrival: np.ndarray, burnable: np.ndarray, line: np.ndarray, t: float
) -> np.ndarray | None:
    """Cells to build so that cells with ``arrival < t`` are cut off from the map edge.

    Returns a boolean mask of new line cells, or None when no line can contain the fire
    region (it already touches the map edge).
    """
    h, w = arrival.shape
    n = h * w
    inside = arrival < t
    edge = np.zeros_like(inside)
    edge[0], edge[-1], edge[:, 0], edge[:, -1] = True, True, True, True
    if (inside & edge).any():
        return None
    cost = np.where(burnable & ~line, 1, 0).astype(np.int64)
    inf = int(cost.sum()) + 1
    cost[inside] = inf

    idx = np.arange(n).reshape(h, w)
    src, snk = 2 * n, 2 * n + 1
    rows, cols, caps = [idx.ravel()], [idx.ravel() + n], [cost.ravel()]
    for dx, dy in _NEIGHBORS:
        ys = slice(max(0, -dy), h - max(0, dy))
        xs = slice(max(0, -dx), w - max(0, dx))
        yd = slice(max(0, dy), h - max(0, -dy))
        xd = slice(max(0, dx), w - max(0, -dx))
        a, b = idx[ys, xs].ravel(), idx[yd, xd].ravel()
        rows.append(a + n)
        cols.append(b)
        caps.append(np.full(a.size, inf))
    seeds = idx[inside]
    rows.append(np.full(seeds.size, src))
    cols.append(seeds)
    caps.append(np.full(seeds.size, inf))
    border = idx[edge]
    rows.append(border + n)
    cols.append(np.full(border.size, snk))
    caps.append(np.full(border.size, inf))
    r, c, k = np.concatenate(rows), np.concatenate(cols), np.concatenate(caps)
    graph = csr_matrix((k.astype(np.int32), (r, c)), shape=(2 * n + 2, 2 * n + 2))
    result = maximum_flow(graph, src, snk)
    if result.flow_value >= inf:
        return None
    residual = graph - result.flow
    residual.data = (residual.data > 0).astype(np.int32)
    residual.eliminate_zeros()
    reach = np.zeros(2 * n + 2, bool)
    reach[breadth_first_order(residual, src, return_predecessors=False)] = True
    cut = reach[:n] & ~reach[n : 2 * n] & (cost.ravel() == 1)
    return cut.reshape(h, w)


class MinCutPolicy:
    """Build the minimum-cut line around the earliest containable forecast region.

    Every ``replan_every`` steps it forecasts again from the current state (with the line
    built so far, which then costs nothing) and re-solves: a model-predictive controller.
    ``replan_every=None`` plans once from the task's no-action baseline. Falls back to
    direct attack when no line can be finished in time.
    """

    def __init__(self, margin: float = 0.3, interval: float = 15.0, replan_every: int | None = 10):
        from simfire.rl.policies import PerimeterPolicy

        self.margin = margin
        self.interval = interval
        self.replan_every = replan_every
        self.fallback = PerimeterPolicy()
        self.target: np.ndarray | None = None
        self.t = None
        self.steps = 0

    def reset(self, task) -> None:
        self.steps = 0
        self._plan(task, task.baseline_arrival)

    def _plan(self, task, arrival: np.ndarray) -> None:
        c = task.config
        sim = task.sim
        now = sim.time
        burnable = sim.rate_of_spread > 0
        line = sim.treatment > 0
        speed = c.resource_spec().walk_rate
        self.target, self.t = None, None
        for t in np.arange(now + self.interval, c.horizon_minutes + 1e-9, self.interval):
            cut = min_cut_line(arrival, burnable, line, float(t))
            if cut is None:
                break  # later regions are larger and reach the edge too
            if not cut.any():
                self.target, self.t = cut, float(t)
                break
            ys, xs = np.nonzero(cut)
            nearest = min(
                np.hypot(xs - x, ys - y).min()
                for i, (x, y) in enumerate(task.positions)
                if task.alive[i]
            )
            travel = nearest * c.cell_size / speed
            build = cut.sum() / c.n_agents * c.step_minutes
            if travel + build < (1 - self.margin) * (t - now):
                self.target, self.t = cut, float(t)
                break

    def act(self, task) -> np.ndarray:
        from simfire.rl.policies import _follow

        self.steps += 1
        if self.replan_every and self.steps % self.replan_every == 0:
            forecast = task.sim.copy()
            forecast.advance(max(0.0, task.config.horizon_minutes - task.sim.time))
            self._plan(task, forecast.arrival)
        if self.target is None:
            return self.fallback.act(task)
        return _follow(task, self.target)
