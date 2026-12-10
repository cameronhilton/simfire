"""The RL environments: API conformance, determinism, reward accounting and baselines."""

import numpy as np
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test
from simfire.rl import (
    FireEnv,
    FireParallelEnv,
    FireTask,
    NoAction,
    PerimeterPolicy,
    RandomPolicy,
    TaskConfig,
    evaluate,
)


def test_gymnasium_api():
    check_env(FireEnv(size=32), skip_render_check=True)


def test_pettingzoo_api():
    parallel_api_test(FireParallelEnv(size=32, n_agents=2), num_cycles=40)


def test_reset_seed_is_reproducible():
    def rollout():
        env = FireEnv(size=40)
        obs, _ = env.reset(seed=11)
        rng = np.random.default_rng(3)
        trace = [obs["grid"].copy()]
        for _ in range(30):
            obs, r, term, trunc, _ = env.step(rng.integers([9, 2]))
            trace.append(obs["grid"].copy())
            trace.append(np.float32(r))
            if term or trunc:
                break
        return trace

    a, b = rollout(), rollout()
    assert len(a) == len(b)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_rewards_add_up_to_area_saved_at_the_horizon():
    # Both reward modes sum to the baseline's final area minus the real run's final area,
    # including when the fire is contained early (the baseline keeps burning).
    totals = []
    for mode in ("forecast", "saved"):
        task = FireTask(TaskConfig(size=48, reward=mode))
        task.reset(seed=4)
        policy = PerimeterPolicy()
        total, info = 0.0, {}
        for _ in range(task.config.max_steps):
            r, term, trunc, info = task.step(policy.act(task))
            total += r
            if term or trunc:
                break
        assert info["burned_over"] == 0
        assert np.isclose(total, info["baseline_final_ha"] - info["forecast_burned_ha"])
        assert np.isclose(total, info["saved_ha"])
        assert total > 0 and info["line_cells"] > 0
        totals.append(total)
    assert np.isclose(*totals)


def test_diagonal_digging_builds_connected_line():
    task = FireTask(TaskConfig(size=48, preburn_minutes=1))
    task.reset(seed=1)
    task.positions[0] = (5, 5)
    # Move southeast while digging: line goes east first, then south.
    for move in (3, 4, 3, 4):
        task.step(np.array([[move, 1]]))
    line = np.argwhere(task.sim.treatment > 0)
    cells = {(int(x), int(y)) for y, x in line}
    assert {(6, 5), (6, 6), (7, 6), (7, 7)} <= cells


def test_standing_in_front_of_the_fire_is_a_burnover():
    results = evaluate(NoAction(), TaskConfig(size=48), seeds=range(6))
    assert any(r["burned_over"] for r in results)
    for r in results:
        if r["burned_over"]:
            assert r["return"] <= -TaskConfig().burnover_penalty


def test_direct_attack_beats_random():
    cfg = TaskConfig(size=48)
    seeds = range(6)
    attack = np.mean([r["return"] for r in evaluate(PerimeterPolicy(), cfg, seeds)])
    random = np.mean([r["return"] for r in evaluate(RandomPolicy(0), cfg, seeds)])
    assert attack > random + 10, (attack, random)


def test_safety_shield_blocks_moves_into_flames():
    task = FireTask(TaskConfig(size=48, preburn_minutes=60))
    task.reset(seed=2)
    ys, xs = np.nonzero(task.sim.burn_state == 1)
    # Stand just east of a flaming cell: moving west (index 6) must be blocked.
    k = int(np.argmax(xs))
    task.positions[0] = (xs[k] + 1, ys[k])
    ok = task.safe_moves(0)
    assert not ok[6] and ok[8]
