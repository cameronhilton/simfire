"""Rate-of-spread adjustment plumbing and the N27 refit procedure (offline, fast)."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from simfire import Landscape, Moisture, Scenario, Simulation, refit, replay
from simfire.data import fires, weather

POST = Path(__file__).parent / "data" / "replay_post_2024"
GR2, SH5 = 102, 145


def _split():
    """West half GR2, east half SH5, flat."""
    fuel = np.full((60, 80), SH5, np.uint8)
    fuel[:, :40] = GR2
    return Landscape(fuel, np.zeros((60, 80), np.float32), 30.0)


def _sim(**kw):
    sim = Simulation(_split(), wind_speed=4.0, wind_from=0.0, moisture=Moisture.dry(), **kw)
    assert sim.ignite(20, 10) and sim.ignite(60, 10)
    sim.advance(240)
    return sim


def test_default_adjustment_is_bit_identical():
    plain = _sim(seed=4)
    for same in ({}, {GR2: 1.0, SH5: 1.0}):
        other = _sim(seed=4, ros_adjustment=same)
        assert plain.arrival.tobytes() == other.arrival.tobytes()
        assert plain.rate_of_spread.tobytes() == other.rate_of_spread.tobytes()
    assert replay.ros_adjustment(None) is None
    assert replay.ros_adjustment({"GR": 1.0, "SH": 1.0}) is None
    assert replay.ReplayConfig().ros_factor is None


def test_a_factor_moves_spread_in_its_fuel_only():
    base = _sim(spotting=False)
    fast = _sim(spotting=False, ros_adjustment={GR2: 1.5})
    slow = _sim(spotting=False, ros_adjustment={GR2: 0.5})
    ros = {k: s.rate_of_spread for k, s in (("base", base), ("fast", fast), ("slow", slow))}
    assert ros["fast"][10, 20] == pytest.approx(1.5 * ros["base"][10, 20], rel=1e-5)
    assert ros["slow"][10, 20] == pytest.approx(0.5 * ros["base"][10, 20], rel=1e-5)
    assert ros["fast"][10, 60] == ros["base"][10, 60]  # shrub untouched

    def burned(sim, cols):
        return int(np.isfinite(sim.arrival[:, cols]).sum())

    grass, shrub = slice(0, 40), slice(40, 80)
    assert burned(slow, grass) < burned(base, grass) < burned(fast, grass)
    assert burned(fast, shrub) == burned(base, shrub)
    with pytest.raises(ValueError, match="ros_adjustment"):
        _sim(ros_adjustment={GR2: 0.0})
    with pytest.raises(ValueError, match="ros_adjustment"):
        _sim(ros_adjustment={GR2: float("nan")})


def test_fuel_groups_map_to_fuel_models():
    groups = replay.FUEL_GROUPS
    numbers = [n for g in groups.values() for n in g]
    assert len(numbers) == len(set(numbers))  # each fuel model in one group
    assert set(range(101, 110)) <= set(groups["GR"]) and 145 in groups["SH"]
    assert not set(range(91, 100)) & set(numbers)  # non-burnable: no group
    adj = replay.ros_adjustment({"GR": 0.5, "TU": 2.0, "SH": 1.0})
    assert adj == {**dict.fromkeys(groups["GR"], 0.5), **dict.fromkeys(groups["TU"], 2.0)}
    with pytest.raises(ValueError, match="unknown fuel groups"):
        replay.ros_adjustment({"XX": 2.0})
    with pytest.raises(ValueError, match="> 0"):
        replay.ros_adjustment({"GR": -1.0})


def _post():
    scn = Scenario.from_geotiff(POST / "landfire.tif")
    fire = fires.FireRecord.load(POST / "fire.json")
    wx = weather.HourlyWeather.from_open_meteo(json.loads((POST / "weather.json").read_text()))
    return fire, scn, wx


def test_replay_ros_factor_reaches_the_engine():
    fire, scn, wx = _post()
    cfg = replay.ReplayConfig(spinup_hours=48, max_hours=8, start="perimeter", spotting=False)
    base = replay.run(fire, scn, wx, cfg)
    ones = replay.run(fire, scn, wx, dataclasses.replace(cfg, ros_factor={"GR": 1.0}))
    assert ones.sim.arrival.tobytes() == base.sim.arrival.tobytes()
    every = dict.fromkeys(replay.FUEL_GROUPS, 2.0)
    fast = replay.run(fire, scn, wx, dataclasses.replace(cfg, ros_factor=every))
    assert fast.observations[-1].sim_ha > base.observations[-1].sim_ha
    assert json.dumps(fast.summary())  # the config stays serializable
    with pytest.raises(ValueError, match="ros_factor"):
        replay.web_block(fire, scn, wx, dataclasses.replace(cfg, ros_factor=every))


def test_a_resumed_spinup_gives_the_same_run_under_other_knobs():
    fire, scn, wx = _post()
    cfg = replay.ReplayConfig(spinup_hours=48, max_hours=8)
    first = replay.run(fire, scn, wx, cfg, keep_spinup=True)
    tuned = dataclasses.replace(
        cfg, seed=3, wind_factor=0.7, ember_rate=0.01, ros_factor={"GS": 1.4, "SH": 0.7}
    )
    plain = replay.run(fire, scn, wx, tuned)
    resumed = replay.run(fire, scn, wx, tuned, spinup=first.spinup)
    assert resumed.sim.arrival.tobytes() == plain.sim.arrival.tobytes()
    assert [o.dice for o in resumed.observations] == [o.dice for o in plain.observations]
    with pytest.raises(ValueError, match="spinup"):
        replay.run(fire, scn, wx, dataclasses.replace(tuned, spinup_hours=24), spinup=first.spinup)


def test_replay_options_compose_rate_knobs():
    assert refit.replay_options(refit.START) == {
        "wind_factor": 1.0,
        "ember_rate": refit.ENGINE_EMBER_RATE,
        "ros_factor": None,
    }
    o = refit.replay_options({"ros_all": 0.5, "ros_T": 2.0, "ros_GR": 0.7})
    assert o["ros_factor"] == {"GR": 0.35, "GS": 0.5, "SH": 0.5, "SB": 0.5}  # TU, TL: 1
    with pytest.raises(ValueError, match="unknown knobs"):
        refit.replay_options({"rh_offset": 5.0})
    for name, values in refit.GRID.items():
        assert refit.START[name] in values  # the untuned model is a candidate
    for knobs in refit.MODELS.values():
        assert set(knobs) <= set(refit.GRID)


def test_batched_search_matches_one_at_a_time():
    from simfire import calibrate

    def score(k):
        return {refit.OBJECTIVE: -((k["a"] - 2) ** 2) - (k["b"] - 0.5) ** 2}

    grid = {"a": (0.0, 1.0, 2.0, 3.0), "b": (0.0, 0.5, 1.0), "c": (5.0, 6.0, 7.0)}
    start = {"a": 1.0, "b": 1.0, "c": 6.0}
    batches = []

    def many(ks):
        batches.append(len(ks))
        return [score(k) for k in ks]

    best, trace = refit.coordinate_search(many, start, grid, ["a", "b", "c"], 3)

    def one(k):
        return {calibrate.OBJECTIVE: score(k)[refit.OBJECTIVE]}

    best1, _ = calibrate.coordinate_search(one, start, grid, 3)
    assert best == best1 == {"a": 2.0, "b": 0.5, "c": 6.0}
    assert batches[:4] == [1, 4, 3, 3]  # one call per knob
    best_b, _ = refit.coordinate_search(many, start, grid, ["b"], 2)
    assert best_b == {"a": 1.0, "b": 0.5, "c": 6.0}  # knobs not searched stay put


def _run(dice, sim, obs, err):
    n = len(dice)
    return {
        "hours": list(range(1, n + 1)),
        "dice": dice,
        "sim_ha": sim,
        "obs_ha": obs,
        "sim_at_edge": [False] * n,
        "direction_error": err,
    }


def test_free_phase_scores():
    runs = [
        _run([0.2, 0.4], [50, 100], [100, 200], [10.0, None]),
        _run([0.4, 0.6], [150, 300], [100, 200], [30.0, -170.0]),
        _run([0.3, 0.5], [100, 200], [100, 200], [20.0, 170.0]),
    ]
    s = refit.fire_score(runs)
    assert s["dice"] == pytest.approx([0.3, 0.5]) and s["free_dice"] == pytest.approx(0.4)
    assert s["area_ratio"] == pytest.approx(1.0)  # median 200 sim ha at the last free one
    assert s["direction_error"][0] == pytest.approx(20.0)
    assert abs(s["direction_error"][1]) == pytest.approx(170.0)  # around the circle, not 0
    assert s["direction_abs"] == pytest.approx(95.0)
    assert s["seed_dice"] == pytest.approx([0.3, 0.5, 0.4])
    other = {**s, "free_dice": 0.2, "area_ratio": 4.0, "direction_abs": None}
    agg = refit.set_score({"a": s, "b": other})
    assert agg[refit.OBJECTIVE] == pytest.approx(0.3)
    assert agg["area_ratio_geomean"] == pytest.approx(2.0)
    assert agg["direction_abs_mean"] == pytest.approx(95.0)
    assert agg["seed_means"] == pytest.approx([0.3, 0.5, 0.4])


def test_selection_ties_keep_the_earlier_condition():
    res = {
        (w, m): {"score": {refit.OBJECTIVE: 0.5}} for w in refit.CONDITIONS for m in refit.MODELS
    }
    assert refit.select(res) == (refit.CONDITIONS[0], next(iter(refit.MODELS)))
    res["hrrr", "group"]["score"][refit.OBJECTIVE] = 0.6
    assert refit.select(res) == ("hrrr", "group")


def test_refuses_shared_fires_and_a_single_fire(tmp_path):
    with pytest.raises(SystemExit):
        refit.main(["--fit", "holdout", "--holdout", "holdout", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        refit.main(["--only", "lake-2024", "--out", str(tmp_path)])
