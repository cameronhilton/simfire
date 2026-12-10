"""Command line interface: ``simfire fetch`` and ``simfire run``."""

from __future__ import annotations

import argparse
import datetime
import sys
import time
from pathlib import Path

import numpy as np

from simfire import Moisture, Scenario, mph

MOISTURE = {
    "very-dry": Moisture.very_dry,
    "dry": Moisture.dry,
    "moderate": Moisture.moderate,
    "wet": Moisture.wet,
}


def _fetch(args: argparse.Namespace) -> int:
    scn = Scenario.from_landfire(
        args.bbox, name=args.name, progress=lambda m: print(m, file=sys.stderr)
    )
    out = scn.save(args.out)
    h, w = scn.landscape.shape
    print(f"saved {scn.name}: {w}x{h} cells at {scn.landscape.cell_size:g} m -> {out}")
    return 0


def _load(args: argparse.Namespace) -> Scenario:
    if args.scenario:
        return Scenario.load(args.scenario)
    return Scenario.procedural(args.size, args.size, seed=args.seed)


def _ignition(scn: Scenario, args: argparse.Namespace) -> tuple[int, int]:
    if args.ignite_lonlat:
        lon, lat = (float(v) for v in args.ignite_lonlat.split(","))
        return scn.lonlat_to_cell(lon, lat)
    if args.ignite:
        x, y = (int(v) for v in args.ignite.split(","))
        return x, y
    # Default: the burnable cell nearest the center.
    h, w = scn.landscape.shape
    ys, xs = np.nonzero(scn.simulation().rate_of_spread > 0)
    k = np.argmin((xs - w / 2) ** 2 + (ys - h / 2) ** 2)
    return int(xs[k]), int(ys[k])


def _moisture_kwargs(args: argparse.Namespace) -> dict:
    """Keyword arguments for the dead fuel moisture model, if it is on."""
    if not args.moisture_model:
        return {}
    month, day = (int(v) for v in args.date.split("-"))
    kw: dict = {
        "moisture_model": True,
        "relative_humidity": args.rh,
        "cloud_cover": args.cloud / 100,
        "start_hour": args.start_hour,
        "day_of_year": float(datetime.date(2025, month, day).timetuple().tm_yday),
    }
    if args.diurnal:
        tmin, tmax, rhmin, rhmax = (float(v) for v in args.diurnal.split(","))
        kw["diurnal"] = (tmin, tmax, rhmin, rhmax)
    return kw


def _run(args: argparse.Namespace) -> int:
    from simfire import viz

    scn = _load(args)
    sim = scn.simulation(
        wind_speed=mph(args.wind_mph),
        wind_from=args.wind_from,
        moisture=MOISTURE[args.moisture](),
        air_temperature=args.air_temp,
        spotting=not args.no_spotting,
        crown_fire=not args.no_crown_fire,
        acceleration=0.0 if args.no_acceleration else 0.115,
        foliar_moisture=args.foliar_moisture / 100,
        seed=args.seed,
        **_moisture_kwargs(args),
    )
    x, y = _ignition(scn, args)
    if not sim.ignite(x, y):
        print(f"cell ({x}, {y}) cannot burn (fuel {scn.landscape.fuel[y, x]})", file=sys.stderr)
        return 1
    t0 = time.perf_counter()
    minutes = args.hours * 60
    out = Path(args.out)
    if out.suffix.lower() in {".gif", ".webp"}:
        viz.animate(sim, out, minutes=minutes, frame_minutes=args.frame_minutes, scale=args.scale)
    else:
        sim.advance(minutes)
        viz.save_png(viz.render(sim), out, scale=args.scale)
    dt = time.perf_counter() - t0
    print(
        f"{scn.name}: ignited ({x}, {y}); after {args.hours:g} h "
        f"burned {sim.burned_area_ha:,.0f} ha, {sim.spot_fires} spot fires, "
        f"{int((sim.crown_state == 2).sum())} crowning cells "
        f"({dt:.2f} s) -> {out}"
    )
    return 0


def _export_web(args: argparse.Namespace) -> int:
    from simfire.scenario import Scenario

    scn = Scenario.load(args.scenario)
    ignition = _ignition(scn, args) if (args.ignite or args.ignite_lonlat) else None
    path = scn.export_web(args.out, ignition=ignition)
    print(f"{scn.name}: {scn.landscape.width}x{scn.landscape.height} -> {path}")
    return 0


def _rl_baselines(args: argparse.Namespace) -> int:
    from simfire.rl import (
        ContourPolicy,
        MinCutPolicy,
        NoAction,
        PerimeterPolicy,
        RandomPolicy,
        TaskConfig,
        evaluate,
    )

    cfg = TaskConfig(size=args.size, resource=args.resource, n_agents=args.agents)
    policies = {
        "none": NoAction(),
        "random": RandomPolicy(0),
        "direct attack": PerimeterPolicy(),
        "contour": ContourPolicy(),
        "min cut": MinCutPolicy(),
    }
    if args.checkpoint:
        from simfire.rl.ppo import PPOPolicy

        policies["ppo"] = PPOPolicy.load(args.checkpoint)
    # Training draws episode seeds at random from [0, 2^31), so a small evaluation range
    # is effectively unseen by any trained policy.
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    print(f"{args.agents} x {args.resource}, {args.size}² cells, {args.seeds} episodes")
    print(f"{'policy':14s} {'return':>8s} {'saved ha':>9s} {'burnovers':>9s}")
    for name, policy in policies.items():
        r = evaluate(policy, cfg, seeds)
        ret = np.mean([x["return"] for x in r])
        saved = np.mean([x["saved_ha"] for x in r])
        burnovers = sum(x["burned_over"] for x in r)
        print(f"{name:14s} {ret:8.1f} {saved:9.1f} {burnovers:9d}")
    return 0


def _rl_train(args: argparse.Namespace) -> int:
    import json

    from simfire.rl import TaskConfig
    from simfire.rl.ppo import PPOConfig, PPOPolicy, save, train

    task = TaskConfig(size=args.size, resource=args.resource, n_agents=args.agents)
    cfg = PPOConfig(
        total_steps=args.steps,
        n_envs=args.envs,
        seed=args.seed,
        device=args.device,
        lr=args.lr,
        entropy=args.entropy,
        shield=not args.no_shield,
    )
    init = PPOPolicy.load(args.init).net if args.init else None
    net, history = train(task, cfg, net=init)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save(net, out, task, history)
    out.with_suffix(".json").write_text(json.dumps(history))
    print(f"saved {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="simfire", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download LANDFIRE data into a scenario directory")
    f.add_argument(
        "--bbox", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"), required=True
    )
    f.add_argument("--name", default="landfire")
    f.add_argument("--out", required=True, help="scenario directory to create")
    f.set_defaults(func=_fetch)

    r = sub.add_parser("run", help="run a fire and save a PNG, GIF or WebP")
    r.add_argument("--scenario", help="scenario directory (default: procedural)")
    r.add_argument("--size", type=int, default=256, help="procedural landscape size (cells)")
    r.add_argument("--seed", type=int, default=0, help="terrain and ember seed")
    ig = r.add_mutually_exclusive_group()
    ig.add_argument("--ignite", help="ignition cell as x,y (column,row); default: center")
    ig.add_argument("--ignite-lonlat", help="ignition point as lon,lat (georeferenced scenarios)")
    r.add_argument("--wind-mph", type=float, default=10.0, help="20-ft wind speed")
    r.add_argument("--wind-from", type=float, default=270.0, help="degrees the wind blows from")
    r.add_argument("--moisture", choices=sorted(MOISTURE), default="dry")
    r.add_argument("--air-temp", type=float, default=25.0, help="air temperature, °C")
    r.add_argument("--no-spotting", action="store_true", help="disable ember spotting")
    r.add_argument("--no-crown-fire", action="store_true", help="keep fire on the surface")
    r.add_argument("--no-acceleration", action="store_true", help="new fires start at full rate")
    r.add_argument("--foliar-moisture", type=float, default=100.0, help="foliar moisture, %%")
    r.add_argument(
        "--moisture-model",
        action="store_true",
        help="model dead fuel moisture from weather, sun and terrain (--moisture sets 10/100-h)",
    )
    r.add_argument("--rh", type=float, default=20.0, help="relative humidity, %% (moisture model)")
    r.add_argument("--cloud", type=float, default=0.0, help="cloud cover, %% (moisture model)")
    r.add_argument(
        "--diurnal",
        metavar="TMIN,TMAX,RHMIN,RHMAX",
        help="daily temperature (°C) and humidity (%%) cycle; overrides --air-temp and --rh",
    )
    r.add_argument("--start-hour", type=float, default=13.0, help="local solar time at start")
    r.add_argument("--date", default="07-15", help="MM-DD of the run (sun position)")
    r.add_argument("--hours", type=float, default=6.0)
    r.add_argument("--frame-minutes", type=float, default=10.0)
    r.add_argument("--scale", type=int, default=2)
    r.add_argument("--out", default="fire.gif")
    r.set_defaults(func=_run)

    e = sub.add_parser("export-web", help="export a scenario for the browser viewer (web/)")
    e.add_argument("--scenario", required=True, help="scenario directory")
    eg = e.add_mutually_exclusive_group()
    eg.add_argument("--ignite", help="suggested ignition cell as x,y")
    eg.add_argument("--ignite-lonlat", help="suggested ignition point as lon,lat")
    e.add_argument("--out", default="web/scenarios", help="viewer scenario directory")
    e.set_defaults(func=_export_web)

    b = sub.add_parser("rl-baselines", help="score the baseline policies on the RL task")
    b.add_argument("--size", type=int, default=64)
    b.add_argument("--resource", choices=["crew", "dozer"], default="dozer")
    b.add_argument("--agents", type=int, default=1)
    b.add_argument("--seeds", type=int, default=20)
    b.add_argument("--seed-start", type=int, default=0, help="first evaluation seed")
    b.add_argument("--checkpoint", help="also score a PPO checkpoint from rl-train")
    b.set_defaults(func=_rl_baselines)

    t = sub.add_parser("rl-train", help="train a PPO policy on the RL task (needs [train])")
    t.add_argument("--size", type=int, default=64)
    t.add_argument("--resource", choices=["crew", "dozer"], default="dozer")
    t.add_argument("--agents", type=int, default=1)
    t.add_argument("--steps", type=int, default=1_000_000)
    t.add_argument("--envs", type=int, default=16)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    t.add_argument("--init", help="start from this checkpoint (e.g. a behavior-cloned net)")
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--entropy", type=float, default=0.01, help="entropy bonus coefficient")
    t.add_argument("--no-shield", action="store_true", help="allow moves into flames")
    t.add_argument("--out", default="out/ppo/dozer.pt")
    t.set_defaults(func=_rl_train)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
