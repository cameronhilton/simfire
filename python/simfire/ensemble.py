"""Burn-probability ensembles: one ignition run many times over perturbed inputs (FSPro-style).

Each member draws its own wind speed, wind direction and dead fuel moisture around the values
given, and (by default) its own ember seed. The ensemble then reports, per cell, the share of
members that burned it (burn probability) and arrival-time percentiles.

**The default spreads are unfitted assumptions**, modest values stated here rather than
calibrated against forecast error or observed fires. The result is the spread of outcomes
over that spread of inputs, not a forecast probability. Defaults (:class:`Perturbation`):

- wind speed: multiplied by ``exp(N(0, 0.2))``, a lognormal factor with median 1 (about
  ±20 % at one standard deviation);
- wind direction: ``N(0, 15°)`` added to the direction the wind blows from;
- dead fuel moisture: the 1-, 10- and 100-h moistures multiplied by one common factor
  ``exp(N(0, 0.15))`` (about ±15 %); live moisture is unchanged. With the dead fuel
  moisture model on, this scales its starting values;
- ember seed: member ``k`` uses ``seed + k``.

Draws are reproducible from ``(seed, member index)``: member ``k`` draws from
``numpy.random.SeedSequence(seed, spawn_key=(k,))`` in a fixed order, so a larger ensemble
with the same seed extends a smaller one instead of reshuffling it. Member 0 with
perturbations off is exactly the single run with ``seed``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from simfire._core import Moisture
from simfire.scenario import Scenario

#: Arrival-time percentiles the ensemble writes.
PERCENTILES = (10, 50, 90)
#: Percentiles whose arrival perimeters are written as GeoJSON.
PERIMETER_PERCENTILES = (50, 90)


@dataclass(frozen=True)
class Perturbation:
    """Spread of the member inputs (see the module docstring). Zero turns a term off."""

    #: Standard deviation of the log of the wind speed factor.
    wind_speed_sigma: float = 0.2
    #: Standard deviation, in degrees, added to the wind direction.
    wind_from_sd: float = 15.0
    #: Standard deviation of the log of the dead fuel moisture factor.
    moisture_sigma: float = 0.15
    #: Give member ``k`` the ember seed ``seed + k`` (otherwise all use ``seed``).
    ember_seeds: bool = True

    @classmethod
    def none(cls) -> Perturbation:
        """Every member gets exactly the given inputs and seed."""
        return cls(0.0, 0.0, 0.0, False)

    def __post_init__(self) -> None:
        for name in ("wind_speed_sigma", "wind_from_sd", "moisture_sigma"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")


@dataclass(frozen=True)
class Member:
    """The inputs of one ensemble member."""

    index: int
    seed: int
    wind_speed: float  # m/s, 20-ft
    wind_from: float  # degrees
    moisture_factor: float  # multiplies the dead fuel moistures


def draw_members(
    n: int,
    *,
    seed: int,
    wind_speed: float,
    wind_from: float,
    perturbation: Perturbation,
) -> list[Member]:
    """The inputs of members ``0..n-1``. Each draws three standard normals in a fixed order
    (speed, direction, moisture) whether or not a term is on, so turning one term off leaves
    the others' draws unchanged."""
    if n < 1:
        raise ValueError(f"an ensemble needs at least 1 member, got {n}")
    p = perturbation
    members = []
    for k in range(n):
        z_speed, z_dir, z_moist = np.random.default_rng(
            np.random.SeedSequence(seed, spawn_key=(k,))
        ).standard_normal(3)
        members.append(
            Member(
                index=k,
                seed=seed + k if p.ember_seeds else seed,
                wind_speed=float(wind_speed * np.exp(p.wind_speed_sigma * z_speed)),
                wind_from=float((wind_from + p.wind_from_sd * z_dir) % 360.0),
                moisture_factor=float(np.exp(p.moisture_sigma * z_moist)),
            )
        )
    return members


def _member_moisture(moisture: Moisture | None, factor: float) -> Moisture | None:
    if factor == 1.0:
        return moisture
    m = moisture or Moisture()
    return Moisture(
        dead_1h=m.dead_1h * factor,
        dead_10h=m.dead_10h * factor,
        dead_100h=m.dead_100h * factor,
        live_herb=m.live_herb,
        live_woody=m.live_woody,
    )


@dataclass
class EnsembleResult:
    """Arrival times of every member, and the statistics derived from them."""

    members: list[Member]
    #: (members, rows, cols) float32 arrival time in minutes, ``inf`` where unburned.
    arrival: np.ndarray
    #: Simulation time every member ran to, minutes.
    minutes: float
    perturbation: Perturbation
    seed: int

    @property
    def n(self) -> int:
        return len(self.members)

    @property
    def burn_probability(self) -> np.ndarray:
        """Share of members that burned each cell, float32 in [0, 1]."""
        return (np.isfinite(self.arrival).sum(axis=0) / self.n).astype(np.float32)

    def arrival_percentile(self, q: float) -> np.ndarray:
        """The time by which at least ``q`` percent of members had burned each cell, float32;
        ``inf`` where fewer than ``q`` percent burned it at all. A member that never burned
        a cell counts as arriving at infinity (inverted-CDF quantile, no interpolation)."""
        return self.arrival_percentiles([q])[q]

    def arrival_percentiles(self, qs: Sequence[float]) -> dict[float, np.ndarray]:
        """:meth:`arrival_percentile` for each of ``qs``, from one sort of the arrival times.

        The sort needs one temporary copy of :attr:`arrival` (4 bytes per member per cell);
        each percentile is then a row of it: the ``ceil(n q / 100)``-th smallest arrival,
        which is numpy's ``inverted_cdf`` quantile."""
        for q in qs:
            if not 0 < q <= 100:
                raise ValueError(f"percentile must be in (0, 100], got {q}")
        ordered = np.sort(self.arrival, axis=0)
        n = self.n
        return {q: ordered[min(n - 1, max(0, int(np.ceil(n * (q / 100))) - 1))].copy() for q in qs}


def run_ensemble(
    scenario: Scenario,
    ignition: tuple[int, int],
    *,
    n: int,
    minutes: float,
    seed: int = 0,
    wind_speed: float = 0.0,
    wind_from: float = 0.0,
    moisture: Moisture | None = None,
    perturbation: Perturbation | None = None,
    progress=None,
    **sim_kwargs: Any,
) -> EnsembleResult:
    """Run ``n`` members from the ignition cell ``(x, y)`` for ``minutes`` each.

    ``sim_kwargs`` go to :meth:`Scenario.simulation` unchanged for every member (spotting,
    crown fire, the moisture model and so on); ``seed``, wind and moisture are set per
    member. Members share the scenario's landscape and run one at a time, but every
    member's arrival times are kept: ``4 * n * rows * cols`` bytes (float32), and as much
    again while :meth:`EnsembleResult.arrival_percentiles` sorts them.
    Deterministic from (scenario, ignition, inputs, seed, n, perturbation).
    """
    perturbation = Perturbation() if perturbation is None else perturbation
    for key in ("seed", "wind_speed", "wind_from", "moisture"):
        sim_kwargs.pop(key, None)
    if "latitude" not in sim_kwargs and scenario.crs and scenario.transform:
        _, south, _, north = scenario.bounds_lonlat()  # once, not per member
        sim_kwargs["latitude"] = (south + north) / 2
    members = draw_members(
        n, seed=seed, wind_speed=wind_speed, wind_from=wind_from, perturbation=perturbation
    )
    arrival = np.empty((n, *scenario.landscape.shape), np.float32)
    for m in members:
        sim = scenario.simulation(
            seed=m.seed,
            wind_speed=m.wind_speed,
            wind_from=m.wind_from,
            moisture=_member_moisture(moisture, m.moisture_factor),
            **sim_kwargs,
        )
        if not sim.ignite(*ignition):
            raise ValueError(f"ignition cell {ignition} cannot burn")
        sim.advance(minutes)
        arrival[m.index] = np.where(sim.burn_state > 0, sim.arrival, np.inf)
        if progress:
            progress(m, sim)
    return EnsembleResult(members, arrival, float(minutes), perturbation, seed)


def write_ensemble(
    result: EnsembleResult,
    scenario: Scenario,
    out_dir: str | Path,
    *,
    perimeter_interval: float | None = None,
    png: bool = True,
    scale: int = 1,
) -> dict[str, Any]:
    """Write an ensemble's outputs into ``out_dir`` with :mod:`simfire.outputs`' writers and
    return the manifest (also saved as ``out_dir/ensemble.json``):

    - ``burn_probability.tif``: share of members that burned each cell (float32, 0 to 1,
      no nodata);
    - ``arrival_p10.tif``, ``arrival_p50.tif``, ``arrival_p90.tif``: arrival-time
      percentiles in minutes, nodata where fewer than that share of members burned;
    - ``arrival_p50.geojson``, ``arrival_p90.geojson`` (georeferenced scenarios only): the
      area at least 50 % (90 %) of members had burned by each perimeter time, every
      ``perimeter_interval`` minutes and at the end; the last one is the 0.5 (0.9)
      burn-probability contour;
    - ``burn_probability.png`` (``png=True``): a preview over the landscape.
    """
    from simfire import outputs

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rasters: dict[str, Any] = {}

    def raster(name: str, data: np.ndarray, nodata: float | None, units: str, what: str):
        path = outputs.write_raster(
            out / f"{name}.tif", data, scenario, nodata=nodata, units=units, description=what
        )
        rasters[name] = {"file": path.name, "units": units, "nodata": nodata, "description": what}

    prob = result.burn_probability
    raster(
        "burn_probability",
        prob,
        None,
        "fraction",
        f"share of {result.n} ensemble members that burned the cell",
    )
    percentiles = result.arrival_percentiles(PERCENTILES)
    for q, arr in percentiles.items():
        raster(
            f"arrival_p{q}",
            np.where(np.isfinite(arr), arr, outputs.FLOAT_NODATA).astype(np.float32),
            outputs.FLOAT_NODATA,
            "min",
            f"time by which {q}% of members had burned the cell (nodata: fewer burned it)",
        )
    georeferenced = bool(scenario.crs and scenario.transform)
    perimeters: dict[str, Any] = {}
    notes = []
    if georeferenced:
        times = outputs.perimeter_times(result.minutes, perimeter_interval)
        for q in PERIMETER_PERCENTILES:
            fc = outputs.arrival_perimeters(
                percentiles[q], scenario, times, properties={"percentile": q}
            )
            path = outputs.write_geojson(out / f"arrival_p{q}.geojson", fc)
            perimeters[f"p{q}"] = {"file": path.name, "times_min": times}
    else:
        notes.append(
            "no CRS (procedural scenario): rasters are on a local grid in meters with no "
            "CRS, and GeoJSON perimeters (WGS84) are not written"
        )
    preview = None
    if png:
        from simfire import viz

        preview = viz.save_png(
            viz.render_probability(scenario.landscape, prob),
            out / "burn_probability.png",
            scale=scale,
        ).name
    manifest = {
        "format": "simfire-ensemble/1",
        "scenario": scenario.name,
        "members": result.n,
        "seed": result.seed,
        "minutes": result.minutes,
        "perturbation": asdict(result.perturbation),
        "caveat": "uncalibrated spread of inputs, not a forecast",
        "georeferenced": georeferenced,
        "rasters": rasters,
        "perimeters": perimeters or None,
        "preview": preview,
        "member_inputs": [asdict(m) for m in result.members],
        "notes": notes,
    }
    (out / "ensemble.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def summary(result: EnsembleResult, cell_size: float) -> str:
    """One line: members, burned area spread and the area at each probability level."""
    cell_ha = cell_size**2 / 1e4
    areas = np.isfinite(result.arrival).sum(axis=(1, 2)) * cell_ha
    prob = result.burn_probability
    levels: Sequence[float] = (0.1, 0.5, 0.9)
    at = ", ".join(f"P>={p:g}: {(prob >= p).sum() * cell_ha:,.0f} ha" for p in levels)
    return (
        f"{result.n} members: burned {np.median(areas):,.0f} ha median "
        f"[{areas.min():,.0f}-{areas.max():,.0f}]; {at}"
    )
