"""Hourly historical weather from the Open-Meteo archive API (no key, no account).

Open-Meteo's ``/v1/archive`` endpoint serves reanalysis (ERA5 at ~25 km and ERA5-Land at
~9 km, blended with ECMWF IFS at ~9 km from 2017 on) for any point and date range. Values
are for the model grid cell nearest the requested point, not a station, so terrain-driven
local winds (gap winds, slope flows) are smoothed out. The data are licensed CC BY 4.0
(credit "Weather data by Open-Meteo.com"); the free API is for non-commercial use.

Wind is reported at 10 m. SimFire takes the 20-ft (6.1 m) open wind, the reference height
of US fire behavior models, so speeds are divided by 1.15, the standard 10 m to 20 ft
reduction for open terrain (10 m wind ≈ 1.15 × 20-ft wind; Lawson & Armitage 2008,
*Weather Guide for the Canadian Forest Fire Danger Rating System*, NRCan). The engine then
applies its own wind adjustment factor down to midflame height. Gusts are not used.

Precipitation is Open-Meteo's hourly total (rain, showers and snow water equivalent, mm)
over the *preceding* hour, so the value labelled ``t + 1 h`` is the rain rate (mm/h) for the
hour that starts at ``t``: :attr:`HourlyWeather.precipitation_rate`. With the dead fuel
moisture model on, rain wets fuels toward the NFDRS 1978 rain values (see the engine's
``moisture.rs``); only whether it rains matters there, not how hard.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from simfire.data import cache_root, http_client

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = (
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
    "precipitation",
)

#: Ratio of the 20-ft (6.1 m) open wind to the 10 m wind.
WIND_20FT_PER_10M = 1 / 1.15


def default_cache_dir() -> Path:
    return cache_root() / "weather"


#: Open-Meteo ``hourly_units`` wind labels and their factor to m/s.
_WIND_UNITS = {"m/s": 1.0, "km/h": 1 / 3.6, "mp/h": 0.44704, "kn": 1852 / 3600}
#: Open-Meteo ``hourly_units`` precipitation labels and their factor to mm.
_PRECIP_UNITS = {"mm": 1.0, "inch": 25.4}


@dataclass
class HourlyWeather:
    """Hourly weather at one point: UTC times and SI values (°C, %, m/s, degrees, %, mm)."""

    times: list[dt.datetime]
    temperature: np.ndarray
    relative_humidity: np.ndarray
    wind_speed_10m: np.ndarray
    wind_from: np.ndarray
    cloud_cover: np.ndarray
    #: Precipitation over the hour *ending* at each time, mm (Open-Meteo's convention).
    precipitation: np.ndarray
    #: Where the data came from (model grid point, elevation, provider).
    source: dict[str, Any]

    @property
    def wind_speed_20ft(self) -> np.ndarray:
        return self.wind_speed_10m * WIND_20FT_PER_10M

    @property
    def precipitation_rate(self) -> np.ndarray:
        """Rain rate (mm/h) for the hour that *starts* at each time: the next hour's total.

        The last hour has no following total and is taken as dry.
        """
        rate = np.zeros_like(self.precipitation)
        rate[:-1] = self.precipitation[1:]
        return rate

    @classmethod
    def from_open_meteo(cls, data: dict[str, Any]) -> HourlyWeather:
        h = data["hourly"]
        # Times are local to the response's timezone; shift them to UTC.
        offset = dt.timedelta(seconds=data.get("utc_offset_seconds") or 0)
        times = [(dt.datetime.fromisoformat(t) - offset).replace(tzinfo=dt.UTC) for t in h["time"]]
        # fetch_json asks for m/s, but a hand-built response may use Open-Meteo's km/h default.
        unit = data.get("hourly_units", {}).get("wind_speed_10m", "m/s")
        if unit not in _WIND_UNITS:
            raise ValueError(f"Open-Meteo wind_speed_10m unit {unit!r} not supported")
        punit = data.get("hourly_units", {}).get("precipitation", "mm")
        if punit not in _PRECIP_UNITS:
            raise ValueError(f"Open-Meteo precipitation unit {punit!r} not supported")
        if "precipitation" not in h:
            # Responses cached before rain was wired in lack the column; refusing them is
            # louder than assuming a dry fire.
            raise ValueError("Open-Meteo response has no hourly precipitation")

        def col(name: str) -> np.ndarray:
            return np.array([np.nan if v is None else v for v in h[name]], dtype=np.float64)

        out = cls(
            times,
            col("temperature_2m"),
            col("relative_humidity_2m"),
            col("wind_speed_10m") * _WIND_UNITS[unit],
            col("wind_direction_10m"),
            col("cloud_cover"),
            col("precipitation") * _PRECIP_UNITS[punit],
            {
                "provider": "Open-Meteo archive (ERA5/ERA5-Land/IFS reanalysis), CC BY 4.0",
                "grid_latitude": data.get("latitude"),
                "grid_longitude": data.get("longitude"),
                "grid_elevation": data.get("elevation"),
            },
        )
        missing = [
            name for name, a in zip(HOURLY, out._columns(), strict=True) if not np.isfinite(a).all()
        ]
        if missing:
            raise ValueError(f"Open-Meteo returned gaps in {missing}")
        return out

    def _columns(self):
        return (
            self.temperature,
            self.relative_humidity,
            self.wind_speed_10m,
            self.wind_from,
            self.cloud_cover,
            self.precipitation,
        )


def fetch_json(
    lat: float,
    lon: float,
    start: dt.date,
    end: dt.date,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """The raw (cached) Open-Meteo response for :func:`fetch`."""
    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(HOURLY),
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "timezone": "GMT",
    }
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    path = cache / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    with http_client(timeout=120) as c:
        r = c.get(ARCHIVE_URL, params=params)
        r.raise_for_status()
        data = r.json()
    if data.get("error"):
        raise RuntimeError(f"Open-Meteo: {data.get('reason')}")
    HourlyWeather.from_open_meteo(data)  # validate before caching
    cache.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data))
    part.replace(path)  # atomic: an interrupted write never leaves a truncated cache file
    return data


def fetch(
    lat: float,
    lon: float,
    start: dt.date,
    end: dt.date,
    *,
    cache_dir: str | Path | None = None,
) -> HourlyWeather:
    """Hourly weather at (lat, lon) for the UTC days ``start`` through ``end`` inclusive."""
    return HourlyWeather.from_open_meteo(fetch_json(lat, lon, start, end, cache_dir=cache_dir))


def hourly_values(
    wx: HourlyWeather,
    *,
    wind_factor: float = 1.0,
    rh_offset: float = 0.0,
    grid_rotation: float = 0.0,
) -> list[dict[str, float]]:
    """Engine weather arguments for each hour of ``wx``: 20-ft wind (m/s), wind direction,
    air temperature, relative humidity, cloud cover (fraction) and rain rate (mm/h).

    ``wind_factor`` multiplies the 20-ft wind and ``rh_offset`` adds percentage points to
    the relative humidity (clipped to 0-100): the global knobs of :mod:`simfire.calibrate`.
    The defaults leave the weather as observed.

    Weather sources give wind directions from true north; the engine reads them from grid
    north. ``grid_rotation`` (degrees, :meth:`simfire.scenario.Scenario.grid_rotation`) is
    added to each direction to turn it into the grid frame.
    """
    if not (np.isfinite(wind_factor) and wind_factor >= 0):
        raise ValueError(f"wind_factor must be finite and >= 0, got {wind_factor}")
    if not np.isfinite(rh_offset):
        raise ValueError(f"rh_offset must be finite, got {rh_offset}")
    if not np.isfinite(grid_rotation):
        raise ValueError(f"grid_rotation must be finite, got {grid_rotation}")
    rain = wx.precipitation_rate
    return [
        {
            "wind_speed": float(wx.wind_speed_20ft[i]) * wind_factor,
            "wind_from": (float(wx.wind_from[i]) + grid_rotation) % 360.0,
            "air_temperature": float(wx.temperature[i]),
            "relative_humidity": min(max(float(wx.relative_humidity[i]) + rh_offset, 0.0), 100.0),
            "cloud_cover": float(wx.cloud_cover[i]) / 100.0,
            "precipitation": float(rain[i]),
        }
        for i in range(len(wx.times))
    ]


def apply(
    sim,
    wx: HourlyWeather,
    t0: dt.datetime,
    *,
    moisture=None,
    wind_factor: float = 1.0,
    rh_offset: float = 0.0,
    grid_rotation: float = 0.0,
    downscale=None,
) -> int:
    """Put ``wx`` on ``sim``'s weather schedule, with simulation time 0 at UTC ``t0``.

    Each hourly value holds from its hour until the next one. The last value at or before
    ``t0`` is applied immediately. Rain is :attr:`HourlyWeather.precipitation_rate`;
    ``wind_factor``, ``rh_offset`` and ``grid_rotation`` are as in :func:`hourly_values`
    (pass the scenario's :meth:`~simfire.scenario.Scenario.grid_rotation` for a
    georeferenced grid). Returns the number of scheduled changes.

    ``downscale(time, wind_speed, wind_from)``, if given, returns a ``(speed, direction)``
    wind grid for that hour (e.g. :class:`simfire.wind.DownscaledWind`), or None to keep the
    hour's wind uniform. It gets the direction already in the grid frame.
    """

    def with_grid(t: dt.datetime, kw: dict[str, Any]) -> dict[str, Any]:
        grid = downscale(t, kw["wind_speed"], kw["wind_from"]) if downscale else None
        return kw if grid is None else {**kw, "wind_grid": grid}

    n = 0
    current = None
    values = hourly_values(
        wx, wind_factor=wind_factor, rh_offset=rh_offset, grid_rotation=grid_rotation
    )
    for t, v in zip(wx.times, values, strict=True):
        kw = {**v, "moisture": moisture}
        at = (t - t0).total_seconds() / 60.0
        if at <= 0:
            current = (t, kw)
        else:
            sim.schedule_weather(at, **with_grid(t, kw))
            n += 1
    if current is None:
        raise ValueError(f"weather starts at {wx.times[0]}, after the simulation start {t0}")
    sim.set_weather(**with_grid(*current))
    return n
