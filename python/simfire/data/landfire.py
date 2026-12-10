"""Client for the LANDFIRE Product Service (LFPS) v2 job API.

LFPS clips national LANDFIRE rasters to an area of interest and returns a multi-band
GeoTIFF in a local equal-area (Albers) projection at 30 m, which SimFire can use
directly. Jobs need only an email address, no key. The address is read, in order, from the
``email`` argument, the ``SIMFIRE_LANDFIRE_EMAIL`` environment variable, or
``landfire_email`` in ``~/.config/simfire/config.toml``.

API (reverse-engineered from https://lfps.usgs.gov, Dec 2026):
  POST /api/job/submit   JSON {Layer_List, Area_of_Interest "W S E N", Email, ...} -> {jobId}
  GET  /api/job/status?JobId=...  -> {status, messages, outputFile}
  GET  /api/products     -> {products: [{layerName, acronym, version, conus, ...}]}
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import tomllib
import zipfile
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

from simfire.data import cache_root, http_client

BASE_URL = "https://lfps.usgs.gov/api"

#: Layers fetched by default: fuels, elevation and canopy (cover, height, base height,
#: bulk density). Canopy base height and bulk density are kept for crown fire modeling.
DEFAULT_LAYERS: tuple[str, ...] = (
    "LF2025_FBFM40",
    "LF2020_Elev",
    "LF2025_CC",
    "LF2025_CH",
    "LF2025_CBH",
    "LF2025_CBD",
)

#: LANDFIRE versions that LFPS serves for CONUS fuels and canopy (Dec 2026). A version
#: "LFyyyy" maps vegetation and fuels after disturbances through the end of yyyy.
FUEL_VERSIONS: tuple[int, ...] = (2016, 2023, 2024, 2025)


def prefire_layers(fire_year: int) -> tuple[str, ...]:
    """Default layers from the newest LANDFIRE version that predates a fire in ``fire_year``.

    Newer versions already show the fire's own scar (grass where shrubs burned), so a
    replay must use fuels mapped before the fire.
    """
    older = [v for v in FUEL_VERSIONS if v < fire_year]
    if not older:
        raise ValueError(f"no LANDFIRE fuel version predates {fire_year} (have {FUEL_VERSIONS})")
    v = max(older)
    return tuple(
        name if name.endswith("_Elev") else name.replace("LF2025_", f"LF{v}_")
        for name in DEFAULT_LAYERS
    )


#: Status polling starts at ``poll_interval`` and slows by this factor per poll, up to
#: :data:`MAX_POLL_INTERVAL` seconds, so a long LFPS queue isn't polled every few seconds.
POLL_BACKOFF = 1.5
MAX_POLL_INTERVAL = 60.0


def poll_delays(first: float, timeout: float):
    """Seconds to wait before each status poll: ``first``, growing by :data:`POLL_BACKOFF`
    up to :data:`MAX_POLL_INTERVAL`, until they add up to ``timeout``."""
    delay, total = max(first, 0.5), 0.0
    while total < timeout:
        yield delay
        total += delay
        delay = min(delay * POLL_BACKOFF, MAX_POLL_INTERVAL)


_TERMINAL_OK = {"Succeeded"}
_TERMINAL_FAIL = {"Failed", "Cancelled", "Canceled", "TimedOut", "Deleted"}


class LandfireError(RuntimeError):
    pass


def default_cache_dir() -> Path:
    return cache_root() / "landfire"


def resolve_email(email: str | None = None) -> str:
    if email:
        return email
    if env := os.environ.get("SIMFIRE_LANDFIRE_EMAIL"):
        return env
    cfg = Path.home() / ".config" / "simfire" / "config.toml"
    if cfg.exists():
        with cfg.open("rb") as f:
            if found := tomllib.load(f).get("landfire_email"):
                return str(found)
    raise LandfireError(
        "LANDFIRE requires an email address: pass email=..., set SIMFIRE_LANDFIRE_EMAIL, "
        'or add landfire_email = "you@example.com" to ~/.config/simfire/config.toml'
    )


def _client(timeout: float = 60.0):
    return http_client(timeout)


def products() -> list[dict]:
    """List all LANDFIRE products available from LFPS."""
    with _client() as c:
        r = c.get(f"{BASE_URL}/products")
        r.raise_for_status()
        return r.json()["products"]


def _format_bbox(bbox: Sequence[float]) -> str:
    west, south, east, north = (float(v) for v in bbox)
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError(f"bbox must be (west, south, east, north) in degrees, got {bbox}")
    return f"{west:.6f} {south:.6f} {east:.6f} {north:.6f}"


def cache_key(bbox: Sequence[float], layers: Sequence[str]) -> str:
    payload = json.dumps({"aoi": _format_bbox(bbox), "layers": sorted(layers)})
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def fetch(
    bbox: Sequence[float],
    *,
    layers: Sequence[str] = DEFAULT_LAYERS,
    email: str | None = None,
    cache_dir: Path | str | None = None,
    poll_interval: float = 5.0,
    timeout: float = 900.0,
    progress=None,
) -> Path:
    """Fetch LANDFIRE layers for ``bbox`` = (west, south, east, north) in WGS84 degrees.

    Returns the path of a cached multi-band GeoTIFF (band descriptions are layer names).
    Repeated calls with the same bbox and layers are served from the cache.
    """
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    out_dir = cache / cache_key(bbox, layers)
    tif = out_dir / "landfire.tif"
    if tif.exists():
        return tif

    say = progress or (lambda msg: None)
    body = {
        "Layer_List": ";".join(layers),
        "Area_of_Interest": _format_bbox(bbox),
        "Email": resolve_email(email),
    }
    with _client() as c:
        r = c.post(f"{BASE_URL}/job/submit", json=body)
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        job_id = data.get("jobId")
        if not job_id:
            msg = data.get("message")
            if isinstance(msg, list):
                msg = "; ".join(m.get("message", str(m)) for m in msg)
            raise LandfireError(
                f"LFPS job submission failed ({r.status_code}): {msg or r.text[:300]}"
            )
        say(f"LANDFIRE job {job_id} submitted")

        deadline = time.monotonic() + timeout
        delays = poll_delays(poll_interval, timeout)
        status: dict = {}
        while time.monotonic() < deadline:
            r = c.get(f"{BASE_URL}/job/status", params={"JobId": job_id})
            status = r.json()
            state = status.get("status")
            say(f"LANDFIRE job {job_id}: {state}")
            if state in _TERMINAL_OK:
                break
            if state in _TERMINAL_FAIL:
                details = "; ".join(
                    m.get("description", "") for m in status.get("messages", [])[-5:]
                )
                raise LandfireError(f"LFPS job {job_id} {state}: {details}")
            remaining = max(deadline - time.monotonic(), 0.0)
            time.sleep(min(next(delays, MAX_POLL_INTERVAL), remaining))
        else:
            raise LandfireError(f"LFPS job {job_id} did not finish within {timeout:.0f} s")

        url = status.get("outputFile")
        if not url:
            raise LandfireError(f"LFPS job {job_id} succeeded but returned no output file")
        r = c.get(url, timeout=300)
        r.raise_for_status()

    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BytesIO(r.content)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".tif")]
        if not names:
            raise LandfireError(f"LFPS output for job {job_id} contains no GeoTIFF")
        tmp = tif.with_suffix(".part")
        tmp.write_bytes(z.read(names[0]))
        tmp.replace(tif)
    (out_dir / "request.json").write_text(
        json.dumps({"job_id": job_id, "layers": list(layers), "bbox": list(bbox)}, indent=2)
    )
    return tif
