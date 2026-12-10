"""Real-world data sources: LANDFIRE fuels and terrain, WFIGS fire perimeters, Open-Meteo
historical weather."""

from __future__ import annotations

import os
from pathlib import Path


def cache_root() -> Path:
    """Root of SimFire's download cache: ``$SIMFIRE_CACHE/simfire``,
    ``$XDG_CACHE_HOME/simfire`` or ``~/.cache/simfire``. Each source uses a subdirectory."""
    base = os.environ.get("SIMFIRE_CACHE") or os.environ.get("XDG_CACHE_HOME")
    return Path(base) / "simfire" if base else Path.home() / ".cache" / "simfire"


def http_client(timeout: float = 60.0):
    """An HTTP client with a generic User-Agent (no personal data is sent)."""
    import httpx

    return httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": "simfire"})
