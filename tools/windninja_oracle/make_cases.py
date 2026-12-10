"""Generate WindNinja reference outputs for the terrain wind parity test.

Writes ``crates/simfire-core/tests/data/windninja/<case>.txt``: the DEM the case ran on and
WindNinja's 20-ft wind (u, v in m/s) at every cell. ``tests/windninja_parity.rs`` compares
``simfire_core::wind`` against them. The files are generated: never edit them by hand.

Each case is a DEM, a domain-average wind and a latitude. WindNinja runs its
mass-conserving solver (``initialization_method domainAverageInitialization``, vegetation
grass, no diurnal or stability terms) with the mesh resolution equal to the DEM cell size,
so its mesh nodes sit on the DEM cells and the two solvers see the same terrain.

DEMs are written as GeoTIFFs in UTM zone 11N (EPSG:32611), centered on the zone's central
meridian at the case's latitude, so grid north is true north at the center and WindNinja
applies no direction correction. The real cases are crops of cached LANDFIRE elevation
(Albers grid) relabeled into that frame: the terrain shape is real, the coordinates are not.

Usage (Docker image built from ``Dockerfile`` here; see README.md)::

    uv run python tools/windninja_oracle/make_cases.py [--image simfire-windninja-oracle:121ca01]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "crates/simfire-core/tests/data/windninja"
IMAGE = "simfire-windninja-oracle:121ca01"
WINDNINJA_COMMIT = "121ca014f713a5001cc5bcba53f15ac1ae78cc88"
CELL = 30.0
#: 20 ft, the fire-behavior reference height, in meters.
HEIGHT_20FT = 6.096


def gaussian_hill(nx: int = 64, ny: int = 64) -> np.ndarray:
    x = (np.arange(nx) - (nx - 1) / 2) * CELL
    y = (np.arange(ny) - (ny - 1) / 2) * CELL
    xx, yy = np.meshgrid(x, y)
    return 1000.0 + 200.0 * np.exp(-(xx**2 + yy**2) / (2 * 250.0**2))


def ridge(nx: int = 80, ny: int = 48) -> np.ndarray:
    """A north-south ridge, 150 m high, slightly off center, with a saddle."""
    x = (np.arange(nx) - 0.45 * (nx - 1)) * CELL
    y = (np.arange(ny) - (ny - 1) / 2) * CELL
    xx, yy = np.meshgrid(x, y)
    saddle = 1.0 - 0.4 * np.exp(-(yy**2) / (2 * 200.0**2))
    return 500.0 + 150.0 * saddle * np.exp(-(xx**2) / (2 * 200.0**2))


def landfire_crop(path: Path, size: int) -> np.ndarray:
    """The ``size`` x ``size`` window of the LANDFIRE elevation with the most relief (largest
    standard deviation), searched on a 16-cell lattice so the choice is deterministic."""
    from simfire.scenario import Scenario

    elev = Scenario.from_geotiff(path).landscape.elevation.astype(np.float64)
    h, w = elev.shape
    best, where = -1.0, (0, 0)
    for r in range(0, h - size + 1, 16):
        for c in range(0, w - size + 1, 16):
            s = float(elev[r : r + size, c : c + size].std())
            if s > best:
                best, where = s, (r, c)
    r, c = where
    return elev[r : r + size, c : c + size]


def cases() -> list[dict]:
    cache = Path.home() / ".cache/simfire/landfire"
    return [
        dict(name="gaussian_hill", dem=gaussian_hill(), lat=37.0, speed=10.0, frm=270.0),
        dict(name="gaussian_hill_light", dem=gaussian_hill(), lat=37.0, speed=2.0, frm=0.0),
        dict(name="ridge", dem=ridge(), lat=40.0, speed=6.0, frm=240.0),
        # Post Fire 2024 (Gorman, CA): the replay fixture's LANDFIRE clip.
        dict(
            name="post_2024",
            dem=landfire_crop(ROOT / "tests/data/replay_post_2024/landfire.tif", 96),
            lat=34.73,
            speed=8.0,
            frm=315.0,
        ),
        # Steep slopes above Lake Chelan, WA (the fit set's Chelan Hills 2026 frame).
        dict(
            name="chelan_hills",
            dem=landfire_crop(cache / "10a8ff7fefb5238a/landfire.tif", 96),
            lat=47.83,
            speed=5.0,
            frm=200.0,
        ),
    ]


def write_dem(path: Path, dem: np.ndarray, lat: float) -> None:
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    xs, ys = transform("EPSG:4326", "EPSG:32611", [-117.0], [lat])
    ny, nx = dem.shape
    west = xs[0] - nx * CELL / 2
    north = ys[0] + ny * CELL / 2
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=nx,
        height=ny,
        count=1,
        dtype="float32",
        crs="EPSG:32611",
        transform=from_origin(west, north, CELL, CELL),
    ) as ds:
        ds.write(dem.astype(np.float32), 1)


def run_windninja(image: str, work: Path, case: dict) -> tuple[np.ndarray, np.ndarray]:
    write_dem(work / "dem.tif", case["dem"], case["lat"])
    cmd = [
        "docker", "run", "--rm", "-v", f"{work}:/work", image,
        "--num_threads", "1",
        "--elevation_file", "/work/dem.tif",
        "--initialization_method", "domainAverageInitialization",
        "--input_speed", f"{case['speed']}", "--input_speed_units", "mps",
        "--input_direction", f"{case['frm']}",
        "--input_wind_height", "20", "--units_input_wind_height", "ft",
        "--output_wind_height", "20", "--units_output_wind_height", "ft",
        "--vegetation", "grass",
        "--mesh_resolution", f"{CELL}", "--units_mesh_resolution", "m",
        "--output_speed_units", "mps",
        "--diurnal_winds", "false",
        "--write_huvw_output", "true",
        "--output_path", "/work/out",
    ]  # fmt: skip
    (work / "out").mkdir(exist_ok=True)
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    tifs = sorted((work / "out").glob("*_huvw.tif"))
    if len(tifs) != 1:
        raise RuntimeError(f"expected one HUVW output, found {tifs}")
    import rasterio

    with rasterio.open(tifs[0]) as ds:
        desc = [d or "" for d in ds.descriptions]
        bands = {d.split()[0].lower() if d else str(i): i + 1 for i, d in enumerate(desc)}
        # Bands are H, U, V, W (then speed and direction); fall back to positions.
        u = ds.read(bands.get("u", 2)).astype(np.float64)
        v = ds.read(bands.get("v", 3)).astype(np.float64)
        if u.shape != case["dem"].shape:
            raise RuntimeError(f"output {u.shape} != DEM {case['dem'].shape}")
    return u, v


def write_case(case: dict, u: np.ndarray, v: np.ndarray) -> Path:
    ny, nx = case["dem"].shape
    lines = [
        f"# WindNinja reference '{case['name']}', generated by tools/windninja_oracle/"
        "make_cases.py: do not edit.",
        f"# WindNinja commit {WINDNINJA_COMMIT}, mass-conserving solver, domain-average "
        "initialization, vegetation grass, mesh resolution = cell size.",
        "# Grids are row-major, row 0 north. u is eastward, v northward (m/s) at 20 ft.",
        f"nx {nx}",
        f"ny {ny}",
        f"cell_size {CELL:g}",
        f"latitude {case['lat']:g}",
        f"speed {case['speed']:g}",
        f"from {case['frm']:g}",
        f"height {HEIGHT_20FT:g}",
    ]
    for label, grid, fmt in (
        ("elevation", case["dem"], "{:.2f}"),
        ("u", u, "{:.4f}"),
        ("v", v, "{:.4f}"),
    ):
        lines.append(label)
        lines.extend(" ".join(fmt.format(x) for x in row) for row in grid)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{case['name']}.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--only", help="comma-separated case names")
    args = ap.parse_args()
    if not shutil.which("docker"):
        raise SystemExit("docker not found")
    only = set(args.only.split(",")) if args.only else None
    for case in cases():
        if only and case["name"] not in only:
            continue
        with tempfile.TemporaryDirectory(prefix="wn-") as tmp:
            u, v = run_windninja(args.image, Path(tmp), case)
        path = write_case(case, u, v)
        spd = np.hypot(u, v)
        print(
            f"{case['name']}: {u.shape[1]}x{u.shape[0]}, speed {spd.min():.2f}-"
            f"{spd.max():.2f} m/s -> {path.relative_to(ROOT)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
