from pathlib import Path

import numpy as np
import pytest
import rasterio  # the data extra is required; fail loudly, never skip
from simfire import Scenario

FIXTURE = Path(__file__).parent / "data" / "landfire_julian_48x40.tif"


def test_landfire_geotiff_loads_with_units():
    scn = Scenario.from_geotiff(FIXTURE, name="julian")
    land = scn.landscape
    assert land.shape == (40, 48)
    assert land.cell_size == 30.0
    assert land.fuel.dtype == np.uint8
    assert set(np.unique(land.fuel)) <= set(range(91, 205))
    assert 800 < land.elevation.mean() < 1600  # meters
    assert land.canopy_cover.min() >= 0 and land.canopy_cover.max() <= 1
    assert land.canopy_height.max() < 60  # meters, not decimeters
    # Crown fuels: LANDFIRE stores base height in m * 10 and bulk density in kg/m^3 * 100.
    cbh, cbd = land.canopy_base_height, land.canopy_bulk_density
    assert cbd.max() > 0 and cbd.max() < 0.5  # kg/m^3
    assert cbh.max() < 20  # meters
    forested = cbd > 0
    assert (cbh[forested] <= land.canopy_height[forested]).mean() > 0.9


def test_georeferencing_roundtrip():
    scn = Scenario.from_geotiff(FIXTURE)
    west, south, east, north = scn.bounds_lonlat()
    assert -116.7 < west < east < -116.5 and 33.0 < south < north < 33.15
    lon, lat = scn.cell_to_lonlat(10, 20)
    assert scn.lonlat_to_cell(lon, lat) == (10, 20)


def test_save_load_roundtrip(tmp_path):
    scn = Scenario.from_geotiff(FIXTURE, name="julian")
    loaded = Scenario.load(scn.save(tmp_path / "julian"))
    assert loaded.name == "julian"
    for attr in ("fuel", "elevation", "canopy_cover", "canopy_height"):
        np.testing.assert_array_equal(getattr(loaded.landscape, attr), getattr(scn.landscape, attr))
    assert loaded.lonlat_to_cell(*scn.cell_to_lonlat(5, 5)) == (5, 5)


def test_procedural_scenario_runs():
    scn = Scenario.procedural(64, 64, seed=9)
    sim = scn.simulation(wind_speed=5, wind_from=180)
    assert sim.ignite(32, 32)
    sim.advance(60)
    assert sim.burned_cells > 1


@pytest.mark.network
def test_landfire_fetch_live(tmp_path):
    scn = Scenario.from_landfire((-116.60, 33.06, -116.59, 33.07), cache_dir=tmp_path)
    assert scn.landscape.cell_size == 30
    assert scn.landscape.fuel.size > 0


def test_save_load_keeps_crown_fuels(tmp_path):
    scn = Scenario.procedural(48, 40, seed=3)
    land = scn.landscape
    assert land.canopy_bulk_density.max() > 0
    loaded = Scenario.load(scn.save(tmp_path / "s"))
    np.testing.assert_array_equal(loaded.landscape.canopy_base_height, land.canopy_base_height)
    np.testing.assert_array_equal(loaded.landscape.canopy_bulk_density, land.canopy_bulk_density)


def test_export_web_layout(tmp_path):
    import json

    scn = Scenario.procedural(50, 30, seed=2)
    path = scn.export_web(tmp_path, ignition=(10, 12))
    meta = json.loads(path.read_text())
    assert (meta["width"], meta["height"], meta["ignition"]) == (50, 30, [10, 12])
    raw = (tmp_path / f"{scn.name}.bin").read_bytes()
    n = 50 * 30
    fuel_bytes = -(-n // 4) * 4
    assert len(raw) == fuel_bytes + 5 * 4 * n
    np.testing.assert_array_equal(
        np.frombuffer(raw[:n], np.uint8).reshape(30, 50), scn.landscape.fuel
    )
    cbd = np.frombuffer(raw, "<f4", count=n, offset=fuel_bytes + 4 * 4 * n).reshape(30, 50)
    np.testing.assert_array_equal(cbd, scn.landscape.canopy_bulk_density)
    index = json.loads((tmp_path / "index.json").read_text())
    assert [e["name"] for e in index] == [scn.name]


def test_geotiff_in_feet_is_rejected(tmp_path):
    # State Plane in US survey feet: cells would otherwise be read as meters (3.28x too big).
    with rasterio.open(FIXTURE) as src:
        profile = {**src.profile, "crs": "EPSG:2229"}
        data, descriptions = src.read(), src.descriptions
    feet = tmp_path / "feet.tif"
    with rasterio.open(feet, "w", **profile) as dst:
        dst.write(data)
        dst.descriptions = descriptions
    with pytest.raises(ValueError, match="meters"):
        Scenario.from_geotiff(feet)
