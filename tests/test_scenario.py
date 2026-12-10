from pathlib import Path

import numpy as np
import pytest
from simfire import Scenario

FIXTURE = Path(__file__).parent / "data" / "landfire_julian_48x40.tif"
rasterio = pytest.importorskip("rasterio")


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
    assert {"canopy_base_height", "canopy_bulk_density"} <= set(scn.extra_layers)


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
