"""Data clients: names and IDs from the network stay out of paths, LANDFIRE polls politely."""

import json

import pytest
from simfire.data import fires, landfire


def test_names_and_ids_are_path_safe(tmp_path):
    assert fires.slug("Lower Sugarloaf-2025") == "lower-sugarloaf-2025"
    assert fires.slug("../../etc/passwd") == "etc-passwd"
    assert fires.slug("A/B\\C 3-9 ..") == "a-b-c-3-9"
    for bad in ("", "..", "/", " - "):
        with pytest.raises(fires.FireDataError):
            fires.slug(bad)
    irwin = "0DC18BD0-8B1E-49B7-BF2D-75D5140D286B"
    assert fires.canonical_irwin("{" + irwin.lower() + "}") == irwin
    for bad in ("../" + irwin, irwin + "/x", irwin[:-1], "", "..", "x" * 36):
        with pytest.raises(fires.FireDataError):
            fires.canonical_irwin(bad)
    # A tampered cache index can't steer the record path (and nothing is fetched).
    (tmp_path / "index.json").write_text(json.dumps({"POST|2024|US-CA": "../../evil"}))
    with pytest.raises(fires.FireDataError):
        fires.fetch("Post", year=2024, state="CA", cache_dir=tmp_path)


def test_landfire_polling_backs_off():
    delays = list(landfire.poll_delays(5.0, 900.0))
    assert delays[0] == 5.0
    assert all(b >= a for a, b in zip(delays, delays[1:], strict=False))
    assert max(delays) == landfire.MAX_POLL_INTERVAL
    assert sum(delays[:-1]) < 900.0 <= sum(delays)
    assert len(delays) < 30  # vs 180 polls at a fixed 5 s
