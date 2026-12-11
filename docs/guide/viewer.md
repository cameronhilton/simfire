# Browser viewer

_Part of the [SimFire v3 docs](../../README.md#documentation)._

![The viewer in 3D terrain mode](../media/viewer-3d.jpg)

The viewer runs the same engine compiled to WebAssembly (~180 KB, no dependencies) in a static page:

```bash
tools/build_web.sh                                   # needs: rustup target add wasm32-unknown-unknown
uv run simfire export-web --scenario scenarios/julian --ignite-lonlat=-116.585,33.095
python3 -m http.server -d web 8765                   # open http://localhost:8765
```

Click to ignite, drag to cut dozer or hand lines, lay wet lines or drop retardant, steer the
wind with the compass, and use Snapshot/Restore to try a different plan from the same moment. Tick "Compare" to run
the snapshot forward without your later actions alongside yours: cells your lines saved show green,
cells that burned only because of your actions show magenta.
The compass and the direction slider set the wind direction relative to the map grid's north. On LANDFIRE bundles that is
within a fraction of a degree of true north; `simfire run --wind-from` takes true north and rotates it.
The Map panel switches the base layer (fuel, elevation, slope, canopy, live spread rate, fuel
moisture) and draws arrival-time contours over the burned area.
"3D terrain" (or `t`) drapes the live map over a WebGL2 terrain mesh you can orbit, with 1–3× vertical exaggeration; click to ignite there, and draw lines in 2D.
In 3D a compass turns with the camera (true north from the bundle's corners, "grid N" on procedural
landscapes), and "Reset view" (or `0`, `Home`) returns to the starting view from the south.
Procedural landscapes work without any exported data.
The "View time" slider shows the map at any earlier time from the arrival times, without
rerunning; drag it back to the right end, or press Play, to return to now. "Copy link" puts
the run in the URL (`#run=...`: the scenario, the controls at reset, and every ignition, line
and weather change with its time), and opening the link replays it to the same state. The
URL fragment also picks a scenario (`#julian`, `#proc:7`), including when it changes in an open
page. "GeoJSON" downloads the burned area at the time shown as polygons in lon/lat, for a
scenario exported with a georeference. The map has a scale bar and a north arrow (grid north
on procedural landscapes). If `web/simfire.wasm` was built from older engine code than the
page expects, the page says to rerun `tools/build_web.sh`.
A footer line and the "About" panel credit the original MITRE SimFire and its authors, the
`behave` physics and the data sources (LANDFIRE, NIFC WFIGS, Open-Meteo), state that this
fork is not affiliated with MITRE, and say that the viewer is a research and education tool,
not an operational forecast, with no historical suppression in replays.

A historical fire can be replayed in the viewer next to its mapped perimeters (see
[Historical replay](replay.md)):

```bash
uv run simfire export-web --replay tests/data/replay_post_2024   # the checked-in Post Fire data
uv run simfire export-web --replay Post --year 2024 --state CA   # or fetch a fire (network)
python3 -m http.server -d web 8765                   # open http://localhost:8765/#post-2024
```

`--replay` takes a fire directory (`fire.json`, plus optional `landfire.tif` and `weather.json`
as in `tests/data/replay_post_2024`), a saved fire JSON, or a WFIGS incident name or IRWIN ID,
and accepts `simfire replay`'s `--start`, `--moisture`, `--spinup-hours` and `--seed`. The
export runs the replay once and adds a `replay` block (`simfire-replay/2`) to the scenario: the
perimeters (outlines in cell coordinates and rasterized masks in `<name>.replay.bin`), the hourly
weather schedule, the ignition cell and time, the offline scores, and the dead fuel moisture
conditioned on the 10 days of weather before ignition (`<name>.spinup.bin`, float32, 12 bytes
per cell: +2.6 MB for the Post Fire). Plain scenarios are unchanged. In Replay mode the viewer
loads that moisture and ignites at once (about 0.3 s from opening the page to the ignited
Post Fire in headless Chromium, against about 41 s when the browser had to spin up the fuels
itself), where and when `simfire replay` does, and drives the weather, rain included, from the
schedule (the weather controls show the current hour and are locked). The conditioned fuels
don't depend on the fire options (spotting, crown fire, acceleration, seed), so changing them
needs no new spin-up. A bundle exported before the spin-up was saved (`simfire-replay/1`)
still works: the viewer spins up in the page once and keeps the result in the browser's
IndexedDB, keyed by the bundle's contents and the engine build, so later loads skip it.
The in-page spin-up matches the exported one to float32 rounding (the WebAssembly build uses
Rust's own `exp`/`sin`/`cos`), and both reproduce the offline Dice on the Post Fire. The newest perimeter at or before the simulation time is
outlined in cyan, with cells it holds that the simulation hasn't burned shaded blue (missed)
and simulated burned cells outside it shaded violet (false alarm); the 3D view shows the same.
The header shows the UTC date and time. The run stops at each perimeter time to score it:
the table lists observed and simulated hectares, Sørensen-Dice, and the Dice `simfire replay`
got at export ("Ref"). With the default settings they match exactly. "Next perimeter" (`n`)
runs to the next one, a row click runs or rewinds to that one, and lines, snapshots and the
no-action compare work as usual.
