# SimFire

Fast, validated wildfire spread simulation on real landscapes, built for interactive
exploration and reinforcement learning.

<p align="center">
  <img src="assets/julian_santa_ana.jpg" width="560"
       alt="Simulated 4-hour Santa Ana wind fire near Julian, California on LANDFIRE fuels and terrain">
  <br><em>The first 4 hours of a 25 mph northeast-wind fire near Julian, CA, on real LANDFIRE 2025
  fuels, canopy and terrain. Timber torches and crowns (black), embers start spot fires ahead of
  the front, and roads stop the fire only where its flames are too short to breach them.</em>
</p>

> **v3 is an independent fork and ground-up rewrite of [MITRE SimFire](https://github.com/mitrefireline/simfire)**,
> created at The MITRE Corporation by Michael Doyle, Michael Threet, Marissa Dotter, Chris Kempis,
> Alex Tapley, Tim Welsh, Dhanuj Gandikota, Lauren Schambach and Aidan Fennelly. Their v2 code is on
> `main` and in git history. This fork is not affiliated with or endorsed by MITRE. See
> [Credits](#credits-and-license); the plan and rationale are in [docs/PLAN.md](docs/PLAN.md).

## What's inside

- **Physics validated against BehavePlus.** Rothermel (1972) surface fire with Albini (1976)
  multi-size-class weighting, dynamic herbaceous curing, wind adjustment factors and elliptical
  fire shape. This is a port of the USFS [`behave`](https://github.com/firelab/behave) engine and
  matches it on **31,800 test cases** (every standard fuel model × moisture × wind × slope ×
  direction × canopy combination, with Rothermel's wind limit off and on). All 13 Anderson and
  40 Scott & Burgan fuel models are included.
- **Event-driven minimum-travel-time spread.** Each cell records the fire's arrival time,
  processed in time order on a multi-ring neighbor stencil
  ([engine.rs](crates/simfire-core/src/engine.rs)), so there are no octagon artifacts and step
  size does not change the result. 512² grids advance in ~0.08 ms per simulated minute with
  spotting and crown fire on (over 1,000× faster than v2).
- **Barriers that behave like barriers.** Hand lines, dozer lines and roads have real widths.
  They hold unless the flame length is long enough to breach them (Wilson 1988), so the
  simulation reproduces the tactical limits crews use. Wet lines and retardant slow spread,
  and can be set to wear off after a given time (`wetline_duration`, `retardant_duration`).
- **Crown fire.** Where LANDFIRE has canopy fuel, fires torch and crown following Van Wagner
  (1977) initiation, Rothermel (1991) crown spread and Scott & Reinhardt (2001) crown fraction
  burned. The port matches BehavePlus on **2,016 crown fire cases**. The engine evaluates
  crowning in every spread direction, so backing fires stay on the ground while the head runs
  through the canopy.
- **Ember spotting.** Burning cells launch embers downwind, up to the maximum spotting distance
  from Albini's surface fire or crown fire plume model. Each ember lights a spot fire with Schroeder's ignition
  probability, which depends on fine fuel moisture, air temperature and shade. Both models are
  ported from BehavePlus and checked against it. Embers cross rivers and dozer lines. Runs stay
  reproducible from a seed, independent of step size. Opt-in: `spot_terrain=True` applies
  BehavePlus's ridge/valley terrain correction (its inputs read from the elevation profile along
  the wind), and `torching_tree_spotting=True` uses its torching-tree model for torching cells,
  with species, stem diameter and tree count set as `torching_*` options.
- **Fire acceleration.** New fires build up to their equilibrium rate (Alexander 1985, the
  FARSITE default), so a fresh spot fire is weaker than the head fire that launched it.
- **Fuel moisture that follows the day.** With `moisture_model=True` (CLI `--moisture-model`),
  dead fuels dry and wet per cell with temperature, humidity, the sun on each slope and canopy
  shade, using NFDRS 1978 timelags ([moisture.rs](crates/simfire-core/src/moisture.rs)). An
  optional daily cycle makes afternoon runs and night runs behave differently.
- **Real data in one call.** A client for the LANDFIRE Product Service v2 fetches fuels,
  elevation and canopy for any CONUS bounding box on a native 30 m equal-area grid, then
  caches it.
- **A Rust core** (`crates/simfire-core`) with Python bindings, in the same shape as a future
  WebAssembly build for the browser viewer.

## Quick start

```bash
uv sync --all-extras                     # builds the Rust extension (needs a Rust toolchain)
uv run simfire run --size 320 --seed 4 --wind-mph 14 --wind-from 240 --hours 8 --out fire.gif
```

Real terrain:

```bash
# LANDFIRE requires an email address per request (no key). Set it once:
export SIMFIRE_LANDFIRE_EMAIL=you@example.com
uv run simfire fetch --bbox -116.70 32.98 -116.52 33.12 --name julian --out scenarios/julian
uv run simfire run --scenario scenarios/julian --ignite-lonlat=-116.585,33.095 \
    --wind-mph 25 --wind-from 45 --moisture very-dry --hours 8 --out julian.gif
```

In the browser (the same engine compiled to WebAssembly, ~180 KB, no dependencies):

```bash
tools/build_web.sh                                   # needs: rustup target add wasm32-unknown-unknown
uv run simfire export-web --scenario scenarios/julian --ignite-lonlat=-116.585,33.095
python3 -m http.server -d web 8765                   # open http://localhost:8765
```

Click to ignite, drag to cut dozer or hand lines, lay wet lines or drop retardant, steer the
wind with the compass, and use Snapshot/Restore to try a different plan from the same moment. Tick "Compare" to run
the snapshot forward without your later actions alongside yours: cells your lines saved show green,
cells that burned only because of your actions show magenta.
The Map panel switches the base layer (fuel, elevation, slope, canopy, live spread rate, fuel
moisture) and draws arrival-time contours over the burned area.
"3D terrain" (or `t`) drapes the live map over a WebGL2 terrain mesh you can orbit, with 1–3× vertical exaggeration; click to ignite there, and draw lines in 2D.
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

A historical fire can be replayed in the viewer next to its mapped perimeters (see
[Historical replay](#historical-replay)):

```bash
uv run simfire export-web --replay tests/data/replay_post_2024   # the checked-in Post Fire data
uv run simfire export-web --replay Post --year 2024 --state CA   # or fetch a fire (network)
python3 -m http.server -d web 8765                   # open http://localhost:8765/#post-2024
```

`--replay` takes a fire directory (`fire.json`, plus optional `landfire.tif` and `weather.json`
as in `tests/data/replay_post_2024`), a saved fire JSON, or a WFIGS incident name or IRWIN ID,
and accepts `simfire replay`'s `--start`, `--moisture`, `--spinup-hours` and `--seed`. The
export runs the replay once and adds a `replay` block to the scenario: the perimeters (outlines
in cell coordinates and rasterized masks in `<name>.replay.bin`), the hourly weather schedule,
the ignition cell and time, and the offline scores. Plain scenarios are unchanged. In Replay
mode the viewer conditions dead fuels on the 10 days of weather before ignition (about 40 s
for the Post Fire in Chrome, once per set of model options), ignites where and when
`simfire replay` does, and drives the weather from the schedule (the weather controls show
the current hour and are locked). The newest perimeter at or before the simulation time is
outlined in cyan, with cells it holds that the simulation hasn't burned shaded blue (missed)
and simulated burned cells outside it shaded violet (false alarm); the 3D view shows the same.
The header shows the UTC date and time. The run stops at each perimeter time to score it:
the table lists observed and simulated hectares, Sørensen-Dice, and the Dice `simfire replay`
got at export ("Ref"). With the default settings they match exactly. "Next perimeter" (`n`)
runs to the next one, a row click runs or rewinds to that one, and lines, snapshots and the
no-action compare work as usual.

From Python:

```python
import simfire
from simfire import viz

scn = simfire.Scenario.from_landfire((-116.70, 32.98, -116.52, 33.12), name="julian")
sim = scn.simulation(wind_speed=simfire.mph(25), wind_from=45, moisture=simfire.Moisture.very_dry())
sim.ignite(*scn.lonlat_to_cell(-116.585, 33.095))
sim.advance(120)                                     # minutes
sim.apply_treatment([(x, 150) for x in range(300, 380)], "dozer")
counterfactual = sim.copy()                          # cheap: the landscape is shared
sim.advance(6 * 60)

sim.arrival          # float32 [rows, cols]: fire arrival time in minutes (inf = unburned)
sim.burn_state       # uint8: 0 unburned, 1 burning, 2 burned
sim.flame_length     # float32: flame length (m) when each cell ignited
viz.save_png(viz.render(sim), "julian.png")
```

Units are SI: meters, minutes, and 20-ft wind in m/s (use `simfire.mph()` / `simfire.kmh()`)
with the meteorological "from" direction. Row 0 is north.

### GIS outputs

`--out-dir` writes a run's results for GIS tools, next to the usual image:

```bash
uv run simfire run --scenario scenarios/julian --ignite-lonlat=-116.585,33.095 \
    --wind-mph 25 --wind-from 45 --hours 8 --out julian.png \
    --out-dir out/julian --perimeter-interval 60
```

- GeoTIFFs on the scenario's own grid, CRS and transform: `arrival_time.tif` (minutes),
  `flame_length.tif` (m) and `fireline_intensity.tif` (kW/m) at ignition, `spread_rate.tif`
  (head fire m/min under the conditions at the end of the run, as FlamMap reports it, not the
  rate when the cell ignited), `crown_state.tif` (0 surface, 1 torching, 2 crowning) and
  `burn_state.tif` (1 burning, 2 burned out). Unburned cells are nodata.
- `perimeters.geojson`: the burned area in WGS84 every `--perimeter-interval` minutes and at
  the end, one MultiPolygon per time with `time_min`, `time_h`, `cells` and `area_ha`.
  Unburned islands are holes and spot fires are separate polygons.
- `outputs.json`: a manifest of the files, units and nodata values.

Procedural landscapes have no CRS. Their rasters are written on a local grid in meters with
no CRS, and their perimeters are skipped (GeoJSON is WGS84 only). From Python:
`simfire.outputs.write_outputs(sim, scn, "out/julian", perimeter_interval=60)`.

### Burn probability

`--ensemble N` runs the same ignition N times with perturbed inputs (FSPro-style) and writes
the results into `--out-dir` instead of an image:

```bash
uv run simfire run --scenario scenarios/julian --ignite-lonlat=-116.585,33.095 \
    --wind-mph 25 --wind-from 45 --hours 8 --ensemble 50 --out-dir out/julian-ens
```

Each member draws its own inputs: the wind speed times a lognormal factor with median 1
(`--wind-speed-sigma`, log-sd 0.2, about ±20 %), the wind direction plus a normal turn
(`--wind-from-sd`, 15°), and the 1-, 10- and 100-h dead fuel moistures times one lognormal
factor (`--moisture-sigma`, log-sd 0.15; live moisture is unchanged). Member k uses ember
seed `--seed` + k (`--same-ember-seed` turns that off). **These spreads are stated
assumptions, not fitted to forecast or observed error, so the output is an uncalibrated
spread of inputs, not a forecast probability.** Runs are reproducible from the scenario,
inputs, `--seed` and N, and a larger N with the same seed adds members without changing the
first ones.

- `burn_probability.tif`: the share of members that burned each cell (0 to 1), and
  `burn_probability.png`, a preview over the landscape.
- `arrival_p10.tif`, `arrival_p50.tif`, `arrival_p90.tif`: the time (minutes) by which 10,
  50 or 90 % of members had burned each cell. A member that never burned the cell counts
  as never arriving, so a percentile is nodata where fewer than that share burned it.
- `arrival_p50.geojson`, `arrival_p90.geojson`: the area at least half (90 %) of members
  had burned by each `--perimeter-interval` and at the end. The last one is the 0.5 (0.9)
  burn-probability contour.
- `ensemble.json`: the settings and every member's drawn inputs.

From Python: `simfire.ensemble.run_ensemble(scn, (x, y), n=50, minutes=480, seed=0,
wind_speed=..., wind_from=..., moisture=...)`, then `simfire.ensemble.write_ensemble(result,
scn, "out/julian-ens")`.

### Reinforcement learning

`simfire.rl` has a Gymnasium environment (one resource) and a PettingZoo parallel
environment (several resources, shared reward). They replace SimHarness. Each step, a crew
or dozer moves or builds line at its production rate while the fire advances. The reward is
the hectares saved compared with the same fire and no action, and a burnover ends the
episode with a penalty. A resource is burned over if it walks into flames, or if the fire
reaches any cell on its path during the step (a fast front can cross and burn out within
one step). The fixed horizon ends an episode with `terminated=True`. Observations are fire,
line, spread rate, terrain and resource channels, plus the wind and the fraction of the
episode elapsed.

```python
from simfire.rl import FireEnv
env = FireEnv(size=64, resource="dozer")     # ~7,000 steps/s at 64²
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

The reward is credited when line is built: it is the drop in the forecast final burned area
(the task runs the fire to the horizon after each build). An episode's return is the
hectares saved at the horizon, compared with no action.

`simfire rl-baselines` scores the classical baselines that a learned policy has to beat,
and `simfire rl-train` trains PPO (on Apple GPUs via MPS; needs the `train` extra). Over 30
episodes on 64² cells (burnovers: episodes out of 30, 1 dozer / 3 crews):

| Policy | 1 dozer: saved (ha) | 3 crews: saved (ha) | Burnovers |
|---|---|---|---|
| none (stand still) | 0.0 | 0.0 | 22 / 28 |
| random | 1.6 | 1.0 | 25 / 30 |
| direct attack (line 2 cells outside the edge) | 89.6 | 27.9 | 0 / 0 |
| forecast contour | 29.5 | 12.9 | 0 / 5 |
| min cut + replanning (MPC) | 89.5 | 32.2 | 0 / 0 |

The min-cut planner plans lines about two cells thick, so that no move of the engine's
spread stencil can jump them. It rarely finds one it can finish in time and otherwise falls
back to direct attack, so the two score about the same.

`simfire rl-train` follows a standard recipe:

1. Behavior-clone the direct-attack planner.
2. Run DAgger rounds.
3. Fine-tune with PPO, using GAE, KL early stopping, and a safety shield that masks moves into flames.

The network is a small IMPALA-style residual CNN with GroupNorm, SiLU and coordinate channels. It looks at two egocentric views of the map: one at full resolution and one coarse view that shows the whole fire.

During training, the greedy policy is scored on held-out validation seeds. The best checkpoint is saved as `<out>.best.pt`, and all statistics go to TensorBoard (`tensorboard --logdir logs/tb`).

`simfire rl-bench` grades checkpoints on fixed tracks and test seeds. It reports the interquartile mean (IQM) of hectares saved with a 95% bootstrap CI, the burnover rate, a score normalized so that random play is 0 and the best planner is 1 (Agarwal et al. 2021) with its CI, and the difference from direct attack with a CI paired by episode. A policy can be several training runs, pooled with `--checkpoint NAME='runs/*.best.pt'`: the bootstrap then resamples runs as well as episodes, so the CIs cover run-to-run variance. GPU/MPS training is not bitwise reproducible, so train several seeds and pool them. Checkpoints record the device they were trained on.

Baselines on the 40 held-out test seeds (2026-12-10):

| Track | Random | Direct attack | Min cut (MPC) |
|---|---|---|---|
| 1 dozer, 64² | 1.2, 90% burnovers | 71.6 [50.0, 94.8], 0% | 71.5, 0% |
| 3 crews, 64² | 0.8, 98% | 15.6 [13.1, 18.9], 2% | 15.6, 2% |
| 1 dozer, 96² | 1.1, 80% | 73.0 [46.5, 107.3], 0% | 73.0, 0% |

These checkpoints were trained before the spread fixes of PLAN §10 N8 (spread after changing conditions; long stencil moves through barriers) and the N7 burnover check, and re-scored on the current engine without retraining. Each policy is **one training run**, so its CIs cover only episode noise (N11: pool several seeds before quoting a policy). The residual policy was trained on the 1-dozer, 64² track only. Each cell is the IQM of ha saved [95% CI], normalized score in parentheses, and the burnover rate:

| Track | Direct attack | Old CNN, DAgger + PPO | ResNet, DAgger only | ResNet, DAgger + PPO |
|---|---|---|---|---|
| 1 dozer, 64² (trained) | 71.6 [50.0, 94.8] (1.00), 0% | 55.1 (0.76), 2% | 23.7 (0.32), 2% | **71.1** [48.5, 91.6] (0.99), 8% |
| 3 crews, 64² | 15.6 [13.1, 18.9] (1.00), 2% | 11.3 (0.71), 30% | 7.9 (0.48), 25% | **15.9** [13.8, 18.4] (1.02), 5% |
| 1 dozer, 96² (larger map) | 73.0 [46.5, 107.3] (1.00), 0% | 51.8 (0.71), 5% | 27.9 (0.37), 2% | **73.2** [56.0, 92.6] (1.00), 0% |

The ResNet policy matches direct attack within its CIs on all three tracks, but burns over more often than the planner it was cloned from; a retrain on the current engine is pending (N5, N11).

Both PPO runs were 1M steps from their DAgger start (lr 1e-4, entropy 0.003). The ResNet run
trains at about 700 steps/s on an M4 Pro, versus 370 for the old network.

### Historical replay

`simfire replay` runs a real fire with the weather it burned in and scores the simulation
against the mapped perimeters:

```bash
uv run simfire replay --fire Post --year 2024 --state CA --seeds 5 --png post.png
```

It fetches (and caches) the incident's perimeters from NIFC's public WFIGS services, LANDFIRE
fuels from the newest version that predates the fire (LF2023 for a 2024 fire, so the burn scar
isn't already in the fuel map), and hourly ERA5-based weather at the point of origin from the
Open-Meteo archive (10 m wind reduced to 20 ft by ÷1.15). Dead fuel moisture is spun up
from 10 days of that weather before ignition. The fire is lit at the reported origin at
discovery (moved to the nearest burnable cell inside the earliest perimeter when the origin
is on a road or in town), or with `--start perimeter` from the earliest perimeter. At each
perimeter time it reports Sørensen-Dice and Jaccard overlap of burned area and both areas.
Nothing is fitted to the fire, and there is no suppression in the simulation.

The default example is the 2024 Post Fire near Gorman (6,300 ha of grass and shrub, mostly
wildland), 5 ember seeds:

| Perimeter (UTC) | Hours | Observed ha | Simulated ha, median [range] | Dice, median [range] |
|---|---|---|---|---|
| Jun 16 01:47 | 5.0 | 816 | 459 [452–467] | 0.50 [0.49–0.52] |
| Jun 16 04:11 | 7.4 | 1,460 | 893 [837–910] | 0.54 [0.49–0.58] |
| Jun 16 18:53 | 22.1 | 4,932 | 2,177 [1,139–2,596] | 0.40 [0.26–0.49] |
| Jun 17 06:14 | 33.5 | 5,917 | 2,753 [1,949–5,691] | 0.44 [0.40–0.58] |
| Jun 17 16:13 | 43.4 | 6,310 | 2,837 [2,195–13,124] | 0.42 [0.40–0.49] |
| Jun 20 19:05 | 118.3 | 6,297 | 2,863 [2,655–21,309] | 0.40 [0.36–0.43] |

The simulation runs the right direction but at about half the real rate through the first
night. Reanalysis winds (5–7 m/s at 10 m) smooth out the local Gorman winds that drove the
real run. Two of five seeds throw embers across a barrier and keep burning well past
where crews held the real fire. Skill depends on the weather grid point and on single ember
draws, so compare ensembles, not single runs.

#### Held-out set

One fire says little about skill, so `simfire.data.fire_set` names a fixed set of eleven
fires from California and north-central Washington, with IRWIN IDs, frames and start modes
checked in. Ten have WFIGS daily perimeters and are scored. The eleventh, the 2020 Valley Fire
in San Diego County, has only a final perimeter, so it is fetched as a landscape for the viewer
and left out of the scores. The set is **held out**: nothing was tuned on it, and the numbers
below are what the engine produced on the first run. Don't calibrate against these fires.

```bash
uv run simfire replay --set holdout --seeds 5 --png out/holdout --json out/holdout/scores.json
uv run simfire replay --set holdout --only basin-2024,york-2023   # a subset
```

Each fire is scored on its perimeters up to 120 h after ignition, because later ones mostly
measure suppression, which the simulation doesn't have. Perimeters smaller than half of an
earlier one are WFIGS placeholder or partial records and are skipped. Fuel shares are the
LANDFIRE FBFM40 groups inside the final perimeter (GR grass, GS grass-shrub, SH shrub, TU timber
understory, TL timber litter, NB non-burnable). Results for 5 ember seeds, untuned (Dec 2026):

| Fire | Fuels in the scar | Scored (h) | Observed ha | Simulated ha, median [range] | Dice median | Dice last | Runs at edge | What goes wrong |
|---|---|---|---|---|---|---|---|---|
| Post 2024 (CA) | GS 56%, SH 26%, NB 11% | 7 (5–118) | 6,297 | 2,863 [2,655–21,309] | 0.42 | 0.40 | 2/5 | Half the real rate on the first night; 2 seeds spot across a barrier |
| Sites 2024 (CA) | SH 78%, GR 13% | 12 (10–119) | 7,754 | 38,288 [27,620–39,344] | 0.34 | 0.33 | 3/5 | Three times too big by 10 h; keeps running east and south past where the real fire stopped |
| Franklin 2024 (CA) | GS 52%, SH 22%, NB 9% | 10 (12–69) | 1,717 | 4,946 [4,946–5,582] | 0.56 | 0.46 | 5/5 | Good through 20 h (Dice 0.70), then burns north and inland, away from the coast |
| Mountain 2024 (CA)\* | GS 53%, GR 31%, NB 9% | 10 (3–102) | 8,379 | 13,040 [13,040–13,040] | 0.73 | 0.71 | 0/5 | Starts from the 4,200 ha perimeter, which inflates Dice; then about 1.6× too big |
| Borel 2024 (CA) | SH 36%, GR 22%, TU 22%, GS 15% | 13 (5–116) | 23,747 | 54,297 [48,052–64,032] | 0.46 | 0.48 | 5/5 | Three times too fast on day 1; close during the day-3 run (Dice 0.51); 2.3× by 116 h |
| Bridge 2024 (CA) | SH 31%, GS 29%, TU 28% | 15 (5–120) | 21,303 | 28,823 [28,723–43,418] | 0.56 | 0.58 | 5/5 | Runs on day 1 instead of day 3 (6,000 vs 1,200 ha at 30 h, Dice 0.09); right size after the real blowup |
| Basin 2024 (CA) | GS 37%, SH 19%, TU 19%, GR 18% | 7 (29–117) | 5,337 | 27,744 [27,742–27,810] | 0.45 | 0.31 | 5/5 | Best start in the set (Dice 0.81, 0.71), then keeps growing to 5× the observed area |
| York 2023 (CA, NV) | GR 66%, GS 33% | 4 (6–105) | 39,147 | 47,253 [47,248–47,287] | 0.50 | 0.65 | 5/5 | Far too slow in the first two days (9,400 vs 27,800 ha at 43 h), then catches up |
| Lower Sugarloaf 2025 (WA) | TU 48%, SH 14%, TL 10%, NB 10% | 6 (38–107) | 3,686 | 5,096 [5,096–5,096] | 0.51 | 0.52 | 0/5 | The closest on size throughout (0.7–2.3× observed) |
| Pearl Hill 2026 (WA) | GR 52%, GS 33%, NB 6% | 10 (20–86) | 3,280 | 1,312 [1,312–1,312] | 0.14 | 0.14 | 0/5 | Stops at cropland that LANDFIRE maps as non-burnable; the real fire ran east through it |

\* Mountain has no reported point of origin, so it starts from its first perimeter (2.8 h).

Across the ten fires, the median per-fire Dice is 0.48 (range 0.14–0.73). Without suppression
the simulation usually overshoots: in 5 of 10 fires it ends more than 1.5× the observed area,
and in 7 of 10 at least one run reaches the grid edge, which makes its area a lower bound.
Three fires under-predict. Post runs at half the real rate. York's real early run was far
faster than the simulation under reanalysis wind. On Pearl Hill the fuel map can't carry fire
through the fields. Timing errors are as large as size errors: Bridge burns the right area two
days early, so its Dice is near zero until the real fire catches up. Ember seeds change the
outcome only for Post, Borel and Bridge, so most of the differences come from the inputs
(weather point, fuel map, ignition), not from chance.

`tests/drift_suite.py` pins whole-fire results (this replay on a cropped checked-in copy of
its data, plus procedural scenarios with fixed seeds) in `tests/data/drift_reference.json`,
and `tests/test_drift.py` fails with a diff if they move. After an intended change:
`uv run python tests/drift_suite.py --update`, with the reason in the commit.

## Layout

| Path | What |
|---|---|
| `crates/simfire-core` | Rust engine: fuels, surface fire, landscape, spread, procedural terrain |
| `crates/simfire-py` | PyO3 bindings (`simfire._core`) |
| `crates/simfire-wasm` | C-ABI WebAssembly build of the engine and renderer for `web/` |
| `web` | Browser viewer (vanilla JS, no build step beyond `tools/build_web.sh`) |
| `python/simfire` | Python API: scenarios, data clients (LANDFIRE, WFIGS perimeters, Open-Meteo weather), historical replay, rendering, CLI, `rl` environments |
| `tools/behave_oracle` | Generates the BehavePlus reference data used by the parity test |
| `docs/PLAN.md` | Modernization plan and roadmap |

## Development

```bash
tools/check.sh            # the full gate: Rust fmt/clippy/tests, extension build, ruff, pytest
cargo run --release -p simfire-core --example bench
uv run pytest -m network  # live LANDFIRE, WFIGS and Open-Meteo tests
uv run python tests/drift_suite.py   # whole-fire drift report (--update to accept a change)
```

## Roadmap

Next up: PPO training against the RL baselines, calibration on a separate set of fires
(the held-out set stays untouched), VIIRS arrival times and HRRR weather for replay. See [docs/PLAN.md](docs/PLAN.md).

## Credits and license

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). SimFire was originally developed by
The MITRE Corporation as part of the [MITRE Fireline](https://github.com/mitrefireline) project
(Copyright 2023 The MITRE Corporation; Approved for Public Release; Distribution Unlimited; Public
Release Case Number 22-3261). Thank you to its authors: Michael Doyle, Michael Threet, Marissa Dotter,
Chris Kempis, Alex Tapley, Tim Welsh, Dhanuj Gandikota, Lauren Schambach and Aidan Fennelly. v3 is an
independent fork, not affiliated with or endorsed by MITRE; [NOTICE](NOTICE) states what it changed.
If this code is used in a deployment or embedded in another project, MITRE asks that you email
opensource@mitre.org. If you cite this work, please cite the original SimFire too
([CITATION.cff](CITATION.cff)).

The surface fire, crown fire and spotting models are ports of the public-domain USFS Missoula Fire
Sciences Laboratory [`behave`](https://github.com/firelab/behave) library (the BehavePlus engine),
which also generates the fuel table and the parity references. The fire science behind them
(Rothermel, Albini, Anderson, Scott and Burgan, Van Wagner, Finney and others) is cited in
[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).

Data: fuels and terrain from [LANDFIRE](https://landfire.gov/) (U.S. Department of the Interior and
USDA Forest Service); fire perimeters from the National Interagency Fire Center (NIFC) WFIGS;
historical weather by [Open-Meteo.com](https://open-meteo.com/)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), from Copernicus ERA5 and ECMWF IFS.
