# SimFire + SimHarness modernization plan

_Review date: 2026-12-09. Repos reviewed: `simfire` @ 04905b1 (last commit Nov 2024), `simharness` @ 0ffdd5d (last commit Aug 2024)._

---

## 0. Progress (updated 2026-12-09)

| Phase | Status | Evidence |
|---|---|---|
| 0: v2 oracle | Skipped. BehavePlus (`firelab/behave`) is the oracle instead | `tools/behave_oracle/` |
| 1: Rust engine | **Done (MVP)** | Behave parity on 31,800 surface-fire cases (wind limit off and on); MTT spread with 24-offset stencil; barrier breaching (Wilson 1988); weather schedule; `copy()` for counterfactuals. 512² at ~0.06 ms/step (~2,200× v2) |
| 5a: Ember spotting | **Done** | Albini surface-fire and active-crown max spot distance + Schroeder ignition probability, parity with behave on 360 cases; seeded, step-size invariant. `ember_rate` 0.005/MW/m is a rough calibration (Julian 25 mph very dry: 2.5–6.5k ha in 8 h vs 0.7k without spotting), not yet fitted to observed fires |
| 5b: Crown fire | **Done** | Scott & Reinhardt (Van Wagner initiation, Rothermel 1991 crown ROS, CFB), parity with behave on 2,016 cases; per-direction torching/crowning; LANDFIRE CBH/CBD in scenario bundles (format 2). Julian 25 mph very dry: 8.6k ha in 8 h vs 2.5k surface-only |
| 5c: Fire acceleration | **Done** | Alexander (1985) `R = R_eq(1 - e^(-aτ))`, a = 0.115/min (FARSITE point-source default), τ from each fire's ignition or spot landing; edge times integrate the accelerating rate exactly; intensity and flame length scale with it. Julian 4 h: 1.7k ha vs 4.6k without |
| 5d: Dead fuel moisture | **Done (opt-in)** | `moisture_model=True`: per-cell 1/10/100-h moisture relaxes toward Simard (1968) EMC at the fuel surface, with NFDRS 1978 sun conditioning scaled by solar incidence on each cell's slope and aspect, cloud and canopy shade; optional daily temperature/RH cycle; hourly updates on a fixed clock (step-size invariant). Julian 8 h from 13:00: 8.7k ha vs 4.5k from 01:00. Not Nelson (2000): the reference implementation (NFDRS4 `deadfuelmoisture.cpp`) is GPL-2.0, incompatible with this Apache-2.0 repo. A clean-room port from the paper is still open. Rain (`precipitation`, mm/h) wets fuels toward the NFDRS 1978 rain values (Cohen and Deeming 1985) |
| Resolution | **Verified** | Same fire on 30/15/10/5/2 m grids: burned area within ~1%, head fire within one cell of ROS×t (GR2, SH5, TU5). Pinned in `test_results_converge_across_cell_sizes`. Fine grids are limited by fuel data and by Rothermel's assumptions below a few meters, not by the engine |
| 2: Data pipeline | **Done (MVP)** | LANDFIRE LFPS v2 client (`simfire fetch`), cached scenario bundles, procedural terrain, PNG/GIF/WebP render, `simfire run` CLI |
| 3: Web viewer | **Done (MVP)** | `crates/simfire-wasm` (C-ABI, ~180 KB, no imports) + `web/` (vanilla JS): ignite, dozer/hand/wet lines, retardant, live wind and moisture, snapshot/restore, what-if compare (the snapshot run without later actions, kept in lockstep, saved/extra area shaded), fuel moisture model with daily cycle, base layers (fuel, elevation, slope, canopy, live spread rate, 1-h moisture; viridis with a legend) and arrival-time contours, hover readout, 3D terrain view (`web/terrain3d.js`: the live frame draped over a WebGL2 mesh, orbit camera, 1–3× exaggeration, ray-picked ignition; lines stay 2D), LANDFIRE bundles via `simfire export-web`. Results match native bit-for-bit (Julian 8 h: 8,640.81 ha). No basemap yet |
| 4: RL | **In progress** | `simfire.rl`: Gymnasium `FireEnv` and PettingZoo `FireParallelEnv` over a shared `FireTask`. Episodes are procedural; crews and dozers move or build 4-connected line at production rates; a burnover terminates (the black is safe) and counts any cell on the resource's path that was flaming at the start of the step or that the fire reaches during it (N7). The horizon is terminal (`terminated=True`, last step clamped to it) and the observation carries the fraction elapsed (N10). Reward is the drop in forecast final burned area, so the return equals the ha saved at the horizon against the no-action baseline; a `saved` mode credits as the fire spreads and settles the same total. Both environments pass the official API checkers; ~7k steps/s at 64². Baselines (`simfire rl-baselines`, 30 seeds, 1 dozer / 3 crews ha saved, 2026-12-10 after N7, N8 and N10): random 1.6/1.0, direct attack 89.6/27.9 (0/0 burnovers), min cut with MPC replanning 89.5/32.2 (0/0; breach-proof two-cell lines, which it rarely can finish in time, so it mostly falls back to direct attack). PPO (`simfire rl-train`): BC + DAgger from direct attack, then PPO with GAE, a safety shield, KL early stopping, validation checkpointing and TensorBoard. The policy is an IMPALA-style ResNet (GroupNorm, SiLU, CoordConv) on fine and coarse egocentric views. `simfire rl-bench` (40 held-out seeds, IQM with bootstrap CIs; normalized so random = 0 and the best planner = 1; since N11 it pools several training runs per policy, with CIs on the normalized score and a paired CI against direct attack) scores it. Three training runs on the current engine, pooled (N11, 2026-12-10): 1.05 [0.82, 1.35] on 1 dozer at 64² (trained, 2% burnovers), 0.91 [0.72, 1.14] on 3 crews (8%) and 1.08 [0.75, 1.58] on a 96² map (1%); every paired CI against direct attack contains zero. It trains at about 650 steps/s; the network passes dominate the cost. Next: weather that changes within an episode, partial observability, multi-agent training. |
| Historical replay + drift suite | **Done (MVP)** | `simfire replay`: WFIGS daily perimeters (public ArcGIS REST, cached; stale `PolygonDateTime` edits re-dated by edit time), pre-fire LANDFIRE (newest version older than the fire), hourly Open-Meteo ERA5-based weather at the origin (10 m wind ÷ 1.15 to 20 ft), 10-day dead fuel moisture spin-up, Dice/Jaccard per perimeter time, `--seeds` ensembles, PNG overlay. No fitting, no suppression. 2024 Post Fire, 5 seeds, Dice median 0.50 at 5 h, 0.40 at 22 h, 0.42 at 43 h; simulated area about half the observed through the first night (reanalysis winds miss the local Gorman winds), 2 of 5 seeds spot across a barrier and overshoot. Drift suite (`tests/drift_suite.py`, reference `tests/data/drift_reference.json`): this replay on a cropped ~0.5 MB fixture plus 3 seeded procedural runs, default suite, `--update` to regenerate. Held-out set (`simfire.data.fire_set`, `simfire replay --set holdout`): 10 scored fires (CA 2023–2024 plus two in north-central Washington, 2025–2026; grass, chaparral, shrub-steppe, desert grass-shrub, conifer) and one final-perimeter-only viewer landscape (2020 Valley Fire, San Diego County). Frames are fixed in the manifest (≤ ~1,450 cells a side), perimeters are scored to 120 h, and partial WFIGS records (< half an earlier perimeter) are skipped. Untuned, 5 seeds: median per-fire Dice 0.48 (0.14 Pearl Hill to 0.73 Mountain, which starts from a perimeter). It overshoots in 5 of 10 (no suppression), reaches the grid edge in 7 of 10, and under-predicts Post, York's first two days and Pearl Hill (cropland is non-burnable in LANDFIRE). Bridge shows timing errors (the right size two days early). Table in the README. **In the viewer** (2026-12-10): `simfire export-web --replay <fire dir | fire JSON | name or IRWIN>` adds an optional `replay` block (`simfire-replay/1`: perimeter rings in cell coordinates, packed masks in `<name>.replay.bin`, hourly weather rows, ignition cell and time, clock, offline scores) to the `simfire-web/1` scenario. Replay mode spins up fuels, ignites, schedules the weather (new C-ABI `sim_schedule_weather`, `sim_arrival`), outlines the latest perimeter, shades misses and false alarms (2D and 3D), and scores Dice at each perimeter time; it reproduces `simfire replay`'s Dice exactly on the Post Fire. The 240 h spin-up took ~40 s in the browser (single-threaded WASM); since N19 it is precomputed at export (`simfire-replay/2`) and the replay ignites in ~0.3 s. Not yet: VIIRS arrival times in the viewer (in Python since N28: `simfire diagnose --firms`), HRRR/RAWS weather, calibration (on fires outside the held-out set) |
| Terrain wind (N3) | **Done (opt-in)** | Rust port of WindNinja's mass-conserving solver (`wind.rs`), parity with WindNinja on 5 cases (speed p95 ≤ 0.0064 m/s). `simfire replay --wind-model terrain`. Held-out Dice 0.479 → 0.461, fit 0.388 → 0.390: not the default. Details in §10 N3 |
| 5: Follow-ons | Not started | |

Comparator scan and ranked improvement ideas: [IDEAS.md](IDEAS.md). Current bottlenecks and the prioritized backlog: [§10](#10-bottlenecks-and-next-work-2026-12-10).

Known gaps in the current engine: foliar moisture is one value per weather period, procgen is single-threaded, the moisture model measures aspect from grid north (LANDFIRE's Albers grid is rotated a few degrees from true north) and rain wets every cell alike (no canopy interception).

---

## 1. TL;DR

- **Neither repo runs as shipped on a current machine.** SimFire's pinned dependencies won't install on Python 3.12. SimHarness needs Python 3.9 (end of life since Oct 2025) and Ray 2.10.
- **The real-world data path is broken.** The `landfire` client (last released Mar 2023) scrapes a LANDFIRE page that now returns 404, and LANDFIRE moved to a new v2 job API. Every operational and historical scenario fails.
- **Performance is limited by the design, not by tuning.** The fire state is a Python list of pygame sprite objects, and each step loops over every burning cell in Python. A naive NumPy stencil with the *same physics* is **~60× faster per step** and **~100× faster to initialize** (numbers below).
- **The physics has real correctness issues:** non-square pixels with real data, only the 1-hour fuel class, no midflame wind adjustment, last-write-wins spread accumulation, and a frame-based burnout.
- **Recommendation:** rewrite the core as a small **Rust engine** with **Python bindings** (for RL and data) and a **WebAssembly build** (for a browser viewer). Keep the Python data pipeline and replace pygame with a map-based web UI. Replace Ray/RLlib with a lightweight PPO stack that trains comfortably on the M4 Pro.
- **Effort (rough, agent-assisted):** about **3–5 weeks of focused sessions** gets you a working core, real data, a polished viewer and RL training on this Mac. A "something runs today" stabilization pass takes about half a day.

---

## 2. What I actually tested

| Check | Result |
|---|---|
| `pip install -e .` on Python 3.12 with the project's constraints | ❌ `reportlab ^3.6` builds from source and its build downloads fonts from a URL that now returns **HTTP 403** |
| Install with latest versions of the same dependencies | ❌ `import simfire` fails: `pkg_resources` was removed from setuptools |
| …after patching that | ❌ `geotiff` (unmaintained) hard-pins `zarr==2.12`, which breaks against current `numcodecs` |
| …after pinning `numcodecs<0.13` | ❌ 35/97 tests fail: reportlab 4 needs a `rlPyCairo` backend, which needs system cairo, only to rasterize a contour SVG |
| …after replacing that SVG step with a direct matplotlib render | ✅ **94/97 pass**. The 3 remaining failures are all LANDFIRE |
| LANDFIRE via the `landfire` client | ❌ `ProductSearch` scrapes `lfps.usgs.gov/helpdocs/productstable.html`, which now returns 404. The new `lfps.usgs.gov/api/job/submit` requires an `Email` parameter |
| Other API breakage found | `collections.Sequence` (removed in Python 3.10), `scipy.ndimage.morphology` (removed), pydantic-v1 config in the `landfire` client |
| BurnMD historical dataset | ✅ Still downloadable: 362 MB `BurnMD.zip` via Git LFS on `mitrefireline/burnmd` |
| Modern data endpoints | ✅ NIFC WFIGS perimeters, USGS 3DEP elevation ImageServer and NOAA HRRR on AWS all respond |
| SimHarness dependency resolution | Resolves only on Python 3.9 or 3.11. No `ray==2.10` wheels for 3.12 |
| Vulnerability audit (`pip-audit` on both `poetry.lock` files) | simfire: 237 advisory entries across 22 packages (Pillow, GitPython, urllib3, setuptools…). simharness: 474 entries across 38 packages (aiohttp, Pillow, aim, torch 2.1, ray 2.10, cryptography, starlette…). Some entries are duplicate aliases, but the lockfiles need a full refresh either way |

The minimal patches that make the old code run are listed in §8, Phase 0.

### Performance benchmark (functional config, chaparral, M4 Pro, headless)

| Grid | Original SimFire init | Original ms/step | NumPy-stencil prototype init | Prototype ms/step |
|---|---|---|---|---|
| 128² | 0.39 s | 23 ms | 3 ms | 0.16 ms |
| 256² | 1.17 s | 50 ms | 12 ms | 0.52 ms |
| 512² | 4.63 s | **125 ms** | 47 ms | **2.0 ms** |
| 1024² | – | – | 0.2 s | 8 ms |
| 2048² | – | – | 0.8 s | 32 ms |

The profile of the original at 256², 150 steps:

- About 80% of the time is spent in `FireManager._get_new_locs._filter_function`: 2.5 million Python calls, one per neighbor per burning cell per step.
- Next come `dataclasses.astuple` on the object array of `Fuel` dataclasses, and a networkx graph that is updated every step.
- Cost per step grows with the fire front at about 11 µs per burning cell.

The prototype is not optimized: it recomputes the full grid with 8 shifted masks. A compiled engine that only touches the active fire front would be another 10–100× faster.

**What this means for RL:** the original reached roughly 20–40 env steps/s per worker, and the RL harness also runs a second "benchmark" sim in lockstep. With 8 Ray workers, 10M steps take on the order of **10+ hours**. With a compiled batched engine, 10M steps on this Mac should take **under an hour** (estimate, to be verified in Phase 4).

---

## 3. Code review findings

### 3.1 SimFire: architecture and structure

1. **Rendering objects are the simulation state.** `FireManager.sprites` is a list of `pygame.sprite.Sprite` objects (one per burning cell), with a parallel `durations` list. Every step does Python work per sprite. The "headless" flag is threaded through every constructor to avoid creating surfaces.
2. **Object arrays of dataclasses.** `terrain.fuels` is an `ndarray[object]` of `Fuel` dataclasses, built with `np.vectorize`. Reading them needs `astuple` per cell, and `get_attribute_data()` loops over every pixel in Python.
3. **`Config` is a 1,143-line god object.** It parses YAML, downloads LANDFIRE data, generates terrain, generates wind and picks random boxes in its constructor. `reset_terrain`, `reset_wind` and `reset_fire` mutate it in place. Building a config at 512² takes 4.6 s, which is expensive for RL resets.
4. **`_save_data` is O(n²).** Every step it re-reads the whole fire-map history from disk, appends one frame and rewrites it all. It also rewrites `metadata.json` every step.
5. **The rendering pipeline is convoluted.** The terrain background is built as matplotlib contour → SVG temp file → svglib → reportlab → PIL. It redirects `sys.stdout` to suppress C noise. Turning rendering on creates a new pygame window every time, and every frame is kept in memory as a PIL image for a later GIF.
6. **Fragile paths.** CFD wind loads `pregenerated_wind_files/*.npy` from a relative path, so it only works from one working directory. Data lands in `~/.simfire` via a global `SF_HOME` environment variable that the simulation sets as a side effect.
7. **Bugs found while reading:**
   - `set_layer_types({"fuel": ...})` raises `KeyError`: it always reads `types["elevation"]` at the end.
   - `update_agent_positions` rescans the full grid for each agent.
   - `_correct_pos` is unused and unclear.
   - `binary_dilation(fuel == 91, [[5,5,5]])` dilates urban cells horizontally only.
   - The LANDFIRE year logic is hard-coded (`layer_search[1]` index magic for 2019 vs 2020).
8. **Tooling is from 2022:** Poetry with `python = "~3.9"`, mypy 0.991, flake8, black and isort. There is also a leftover GitLab CI next to GitHub Actions, and the CI installs Poetry with `curl -sSkL` (TLS verification disabled).

### 3.2 SimFire: physics and model fidelity

These matter if the goal is "useful", not just "fast":

| Issue | Effect |
|---|---|
| Real data is fetched in **EPSG:4326** (lat/lon), then every pixel is treated as a 30 m square | At 38°N a 0.000277° pixel is about 31 m north–south but only about 24 m east–west. East–west spread distances are off by about 25%, and the error varies with latitude |
| Only the **1-hour dead fuel load** is used, with FBFM13 only | Ignores 10-hour, 100-hour and live fuels. LANDFIRE's primary product is now **FBFM40** (Scott & Burgan), which isn't supported |
| Wind is used directly as **midflame wind**, with no wind adjustment factor and no wind limit | Spread is too fast under strong wind |
| Spread accumulation does `rate_of_spread[y, x] = R` with duplicate indices | When several burning neighbors feed the same cell, the **last write wins**. The result is arbitrary, not the max or a sum |
| No distance correction for diagonals; the ignition threshold is `burn_amount > pixel_scale` | Diagonal spread is about 41% too fast. Combined with 8-neighbor stepping, this produces the octagon-shaped fire in every GIF |
| `max_fire_duration` is counted in **frames**, not minutes | Burnout depends on `update_rate`. Residence time should come from the fuel (≈ 384/σ minutes) |
| Default fuel moisture `0.001` (0.1%) | Unrealistically dry, so everything burns |
| Control lines **subtract** a constant from the rate of spread (980/490/245 ft/min); they are 1 cell wide regardless of `pixel_scale` | Effectively binary barriers. Fire can slip diagonally through 1-cell lines |
| No spotting, crown fire, time-varying weather, diurnal moisture or suppression production rates | Fine for v1, but these are the things that make mitigation decisions interesting |

The Rothermel formula itself in `world/rothermel.py` is a faithful single-size-class implementation and is a good starting point.

### 3.3 SimHarness

1. **The stack is end-of-life:** Python 3.9, Ray 2.10, RLlib's **old API stack** (`ModelV2`, `TorchModelV2`, `RolloutWorker`, `WorkerSet`, `Episode`, `DefaultCallbacks`, `config.rollouts`). These APIs are deprecated or removed in current Ray, so this is a port, not an upgrade.
2. **The dependency specs contradict each other.** `requirements.txt` asks for simfire 1.5.9, gymnasium 0.26.3 and torch 1.13+cu116. `pyproject.toml` asks for simfire ~2, gymnasium 0.28.1 and torch ^2.1. The CUDA wheels don't exist on macOS at all.
3. **There are two parallel environment hierarchies.** The legacy one is `reactive.py` and `reactive_marl.py` (1,750 lines). The newer one is `fire_harness.py` and its subclasses (1,160 lines). There is also a 900-line `InitializeSimfire` callback that manages simulator state across Ray workers.
4. **365 FIXME/TODO markers and 2 test files** across about 10k lines.
5. **The counterfactual reward runs a full second simulation in lockstep** (`benchmark_sim`). That roughly doubles the cost even though the no-mitigation outcome is deterministic per scenario and could be computed once and cached.
6. Experiment tracking uses Aim 3.17 (38 advisories in the lock). Configuration is a deep Hydra tree with about 25 YAML files.

### 3.4 What is worth keeping (the spirit)

- The concept: an **open, Rothermel-based, RL-friendly wildfire sim** where agents (firefighters) move and dig lines while a real-terrain fire spreads.
- The **real-world grounding**: LANDFIRE fuels and topography, BurnMD historical fires with mitigations and perimeters.
- The **simple Python API**: `sim.run("2h")`, `update_mitigation(...)`, `update_agent_positions(...)`, `get_attribute_data()`. The new engine should keep a compatible shim.
- The RL framing in SimHarness: movement + interaction actions, multi-agent, damage-aware rewards, evaluation on fixed fire scenarios.

---

## 4. Should it still be Python?

**Mostly no for the engine, yes for the edges.**

| Option | Speed vs today | Browser UI | Batched RL envs | Effort | Verdict |
|---|---|---|---|---|---|
| A. Fix Python + NumPy/Numba | 50–100× | ❌ (needs a separate JS port) | OK, but GIL-bound | Low | Good **stopgap** and reference oracle |
| B. JAX (vmap all envs on GPU) | Large on CUDA | ❌ | Excellent on CUDA | Medium | Weak on Apple Silicon (Metal backend is experimental) |
| C. **Rust core + PyO3 + WASM** | 500–5000× (estimate) | ✅ same engine in the browser | ✅ multi-threaded, no GIL | Medium | **Recommended** |
| D. TypeScript only | ~Numba | ✅ | ❌ awkward for RL | Medium | Loses the Python and RL ecosystem |

Why Rust:

- **One deterministic engine** serves three frontends: Python (RL, notebooks), the browser (an interactive viewer anyone can open) and a CLI (batch runs).
- The engine is small: a grid, a priority queue and about 200 lines of fire-behavior math. That is an ideal Rust crate.
- `rayon` gives batched environments across all 12 M4 cores with no Python overhead.
- `maturin` produces wheels for macOS, Linux and Windows. `wasm-bindgen` produces the web build.

Python stays for what it's best at: geospatial data (rasterio, pyproj, xarray), RL training (PyTorch on MPS) and notebooks.

---

## 5. Target architecture

```
simfire/                       (monorepo, v3)
├── crates/
│   ├── simfire-core/          Rust: fuels, Rothermel+Albini, wind/slope, spread engine,
│   │                          mitigations, suppression resources, seeded RNG, scenario IO
│   ├── simfire-py/            PyO3 bindings → `import simfire` (compat shim for v2 API)
│   └── simfire-wasm/          wasm-bindgen build for the web viewer
├── python/
│   ├── simfire/               Python package: API, data pipeline, plotting, exports
│   │   └── data/              LANDFIRE v2, 3DEP, BurnMD, WFIGS, HRRR → scenario bundles
│   └── firegym/               (replaces simharness) Gymnasium/PettingZoo envs, PPO, eval
├── web/                       TypeScript + Vite: MapLibre/deck.gl viewer, editor, playback
└── scenarios/                 small curated scenario bundles + golden test outputs
```

### 5.1 Engine design

- **State as a fire arrival-time field** (`f32` per cell) instead of per-step status maps:
  - Burning means `t_arrival ≤ now < t_arrival + residence_time`. Burned means `now ≥ t_arrival + residence_time`.
  - A whole run is stored as one float raster.
  - Scrubbing the timeline in the UI is free.
  - The final perimeter at any time is one threshold.
- **Event-driven spread**: Dijkstra / minimum-travel-time style propagation, as in FlamMap MTT:
  - Use a **16-neighbor stencil** to kill the octagon artifact.
  - Use **elliptical spread** (head rate of spread from Rothermel, length-to-width ratio from wind), with proper diagonal distances.
  - `advance(dt)` processes events up to the new time. A new fireline only changes edge costs on unburned cells, so steps are incremental.
- **Fuel model:**
  - Full Rothermel 1972 with **Albini 1976 multi-size-class** weighting (dead 1/10/100-hour, live herbaceous, live woody).
  - **All 40 Scott & Burgan (FBFM40) models** and their non-burnable classes, plus the 13 Anderson models.
  - Dynamic herbaceous curing.
  - Fuels stored as a `u8` fuel-model index plus lookup tables (struct-of-arrays, cache friendly).
- **Environment:**
  - 20 ft wind → midflame via a wind adjustment factor; wind limit; slope via tan φ projected onto the spread direction.
  - Per-class dead and live moisture.
  - Time-varying wind and moisture grids, interpolated hourly.
- **Mitigations as resources, not pixels:**
  - Hand crews, dozers and engines with **line production rates** by fuel and slope (NWCG tables), plus line width in meters.
  - Wet line that decays over time; retardant drops; backburns.
  - This turns RL actions into realistic, budgeted decisions.
- **Later:** ember spotting (probabilistic, wind-driven) and crown fire initiation (Van Wagner).
- **Determinism:** a seeded counter-based RNG, so every run is reproducible from `(scenario, seed, action log)`.
- **Validation:**
  - Unit-test fire behavior against published BehavePlus values for the standard fuel models.
  - Run a regression comparison against the old SimFire (Phase 0 oracle).
  - Hindcast BurnMD fires and score with Sørensen/IoU against observed perimeters.

### 5.2 Data pipeline (Python)

- **Scenario bundle** = a small directory, one per area:
  - `scenario.json`: CRS, transform, resolution, provenance, ignition, weather source.
  - Cloud-optimized GeoTIFFs (or a Zarr v3 store) for `fuel_model`, `elevation`, `slope`, `aspect`, `canopy_*`, optional `structures` and `roads`.
  - Everything is reprojected to a **local UTM / equal-area grid in meters**, which fixes the non-square pixel bug.
- **Sources:**
  - **LANDFIRE LFPS v2** (new job API, FBFM40 + canopy layers, LF 2022–2024). This is our own small client, about 150 lines with `httpx`, replacing the abandoned `landfire` package. Note: the API requires an email parameter.
  - **USGS 3DEP** elevation via ImageServer `exportImage` (10 m available).
  - **BurnMD** (Git LFS zip) for historical fires with mitigations.
  - **NIFC WFIGS** perimeters for recent fires.
  - Optional **NOAA HRRR / RTMA** hourly wind and RH from the AWS open data bucket.
  - Optional building footprints and OpenStreetMap roads for values at risk.
- Content-addressed **local cache** so RL never touches the network after the first fetch.
- Replace `geotiff`, `landfire`, `svglib`, `reportlab`, `noise`, `wurlitzer` and `opencv` with `rasterio`/`rioxarray`, `pyproj`, `httpx` and the engine's own procedural noise.
- **Outputs:**
  - Arrival-time raster (COG).
  - Action and event log (Parquet/JSONL).
  - Optional MP4/GIF/WebM export.
  - No more per-step full-grid dumps.

### 5.3 Viewer and interface (replaces pygame)

A browser app running the WASM engine locally (no server):

- **Real map context:** MapLibre basemap, hillshade from the DEM, optional **3D terrain**, a toggleable fuel-model palette and a values-at-risk overlay.
- **A fire that looks alive:**
  - The arrival-time field drives a WebGL shader: emissive yellow-orange at the active front, cooling to ember red, then char.
  - Flicker noise and a heat-shimmer glow on the front.
  - Smoke particles advected by the wind field.
  - Animated **wind particle streamlines** (earth.nullschool style).
- **Timeline scrubber** with play, pause and speed (1 min to 1 day per second). Because state is arrival time, scrubbing is instant.
- **Editing tools:** draw firelines and wet lines, place crews and dozers with live "time to complete" estimates, click to ignite, change wind and moisture, and see the projected spread update in real time.
- **Split view and diff:** with versus without mitigation, or sim versus the observed historical perimeters.
- **Policy playback:** load a trained RL policy exported to **ONNX** and watch it play in the browser (ONNX Runtime Web).
- **Shareable scenarios:** a URL holds the scenario, seed and action log.

Python users get `sim.show()` (an ipywidgets/anywidget viewer embedding the same web component) and `sim.export("run.mp4")`.

### 5.4 RL on the M4 Pro (replaces SimHarness)

Yes, this is very feasible on a 48 GB M4 Pro once the environment is fast. The original setup was bottlenecked by the simulator, not the GPU.

- **Environment API:** Gymnasium 1.x `VectorEnv` (single agent) and PettingZoo `ParallelEnv` (multi-agent). Both are thin wrappers over a **batched Rust env** that steps N environments in parallel threads with zero-copy NumPy observations.
- **Observation:**
  - Multi-channel egocentric crop: fuel, slope, wind u/v, time-to-arrival, lines, other agents.
  - Plus a coarse global downsample.
  - Normalized in the engine.
- **Actions:** movement plus dig (and later resource deployment), with action masking for invalid moves.
- **Reward:** acres and values saved relative to a **cached no-action baseline** (computed once per scenario and seed, not simulated in lockstep), plus shaping terms. Port the useful pieces of SimHarness's damage-aware rewards.
- **Trainer:**
  - Single-file **PPO in PyTorch (CleanRL style)** on MPS, or **PufferLib** for its fast vectorization.
  - Small IMPALA-CNN encoder; recurrent variant optional.
  - TensorBoard or W&B logging, configuration via `pydantic`/`tyro` instead of the Hydra tree.
  - **No Ray.**
- **Curriculum:** 64² flat → 128² procedural → real-terrain scenarios → historical BurnMD fires.
- **Baselines** (essential for judging the RL):
  - Do nothing.
  - Scripted "dig upwind of the head" heuristic.
  - A **min-cut fireline planner**: the optimal barrier for a given line budget on the travel-time graph. A strong classical baseline that is also a great standalone feature.
- **Evaluation suite:** a frozen set of scenarios × seeds with published scores (a small "FireBench").
- **Rough budget (estimate, to be verified):**
  - 128² envs × 64 in parallel → tens of thousands of env steps/s on CPU.
  - PPO updates on MPS → about 10M steps in well under an hour.
  - The original paper-scale experiments become a lunch-break run.

---

## 6. Feature ideas (follow-ons that make it cool and useful)

Ordered roughly by value ÷ effort:

1. **Historical replay and calibration.** "Replay the Caldor Fire": load BurnMD or WFIGS perimeters and HRRR weather, run the sim alongside the real progression, then **auto-calibrate** moisture and wind adjustment with CMA-ES or Bayesian optimization so the sim matches reality. Report the skill score per fire.
2. **Burn-probability ensembles.** Run 1,000 Monte Carlo fires with perturbed weather and ignitions in seconds and render a burn-probability heatmap. (The old `BurnProbabilityLayer` was a stub aiming at this.)
3. **Incident-commander game mode.** A budget of crews and dozers with real production rates and time pressure, scored on acres and structures saved. An **AI advisor** (the RL policy or min-cut planner) suggests line placements you can accept or ignore.
4. **Optimal fireline / fuel-break planner.** Given a line budget, compute where to cut (min-cut on the arrival-time graph). Applied over long horizons, this becomes **fuel-treatment and prescribed-burn planning**: where to treat fuels to reduce burn probability near communities.
5. **Values at risk.** Building footprints, roads (also natural fire breaks) and WUI zones, with rewards and scoring in structures protected instead of raw acres.
6. **"What's burning now" mode.** Pull current WFIGS incidents and the HRRR forecast and project 24–48 hours of spread, clearly labeled as a research toy and not an operational forecast.
7. **Natural-language control.** "Put a dozer line along the ridge north of the fire": an LLM turns the request into engine actions, or explains what the RL policy is doing and why.
8. **Spotting and crown fire,** smoke plume visualization and night/day moisture cycles. These are what make big fire runs dramatic and realistic.
9. **FireBench.** A public, versioned scenario suite and leaderboard for wildfire-mitigation RL. This is what made SimHarness a paper, and it is much easier to adopt when it runs in a browser.

---

## 7. Priorities: what to rewrite first

1. **Core engine** (correctness + speed). Everything else depends on it.
2. **Real data loading** (LANDFIRE v2 + 3DEP into UTM scenario bundles). Without this it's a toy.
3. **Web viewer.** This is where the "wow" is and where you can see whether the physics looks right.
4. **RL environment + PPO + baselines.**
5. Follow-on features (§6), starting with historical replay and the min-cut planner.

---

## 8. Phased plan with effort

Effort is in **focused working days with Claude** and is rough; treat ±50% as normal.

### Phase 0: Stabilize the old code as a reference oracle (≈0.5 day, optional but recommended)
- Move to `uv` + `pyproject` (PEP 621) on Python 3.12.
- Apply these patches:
  - `pkg_resources` → `importlib.resources`.
  - `collections.Sequence` → `collections.abc.Sequence`.
  - `scipy.ndimage.morphology` → `scipy.ndimage`.
  - Replace the SVG/reportlab render with a direct matplotlib Agg render.
  - Drop `geotiff` for `rasterio`.
- Mark the LANDFIRE tests as network/xfail.
- Generate **golden outputs** (fire maps for fixed seeds) to compare the new engine against.
- Run `pip-audit` clean.
- ✅ I already verified that patches 1–4 take the suite from 35 failures to 3.

### Phase 1: Rust engine MVP (≈5–7 days)
- Grid, fuel tables (FBFM13 + FBFM40), Rothermel + Albini, wind adjustment factor and slope.
- Arrival-time spread with a 16-neighbor elliptical stencil, firelines and wet lines, residence time.
- Seeded procedural terrain and fuels.
- PyO3 bindings with a v2-compatible `FireSimulation` shim.
- Criterion benchmarks; BehavePlus-value unit tests; comparison against the Phase 0 golden outputs.

### Phase 2: Data pipeline (≈3–4 days)
- LFPS v2 client, 3DEP fetch, UTM reprojection, scenario bundle format and cache.
- BurnMD importer (ignition, perimeters, mitigations); WFIGS importer.
- CLI: `simfire fetch --bbox ...` and `simfire run scenario/ --hours 12 --export run.mp4`.

### Phase 3: Web viewer (≈5–7 days)
- WASM build plus a Vite/TypeScript app with MapLibre, a WebGL fire layer, hillshade/3D terrain, wind particles, timeline, editing tools and split compare.
- Jupyter widget embedding the same component.

### Phase 4: RL (≈4–6 days)
- Batched env and Gymnasium/PettingZoo wrappers.
- PPO on MPS, curriculum, baselines (including the min-cut planner), evaluation suite.
- ONNX export and policy playback in the viewer.
- Port the SimHarness reward ideas; retire Ray, Aim and Hydra.

### Phase 5: Follow-ons (pick from §6, ≈2–5 days each)
- Historical replay and calibration, ensembles and burn probability, game mode, values at risk, spotting and crown fire.

**MVP (Phases 0–3): about 2.5–3.5 weeks. Add RL (Phase 4): about 3.5–5 weeks total.**

---

## 9. Decisions needed from you

1. **Engine language:** Rust core (recommended) or stay in Python with NumPy/Numba (faster to start, no browser engine)?
2. **Repo shape:** a new monorepo or major version (`simfire` v3 with SimHarness folded in as `firegym`), or keep two repos? Both projects are Apache-2.0 from MITRE, so a fork is fine with attribution kept. MITRE also asks for a courtesy email to `opensource@mitre.org` if the software is deployed or embedded in another project.
3. ~~**Backward compatibility:** keep a v2-compatible Python API shim, or design the API fresh?~~ Decided (Cameron, 2026-12-12): a thin compatibility layer plus a migration guide, with no attempt at v2-identical numbers (v3 fixes v2's physics, §3.2). The native API stays the primary one. Done as N31 (§10): `simfire.compat.v2` and [docs/guide/migrating.md](guide/migrating.md).
4. **LANDFIRE v2** needs an email address in each request. Which address should the client send (configured locally, never committed)?
5. **Primary goal ordering:** a beautiful interactive simulator first, or RL research first? The plan assumes sim first, then RL.

---

## 10. Bottlenecks and next work (2026-12-10)

Engine speed is no longer a constraint (512² at ~0.06 ms/step; RL env stepping is under 10% of training time). Data coverage aside, the limits are:

| # | Bottleneck | Evidence (see §0) | What removes it |
|---|---|---|---|
| B1 | **No evidence that simulated fires match real ones** | Behave parity proves the equations, not the spread. One replay (Post 2024): Dice ≈ 0.4–0.5, area about half the observed through the first night. `ember_rate` is uncalibrated | A frozen multi-fire set with fit/held-out split, skill reported for every physics change, then calibration of a few global knobs (N1, N2) |
| B2 | **Wind has no terrain response** | Post's main miss is local Gorman winds; the engine takes a per-cell wind grid but nothing filled it. N3 now fills it (opt-in), and it does not help: downscaling one reanalysis point is not enough | Better wind *input* (gridded HRRR or stations) through the N3 solver (N3) |
| B3 | **RL policies don't generalize** | Pooled over 3 runs (N11): normalized 1.05 on the trained track, 0.91 with crews (8% burnovers against direct attack's 2%), 1.08 on a larger map, so it matches its teacher rather than beating it; one run of three scores 0.79 with crews; episodes are procedural only; compute is network-bound, not env-bound | Mixed-track curriculum, real-terrain and real-weather episodes, network design (N5) |
| B4 | **Documented physics gaps** | §0 "Known gaps". Rain, spotting terrain correction, torching-tree spotting and treatment decay are now in (opt-in, N4a–d); Nelson moisture is still blocked on a clean-room port | Small, independently testable fixes (N4) |
| B5 | **Shared-checkout workflow** | One `.venv`: a training run blocks the full gate for ~1 h; full gate takes minutes; all merges go through one integrating session | Train from a dedicated worktree; keep the gate fast (N6) |

### Backlog, in priority order

Each item is done when its acceptance check passes and its §0 row (or IDEAS entry) is updated with real numbers. Owners are sessions; "open" means free to claim (claim per AGENTS.md before starting).

| ID | Item | Acceptance check | Status / owner |
|---|---|---|---|
| N1 | **Multi-fire validation set.** 6–10 historical fires (mixed fuels, regions, wind regimes), cached and reproducible, with a fit/held-out split decided *before* any tuning | One command reruns the whole set and prints Dice per perimeter time plus area ratio per fire; a cropped subset joins the drift suite | Sets in: held-out (10 scored fires, `5095b67`) and fit (6 fires, disjoint, `799dfff`); `simfire replay --set` reruns a set and prints the per-fire table. **Done**: cropped fit-set fire in the drift suite (simfire-9c, `4734611`): `apple-acres-2025`, scored over its first-day run (perimeters at 4.8, 11.4, 12.2 h; obs 365 / 1,310 / 1,121 ha, sim 341 / 731 / 764 ha, Dice 0.19 / 0.42 / 0.48), fixture `tests/data/replay_apple_acres_2025/` (113 KB) rebuilt from the cache by `tests/drift_suite.py --make-fit-fixture`; existing cases byte-identical; +4.1 s of pytest. The drift suite now pins one fit fire and one held-out fire (Post, pinned before the sets existed) |
| N1b | Viewer replay overlay (observed perimeters under the sim, live skill) | Observed perimeters draw on the sim clock in `web/`; the score matches `simfire replay` | Viewer replay mode with observed perimeters and live Dice is in (`3391460`). Not checked here: that its score matches `simfire replay` |
| N2 | **Calibration of global knobs** (ember rate, wind adjustment, dead-moisture offset) on the fit fires only | Held-out skill reported before/after; no per-fire tuning; knob values and fit procedure documented | **Done, negative result** (simfire-c1, `8961002`; run on `fb3cd1b`, 2 seeds fit / 3 held-out): `ReplayConfig` knobs `ember_rate`, `wind_factor`, `rh_offset` and `python -m simfire.calibrate` (coordinate search over fixed grids on the fit set only, then held-out untuned vs fitted). Search picked `ember_rate` 0, wind and RH untuned. Fit growth-phase Dice 0.299 → 0.301 (area ratio 0.46 → 0.45). Held-out growth-phase Dice 0.479 → 0.470, all-perimeter 0.479 → 0.470, area ratio 1.23 → 1.07 (geometric means). The fit gain is within seed noise and held-out skill drops, so no knob default changed. Global knobs don't remove B1; per-fire misses (Thompson, Chelan Hills, early Lake and Kartar perimeters) look like ignition timing and local wind (N3), not a global offset |
| N3 | **Terrain-aware wind** (options below; HRRR as a weather source) | Skill on the N1 set with and without downscaling, per fire | **Solver done, opt-in; does not improve skill** (simfire-9c; `e9abecb` oracle, `09f1c29` solver, `f225a27` replay hookup, `801f90e` eval tool). `simfire_core::wind::TerrainWind` ports WindNinja's mass-conserving solver (commit 121ca01; the method and its settings are documented in `crates/simfire-core/src/wind.rs`). Parity with WindNinja's own CLI (`tools/windninja_oracle/`, Docker build) on 5 cases with the mesh on the DEM cells (Gaussian hill strong/light wind, ridge with saddle, Post and Chelan Hills DEM crops): speed abs error p95 ≤ 0.0064 m/s, max 0.012; direction p95 ≤ 0.024°, max 0.041°. On replay's default 120 m mesh (`122de6e`): a block-constant hill matches to 0.0003 m/s; on the real Post crop the solver matches WindNinja given WindNinja's terrain sampling (max 0.0014 m/s), but WindNinja point-samples the DEM per mesh block where `wind.rs` averages it, which moves the 20-ft wind by median 0.105, p95 0.375, max 0.705 m/s and direction p95 2.1°, max 6.6° (8 m/s wind): a modelling difference, kept. WindNinja's loose stopping rule leaves fields within p95 0.02–0.12 m/s of a converged solve. Runtime (M-series, other jobs running): mesh on the 30 m cells 256² 0.09 s assembly + 1.6–2.0 s per solve, 512² 0.37 s + 7.8 s (not sub-second; the preconditioner is sequential); on a 120 m mesh a 512² grid takes 0.37 s per solve, 1024² 1.6–1.9 s. Pipeline: `simfire replay --wind-model terrain [--wind-mesh 120]`, `ReplayConfig(wind_model="terrain")`, `Scenario.terrain_wind()`; how hourly winds share solves is in `python/simfire/wind.py`. Off by default; behave parity and drift unchanged. Skill (3 seeds, 120 h, `tools/terrain_wind_eval.py`, cached data only, no parameter fitted): **fit** growth Dice 0.300 → 0.299, all-perimeter 0.388 → 0.390, growth area ratio 0.46 → 0.45. **Held-out** growth Dice 0.479 → 0.461, all-perimeter 0.479 → 0.461 (median 0.491 → 0.471), growth area ratio 1.23 → 1.07, last area ratio 1.77 → 1.31. Per fire, all-perimeter Dice (growth area ratio) uniform → terrain: fit lake 0.366 → 0.360 (4.19 → 4.19), airport 0.669 → 0.674 (1.11 → 1.09), thompson 0.049 → 0.049 (0.51 → 0.54), kartar 0.457 → 0.472 (0.91 → 0.86), chelan-hills 0.474 → 0.471 (0.01 → 0.01), apple-acres 0.316 → 0.316 (0.56 → 0.55); held-out post 0.471 → 0.364 (0.88 → 0.39), sites 0.372 → 0.402 (3.43 → 3.13), franklin 0.570 → 0.527 (1.58 → 1.44), mountain 0.734 → 0.734 (1.16 → 1.16), borel 0.511 → 0.494 (2.27 → 1.85), bridge 0.552 → 0.531 (0.85 → 0.76), basin 0.463 → 0.435 (3.27 → 3.05), york 0.462 → 0.447 (0.76 → 0.72), lower-sugarloaf 0.515 → 0.537 (1.12 → 1.14), pearl-hill 0.144 → 0.144 (0.27 → 0.27). Rerun offline on `94c2907` plus this lane's review fixes (no replay change; before N12) reproduced every figure above; the held-out growth area ratio 1.23 → 1.07 and median 0.491 → 0.471 equal N2's by coincidence (the uniform baselines are the same runs, and the per-fire terrain values differ from N2's fitted ones on 6 of 10 fires). Terrain wind mostly slows fires (lower ground under the domain-average wind), which helps the overshooting fires a little and hurts Post badly: its Gorman winds are a gap flow the reanalysis point under-states, and downscaling a weak point wind does not create them. Default stays uniform. Open: viewer/wasm support (not touched this round); rotating directions by grid convergence (N12); a faster parallel preconditioner; per-cell roughness; diurnal and stability terms; HRRR or gridded initialization instead of the single Open-Meteo point. Decision (Cameron, 2026-12-10): `coarsen` keeps the block mean, not WindNinja's one-point sampling; the coarse-mesh parity case bounds the difference. |
| N4a | Wet line and retardant decay over time | Rust test: effect fades on a documented schedule; drift suite unchanged unless cases use them | **Done** (simfire-c1): opt-in `wetline_duration` / `retardant_duration` (default never); the expiry is an exact-time event, so step-size invariant. Off by default, so the drift suite and all three RL benchmark tracks are unchanged (40 seeds, identical output). Defaults are not fitted: picking realistic durations needs a source |
| N4b | Spotting distance terrain correction (behave's ridge/valley "mountain" correction) | Parity with behave on spotting cases over terrain | **Done**: opt-in `spot_terrain` (default off; drift suite unchanged). behave's correction is ported exactly; its inputs (source location, ridge-to-valley relief and distance) are an engine assumption, read from the elevation profile along the wind within `spot_terrain_half_length` (1000 m) of the burning cell (see `spotting.rs`). Parity: 5,016 flat/mountain cases from `spot_oracle terrain` (1,800 surface, 192 active crown, 3,024 torching), max abs error 1.0e-4 m (crown), 1.5e-6 m otherwise |
| N4c | Rain in the dead fuel moisture model | Test: moisture rises with precipitation and dries back; Open-Meteo precipitation feeds it in replay | **Done**: `Weather.precipitation` (mm/h) drives NFDRS 1978 rain values (Cohen and Deeming 1985, PSW-82) through the timelags. Replay (simfire-c1): Open-Meteo hourly precipitation (the total over the preceding hour, so shifted one hour back into a rate) goes through `weather.apply` into the schedule, and the viewer's replay block carries a `rain_mm_h` column. Drift suite unchanged: the Post fixture's 14 days have no rain. The viewer does not apply rain yet (the wasm weather record has no precipitation field), so on a fire with rain its Dice can differ from `simfire replay` |
| N4d | Torching-tree spotting (species/DBH defaults from LANDFIRE EVT) | Parity with behave's torching-tree model | **Done**: opt-in `torching_tree_spotting` (default off). All 14 behave species ported; 3,024 parity cases (all species, flat and mountain), max abs error 1.5e-6 m. Tree height from canopy height; species, DBH and tree count are landscape-wide `SimConfig` values (ponderosa pine, 0.3 m, 5 trees), unfitted assumptions. Per-cell species from LANDFIRE EVT not done |
| N4e | `is_extinguished` respects scheduled weather; multithreaded procgen | Unit tests | **Done** for `is_extinguished` (simfire-c1): not extinguished while a weather change or treatment expiry is pending, unless nothing burnable borders the fire; moisture-model updates still don't count. Procgen threading dropped: env stepping is under 10% of RL time, and threads would risk determinism |
| N4f | Nelson (2000) dead fuel moisture, clean-room from the paper | Matches published curves; no GPL source consulted | Open (L) |
| N5 | **RL generalization**: train across tracks and map sizes, real-terrain bundles, historical weather | Normalized score ≥ 0.9 on all three benchmark tracks, from `simfire rl-bench` | simfire-6d (RL owner) |
| N6 | Workflow: training runs in a dedicated worktree with its own `.venv`; CI calls `tools/check.sh` | Documented in AGENTS.md; CI runs the same gate | simfire-c1 (AGENTS.md); CI switch: simfire-6d |
| N7 | **RL burnover check misses fast fronts** (review R1, high). `task.py` checks only whether the end cell is flaming after the step. A front that arrives and burns out within one step, or a walk across the flame band, goes uncounted | Test: fast grass fire, crew-length step, resource in the path → burnover. Then re-run `rl-bench` and update the README/§0 burnover rates and returns | **Done** (simfire-c1, `13d0576`): a resource is burned over if any cell on its path (start, crossed, end) was flaming at the start of the step or has its arrival in the step window, or the end cell is flaming. Conservative: no timing of the walk within a step. Tests: fast grass + crew step + resource in path; a walk through the flame band; the black is safe (first two fail on the old check). Baselines re-run (30 seeds): direct attack and min cut now 1/30 burnovers on each track, ha saved unchanged; rl-bench direct attack dozer-96 0% → 2%. PPO bench numbers marked stale in the README (re-score pending) |
| N8 | **Spread after changing conditions** (review E1, E2). E1: `best_arrival` credits non-source edges with progress under the latest conditions since the neighbor burned, so after a stall or speed-up frontier cells ignite early, up to a 2-cell jump at a change. E2: knight moves cross a 1-cell wet line, retardant or zero-rate cell at the untreated rate (the viewer draws 1-cell wet lines) | E1: a pinning test (W1, W2 at T1, W2 again at T2 equals W1 then W2; also wet stall then dry). E2: a 1-cell wet line with `wetline_factor: 0` holds. Drift re-baselined with an explanation | **Done** (branch `c1-engine`, lane simfire-c1). E1: each frontier cell keeps per-edge progress, checkpointed at every change that touches it, so progress accumulates period by period (a stall adds none). E2: knight moves are charged a quarter of their length in each cell they cross, at that cell's rate (a breached barrier at the neighboring endpoint's rate; unchanged over uniform fuel); a rate-0 cell blocks them; a diagonal can't squeeze between two corner cells that can't burn. Tests: `crates/simfire-core/tests/changing_conditions.rs` (7, 6 fail on the old engine). Behave parity green. Moved: dry-moisture fingerprint re-pinned; drift procedural cases burn 1–19% less (later arrivals); Post replay without spotting −10% at 5 h, −2% at 43 h, with spotting (chaotic) seed 0 +32% at 43 h. RL baselines (30 seeds) min cut / direct attack: 1 dozer 64² 78.6/78.8 → 89.5/89.6 ha, 3 crews 37.2/34.7 → 30.9/27.9, 1 dozer 96² 90.8/90.9 → 102.0/102.0. README tables and the held-out set results predate this. Step cost back to pre-N8 in `examples/bench` after the follow-up (dense progress slots, rate-only direction lookups, skipping the acceleration solve for edges that cannot win) |
| N9 | **Input validation and binding drift** (review E3–E5, B4, B5, B7–B9) | `is_extinguished` ignores burned cells' stale heap entries; `advance` rejects non-finite input in Rust and wasm; `schedule_weather` rejects NaN; wind-grid length checked; procgen preconditions; py `Landscape` checks canopy shapes; wasm `sim_cell_info` fills NaN out of range; wasm `alloc` 8-aligned; py/wasm seed width and `arrival` precision documented or aligned. Each has a unit test | **Done** (branch `c1-engine`, lane simfire-c1). Core: `is_extinguished` skips queued events for burned cells; new `SimError` with `try_advance` (finite, ≥ 0), `try_schedule_weather` (no NaN), `try_set_weather` and `Weather::validate` (wind grid one value per cell); the plain methods panic on these. `procgen::generate` returns `Result` and checks size, `cell_size`, `feature_scale`, `relief`, `base_elevation`. Python: canopy layer shapes checked, errors from these raise `ValueError`. wasm: `sim_advance`/`sim_schedule_weather` return 0 on rejection (the viewer throws), `landscape_procedural` returns null on bad params, `sim_cell_info` writes NaN out of range, `alloc` is backed by `u64` words. Seed width (u64 py, u32 wasm) and `arrival` precision (f32 py, f64 wasm) documented, not changed. Tests: `crates/simfire-core/tests/validation.rs`, wasm unit tests, `test_input_validation`. Drift unchanged |
| N10 | **RL task semantics** (review R2, R4–R7) | Horizon ends with `terminated=True` (or elapsed time added to the observation); last step clamped when the horizon isn't a whole number of steps; min-cut charges zero-rate cells and requires breach-proof thickness; checkpoint records the resolved device; docs say training isn't bitwise reproducible on GPU/MPS | **Done** (simfire-c1, `edcf3a6`, `9a65e0d`): both: `terminated=True` at the horizon (the reward is defined against a baseline that stops there, so nothing to bootstrap) *and* a `progress` observation (a fixed-horizon state is Markov only with time); last step clamped; checkpoints record device and torch version; GPU/MPS non-reproducibility documented, CPU reproducibility pinned by a test. Min cut: each cell connects to every cell within the stencil radius (2), so no stencil move jumps the cut, whatever the flame length (lines about 2 cells thick). Zero-rate, rock and line cells stay free nodes but no longer block jumps over them; this replaces "charging" them. Tested end to end: a planned hand line holds in the engine at reach 2 and is breached at reach 1. Baselines: min cut 78.6 → 78.8 (1 dozer), 37.2 → 35.8 (3 crews); it finds a finishable cut on only 3–4% of steps and otherwise does direct attack |
| N11 | **Benchmark statistics** (review R3) | `rl-bench` pools several training runs per policy (stratified bootstrap over runs × episodes), gives a CI for the normalized score, and a paired CI against direct attack | **Tooling done** (simfire-c1, `a16d4fd`): `--checkpoint NAME='runs/*.best.pt'` pools runs; per track, the bootstrap resamples episodes (shared across policies, so comparisons are paired) and each policy's runs; CIs on IQM, normalized score and IQM − direct attack; deterministic unit tests. Validated on 3 tiny CPU runs. **Numbers done** (simfire-9c, 2026-12-10): 3 seeds of the README recipe (`--lr 1e-4 --entropy 0.003`, BC + DAgger, then 1M PPO steps) on the current engine, `simfire rl-bench --checkpoint 'resnet=out/ppo/resnet-s*.best.pt'`, 40 test seeds. IQM ha saved [95% CI], normalized [95% CI], burnovers, IQM − direct attack [paired 95% CI]: dozer-64 75.2 [55.0, 93.3], 1.05 [0.82, 1.35], 2%, +3.6 [−14.3, +19.4]; crews-64 14.4 [11.9, 17.6], 0.91 [0.72, 1.14], 8%, −1.3 [−4.6, +1.9]; dozer-96 79.0 [60.9, 100.5], 1.08 [0.75, 1.58], 1%, +6.0 [−24.8, +29.1]. Per seed (dozer-64 / crews-64 / dozer-96): 1.17/0.99/1.04, 1.08/0.96/1.10, 0.90/0.79/1.12; seed 2 burns over in 18% of crew episodes. The earlier single run (0.99/1.02/1.00) sits inside the pooled CIs. N5's ≥ 0.9 target is met by the pooled point estimates but not by the CI lower bounds (crews 0.72) |
| N12 | **Data pipeline robustness** (review P3, P4, P8, P9, P11) | Wind rotated by grid convergence (or rejected above ~1°); scenario names slugified and server IRWIN IDs validated before they become paths, and the viewer URL-encodes names; `--refresh` for fire caches; LANDFIRE polling survives a bad response and streams the download; CLI rejects ignored option combinations, `--seeds 0` and Feb 29; atomic writes in `fires.py` | **Done** (simfire-c1; wind rotation simfire-9c). e5f0824: IRWIN IDs validated, `fires.slug`, `fires.fetch(refresh=)`, LANDFIRE poll backoff. 4adb102: atomic writes in `fires.py`; LFPS polls survive up to 5 bad responses in a row; zip streamed to disk. e06afd1: grids more than 1° from true north are refused on load (LFPS output is within 0.03°); `export_web` refuses non-slug names; the viewer URL-encodes names. 3bae840: CLI rejects ignored option combinations and `--seeds 0`, parses `--date` up front (Feb 29 accepted), slugifies names, `export-web --replay --refresh`. 34f91a8: `tests/conftest.py` blocks other hosts in unmarked tests. `replay.load_bundle` now slugs its scenario name (`0146938`). `21d7d5b`: wind rotated by grid convergence: `Scenario.grid_rotation()` (convergence at the grid centre) and `grid_wind_from()`; `weather.apply`/`hourly_values(grid_rotation=)`, passed by `replay.run` (so terrain wind gets grid-relative directions) and `replay.web_block` (viewer rows are grid-relative, `grid_rotation_deg` recorded); `simfire run --wind-from` is true north on georeferenced scenarios. Sign pinned on synthetic rotated grids (a true-west wind on a 30° grid spreads to bearing 89.7° in lon/lat; 120.1° unrotated). The load bound is now 5° (aspect in the moisture model is still from grid north; EPSG:5070 in the West stays refused). Cached LFPS landscapes (6 fit, 10 held-out, both fixtures): centre rotation ≤ 0.0001°, worst corner 0.03–0.22°, so the drift suite is byte-identical. Open: aspect from true north in the moisture model (engine change); per-cell rotation (centre value only); the viewer's manual wind slider is grid-relative and unlabelled as such |
| N13 | Wind-limit parity (review E6): `SimConfig::wind_limit` path untested | Limit-on cases added to `oracle.cpp` and the behave parity test | **Done** (simfire-c1, 5cf6a4b): 19,080 limit-on cases (5–60 mph), 2,763 of them hit the cap; all 31,800 pass with `surface.rs` unchanged. Old rows byte-identical; behave commit now recorded in the oracle README |
| N14 | Viewer JS has no gate coverage | `tools/web_smoke.py` (Playwright) runs in CI or as an opt-in gate step | **Done** (simfire-c1, ac86d87): `tools/check.sh --web` builds the wasm, serves a temp copy of `web/` with exported procedural and Post-fixture bundles, and runs 10 checks (loads, sim runs, load races, 404 recovery, URL encoding, no console errors). Playwright comes from `uv run --with`, not a project dependency |
| N15 | **GIS outputs** (product review 2026-12-10: results are images only; FlamMap, FARSITE and ELMFIRE hand back rasters and perimeters) | `simfire run --out-dir DIR` (and a Python call) writes georeferenced GeoTIFFs in the scenario's CRS (arrival time, flame length, spread rate, fireline intensity, crown fire activity, burn state; nodata for unburned) and GeoJSON perimeters in WGS84 at a chosen interval and at the end. A test round-trips them with rasterio: CRS, transform and values match the in-memory sim; perimeter area matches burned area within a cell's width of edge. README documents it | **Done** (simfire-9c agent, `61e4517`): `simfire.outputs.write_outputs` and `simfire run --out-dir DIR [--perimeter-interval MIN]` write all six layers (spread rate is the engine's head fire rate under end-of-run conditions, FlamMap-style; the engine keeps no per-cell rate at ignition, so none is exported), `perimeters.geojson` from the arrival raster, and an `outputs.json` manifest. Procedural scenarios: rasters on a local metre grid with no CRS, perimeters skipped (noted in the manifest). `tests/test_outputs.py` (8 tests): every layer round-trips exactly through rasterio on the Julian fixture; six Post Fire perimeters are within 1% of their burned cells' area (and within one cell width of edge). Full gate at `61e4517`'s tree: rust 74 passed, pytest 121 passed |
| N16 | **Burn-probability ensemble** (FSPro-style; builds on N15's writers) | `simfire run --ensemble N` perturbs wind speed, direction and fuel moisture with documented, seeded distributions plus the ember seed; writes a burn-probability GeoTIFF and arrival-time percentile rasters (P10/P50/P90) plus P50/P90 contours as GeoJSON; reproducible from (scenario, seed, N). Tests: deterministic output for a fixed seed; probability in [0, 1]; N = 1 with no perturbation equals a single run | **Done** (simfire-9c agent, `64bb4a8`): `simfire.ensemble` and `simfire run --ensemble N --out-dir DIR`. Unfitted defaults: wind speed x lognormal (log-sd 0.2), direction + normal (sd 15°), dead fuel moisture x lognormal (log-sd 0.15), ember seed `seed + k`; member draws from `SeedSequence(seed, spawn_key=(k,))`, so larger N extends smaller N. Writes burn probability, arrival P10/P50/P90 (inverted-CDF; nodata where fewer than that share burned), P50/P90 arrival perimeters (the last is the 0.5/0.9 probability contour), PNG preview and `ensemble.json`. `tests/test_ensemble.py` (14 tests) covers all three checks bit for bit. README calls it an uncalibrated spread of inputs, not a forecast. Full gate: rust 74 passed, pytest 135 passed |
| N17 | **Viewer basics** (product review 2026-12-10) | In `web/`: (a) shareable run link: scenario, weather, model options, seed and the ordered action log in the URL; opening it replays to the same state (same ha); (b) time scrubber that shows any past time from arrival times without rerunning; (c) scale bar and north arrow; (d) map drawn during replay spin-up instead of a blank canvas; (e) `hashchange` switches scenario; (f) the JS checks a wasm ABI version and says "rebuild with tools/build_web.sh" on mismatch (a stale `web/simfire.wasm` currently throws on every frame); (g) download the current perimeter as GeoJSON from the bundle's `corners`. Each covered by a `tools/web_smoke.py` check; `tools/check.sh --web` green | **Done** (simfire-9c, 9a45ae5 engine ABI + past-time renderer, dbec539 viewer): (a) `#run=` + deflate-raw base64url JSON (scenario, controls at reset, timed ignitions/lines/weather; snapshot/restore truncates the log); a 180-min procedural run (247.05 ha, 4 actions) is a 323-char link and rebuilds identically in a new page, as does a replay-mode run (140.94 ha); (b) "View time" slider via `renderer_draw_at`; (c) scale bar, true north from `corners` or "grid N"; (d) landscape drawn during spin-up; (e) `hashchange`; (f) `sim_abi_version()` = 2, stale or mismatched wasm shows "web/simfire.wasm is out of date: run tools/build_web.sh"; (g) GeoJSON MultiPolygon (bilinear corner mapping). `tools/check.sh --web` GATE GREEN at landing: rust 75/0, web smoke 21/21 ok. After the review fixes (hostile `#run=` links refused with an error, input locked while a link rebuilds; on `4ac9446`): GATE GREEN, rust 88/0, pytest 152 passed (4 network tests deselected; the whole Python suite on that head, not an N17 count), web smoke 32/32 ok. Cut: spot-fire and crown counts in the header stay live while scrubbed; GeoJSON is off for procedural maps |
| N18 | Scenario gallery: a few ready-made real landscapes in the viewer's picker without the CLI | Decide first: check small bundles into git (size budget) or publish them elsewhere; bundles under `web/scenarios/` are untracked today | Approved (Cameron, 2026-12-10): 4–6 landscapes (Julian, Post, a few fit-set fires), ≤ 600² each, checked in gzip-compressed (~3–4 MB total), regenerated by a script from cached data. **Done** (simfire-9c agent): `21c0471` `simfire.gallery` (manifest `GALLERY`) and `tools/build_gallery.py` regenerate `web/gallery/` from `~/.cache/simfire` only (run with the network blocked), gzip with no name and mtime 0 (byte-identical on rerun). 4 bundles, 4,040,969 bytes total: `julian` 561×518 (0.71 MB), `post-2024` 513×600 cropped from the held-out 513×1113 frame around its scored perimeters (1.59 MB; the fixture is 323×667, also over 600, and has only 5 perimeters), `thompson-2024` 440×388 and `apple-acres-2025` 340×396 from the fit set on their set frames (0.95 MB, 0.79 MB). Plain float32 spin-ups would have been ~2.65 MB for Post alone, so replay bundles use a new lossless `float32-palette` spin-up encoding (`replay.export_web(spinup_encoding=...)`, default unchanged; decodes bit for bit, halves the compressed size or better). Lake, Airport, Kartar and Chelan Hills are left out for the budget (Lake's scored perimeters span 720×527 cells). Each bundle has an `about` line naming the fire and data sources. `8259764` viewer: grouped picker, `gallery:<name>` keys (`#name` prefers a local export, `#gallery:name` the gallery), `.gz` via `DecompressionStream`, palette decoder; web smoke checks every gallery bundle and Dice == Ref on Apple Acres. Full gate with `--web` on `8259764`: GATE GREEN, rust 90 passed 0 failed, pytest 166 passed (4 network deselected), web smoke 52 ok 0 failed. Review fixes `84159e3` (gallery inflation capped at 64 MB, gzip-magic guard in the build, cache docs, NOTICE); full gate with `--web` there: rust 90 passed 0 failed, pytest 177 passed (4 deselected). CI did not run |
| N19 | Viewer replay spin-up precomputed; attribution panel; 3D reset/compass (Cameron, 2026-12-10) | (1) `export-web --replay` saves the fuel moisture at ignition and the viewer ignites without spinning up; legacy bundles spin up once per browser (IndexedDB); Dice still equals Ref. (2) About panel and footer crediting MITRE SimFire, behave and the data, not-affiliated and not-a-forecast lines. (3) 3D Reset view and a compass that turns with the camera. `tools/check.sh --web` green | **Done** (simfire-9c agent): `9e5f4b9` spin-up: `simfire-replay/2` adds `spinup` (moisture clock in the JSON, `<name>.spinup.bin` 12 bytes/cell, +2.6 MB on the full Post export); engine `Simulation::moisture_state`/`try_resume_moisture` (no physics change), PyO3 `moisture_state`/`resume_moisture`, C-ABI `sim_moisture_state`/`sim_resume_moisture`, rain added to the wasm weather record (the viewer ignored replay rain before), ABI 2 -> 3. Opening `#post-2024` to the ignited replay in headless Chromium: 41.4 s / 42.4 s before, 0.28-0.29 s after; a legacy bundle's second load takes the state from IndexedDB (~0.2 s). The wasm spin-up matches the native one to float32 rounding (3,804 of 646,323 values, <= 1.7e-7 relative: Rust libm vs the system's); both give Dice == Ref exactly. `752f31e` About panel and footer. `85a2c38` 3D compass (yaw + true north) and Reset view (button, `0`, `Home`; no double-click, a click ignites). Full gate with `--web` on `85a2c38`: GATE GREEN, rust 90 passed 0 failed, pytest 154 passed (4 network deselected), web smoke 42 ok 0 failed. CI did not run |
| N20 | **BurnMD** (MITRE Burn Mitigation Dataset, `mitrefireline/burnmd`, 362 MB via Git LFS): historical fires with documented suppression/mitigation actions | Report: contents (fires, perimeters, mitigation lines and their timing), license, overlap with the fit and held-out sets, and whether mitigations can drive replay treatments | **Investigated** (simfire-9c, 2026-12-10; reader `7d36a52`): see "N20 BurnMD findings" below. Conditional go: lines usable as inputs for 2020–2021 fires at their mapped time, with no hour-level timing and no widths; the only overlap with our sets is Valley 2020 (held-out). **Poodle 2020 with/without lines done** (simfire-9c, 2026-12-10; `1451a19`, `a468331`, `300299c`): opt-in `simfire replay --burnmd … --mitigations mapped`. BurnMD times are UTC (checked against WFIGS). Lines changed nothing (Dice identical at all 4 perimeters, 5 seeds): every line is mapped ≥ 70 h in, when the untreated sim (3× too big by 44 h) had already burned 99.6% of line cells; 64% of line length is within 2 cells of the final perimeter. Inconclusive, not a skill gain. Valley 2020: score without lines only, if Cameron agrees (finding 6) |
| N21 | `simfire serve`: local viewer with a "new map" form (bbox or draw on a map) that fetches LANDFIRE with the configured email and exports a bundle | Works end to end locally; public hosting can't fetch for visitors | On hold (Cameron, 2026-12-10): after other features |
| N22 | **Error breakdown per fire, before any fix** (prerequisite for N23–N28). Cameron, 2026-12-10: Post and Apple Acres are far off; list options, then pick what the data supports | `simfire diagnose` (or a tool script) splits each fit fire's error into direction (centroid bearing of observed vs simulated growth), rate (area ratio while free-burning), timing and late overshoot (growth after the observed fire stopped), from cached data. One table for the fit set; held-out read once for the record, not tuned on | **Done** (simfire-9c, 2026-12-10; tool `dfa5c9a`): `simfire diagnose` ([guide](guide/replay.md#where-the-error-comes-from)); fit set 3 seeds, 120 h, untuned, offline; see "N22 findings" below. No single cause: Thompson's ignition sits in a burnable pocket holding 7% of its first perimeter; Kartar, Lake and Apple Acres run 40–145° off the observed growth; Chelan Hills is a rate miss under calm reanalysis weather; 4 of 6 overshoot after the real fire stopped. Order supported: ignition-region rule, N24, N23, then N25; N26 not supported by the fit set; N27 last. First look (simfire-9c, 2026-12-10, gallery bundle, seed 0): **Apple Acres** gets the size right at 4.8 h (341 vs 365 ha) but Dice is 0.19: the observed scar lies 17–32° (NNE) of the ignition cell, while Open-Meteo's wind is from 237–265° and pushes the fire ENE, a 40–50° miss. The fire then stopped at about 1,310 ha from 11 h on, while the run grows to 6,260 ha at 80 h and reaches the grid edge. The reported origin is 1.1 km outside the first perimeter, and the replay ignites inside it by design. **Post** (N3) runs at about half the observed area through the first night: the reanalysis point misses the Gorman gap winds. The three fit-set clues (Chelan Hills 0.01, Thompson 0.05, Lake 4×) are explained in the findings |
| N23 | **Better wind input**: HRRR (3 km hourly analysis, archive from 2014, NOAA open data on AWS, no key) and/or station winds (RAWS via Synoptic, which needs a token: Cameron's call), feeding the N3 terrain solver as a gridded or multi-point initialization | Fit-set growth Dice and direction error (N22) with Open-Meteo vs HRRR vs stations, then held-out once. Kept only if it helps the fit set | **HRRR done, opt-in; does not help the fit set, so ERA5 stays the default** (simfire-9c, 2026-12-10; code `1af2df5`). `ReplayConfig.weather_model = "era5" \| "hrrr"`, `--weather-model` on `simfire replay`, `export-web --replay` and `simfire diagnose`; diagnose also takes `--wind-model`/`--wind-mesh` ([guide](guide/replay.md#weather-source-era5-or-hrrr)). HRRR comes from Open-Meteo's Historical Forecast API (`models=gfs_hrrr`), not NOAA's AWS archive, so it is one point like ERA5, not a gridded initialization. Fit set: mean per-fire Dice 0.388 → 0.362 (HRRR) / 0.368 (HRRR + terrain), and worse on 4 of 6 fires; only Chelan Hills improves. Held-out, for the record: 0.479 → 0.466 / 0.475. See "N23 findings". Stations (RAWS via Synoptic) not tried: they need a token, which is Cameron's call |
| N24 | **Hold after the fire stops** (suppression proxy). Many fires stop growing after day 1 (Apple Acres from 11 h; Poodle by 70 h) while runs keep going, and BurnMD lines arrive too late to matter (N20) | Either score free-burning periods separately from held periods (no model change), or an opt-in containment model fitted on the fit set (e.g. growth stops where the observed final perimeter shows no growth for a day; a hold probability by fuel and time of day). Held-out reported both ways | **Done (scoring split; no model change)** (simfire-9c, 2026-12-11; code `b38f851`). One held rule in `simfire.replay` (`HELD_GROWTH` 5%, `held_flags`, `free_phase`, `held_excess`), shared with `simfire diagnose`. A scored perimeter is held when the observed area grew < 5% over the largest earlier one, and the free phase is every perimeter before the first held one. `summary()` (`phases`), `table()`, `ensemble_table`, `ensemble_summary` and the `--set` table add free-phase Dice (median over the free phase), free/held counts and the held overshoot (× last observed area). Existing fields and the drift reference are unchanged. Opt-in `simfire replay --score-until held` (`ReplayConfig.score_until`). The viewer export flags `held` per scored perimeter ([guide](guide/replay.md#free-and-held-perimeters)). Fit set: mean free-phase Dice 0.325 vs all-perimeter 0.388. HRRR is still worse on the free phase (0.302), and the region rule better (0.407, Thompson only). See "N24 findings". The containment model is split out as N30 |
| N25 | **Wind-uncertainty ensembles**: perturb wind direction (e.g. ±30°) and speed (×0.7–1.4) per run and score burn probability against the observed perimeter (reliability, Brier) instead of one run's Dice | `simfire replay --ensemble` (reuses N16 burn probability); a reliability table on the fit set | **Done, opt-in; mixed result** (simfire-9c, 2026-12-11; code `ef04a93`, default spread `daa100f`). `ReplayConfig.wind_member` ([guide](guide/replay.md#wind-uncertainty-ensembles)): each member adds a constant direction offset N(0, sd) and multiplies the speed by a lognormal factor for the whole run (an AR(1) option exists); seeded per (seed, member). `simfire replay --ensemble N` (`--wind-from-sd`, `--wind-speed-sigma`, `--wind-corr-hours`, `--out-dir` through N16's writers); `simfire.probscore` (Brier, Brier skill against the plain run as 0/1, reliability, AUC) on the burnable cells of the grid minus the start cells, free phase by default; `simfire ensemble-fit`. Defaults bit-identical; drift suite unchanged. Fit set, 24 members: ERA5 with 45° / 0.35 is chosen (Brier skill +0.099, AUC 0.653 → 0.769, Dice of p ≥ 0.5 0.325 → 0.329); every LOFO fold picks the same, so LOFO = +0.099; HRRR is worse than plain ERA5 at every spread; skill is flat beyond the grid (60°: +0.101). Held-out once: Brier skill +0.162 (positive on all 10), AUC 0.784 → 0.890, Dice of p ≥ 0.5 0.442 → 0.423. **But a Gaussian blur of the plain run's footprint, with no wind physics, scores clearly better** (fit +0.263, held-out +0.280 / AUC 0.923 at σ 2.4 km, or +0.266 / 0.921 at the first pass's 1.2 km; blurring the ensemble too: +0.283 / 0.932): the skill is mostly hedging an overconfident footprint, and cells the ensemble gives p > 0.9 burn only 46% (fit) and 40% (held-out). No default changed. See "N25 findings" |
| N26 | **Cured cropland as fuel**: LANDFIRE maps farmland as non-burnable, but dryland wheat burns in July–August (Pearl Hill under-predicts; Apple Acres is grass among farms) | An opt-in map from LANDFIRE EVT agriculture classes to a grass model by month, tested on the fit fires that contain cropland | Open. Check first (N22) how much observed scar lies on NB cells per fire |
| N27 | **Calibration, second round**: N2's three global knobs found nothing; refit with the N22 error split as the target (rate and direction separately), adding wind reduction and a per-fuel-group spread adjustment, fit set only | Held-out skill before/after, knobs documented, no per-fire tuning | **Done, negative result** (simfire-9c, 2026-12-11; code `b515044`, `9a807e3`, `11d53e5`). Opt-in `ReplayConfig.ros_factor` (spread multiplier per Scott & Burgan fuel group, applied by the engine to the Rothermel rate as `SimConfig::ros_adjustment`; default bit-identical) and `simfire refit` ([guide](guide/replay.md#calibration-knobs-and-simfire-refit)): free-phase Dice as the objective on the fit set, ERA5 and HRRR as conditions, wind factor, global and per-group spread multipliers and ember rate by coordinate search, leave-one-fire-out, 3 seeds. In-sample the best setting (HRRR, wind ×0.7, GR ×2, GS ×1.4, SH ×0.7, timber ×1.4) lifts the fit mean free-phase Dice 0.325 → 0.367, but **leave-one-fire-out gives 0.256**, and no single (weather, model) reaches the untuned 0.325 out of sample (best 0.315). Held-out, once: all-perimeter 0.479 → 0.422, free-phase 0.435 → 0.393. Each group multiplier is set by one fire (grass by Apple Acres, HRRR's gain by Chelan Hills). Seed noise is ≤ 0.006 on the objective, so this is fire-to-fire variance, not seed noise. HRRR + a rate correction does not beat untuned ERA5. No default changed. See "N27 findings". Review follow-ups, not done (minor): the spin-up fingerprint leaves out canopy cover and the weather values (it checks model, span and count only); the refit run key leaves out the cached input data (LANDFIRE, weather, perimeters), so a re-fetch reuses old runs; later refit stages only warn on a code change; the script behind `verify.log` (390 runs rerun identical) was not kept |
| N28 | **Satellite arrival times** (VIIRS 375 m via NASA FIRMS) for scoring and diagnosis: hour-level growth instead of 1–2 perimeters a day | Arrival-time error per fire on the fit set; replay scorer reads FIRMS detections | **Done (opt-in diagnosis)** (simfire-9c, 2026-12-11; code `8ce279e`). `simfire.data.firms` (key from `SIMFIRE_FIRMS_KEY` or `firms_map_key`, redacted everywhere; cache per source, frame and day), `simfire firms --set`, `simfire diagnose --firms` ([guide](guide/replay.md#satellite-detections-nasa-firms)). Default outputs and the drift suite are unchanged. VIIRS gives two windows a day (about 01:30 and 13:30 local solar time), not hourly, and its footprint covers 43–95% of the fit scars. Fit set: FIRMS bearings agree with the perimeter bearings; Lake's direction miss starts on day 2, Kartar's at the start; Chelan Hills' first night was clouded out, so overnight vs morning can't be told. ERA5 runs are late on all six (median +6 to +36 h). HRRR's direction is closer to FIRMS (mean window error 73° → 52°); its Dice loss is rate, not direction. Usable for direction in N27, not for rate. See "N28 findings" |
| N29 | **Ignition-region rule** (N22 recommendation 1): with an origin start and an early first perimeter, light the fire in the connected burnable region holding the most of that perimeter, not just the nearest burnable cell with 500 connected cells | Fit set before/after (`simfire diagnose --set fit --seeds 3`); only fires whose ignition moves may change; held-out once for the record. Default only if the fit set supports it | **Done** (simfire-9c, 2026-12-10; code `1bd955d`): `ReplayConfig.ignition = "region"` (opt-in) or `"nearest"` (the old rule, still the default; Cameron, 2026-12-10: one fit fire is too little evidence to change the default, and on the held-out record it trades Pearl Hill for Post and Bridge); `--ignition` on `simfire replay`, `export-web` and `diagnose`. Fit set: only Thompson moves, Dice median 0.049 → 0.512; the other four origin-start fires are identical in every seed. Held-out, for the record: 3 of 10 move, Pearl Hill up (0.14 → 0.62), Post and Bridge down. Default unchanged, so the drift suite is unchanged. See "N29 findings" below |
| N30 | **Containment model** (N24 follow-up): stop or slow simulated growth where crews held the real fire, so held-phase scores measure something | An opt-in model whose inputs exist at simulation time only: e.g. a hold probability by fuel group, time of day, fire age and distance to roads/ridges, fitted on the fit set's free/held split (N24). Never the observed final perimeter or any perimeter later than the simulation clock. Fit-set held overshoot and free-phase Dice before/after; held-out once | Open. Risky: the obvious designs (stop at the final scar, or when the observed area stops growing) read future perimeters and would fit the answer. Score with N24's split, so a model that only trims held overshoot can't hide a worse free-phase prediction |
| N31 | **v2 and SimHarness migration path** (decision 3, §9; Cameron, 2026-12-12: a thin compat layer plus a guide, no v2-identical numbers) | v2's `functional_config.yml` runs unchanged through the layer; v2's methods keep their signatures and return shapes; keys and methods v3 can't honor are refused with the v3 alternative; offline tests; a guide covering v2 and SimHarness | **Done** (simfire-9c agent, branch `v2-migration`: `dd0d708` binding exposes fuel SAV/heat, `927522a` `compat` extra (PyYAML), `cce0a66` `simfire.compat.v2`, `705fefd` [migration guide](guide/migrating.md), `e68a0f3` NOTICE/ACKNOWLEDGMENTS). `Config` translates area, simulation, mitigation, operational (v3 LANDFIRE client and cache; download only with `allow_network=True`), functional terrain (Perlin → procedural terrain rescaled to v2's range, Gaussian, flat, chaparral → Anderson 4), simple wind (20-ft wind, toward → from), moisture and fire start; refuses Perlin/CFD wind, historical layers, `save_data`, the spread graph, 4-neighbour spread and random operational boxes. `FireSimulation` keeps `run`, `fire_map` (`BurnStatus` codes), `update_mitigation` (FIRELINE/SCRATCHLINE/WETLINE → dozer/hand/wet line), `load_mitigation`, agents, actions, attributes (w_0, sigma, delta, M_x derived from the fuel table; chaparral gives v2's sigma 1739), bounds, seeds (plus `spotting`), layer types, `save_gif`; `rendering` and `save_spread_graph` raise `NotImplementedError`. `tests/test_compat_v2.py` (47 tests, <1 s) runs v2's own example configs (copied with attribution to `tests/data/v2_configs/`). Full gate at `e68a0f3`: GATE GREEN, rust tests 96 passed 0 failed, pytest 307 passed (6 deselected). CI did not run. Gaps a migrator would miss: RL episodes on real terrain (SimHarness had operational/BurnMD locations), mixed local/global and per-agent rewards, `bench_fire_map` observations, RLlib algorithms and Ray sweeps, per-fuel production-rate tables, aircraft |

#### N3 wind options (checked 2026-12-10)
WindNinja (USFS Missoula Fire Sciences Lab, `firelab/windninja`) is public domain (17 U.S.C. 105) with BSD-licensed outside contributions, so it is compatible with this repo and can be read and ported freely. It is actively maintained and validated on the Askervein and Bolund field campaigns. Its default mode is a mass-conserving solver; the optional momentum solver runs OpenFOAM.

| Option | Effort | Pros | Cons |
|---|---|---|---|
| A. Shell out to the WindNinja CLI in the data pipeline; cache the grid in the bundle | ~1 day | Validated, standard (FARSITE/FlamMap) | Heavy native build (GDAL, Boost, OpenFOAM for momentum mode; not yet tried here); slow external step; not available in the browser or on weather changes mid-run |
| B. Terrain weighting heuristic (MicroMet-style: curvature speed-up, slope deflection) into `wind_grid` | < 1 hour | Trivial, instant, runs everywhere | A rule of thumb with no validation; can't show it beats uniform wind |
| C. **Port the mass-conserving solver to Rust** (terrain-following mesh, one sparse linear solve), validated against WindNinja outputs as an oracle | ~1–2 days | Plugs straight into `wind_grid`; runs in Python, CLI and WASM; fast enough to recompute on weather changes (estimate: sub-second at 512², unmeasured); no runtime dependency | Needs WindNinja installed once locally to generate reference outputs; momentum mode not covered |

Recommendation if chosen: C, with A used only to produce the reference outputs.

#### N20 BurnMD findings (simfire-9c, 2026-12-10)
Source: `mitrefireline/burnmd` (4 commits, last 2023-11-28), `BurnMD.zip` 362,131,110 bytes, LFS sha256 `4eefcbfd…34c7` (verified), 1.1 GB extracted. **License:** Apache-2.0, © 2023 MITRE, public release case 23-0837 (in the paper). Redistribution is allowed under Apache-2.0 with the notice; we don't redistribute it anyway: the reader (`python/simfire/data/burnmd.py`, `simfire burnmd`; code `7d36a52`) reads a local extract in `~/.cache/simfire/burnmd/BurnMD/`. Paper: Dotter et al., ICLR 2023 Climate Change AI workshop. Counts below come from that reader after collapsing archived versions.

1. **Contents.** ESRI shapefiles per state and year (`<State>/<year>/XX_{LINES,POINTS,POLYGONS}_<year>.shp`, plus per-fire copies under `fires/`), 11 western states, 2018–2021. 224 incidents in the extract (the paper says 308, so the release is a subset). It is NIFC's operational NIFS data (event lines, points and polygons) with MITRE's additions. CRS: lines and most points are WGS84; 17 of 40 polygon layers have no `.prj` (14 are WGS84 by coordinates, the 2021 ID/NM/UT ones are Web Mercator), and 19 point/polygon layers are Web Mercator. Rows are archive versions of each NIFS feature (`GDB_FROM_D`/`GDB_TO_DAT`), so features repeat (39,353 line rows hold 15,371 features). **Mitigations** are line features by `FeatureCat`. After de-versioning there are 7,387 that map to an engine treatment: 5,180 dozer or plow, 1,996 hand or "Completed Line", 206 retardant drops (drawn as lines), 5 foam. There are also 3,225 "Contained Line" and 1,549 "Road as Completed Line" rows (fire edge and existing roads), burnouts (178 completed, no engine treatment) and planned or proposed lines. Points are logistics and heat (drop points, helispots, IR heat, "Dozer Push"); retardant drops are not points. **Width:** 9% of mitigation lines (673) carry `LineWidthF` (dozer median 12 ft when present, hand line 2 ft). **Timing:** each line has `LineDateTi`, the time it was mapped, in 57% of mitigation lines. MITRE's per-vertex build times (`Mitigation`, 57% of mitigation lines) are *estimates* back-calculated from that time with NWCG production rates (20-person crew, D6 dozer, Anderson fuel model). The paper says so (§3.2.1). They are not observations. They sit as a Python-list string in a 254-character DBF field, so 83% are cut off after about nine vertices. Some carry an 1899 date (an OLE time-only value). Where uncut, the last estimate equals `LineDateTi` only 49% of the time. **Resolution:** 2018–2019 timestamps are dates only (all perimeters and lines); 2020–2021 have times, but many are end-of-day placeholders (`23:59:59`, or `15:59:59`/`16:59:59`, possibly a time-zone shift of a date). Time zone is not documented; NIFS stores UTC (since checked against WFIGS: UTC, see 6).
2. **Perimeters and ignition.** A time series, not just a final perimeter: 2,973 perimeter features, 149 of 224 fires with ≥ 3 distinct times. They come by several map methods at once (IR, mixed methods, hand sketch), overlapping, which the paper keeps as near-duplicates. MITRE added `FireInitPo` (origin; 163 fires; sometimes "lon, lat"), `DateStart` (195; often a date only; one says 2108) and `DateContai` (124). IRWIN IDs on 219 fires, usually several per fire (complex, parent or zero IDs), so they join to WFIGS and to `fire_set.py`.
3. **Overlap with our sets.** By IRWIN ID and by name and year, the only overlap is **Valley 2020 (held-out, `scored=False`)**: IRWIN `A55E40C0…`, 8 BurnMD perimeters over Sep 6–9 2020 (WFIGS has only the final one), 52 mitigation lines (23 dozer and 13 hand with estimates, 14 retardant), but no origin or start in BurnMD. Every fit fire and every other held-out fire is 2023–2026, after BurnMD ends. 2019+ candidates with an origin, ≥ 3 perimeter times and ≥ 10 timed mitigation lines: Williams Flats 2019 WA (13 perimeter dates, 180 timed lines, 18,000 ha), 204 Cow 2019 OR, Decker 2019 CO, Pine Lodge 2019 NM, Grizzly Creek 2020 CO, Numbers 2020 NV, Poodle 2020 NV, Backbone and Pinnacle 2021 AZ. Only Poodle 2020 has timed perimeters *and* timed lines inside the first 120 h (4 perimeters, 23 lines, 39 km); Valley 2020 has the most (8 and 49, 97 km). All are CONUS. Pre-fire LANDFIRE for 2018–2021 is LF2016 only (`landfire.FUEL_VERSIONS`), 2–5 years stale.
4. **Fit to the engine.** Dozer, plow, hand and "Completed Line" map to the `dozer`/`handline` kinds of `Simulation.apply_treatment`. Retardant maps to `retardant`, and foam to `wetline` with the N4a decay. The mapping is `burnmd.TREATMENT_KIND`. Rasterize each line onto the grid and apply it when the sim clock reaches its time. Missing: per-line widths (the engine's are global config, see `SimConfig` in `crates/simfire-core/src/engine.rs`), build progress (estimates only), burnouts, and retardant coverage level and drop time (drawn per day). Risks: (a) lines are mapped after the fact. On Pinnacle, Grizzly Creek and Backbone the first mitigation line is dated 135–170 h after start, past our 120 h scoring window. Applying them at `LineDateTi` is late, and applying them earlier uses hindsight. (b) Completed lines often trace the final perimeter, so applying them stops the sim where the real fire stopped. That inflates skill unless scored only before each line's time. (c) Daily or date-only times (2018–2019) are too coarse for the first-day runs we score. (d) Near-duplicate perimeters need a method filter before scoring.
5. **Recommendation: conditional go, small.** Usable for 2020–2021 fires as *inputs* that turn on at `LineDateTi`, never earlier, and only as a with/without-suppression comparison. Using documented lines as inputs is not tuning, so the held-out rule is not broken. But Valley 2020 is held-out: its BurnMD perimeters may be used to score it, not to pick suppression rules or settings. Don't tune on it. Not usable for timing within a day, or for 2018–2019. Smallest next step: `simfire replay --burnmd` for a single fit-side fire (Poodle 2020, origin and start known, not in any set). Rasterize the mitigation lines with the global widths, apply each at its `LineDateTi`, and score against BurnMD's mixed-methods perimeters with and without lines. If skill improves without the lines simply copying the final perimeter (check Dice before the first line time), add Valley 2020 as a scored held-out fire with BurnMD perimeters.
6. **Poodle 2020 with and without lines (simfire-9c, 2026-12-10; code `1451a19`, `a468331`, `300299c`).** Opt-in `replay.run(treatments=...)`, `burnmd.schedule`/`fire_record` and `simfire replay --burnmd Nevada/2020/Poodle --perimeters burnmd --mitigations mapped` (guide: [replay.md](guide/replay.md#documented-suppression-lines-burnmd)). Untuned defaults, 5 ember seeds. **Inputs:** WFIGS has no perimeters for Poodle, so BurnMD's 4 perimeters are scored, with discovery (2020-08-12 22:16 UTC) and origin from the IRWIN record (WFIGS Incident Locations). LF2016 fuels (LF2020 elevation), 934×888 cells at 30 m, Open-Meteo at 40.88 N 119.70 W. **Time zone: UTC, not ambiguous**, so one variant was run. On 45 2020–2021 BurnMD fires a perimeter time equals WFIGS's `poly_PolygonDateTime` (UTC epoch) to the second; no fire is off by a whole-hour zone offset. `LineDateTi` equals the archive time `GDB_FROM_D` on 95% of 2020 lines (15,198/15,962), and edits are fewest at 06–10 h, which is night in UTC−6/−7. Only MITRE's `DateStart` is local (Poodle: 15:00 vs IRWIN 22:16 UTC). **Lines:** 67 mitigation lines, all timed (66 dozer, 1 hand, 95 km). Left out: 8 contained-line and 2 fire-edge features. There are no burnouts, retardant or foam. Every line is dated ≥ 70.2 h after discovery, the first 35 s before the third perimeter; only 10 (23.5 km) predate the last perimeter.

   | Perimeter (UTC) | h | Observed ha | No lines: sim ha median [range] | Dice | Lines at mapped time: sim ha | Dice |
   |---|---|---|---|---|---|---|
   | Aug 14 17:50 | 43.6 | 214 | 14,245 [13,859–14,512] | 0.030 | identical | identical |
   | Aug 14 18:47 | 44.5 | 4,788 | 14,637 [14,251–14,887] | 0.448 | identical | identical |
   | Aug 15 20:28 | 70.2 | 5,501 | 33,524 [33,056–33,726] | 0.280 | identical | identical |
   | Aug 16 21:55 | 95.7 | 5,505 | 63,075 [61,966–63,208] | 0.160 | identical | identical |
   | Aug 17 22:16, last perimeter carried forward\* | 120.0 | 5,505 | 70,499 [70,379–70,524] | 0.144 | identical | identical |

   \* The fire had stopped (13,593 ac Aug 15, 13,601 Aug 16, IRWIN final 13,606), so the last perimeter is reused at 120 h to let later lines act. That row came from a one-off script (not committed); `simfire replay --burnmd` scores only BurnMD's own perimeters, so it reproduces the first four rows and applies 10 lines, not 23. The 214 ha perimeter is a partial record (96% inside the next one). Dice ranges are within ±0.01 of the median. All 5 runs reach the grid edge from 95.7 h on, so those areas are lower bounds. The sensitivity run with MITRE's back-calculated vertex times is also identical. The DBF cut-off leaves estimates on only 440 of 22,668 line segments; the rest fall back to `LineDateTi`. **Before-line skill:** the two perimeters before the first line are identical in every seed by construction (Dice 0.030, 0.448). Every later one is identical too. **Why the lines do nothing:** the untreated simulation is already 3× the observed area at 44 h. By each line's mapped time it has burned 1,399 of the 1,404 line cells it reaches (all seeds; 1,544 of 1,556 in the estimated-time run). The engine doesn't treat burned cells, so the lines arrive behind the simulated front. **Leakage:** 48% of all line length lies within 1 cell (30 m) of the final observed perimeter's edge, 64% within 2 cells, 18% inside it and 18% outside. For the 10 lines dated before the last perimeter: 47%, 59%, 30% and 11%. **Verdict:** this test doesn't say whether lines improve skill. On Poodle the lines are mapped after the real fire had stopped, two-thirds of their length traces its final edge, and our fire is long past them. Mapped-time lines can only help where the simulation is roughly on time and the lines predate the scored run. Poodle has neither. Applying them earlier would be hindsight. **Valley 2020:** don't add a with-lines condition to the held-out set on this evidence. Scoring Valley *without* lines on its 8 BurnMD perimeters (UTC-checked: its final perimeter matches WFIGS to the second) is independent of this result and would turn a final-only fire into a scored one. It would be score-only, with no settings chosen from it. Cameron's call.

#### N22 findings (simfire-9c, 2026-12-10)
`simfire diagnose --set fit --seeds 3` (tool `dfa5c9a`), untuned defaults, perimeters to 120 h, cached data only (run with `HTTPS_PROXY` pointed at a dead port). Raw JSON and the per-interval markdown are in `~/.cache/simfire/n22/` (`fit.*`, `holdout.*`), not in the repo. Bearings are clockwise from true north; errors are simulated minus observed; medians over seeds (angles around the circle; seeds barely differ on these fires except Airport, whose held growth varies about ±20% by seed). Summaries were recomputed from the stored runs after review (`v2` files in the same folder): the held column now separates growth beyond the observed area from the run catching up. "Growth" is the cells burned since the previous scored perimeter. "Free" intervals are those where the observed area grew ≥ 5% over its largest earlier perimeter; the rest are "held". The rotation-corrected Dice turns the simulated growth about the ignition cell (full circle, 5° steps) and keeps the best.

| Fire | Direction error, first interval / free median | Wind toward minus observed growth bearing, first interval | Growth area ratio (N2 definition) | Growth Dice raw → rotated (free median) | Held: sim growth in held intervals / growth beyond the observed area (× final observed area) | Scar on NB (agriculture) | Ignition offset | First perimeter in the ignition cell's burnable region | Timing at the first perimeter |
|---|---|---|---|---|---|---|---|---|---|
| Lake 2024 | −112° / 112° | −88° | 4.19 | 0.03 → 0.11 | 2,835 / 2,835 ha (0.23×) | 4% (0%) | 0 m | 55% | 13.4 h late |
| Airport 2024 (perimeter start) | +37° / 43° | −19° | 1.11 | 0.22 → 0.30 | 6,418 / 6,418 ha (0.67×) | 5% (0%) | n/a | n/a | 2.1 h early |
| Thompson 2024 | −90° / 95° | +38° | 0.51 | 0.00 → 0.07 | 1,206 / 1,103 ha (0.72×) | 5% (0%) | 582 m | **7%** | 39 h late |
| Kartar 2026 | −109° / 99° | **−145°** | 0.91 | 0.03 → 0.14 | 16,526 / 16,526 ha (**3.48×**) | 2% (0%) | 0 m | 98% | 27 h late |
| Chelan Hills 2026 | +22° / 22° | +17° | **0.01** | 0.01 → 0.01 | 3,297 / 0 ha (0.00×: catching up) | 7% (1%) | 277 m | 57% | never (> 99 h) |
| Apple Acres 2025 | +43° / 30° | +56° | 0.56 | 0.26 → 0.36 | 5,679 / 5,099 ha (**3.88×**) | 9% (0%) | 1,148 m | 92% | 0.3 h late |

Per fire, the dominant component:
1. **Thompson: ignition.** The reported origin is on urban (FBFM 91) outside the first perimeter, and the replay's rule (nearest burnable cell inside the first perimeter with ≥ 500 connected burnable cells) picks a cell beside water and town whose 4-connected burnable region is 2,637 ha but holds only 7% of the first perimeter and 5% of the scar. The simulation fills that pocket (100% of its burned cells are in it; 2,637 ha by 105 h) and burns north, away from the observed scar to the east. This is the Dice 0.05. Counterfactual (seed 0, a scratch patch, not committed): igniting in the burnable region that holds most of the first perimeter, at its cell nearest the origin, lifts Dice at 28, 51 and 105 h from 0.075, 0.057, 0.040 to 0.549, 0.580, 0.292. The first perimeter is still far too small (45 vs 1,213 ha at 5.6 h), and the run then overshoots 3.7× by 105 h.
2. **Chelan Hills: rate under calm reanalysis weather.** Direction is fine (+22°; wind within 17° of the observed growth). The fire was discovered 00:29 PDT and mapped at 3,904 ha 12.7 h later, while Open-Meteo has 0.5–1.4 m/s 20-ft wind and RH 41–83% for the first 10 h at its grid point (231 m elevation, about 5 km WSW of the origin). The simulation, lit in TL3 litter next to town and water, burns 29 ha. It isn't a discovery-time error: lighting 7 h earlier gives 158 ha at the first perimeter. Its burnable region (3,764 ha) holds only 57% of the scar, so even later the run plateaus near 3,300 ha. The 0.01 growth ratio is the first perimeter alone; the real overnight run had winds the reanalysis doesn't show.
3. **Kartar: direction.** The observed first-day growth went WSW (258°) while the reanalysis wind pushed ESE (toward 112°): a 145° disagreement, and the simulation follows the wind. Then the observed fire stopped (6 held intervals) while the run grew 16,500 ha, 3.5× the final scar.
4. **Lake: direction and rate together, with a timing miss.** The first perimeter (1,892 ha only 2.2 h after discovery) is reached 13 h late. From 14.5 to 48 h the run grows 15,700 ha toward NNW (333°) while the real fire grew 1,750 ha toward SSE (152°) under a weak (1.8 m/s) westerly (blowing toward 90°): neither growth follows the wind, which shows the limit of bearings from the ignition cell for later, ring-shaped growth more than a wind miss. That is 4× too fast in the wrong direction while the real fire was still growing, so the 5% held rule doesn't catch it. Rotation doesn't rescue it (0.11), so the shape is wrong too. Most of the 4× overshoot happens in free intervals. Fuel and ignition aren't the cause (offset 0, NB 4%).
5. **Apple Acres: direction, then held overshoot.** The first 4.8 h are the right size (341 vs 365 ha) but 43° clockwise of the observed growth; the wind is 56° off it. Rotation lifts that interval's growth Dice from 0.19 to 0.40. After 11 h the real fire held at about 1,310 ha while the run added 5,700 ha, 5,100 ha of it beyond the observed fire (3.9× the scar).
6. **Airport: held overshoot, then direction.** Perimeter start, so Dice has a seed floor. Growth is about the right size while free (0.89); the run grows 6,400 ha beyond the observed fire (0.67×) in the 10 held intervals, and its free-interval growth runs 30–80° clockwise of the observed.

**Fuel (for N26):** NB cells are 2–9% of each fit scar and agriculture ≤ 1%. Most NB in the scars is urban and barren (Apple Acres: 7.8% barren). Cropland as fuel is not supported by the fit set. Pearl Hill (held-out, 3% agriculture in the scar, and the fire Cameron's cropland hypothesis came from) can't be used to choose it.

**Recommendation, in order:**
1. **Ignition-region rule** (new, small; not one of N23–N28): ignite in the burnable region that holds most of the first perimeter (or several cells across it), not just the nearest burnable cell with 500 neighbours. It fixes the Thompson pathology. It changes `replay.ignition_cell`, so the drift suite's Post replay may move and must be regenerated with a reason. Design it on the fit set only. Done as N29, opt-in (`--ignition region`); the default and the drift suite are unchanged (see "N29 findings").
2. **N24, hold after stop, as a scoring split first**: growth beyond the observed fire in held intervals is ≥ 0.5× the final scar on 4 of 6 fit fires (Airport 0.67×, Thompson 0.72×, Kartar 3.5×, Apple Acres 3.9×); Chelan Hills only catches up. Scoring free and held periods separately costs nothing and stops this from masking the other errors. A containment model is a later, riskier step.
3. **N23, better wind**: the first-interval wind disagrees with the observed growth by 145° (Kartar), 88° (Lake) and 56° (Apple Acres), and Chelan Hills' reanalysis night is calm. Direction is the largest free-burning error on 3–4 of 6 fires. This is the strongest physics case, but the data can't show that HRRR or stations would be right where Open-Meteo is wrong; test it on these fires.
4. **N25, wind ensembles**: cheap, but ±30° would not cover the 90–145° misses. Useful after N23 to express the remaining spread.
5. **N28 (FIRMS)**: Lake's 2.2 h first perimeter and Chelan Hills' overnight run are timing questions daily perimeters can't settle. Needs Cameron's key.
6. **N26**: not supported by the fit set (see Fuel). **N27 last**: rate errors point both ways (Lake 4× fast, Chelan Hills 100× slow, the others within 0.5–1.4× when free), so a global rate knob would trade one for another, as N2 found.

**Held-out, for the record only (nothing chosen from it):** all ten scored fires ran from cache (Valley has no scored perimeters). The same patterns show up: first-interval direction errors above 100° on Sites, Borel, Bridge and York; held overshoot ≥ 1× the scar on Post and Franklin; and the ignition region holds ≤ 18% of the first perimeter on Post (7%), Franklin (0% read at end of run; 57% at ignition, see N29) and Pearl Hill (18%, origin 6.4 km away). Table: `~/.cache/simfire/n22/holdout.md`.

**Limits:** centroid bearings are crude for ring-shaped later growth and for perimeter starts. The held rule (< 5% growth) misses fires that are only partly contained (Lake). Timing uses mapping times, which are upper bounds on arrival. Wind is the single Open-Meteo point the replay uses, not what the fire saw.

#### N29 findings (simfire-9c, 2026-12-10)
**Rule** (`replay.ignition_cell`, code `1bd955d`): with `start="origin"` and a first perimeter mapped ≤ 24 h after discovery, take the cell the old rule picks (the burnable cell inside the first perimeter nearest the reported origin whose region has ≥ 500 cells). If another region of ≥ 500 cells holds more of the first perimeter, move to that region's cell inside the perimeter nearest the origin. Ties keep the old cell, so a fire whose origin region already holds the most never moves. Burnable means rate of spread > 0 at ignition, after the spin-up, as the old rule saw it. Regions are 4-connected. Without a breach, the engine's spread reaches exactly the 4-connected burnable cells: a diagonal or knight step between burnable cells is open without a breach only when the cells it passes are open. The source comment above `replay.burnable_regions` points at `Simulation::travel`. `simfire diagnose` now takes the region at ignition too (`ReplayResult.ignition_region`), not at the end of the run as in N22. On the fit set that changes no number. On the held-out set it turns Franklin's 0% into 57%, so Franklin's N22 "0%" was the end-of-run artifact the N22 review suspected.

**Fit set, before/after** (3 seeds, 120 h, untuned, offline; before = `v3` a948481, after = the region rule; `--ignition nearest` on the new code reproduces "before" exactly in every interval of every seed). Raw output is in `~/.cache/simfire/n29-ignition/` (`before-fit.*`, `after-region-fit.*`, `after-nearest-fit.*`, `fit-before-after.md`).

| Fire | Ignition moved | First perimeter in the ignition region | Dice median | Free growth Dice median | First-interval growth Dice | Every interval identical |
|---|---|---|---|---|---|---|
| Lake 2024 | no | 55% | 0.366 | 0.034 | 0.034 | yes |
| Airport 2024 (perimeter start) | n/a | n/a | 0.669 | 0.216 | 0.527 | yes |
| **Thompson 2024** | **yes**, (133, 215) → (141, 192), 1.3 km from the origin | **7% → 59%** | **0.049 → 0.512** | 0.000 → 0.041 | 0.005 → 0.070 | no |
| Kartar 2026 | no | 98% | 0.457 | 0.031 | 0.041 | yes |
| Chelan Hills 2026 | no | 57% | 0.474 | 0.010 | 0.010 | yes |
| Apple Acres 2025 | no | 92% | 0.316 | 0.256 | 0.188 | yes |

Thompson's Dice at 28, 51 and 105 h goes from 0.075, 0.057, 0.040 to 0.549, 0.580, 0.292, the same as the N22 counterfactual. Its first perimeter is still far too small (45 vs 1,213 ha at 5.6 h), and the held excess grows from 1,103 to 4,082 ha (2.7× the scar): the fire now burns in the fuel the real one burned, and keeps burning after the real one stopped (N24). On the fit set one fire improves a lot and nothing else moves; that is one fire of evidence, so the rule ships opt-in (Cameron, 2026-12-10).

**Held-out, once, for the record only (nothing chosen from it).** Before = N22's `holdout.v2.json`; after = `after-region-holdout.*`.

| Fire | Ignition moved | First perimeter in region, before → after | Dice median, before → after |
|---|---|---|---|
| Pearl Hill 2026 | yes (origin 7.7 km away) | 18% → 65% | 0.144 → 0.620 |
| Post 2024 | yes | 7% → 21% | 0.471 → 0.341 |
| Bridge 2024 | yes, 2 cells | 46% → 46% | 0.552 → 0.299 |
| Sites, Franklin, Borel, Basin, York, Lower Sugarloaf | no | unchanged (Franklin 0% → 57%: the at-ignition fix above) | identical in every seed |
| Mountain 2024 (perimeter start) | n/a | n/a | identical |

The mean of the ten Dice medians goes from 0.479 to 0.489. The two losses share a pattern the fit set can't show: a small edge in perimeter share. On Post the first perimeter is split among many small regions (the largest holds 21%), and the old cell's fire breached the roads around its 276 ha region and ran with the real one to 5,235 ha by 33 h. On Bridge both regions round to 46%; the winner has a few cells more but is 1,660 ha against the old region's 38,853 ha. The rule treats region borders as hard walls and ignores region size. They were on Thompson (100% of its burned cells stayed in its pocket), but where flames breach them, a small edge in perimeter share isn't worth a move. A guard (e.g. move only when the new region holds a majority of the first perimeter, or a clear margin over the old one) would have kept Post and Bridge and moved Thompson and Pearl Hill. It was **not** adopted: it comes from held-out fires, and no fit fire tests it. Adopting it, or making either rule the default, needs new fit-set evidence (more fit fires with moved ignitions). Cameron chose to keep the old rule as the default meanwhile (2026-12-10).

**Drift (with `--ignition region`; not the default, so the drift reference is unchanged):** the Post fixture (`tests/data/replay_post_2024`, cropped) would move. On its cropped grid the old cell (101, 99) sits in a 276 ha region holding 7% of the 816 ha first perimeter; the rule moves it to (78, 138), a 433 ha region holding 21%. Dice at 5.0/7.4/22.1/33.5/43.4 h falls from 0.45/0.40/0.26/0.43/0.49 to 0.02/0.10/0.10/0.32/0.39, and simulated area at 43.4 h from 2,698 to 1,828 ha. The Apple Acres and procedural cases didn't move. The gallery bundles and the replay guide's tables use the default rule, so they stay as they are.

#### N23 findings (simfire-9c, 2026-12-10)
**Source, checked 2026-12-10.** Open-Meteo's Historical Forecast API (`historical-forecast-api.open-meteo.com/v1/forecast?models=gfs_hrrr`, no key) gives HRRR for all six variables the replay uses (temperature, RH, 10 m wind speed and direction, cloud cover, precipitation), plus gusts (not used). HRRR hours start 2018-01-01 00 UTC: probes on 2016-06 to 2017-12 came back all null, and 2018-01-01 has every value except the first hour's precipitation. Open-Meteo's docs list HRRR "Available Since 2018-01-01", 3 km, hourly, stitched from the first hours of each run, CONUS only. The PLAN's earlier "from 2014" was NOAA's own AWS archive. All 17 fit and held-out fires (2020–2026) came back with no gaps, so no fallback was needed: gaps raise and name the hours, and a pre-2018 request is refused before any network call. Terms: the same Open-Meteo CC BY 4.0 licence and non-commercial free tier as the archive API (600 calls/min, 10,000/day). The licence page lists NOAA NCEP data under NOAA's own disclaimer (public domain), so `NOTICE` and `ACKNOWLEDGMENTS.md` now credit HRRR too, since `tests/data/open_meteo_hrrr_post_2024-06-15.json` is a recorded HRRR response. HRRR's first-12 h wind at the origin is stronger than ERA5's on 16 of 17 fires (Pearl Hill equal; e.g. Post 5.7 → 9.1 m/s, Mountain 4.5 → 9.5, Basin 1.8 → 4.2 at 10 m), with RH within a few points except Chelan Hills (61 → 26%) and Kartar (42 → 31%).

**Fit set** (`simfire diagnose --set fit --seeds 3`, offline with a dead proxy, untuned, 120 h; ERA5 reproduces the N22 table exactly). Direction errors are simulated minus observed growth bearing, first scored interval; held excess is growth beyond the observed area after the real fire stopped, × final scar. Raw JSON, markdown and this table (`fit.compare.md`) are in `~/.cache/simfire/n23-hrrr/`.

| Fire | Dice median: ERA5 / HRRR / HRRR+terrain | Growth Dice, free median | First-interval direction error (°) | Free growth ratio | Held excess (× scar) |
|---|---|---|---|---|---|
| Lake 2024 | 0.366 / 0.258 / 0.279 | 0.034 / 0.007 / 0.007 | −112 / −120 / −124 | 4.02 / 6.12 / 5.76 | 0.23 / 0.48 / 0.40 |
| Airport 2024 | 0.669 / 0.603 / 0.610 | 0.216 / 0.116 / 0.156 | +37 / +36 / +38 | 0.89 / 1.12 / 1.06 | 0.67 / 0.74 / 1.02 |
| Thompson 2024 | 0.049 / 0.050 / 0.049 | 0.000 / 0.000 / 0.000 | −90 / −88 / −87 | 0.93 / 0.97 / 1.00 | 0.72 / 0.72 / 0.71 |
| Kartar 2026 | 0.457 / 0.378 / 0.390 | 0.031 / 0.038 / 0.038 | −109 / −110 / −108 | 1.42 / 2.50 / 2.41 | 3.48 / 3.12 / 3.21 |
| Chelan Hills 2026 | 0.474 / **0.571** / **0.571** | 0.010 / 0.079 / 0.078 | +22 / +17 / +18 | 0.01 / 0.05 / 0.05 | 0 / 0 / 0 |
| Apple Acres 2025 | 0.316 / 0.310 / 0.310 | 0.256 / 0.219 / 0.214 | +43 / +57 / +57 | 0.52 / 0.73 / 0.73 | 3.88 / 3.88 / 3.88 |
| **Mean (median abs. direction error)** | **0.388 / 0.362 / 0.368** | **0.091 / 0.076 / 0.082** | **66 / 72 / 72** | | |

HRRR doesn't fix direction anywhere it was wrong. Its first-interval wind is as far off the observed growth as ERA5's on Kartar (−135° vs −145°) and Lake (−103° vs −88°), and further off on Apple Acres (+82° vs +56°: HRRR blows from W–WNW, toward ESE, while the scar lies NNE). Its stronger winds speed up fires that were already too fast (Lake 4.0× → 6.1×, Kartar 1.4× → 2.5× free growth). The one gain is Chelan Hills, where HRRR's drier, windier night lifts the growth ratio from 0.01 to 0.05 (still 20× too slow) and Dice 0.47 → 0.57. Terrain downscaling on top of HRRR changes little (+0.006 mean Dice), as N3 found with ERA5.

**Held-out, once, for the record (nothing chosen from it):** mean per-fire Dice 0.479 (ERA5) / 0.466 (HRRR) / 0.475 (HRRR + terrain); free growth Dice 0.146 / 0.159 / 0.183; median absolute first-interval direction error 43° / 38° / 39°. Post 2024 is the one the item was meant for: HRRR's first-night gap wind lifts its growth Dice 0.07 → 0.24 (0.31 with terrain), but the run then overshoots (growth-phase area ratio 0.88 → 2.01) and its Dice median doesn't move (0.471 → 0.463). York improves (0.46 → 0.59); Sites, Basin and Borel get worse (faster). Table: `~/.cache/simfire/n23-hrrr/holdout.compare.md`.

**Recommendation:** keep ERA5 as the default. HRRR is worse on the fit set (4 of 6 fires, mean Dice −0.026), so it doesn't meet this item's own bar. Keep it as an opt-in for single-fire studies where a 3 km wind matters (gap and downslope winds, as on Post and Chelan Hills). The fit set's direction misses (Kartar, Lake, Apple Acres) are not explained by the wind at one point, from either model, so the next steps are N24 (score held periods apart) and N25 (wind ensembles), not more wind sources. A gridded HRRR field through the N3 solver (NOAA's AWS GRIB2 archive, multi-point initialization) and stations are untested. The default was not changed, so the drift suite was not regenerated. It wouldn't reach the suite through the weather anyway: `tests/drift_suite.py` reads each bundle's checked-in ERA5 `weather.json`. A default change would make `replay.run` refuse that weather (model check) until the bundles or configs were updated.

#### N24 findings (simfire-9c, 2026-12-11)
**Split** (code `b38f851`; [guide](guide/replay.md#free-and-held-perimeters)). The held rule is N22's (observed area < 5% over the largest earlier scored perimeter; the first is never held), now one function, `replay.held_flags`, which `simfire diagnose` calls too. Free phase = the perimeters before the first held one. Free-phase Dice = the median Dice over the free phase (per perimeter the median over seeds first). That is the same aggregation as the all-perimeter median and as N2's growth-phase Dice. The Dice at the last free perimeter is listed too, but it rests on one mapping time. Held overshoot = N22's held excess: simulated area added in held intervals beyond the larger of the run's start-of-interval area and the largest observed area so far, median over seeds, × last scored observed area.

**Free phase vs N2's growth phase:** different, so both stay. N2's `growth_phase` ends at the first perimeter reaching 90% of the largest observed area. It looks ahead to the final size, ends while Thompson and Kartar still grew (2 vs 3 and 3 vs 4 perimeters), and runs past Lake's and Airport's stalls (8 vs 3, 8 vs 2). They agree only on Chelan Hills and Apple Acres. `calibrate` is untouched, so its numbers can't move.

**Check:** with the shared rule, the new `diagnose.summarize` reproduces every stored N22, N23 and N29 per-fire summary exactly (held flags, held growth and excess, free counts, Dice medians), fit and held-out. Tables below are recomputed from those stored runs (3 seeds, 120 h, untuned, offline). Script and output: `~/.cache/simfire/n24/` (`recompute.py`, `tables.md`, `tables.json`). A fresh `simfire replay --set fit --seeds 3` on the new code (offline, `fit-end.*`) prints the same all-perimeter and free-phase Dice medians for every fire, and the same held overshoot on five. On Lake it gives 2,835.09 ha against diagnose's 2,834.91 ha: one cell at 48.1 h, where diagnose rebuilds the mask from arrival times at the perimeter hour and replay counts cells at the engine clock. That difference predates N24. `--score-until held` (`fit-held.*`) gives identical observations up to the end of each free phase, the same free-phase Dice and a shorter set run (6:21 vs 7:36 wall clock, the two runs side by side).

**Fit set, ERA5, nearest ignition (the defaults):**

| Fire | Scored | Free phase (to h) | Free / held | Dice median, all | **Free-phase Dice** | Dice at last free | Growth phase (N2): n / Dice | Held overshoot, ha (× last obs.) |
|---|---|---|---|---|---|---|---|---|
| Lake 2024 | 10 | 3 (48.1) | 7 / 3 | 0.366 | 0.389 | 0.471 | 8 / 0.376 | 2,835 (0.23×) |
| Airport 2024 (perimeter start) | 14 | 2 (11.3) | 4 / 10 | 0.669 | 0.769 | 0.741 | 8 / 0.703 | 6,418 (0.67×) |
| Thompson 2024 | 7 | 3 (51.0) | 3 / 4 | 0.049 | 0.057 | 0.057 | 2 / 0.040 | 1,103 (0.72×) |
| Kartar 2026 | 10 | 4 (68.6) | 4 / 6 | 0.457 | 0.416 | 0.612 | 3 / 0.365 | 16,526 (3.48×) |
| Chelan Hills 2026 | 6 | 1 (12.7) | 1 / 5 | 0.474 | **0.010** | 0.010 | 1 / 0.010 | 0 (0.00×) |
| Apple Acres 2025 | 5 | 2 (11.4) | 2 / 3 | 0.316 | 0.307 | 0.425 | 2 / 0.307 | 5,099 (3.88×) |
| **Mean** | | | | **0.388** | **0.325** | 0.386 | 0.300 | 1.50× |

**Conditions on the fit set, all-perimeter / free-phase Dice median** (N23's HRRR runs and N29's region runs):

| Fire | ERA5 (default) | HRRR | HRRR + terrain | ERA5, region ignition |
|---|---|---|---|---|
| Lake 2024 | 0.366 / 0.389 | 0.258 / 0.317 | 0.279 / 0.335 | 0.366 / 0.389 |
| Airport 2024 | 0.669 / 0.769 | 0.603 / 0.683 | 0.610 / 0.708 | 0.669 / 0.769 |
| Thompson 2024 | 0.049 / 0.057 | 0.050 / 0.056 | 0.049 / 0.055 | **0.512 / 0.549** |
| Kartar 2026 | 0.457 / 0.416 | 0.378 / 0.385 | 0.390 / 0.399 | 0.457 / 0.416 |
| Chelan Hills 2026 | 0.474 / 0.010 | 0.571 / 0.079 | 0.571 / 0.078 | 0.474 / 0.010 |
| Apple Acres 2025 | 0.316 / 0.307 | 0.310 / 0.291 | 0.310 / 0.292 | 0.316 / 0.307 |
| **Mean** | **0.388 / 0.325** | **0.362 / 0.302** | **0.368 / 0.311** | **0.466 / 0.407** |

Held overshoot (× last observed area), same order: Lake 0.23 / 0.48 / 0.40 / 0.23; Airport 0.67 / 0.74 / 1.02 / 0.67; Thompson 0.72 / 0.72 / 0.71 / **2.66**; Kartar 3.48 / 3.12 / 3.21 / 3.48; Chelan Hills 0 in all four; Apple Acres 3.88 in all four.

What it says:
1. **HRRR doesn't look better once held overshoot is excluded.** Its free-phase Dice is worse than ERA5's on 5 of 6 fit fires (Thompson by 0.001) and better only on Chelan Hills (0.010 → 0.079). The mean drops 0.325 → 0.302 (0.311 with terrain), the same verdict as N23. HRRR's misses are in the free phase: direction and too-fast growth (Lake, Kartar), not overshoot after containment.
2. **The region rule looks better on the fit set, and by more.** Free-phase mean 0.325 → 0.407, all from Thompson (0.057 → 0.549). The cost N29 saw, Thompson's held excess growing to 2.7× the scar, lies entirely in held intervals, so the split puts it under held overshoot. It is still one fire of evidence, and the held-out record below cuts the other way, so this alone doesn't argue for a default change.
3. **All-perimeter Dice flatters slow runs, not only fast ones.** The fit mean *falls* from 0.388 to 0.325 when held perimeters are left out. Chelan Hills' 0.47 is a run catching up with a fire that had stopped: its only free perimeter scores 0.01. Kartar and Apple Acres also score lower on their free phase than overall. Held perimeters reward catching up as much as they punish overshoot, so the all-perimeter number mixes both.
4. **Held overshoot is concentrated:** Kartar (3.5×) and Apple Acres (3.9×) carry most of it. Their free-phase Dice (0.42, 0.31) is close to their all-perimeter Dice, so most of their error is free-burning (direction, N22), and a containment model alone would leave their free-phase scores as they are.

**Held-out, once, for the record only (nothing chosen from it).** Mean all-perimeter / free-phase Dice: ERA5 0.479 / 0.435, HRRR 0.466 / 0.442, HRRR + terrain 0.475 / 0.449, region ignition 0.489 / 0.418. HRRR's small free-phase gain is York (0.336 → 0.601) and Post (0.478 → 0.541). The region rule's all-perimeter gain hides a free-phase loss: Pearl Hill rises 0.144 → 0.620 overall but falls 0.196 → 0.095 in its free phase (2 of 10 perimeters), so the gain is a run catching up after the real fire stopped; Post falls 0.478 → 0.266 and Bridge rises 0.105 → 0.249. Per-fire ERA5 split: free phase / free / held perimeters and held overshoot are Post 5/5/2, 1.50×; Sites 5/5/7, 0.61×; Franklin 4/4/6, 1.11×; Mountain 2/2/8, 0.44×; Borel 3/8/5, 0.47×; Bridge 5/7/8, 0.69× (free-phase Dice 0.105: it runs on day 1, not day 3); Basin 6/6/1, 0.97×; York 3/3/1, 0; Lower Sugarloaf 2/4/2, 0; Pearl Hill 2/2/8, 0. Tables: `~/.cache/simfire/n24/tables.md`.

**Limits and surprises.** The free phase can be very short because the rule doesn't look at elapsed time. Airport's ends at 11.3 h because a second perimeter 0.2 h later has the same area, so only 2 of its 4 free perimeters (14 scored) count. Lake's ends at 48 h on a 5 h stall, before 4 more free perimeters; Borel's covers 3 of its 8 free perimeters. A minimum interval length, or a growth rate per hour, would fix that, but it would change N22's held counts, so it is left for whoever takes N30. As in N22, the rule misses partial containment (Lake grows slowly but > 5% while the run quadruples). The free-phase Dice still has the perimeter-start floor (Airport, Mountain).

#### N28 findings (simfire-9c, 2026-12-11)
**Source, checked 2026-12-11.** NASA FIRMS area API, `api/area/csv/<MAP_KEY>/<SOURCE>/<w,s,e,n>/<DAY_RANGE>/<DATE>`. DAY_RANGE is 1–5 (the API page says so; the PLAN's "1–10" was wrong), and a request covers DATE through DATE + range − 1 (checked: range 2 from 2024-07-06 returned rows for Jul 6 and 7 only). FIRMS's `data_availability` list, read the same day: standard (`_SP`) VIIRS for Suomi NPP from 2012-01-20, NOAA-20 from 2018-04-01 and NOAA-21 from 2023-03-01, all to 2026-08-31; NRT after that (NOAA-21 NRT from 2024-01-17). So every fit and held-out fire (2023-07 to 2026-07) has standard data from all three satellites, and no NRT was used. Key status: 5,000 transactions per 10 minutes. All 16 scored fires took 96 requests (6 a fire: 3 satellites × two runs of ≤ 5 days). An invalid source comes back as HTTP 400 with a one-line text body. Licence: NASA data, openly shared without restriction. The acknowledgment (FIRMS, part of NASA's LANCE and ESDIS) and Schroeder et al. (2014) for the VIIRS 375 m product are now in `NOTICE` and `ACKNOWLEDGMENTS.md`. NASA's Earthdata citation pages refused automated fetches (HTTP 403), so the wording follows FIRMS's standard acknowledgment as quoted by other sites; Cameron may want to check it against https://www.earthdata.nasa.gov/data/tools/firms before anything is published.

**Build** (code `8ce279e`; [guide](guide/replay.md#satellite-detections-nasa-firms)). `simfire.data.firms`: the key comes from `SIMFIRE_FIRMS_KEY` or `firms_map_key` in `~/.config/simfire/config.toml`, and every error, retry and `httpx` log line shows `<MAP_KEY>` instead. Exceptions are raised outside the `except` block, so no URL rides along in a chained exception. Detections are cached per (source, frame, UTC day) as FIRMS's own CSV rows; names and contents never hold the key. Filter: drop `confidence == l` (daytime sun glint or a weak < 15 K anomaly) and standard rows whose `type` isn't 0 (vegetation fire). The arrival map marks each 30 m cell with the earliest detection whose scan × track footprint covers its centre. `simfire firms --set <set>` fetches a set. `simfire diagnose --firms` (opt-in) adds, per run: Dice of the simulated burned area against the cumulative footprint at each overpass (raw and clipped to the final perimeter); the bearing of new detections against the simulated growth per overpass window (passes < 3 h apart); and per-cell timing (simulated arrival minus first detection, median and IQR, over cells both reached; cells detected before ignition or seeded at ignition are left out). Detections apart from the final perimeter are counted, not masked. Default outputs and the drift suite don't read FIRMS. `replay.run` was left alone: diagnose already has the arrival grid, and a replay hook would duplicate it.

**What VIIRS can see.** Passes come in two windows a day, 00:45–03:30 and 11:20–14:05 local solar time, with 3–6 passes in each. That leaves gaps of about 8 h (morning) and 11 h (afternoon and evening, the main burning period) with nothing seen. So it isn't the hourly view the item hoped for: it gives two snapshots a day, each with a direction and an area. The footprint covers 95% of Lake's final perimeter, 93% Airport, 89% Thompson, 68% Kartar, 62% Apple Acres and 43% Chelan Hills. Grass that burned out between passes is never seen, so detected area is a lower bound on the burned area and many cells have no detection time. Observations only (no simulation; `~/.cache/simfire/n28/timeline-fit.md`):

| Fire | Discovery (local solar) | First kept detection, h after discovery | Footprint covers scar | Detections apart from the final perimeter | First FIRMS window: growth bearing, ha in scar | Perimeter-based first interval bearing (N22) |
|---|---|---|---|---|---|---|
| Lake 2024 | 14:47 | 10.0 | 95% | 49 of 4,122 | 275° (W), 5,728 ha by 12.1 h | 273° |
| Airport 2024 (perimeter start, 10.3 h after discovery) | 12:10 | 0.2 | 93% | **236 of 2,069** (another fire in the frame, from 0.6 h) | 236° (contaminated) | 153° |
| Thompson 2024 | 09:45 | 2.3 | 89% | 4 of 298 | 84° (E), 740 ha by 4.0 h | 80° |
| Kartar 2026 | 18:05 | 6.7 | 68% | 1 of 508 | 265° (W), 1,502 ha by 8.7 h | 258° |
| Chelan Hills 2026 | 23:29 | 11.9 | 43% | 1 of 226 | 70° (ENE), 1,234 ha by 14.4 h | 50° |
| Apple Acres 2025 | 14:28 | 10.5 | 62% | 0 of 241 | 24° (NNE), 653 ha by 13.0 h | 17° |

Where the first window is clean, its bearing agrees with the perimeter-based bearing within 2–20°. On the five fires without a second fire in the frame, FIRMS confirms the observed growth directions N22 used.

**Fit set against FIRMS** (`simfire diagnose --set fit --seeds 3 --firms`, untuned, 120 h, offline behind a dead proxy). Dice is against the footprint clipped to the final perimeter, median over overpasses. Timing is simulated minus first detection over cells inside the final perimeter, in hours, median [IQR]; positive means the simulation is late. The window direction error is the median absolute error over overpass windows. Raw JSON and markdown: `~/.cache/simfire/n28/fit-{era5,hrrr,region}.*`; this table: `fit-tables.md`.

| Fire | Windows | Dice in scar: ERA5 / HRRR / region | Timing in scar, h: ERA5 / HRRR / region | Detected cells never reached (ERA5) | Window direction error: ERA5 / HRRR / region | First window direction error: ERA5 / HRRR |
|---|---|---|---|---|---|---|
| Lake 2024 | 8 | 0.42 / 0.40 / 0.42 | +9.2 [−0.6, +23.6] / +0.8 [−10.1, +4.1] / = ERA5 | 11% | 103° / **26°** / 103° | +68° / +9° |
| Airport 2024 | 6 | 0.63 / 0.63 / 0.63 | +5.9 [+2.1, +12.6] / +2.7 [−0.5, +8.2] / = | 38% | 58° / 44° / 58° | −45° / −44° (contaminated) |
| Thompson 2024 | 5 | 0.06 / 0.06 / **0.44** | +8.7 [+7.5, +10.5] / +8.5 / +16.1 [+7.1, +24.3] | 94% (region: 30%) | 102° / 97° / **12°** | −95° / −95° (region −24°) |
| Kartar 2026 | 9 | 0.36 / 0.30 / 0.36 | +35.8 [+16.0, +46.6] / +26.4 [+7.3, +37.1] / = | 1% | 127° / 95° / 127° | −133° / −121° |
| Chelan Hills 2026 | 4 | 0.39 / 0.46 / 0.39 | +22.8 [+8.2, +30.7] / +4.7 [+2.9, +6.1] / = | 29% | 41° / 29° / 41° | +2° / −2° |
| Apple Acres 2025 | 4 | 0.32 / 0.29 / 0.32 | +8.8 [+3.3, +12.2] / +4.5 [−0.1, +8.5] / = | 11% | 7° / 18° / 7° | +25° / +18° |
| **Mean** | | **0.36 / 0.36 / 0.43** | ERA5 late on all six | | **73° / 52° / 58°** | |

**Answers.**
1. **When and where the fit fires grew.** *Lake:* VIIRS can't time the 2.2 h, 1,892 ha first perimeter: discovery was at 14:47 local solar, and the first pass came 10 h later (00:46). By then the footprint already covered 4,169 ha of the scar, 4–5 km west (278°) of the origin. Growth stayed west through the first day (262–293°) and turned SSE (135–151°) from the second night (23 h) to 95 h. *Chelan Hills:* the three satellites passed over the first night 2–4 h after discovery, and every pass came back empty (not even a low-confidence pixel). ERA5 has 53–77% cloud then and HRRR 98%, so those passes were most likely clouded out. At the first clear pass, 11:21 local solar (11.9 h), the active front was already 4.1 km ENE (69°) of the origin, and 57% of the 3,985 ha scar was never hot at any pass. So most of the growth came before late morning, but FIRMS can't say whether it was overnight or after dawn: clouds hid the night passes, and no satellite passes between 03:30 and 11:20. *Apple Acres:* the run was NNE, 24° in the first window, then 10°, then 357°, matching the perimeter bearing (17°). New detections stopped after 36.6 h, while the perimeters call the fire held from 11.4 h. The day-2 detections are inside the mapped perimeter, burning on in the interior.
2. **Does the half-day view change N22/N23/N24?**
   - *Lake:* the direction miss isn't at the start. ERA5's first window is 68° off; in the second the simulation catches up to the west (−3°). From the second night on it runs NNW while the real fire ran SSE (124–175° off in 4 windows). N22's −112° first-interval error was really a timing miss: 33 simulated ha at 2.2 h.
   - *Kartar:* the miss is at the start. Detections go W (265°) in the first 9 h while the run goes ESE (−133°). It closes only when the real fire turns east on day 3 (+8° to +41°), after most of the growth.
   - *Apple Acres:* only the first window is off (+25°); later ones are within 7°.
   - *Thompson:* off by 95–127° in every window under the nearest rule, 6–24° under the region rule. FIRMS backs N29's fix independently of the perimeters.
   - **HRRR (changes the N23 reading):** HRRR's direction is closer to FIRMS than ERA5's on 5 of 6 fires (Thompson by only 5°; Apple Acres worse, 7° → 18°), and the mean window error drops 73° → 52°. Lake is the big one: 103° → 26°, with the right west run on night 1 (+9°) and the SSE turn on days 3–4 (+24°, +2°). HRRR's timing is also closer on all six (Thompson barely; Chelan Hills +22.8 → +4.7 h). Its worse perimeter Dice on Lake (N23: 0.366 → 0.258) is rate: about 14,000 simulated ha a window against 900–3,500 detected. It is not direction. It is also the price of being earlier: on 4 of 6 fires HRRR runs reach 19–76% more cells that VIIRS never saw. So "HRRR doesn't help" holds for Dice, but its direction is better and its rate is too fast. That points at N27 (rate) and N25 rather than back at the wind source. Dice in scar doesn't separate the conditions (0.36 / 0.36), except Thompson under the region rule (0.06 → 0.44).
   - *The simulation is late against FIRMS on every fit fire under ERA5* (median +6 to +36 h inside the scar), including Lake, which N22 called 4× too fast. Lake is late on night 1 and too big later in the wrong direction. First detection is mostly an upper bound on arrival, so true lateness is at least this large, give or take the about 375 m a footprint reaches ahead of the fire.
3. **Good enough to calibrate against (N27)?** For **direction**, yes: two bearings a day per fire that agree with the perimeters where both exist, add the windows between perimeters, and separate a start miss (Kartar) from a later one (Lake). For **timing**, only coarsely: the IQRs are 3–30 h wide, and timing should be read next to the count of cells only the simulation reached, since a faster run is "less late" partly because it overshoots. For **rate or area**, no: the footprint covers 43–95% of the scar and inflates what it covers. Before any of it is used: other fires in the frame must be handled (Airport's 236 detections), and the cloud-hidden windows must be told apart from no growth (Chelan Hills night 1; FIRMS lists detections, not passes, so that needs the overpass schedule or a cloud mask). GOES (FIRMS has `GOES_NRT` from 2022-08, 2 km) could fill the 8–11 h gaps but wasn't tried.

**Held-out, once, for the record only (nothing chosen from it):** ERA5, the default, 3 seeds (`~/.cache/simfire/n28/holdout-era5.*`, `holdout-tables.md`, `timeline-holdout.md`). The footprint covers 21–100% of the final perimeter: Pearl Hill 21%, York 34% and Lower Sugarloaf 41% are poorly seen, and Pearl Hill's 103 detections are never reached by the run. Basin and Lower Sugarloaf have detections 8 and 6 h before the reported discovery. Dice in scar averages 0.40 (Pearl Hill 0.00 to Mountain 0.66), and the mean window direction error is 51° (Post 10° to Sites 126°). Timing in scar: late on 7 of the 9 fires that have one (median +8.5 to +44.9 h), early on Sites (−7.6 h) and Bridge (−13.4 h). That matches the README's note that Bridge runs two days early. Nothing was chosen from these numbers.

**Limits.** Footprints are axis-aligned rectangles, scan × track around the pixel centre. The real pixel is rotated by the orbit (about 10°) and overlaps its neighbours, so a cell's first time can be one pass early or late at a footprint edge. Overpass windows from different satellites are pooled. Bearings are from the ignition cell, which is crude for ring-shaped later growth (N22 limit). The raw (unclipped) Dice is in the JSON but not used for conclusions, because the footprint overshoots the scar.

#### N27 findings (simfire-9c, 2026-12-11)
**Procedure** (`simfire refit`, code `9a807e3` and `11d53e5`; [guide](guide/replay.md#calibration-knobs-and-simfire-refit)). Fit set only, 3 ember seeds, offline behind a dead proxy, 12 worker processes. Objective: mean over fires of the free-phase Dice (N24). Runs stop after the free phase (`score_until="held"`), so held overshoot is never fitted. Rate (free-phase area ratio at the last free perimeter, geometric mean over fires) and direction (median absolute growth-centroid bearing error over free-phase intervals, mean over fires) are reported, not fitted. Conditions: `era5`, `hrrr`. Models: `global` searches `wind_factor` (0.5–1.2), `ros_all` (a spread multiplier for every fuel, 0.35–2) and `ember_rate` (0, 0.005, 0.01). `group` adds one multiplier each for GR, GS, SH and timber (TU + TL), each 0.5–2. Slash is not searched (0% of every fit scar). TL is tied to TU because only Thompson has more than 3% TL. `rh_offset` is not searched (N2 found nothing). Coordinate search, 2 passes, ties keep the current value. Then leave one fire out: all four searches and the choice among them rerun on five fires, and the sixth is scored with what they chose. That took 7,131 free-phase replays in 2.6 h. A fuel spin-up is resumed instead of recomputed (exact: tested on the Post fixture and checked against stored full runs of three fit fires). Output: `~/.cache/simfire/n27/` (`report.md`, `report.json`, `runs/`, logs). Cache provenance (review of `9fe5239`): the reported runs were keyed by fire, weather, knobs and seed only. That cache, now kept as `runs-v0/`, holds 7,257 files. The 126 beyond the 7,131 are 36 from a timing check (12:19–12:21; code identical in engine and replay to `b515044`/`9a807e3`) and 90 from a first fit job on `9a807e3`, killed before the spin-up resume landed. The restarted job counted only its own runs. A sample was rerun on committed `9fe5239` and compared field by field with the stored run: 390 runs (all 126 early files, plus 264 drawn from 24 strata: 6 fires × 2 weathers × search and leave-one-fire-out). All 390 were identical and none differed, so the numbers above stand without a full rerun. Run files are now keyed by the code version (package version plus a hash of the Python sources and `_core`) and the full settings (fire-set entry, the whole `ReplayConfig` including `max_hours`, `score_until`, ignition and spin-up). They are written atomically, and a later stage refuses a report made with other seeds or procedure.

**Engine knob.** `SimConfig::ros_adjustment` (per fuel model number, 1 everywhere by default; see `crates/simfire-core/src/engine.rs`) multiplies the surface head rate after Rothermel, as the wet-line factor does. Everything downstream of the surface rate follows it: intensity and flame length (so breaching and spotting), whether a cell torches, the crown fraction burned and the torching rate. Only the active crown rate itself is not scaled. Fuel numbers not in the fuel table are refused. The Python binding takes `ros_adjustment={fuel: factor}`. `ReplayConfig.ros_factor` maps fuel groups onto it. The wasm build keeps the default. The default multiplies by exactly 1.0. `behave_parity.rs` and the drift suite pass unchanged, and new tests pin bit-identity and the direction of a factor.

**Check.** The untuned runs reproduce N24 exactly: fit free-phase Dice 0.325 (ERA5) and 0.302 (HRRR). The diagnose stage reproduces N28's FIRMS window errors (73° / 52°), and the held-out ERA5 run reproduces N24's 0.479 / 0.435.

**Fit set, in-sample** (free phase; seed range = the objective from each seed alone):

| Setting | Knobs | Free-phase Dice (seed range) | Area ratio | Direction (°) |
|---|---|---|---|---|
| ERA5, untuned (default) | – | 0.325 (0.324–0.325) | 0.52 | 67 |
| HRRR, untuned | – | 0.302 (0.296–0.302) | 0.97 | 65 |
| ERA5 / global | wind ×1.2, ember 0 | 0.331 (0.331–0.331) | 0.62 | 68 |
| ERA5 / group | wind ×1.2, GR ×2, timber ×0.5 | 0.353 (0.348–0.353) | 0.81 | 67 |
| HRRR / global | wind ×0.7, ember 0 | 0.317 (0.317–0.317) | 0.70 | 67 |
| **HRRR / group (selected)** | wind ×0.7, GR ×2, GS ×1.4, SH ×0.7, timber ×1.4 | **0.367** (0.366–0.367) | 1.23 | 66 |

**Leave one fire out** (each fire scored with knobs fitted on the other five; "selected" also picks the weather and model on those five):

| Setting | LOFO free-phase Dice | Area ratio | Direction (°) | In-sample | Untuned ERA5 |
|---|---|---|---|---|---|
| ERA5 / global | 0.315 | 0.66 | 69 | 0.331 | 0.325 |
| ERA5 / group | 0.254 | 0.47 | 75 | 0.353 | 0.325 |
| HRRR / global | 0.300 | 0.80 | 71 | 0.317 | 0.325 |
| HRRR / group | 0.314 | 1.35 | 65 | 0.367 | 0.325 |
| **selected** | **0.256** | 0.70 | 74 | 0.367 | 0.325 |

Seed ranges in LOFO are ≤ 0.003. Per fire, free-phase Dice: untuned ERA5 → each setting fitted without that fire:

| Left out | Untuned ERA5 | Untuned HRRR | ERA5 / global | ERA5 / group | HRRR / global | HRRR / group | Chosen without it |
|---|---|---|---|---|---|---|---|
| Lake 2024 | 0.389 | 0.317 | 0.306 | 0.219 | 0.345 | 0.247 | HRRR / group: wind ×1.2, all ×1.4, GR ×1.4, GS ×2, SH ×0.5, timber ×1.4, ember 0 |
| Airport 2024 | 0.769 | 0.683 | 0.773 | 0.770 | 0.697 | 0.757 | HRRR / group: wind ×0.7, all ×1.4, GR ×1.4, SH ×0.5 |
| Thompson 2024 | 0.057 | 0.056 | 0.054 | 0.056 | 0.049 | 0.043 | HRRR / group (= the full-set knobs) |
| Kartar 2026 | 0.416 | 0.385 | 0.416 | 0.346 | 0.397 | 0.358 | HRRR / group: wind ×0.7, GR ×2, GS ×2, SH ×0.7, timber ×1.4, ember 0 |
| Chelan Hills 2026 | 0.010 | 0.079 | 0.012 | 0.007 | 0.053 | 0.109 | ERA5 / group: wind ×1.2, GR ×2, GS ×0.7, timber ×0.5 |
| Apple Acres 2025 | 0.307 | 0.291 | 0.332 | 0.125 | 0.258 | 0.371 | ERA5 / group: GR ×0.5, GS ×2, SH ×0.5, timber ×2, ember 0.01 |

**Fit set, full replays to 120 h** (`--stage diagnose`, with FIRMS; untuned ERA5 / untuned HRRR / selected). Means: all-perimeter Dice 0.388 / 0.362 / 0.372; free-phase Dice 0.325 / 0.302 / 0.367; free area ratio 0.52 / 0.97 / 1.23; FIRMS window direction error 73° / 52° / 62°; simulated minus first detection in the scar +15.2 / +7.9 / +5.5 h. Per fire, free area ratio: Lake 2.58 / 4.64 / 2.87, Airport 1.31 / 1.88 / 1.40, Thompson 0.93 / 0.97 / 1.56, Kartar 1.48 / 2.61 / **4.22**, Chelan Hills 0.01 / 0.05 / 0.09, Apple Acres 0.56 / 0.78 / 1.40. The share of reached scar cells VIIRS never saw hardly moves (22% / 25% / 24%), because it mostly measures VIIRS's coverage of the scar. Table: `~/.cache/simfire/n27/report.md`.

**Held-out, once, for the record (nothing chosen from it)** (untuned ERA5 → selected, 3 seeds, 120 h):

| Fire | Dice all | Free-phase Dice | Free area ratio | FIRMS window dir. (°) |
|---|---|---|---|---|
| Post 2024 | 0.471 → **0.035** | 0.478 → 0.042 | 1.90 → 0.04 | 10 → 30 |
| Sites 2024 | 0.372 → 0.375 | 0.404 → 0.389 | 3.43 → 3.50 | 126 → 120 |
| Franklin 2024 | 0.570 → 0.596 | 0.651 → 0.711 | 1.58 → 1.88 | 63 → 91 |
| Mountain 2024 | 0.734 → 0.714 | 0.747 → 0.726 | 1.16 → 1.37 | 69 → 40 |
| Borel 2024 | 0.511 → 0.454 | 0.427 → 0.360 | 2.49 → 3.51 | 25 → 18 |
| Bridge 2024 | 0.552 → 0.565 | 0.105 → 0.109 | 1.18 → 1.13 | 19 → 31 |
| Basin 2024 | 0.463 → 0.363 | 0.481 → 0.364 | 3.17 → 5.89 | 69 → 33 |
| York 2023 | 0.462 → 0.532 | 0.336 → 0.545 | 0.76 → 2.67 | 43 → 52 |
| Lower Sugarloaf 2025 | 0.515 → 0.440 | 0.524 → 0.477 | 0.60 → 1.01 | 37 → 83 |
| Pearl Hill 2026 | 0.144 → 0.143 | 0.196 → 0.204 | 0.27 → 0.33 | 46 → 48 |
| **Mean** (area: geometric) | **0.479 → 0.422** | **0.435 → 0.393** | 1.30 → 1.23 | 51 → 55 |

What it says:
1. **No knob setting is supported.** The in-sample gain (+0.042) is smaller than the out-of-sample loss. Every searched setting scores below the untuned model when it is fitted without the fire it is scored on. The best is ERA5 / global at 0.315 vs 0.325. Choosing among the four searches makes it worse (0.256), because the choice follows whichever fire is most sensitive. The held-out set agrees (−0.057 all-perimeter, −0.042 free phase). As in N2, the defaults stay.
2. **Each group multiplier is set by one fire.** Grass ×2 comes from Apple Acres (81% GR in its scar): with it, ERA5 / group lifts Apple Acres 0.307 → 0.464. Without it, the grass multiplier flips to ×0.5, and Apple Acres scores 0.125 with those knobs. HRRR / group's in-sample lead is mostly Chelan Hills (0.010 → 0.147 with every fuel faster). With Chelan Hills left out, the choice goes to ERA5. Timber ×0.5 (ERA5) and ×1.4 (HRRR) both rest on Thompson, whose free phase is ruled by its ignition pocket (N22, N29), not by rate. Knobs at the grid edge (wind ×1.2 under ERA5, GR ×2) are fits to single fires, not missing grid range.
3. **The hypothesis (HRRR direction + a rate correction) does not hold up out of sample.** HRRR with a wind reduction alone (×0.7 on the full set; ×0.5–0.7, three times with every fuel ×1.4, across the folds) improves on untuned HRRR in sample (0.302 → 0.317) but not on untuned ERA5, and its LOFO score is 0.300. The rate errors point both ways (N22): slowing the fast fires (Lake, Kartar) also slows the slow ones (Chelan Hills, Apple Acres), and the group knobs can't separate them, because the fires that are too fast and too slow burn in the same fuels (mixed GR, GS and SH on Lake, Airport, Kartar and Chelan Hills alike). Rate is a per-fire weather problem (Chelan Hills' calm reanalysis night, Lake's and Kartar's direction), not a per-fuel one.
4. **Direction doesn't respond to these knobs.** The fit-set free-phase direction error stays at 65–68° in every setting. FIRMS confirms HRRR's better direction (73° → 52° mean window error). The fitted setting gives part of it back (62°).
5. **Barriers make the response non-smooth.** On held-out Post, the fitted run never leaves its 276 ha ignition region (276 ha from 22 h to 118 h), while the untuned one breaches the roads around it and runs with the real fire (Dice 0.471 → 0.035). Breaching depends on flame length (wind ×0.7, SH ×0.7), so a small change in a global knob can flip a whole fire. N29's Post loss had the same cause.
6. **Seed noise is not the limit.** The objective's spread over seeds is ≤ 0.006 in every setting. Ember spotting barely changes these fires: `ember_rate` 0 beats the default by 0.001 (ERA5) and 0.002 (HRRR) in the global searches. The uncertainty is fire to fire: with six fit fires, a knob that helps one fire and hurts the others can win in sample.

**Knobs:** `wind_factor` moved (×1.2 ERA5, ×0.7 HRRR) and doesn't generalize. `ros_all` never moved on the full set, but moved to ×1.4 in seven of the 24 fold searches. The group multipliers moved to grid edges and flip between folds. `ember_rate` 0 wins by ≤ 0.002. `rh_offset` was not searched. **Recommendation:** keep every default (ERA5, no multipliers, the engine's ember rate). `ros_factor` and `simfire refit` stay opt-in, for when there are enough fit fires per fuel group (several per group, not one) to fit a fuel multiplier. Before more global calibration, the fit set needs to grow (Decision 3), and the per-fire errors (ignition, wind at the fire, containment) need fixing first. N25 (wind ensembles) and N30 (containment) remain the next steps.

**Limits.** The grids are coarse (about ×1.4 steps), and coordinate search finds a local optimum. A finer grid would raise the in-sample number further but not the LOFO one. The direction metric is the centroid bearing from the ignition cell (N22 limit). The diagnose table's per-fire direction column counts every interval not held, including ones after the free phase, so it can differ from the fit tables' free-phase direction (Lake under HRRR: 39° vs 120°).

#### N25 findings (simfire-9c, 2026-12-11)
**Procedure** (`simfire ensemble-fit`, code `ef04a93`; every run's cache key carries code version `3.0.0-alpha.1+615c642ba0ed5e21`, the same in all four stages; [guide](guide/replay.md#wind-uncertainty-ensembles)). Fit set only, offline behind a dead proxy, 7 worker processes at `nice 10` (another session was running jobs). Each member adds a constant offset N(0, sd) to every hour's wind direction and multiplies every hour's speed by exp(N(0, σ)), with ember seed = member index. **Why constant:** the misses N22 and N28 found last a burning period or longer (Kartar's reanalysis wind blew the wrong way for the whole first day), and an error that changes every hour mostly averages out over a run. An AR(1) series is the option (`--wind-corr-hours`), checked below. Members 0–23 draw the same normals at every spread (common random numbers), so neighbouring spreads are compared on paired draws. Runs stop after the free phase (N24). **Scores:** per fire, pooled over its free-phase perimeters, on the burnable cells of the grid (fuel models with any load; urban, water, agriculture, barren and snow out) minus the cells the run started from. Brier skill = 1 − BS(ensemble) / BS(plain ERA5 replay, seed 0, as a 0/1 forecast), the current default output, for both weather conditions. The objective is its mean over the six fires. Dice (of the p ≥ 0.5 footprint and of the plain run) is over the whole grid, as replay Dice always is. **Grid:** direction sd 0, 15, 30, 45°; speed log-sd 0, 0.2, 0.35; ERA5 and HRRR; 24 members; 3,468 runs in 94 min. Ties would have gone to ERA5 and the smaller spread. Outputs are in `~/.cache/simfire/n25/` (`report.md`, `report.json`, `runs/` (55 MB), `study.log`). The out-of-grid and blur checks are `edge.*` and `blur*.*`, with their scripts.

**Fit set, in-sample** (mean over fires, median in brackets; "own" = against the same weather's plain run; the full 24-row grid is in `report.md`):

| Setting (dir sd ° / speed log-sd) | Brier skill vs plain ERA5 | vs own plain run | AUC (plain ERA5 0.653) | Dice p ≥ 0.5 (plain ERA5 0.325) |
|---|---|---|---|---|
| ERA5 0 / 0 (ember seeds only) | +0.004 (+0.000) | +0.004 | 0.664 | 0.324 |
| ERA5 0 / 0.35 | +0.057 (+0.053) | +0.057 | 0.715 | 0.332 |
| ERA5 15 / 0.2 | +0.065 (+0.076) | +0.065 | 0.707 | 0.336 |
| ERA5 30 / 0 | +0.059 (+0.061) | +0.059 | 0.699 | 0.324 |
| ERA5 30 / 0.35 | +0.086 (+0.067) | +0.086 | 0.749 | 0.334 |
| ERA5 45 / 0 | +0.069 (+0.049) | +0.069 | 0.709 | 0.322 |
| ERA5 45 / 0.2 | +0.090 (+0.064) | +0.090 | 0.750 | 0.333 |
| **ERA5 45 / 0.35 (chosen)** | **+0.099 (+0.057)** | +0.099 | **0.769** | **0.329** |
| HRRR 0 / 0 | −0.335 (−0.339) | +0.002 | 0.698 | 0.300 |
| HRRR 45 / 0.35 (HRRR's best) | −0.112 (−0.012) | +0.158 | 0.786 | 0.301 |

ERA5 skill rises with both spreads. HRRR is below plain ERA5 at every spread, because its plain run's Brier score is a third worse (the too-fast rate of N27). Against its own plain run, though, HRRR's ensemble gains more (+0.158). **Beyond the grid** (ERA5, the same 24 members, checked after the main study and not part of the choice): 0 / 0.5 +0.052, 45 / 0.5 +0.094, 60 / 0.2 +0.093, 60 / 0.35 +0.101, 60 / 0.5 +0.099, 90 / 0.2 +0.090, 90 / 0.35 +0.096, 90 / 0.5 +0.095. The surface is flat from 45° on, so the grid edge didn't cap the choice.

**Leave one fire out:** every fold chose ERA5 45 / 0.35, so the LOFO scores equal the in-sample ones: Brier skill +0.099, AUC 0.769, Dice of p ≥ 0.5 0.329 against the plain run's 0.325. The choice is stable. But this objective rewards more spread on almost every fire, so the stability says little about whether 45° is right.

**Per fire, fit set** (ERA5 45 / 0.35; ember seeds only in brackets):

| Fire | Free perimeters | Burned share of domain | Brier ens / plain | Brier skill (seeds only) | AUC ens / plain | Dice p ≥ 0.5 / plain |
|---|---|---|---|---|---|---|
| Lake 2024 | 3 | 0.048 | 0.0627 / 0.0663 | +0.054 (+0.020) | 0.860 / 0.744 | 0.418 / 0.392 |
| Airport 2024 | 2 | 0.022 | 0.0262 / 0.0278 | +0.059 (+0.002) | 0.935 / 0.842 | 0.764 / 0.769 |
| Thompson 2024 | 3 | 0.129 | 0.1780 / 0.1874 | +0.050 (0.000) | 0.592 / 0.484 | 0.053 / 0.057 |
| Kartar 2026 | 4 | 0.078 | 0.0658 / 0.0815 | **+0.193** (0.000) | 0.809 / 0.700 | 0.450 / 0.416 |
| Chelan Hills 2026 | 1 | 0.131 | 0.1303 / 0.1306 | +0.002 (0.000) | 0.506 / 0.503 | 0.010 / 0.010 |
| Apple Acres 2025 | 2 | 0.074 | 0.0593 / 0.0776 | **+0.236** (0.000) | 0.913 / 0.648 | 0.277 / 0.307 |

**Reliability, chosen setting** (cells of every free-phase perimeter pooled):

| Forecast bin | Fit cells | Fit mean forecast | Fit burned | Held-out cells | Held-out mean forecast | Held-out burned |
|---|---|---|---|---|---|---|
| 0 | 5,762,515 | 0.000 | 0.023 | 22,447,613 | 0.000 | 0.006 |
| (0, 0.1] | 565,380 | 0.059 | 0.060 | 2,909,794 | 0.052 | 0.087 |
| (0.1, 0.2] | 251,280 | 0.143 | 0.120 | 1,094,898 | 0.145 | 0.126 |
| (0.2, 0.3] | 263,143 | 0.244 | 0.107 | 1,061,780 | 0.244 | 0.130 |
| (0.3, 0.4] | 88,481 | 0.356 | 0.185 | 382,906 | 0.351 | 0.188 |
| (0.4, 0.5] | 118,928 | 0.448 | 0.191 | 433,771 | 0.459 | 0.268 |
| (0.5, 0.6] | 38,332 | 0.563 | 0.265 | 305,708 | 0.566 | 0.305 |
| (0.6, 0.7] | 47,214 | 0.648 | 0.231 | 287,071 | 0.644 | 0.329 |
| (0.7, 0.8] | 63,606 | 0.744 | 0.265 | 289,389 | 0.740 | 0.286 |
| (0.8, 0.9] | 37,585 | 0.849 | 0.416 | 106,420 | 0.850 | 0.362 |
| (0.9, 1] | 292,588 | 0.984 | 0.459 | 1,818,659 | 0.996 | 0.396 |

The forecast is reliable below 0.2. Above that it is overconfident by about a factor of two: the cells nearly every member burns (the runs' common core) burn in reality less than half the time. On the fit set, 2.3% of the cells no member reached did burn: Thompson's and Chelan Hills' scars, which no wind offset reaches (an ignition pocket and a rate miss, N22).

**Ensemble size** (Kartar, ERA5 45 / 0.35, members 0–23 against 0–47): |p(24) − p(48)| is at most 0.19 and averages 0.038 over the cells either one burns. Two disjoint sets of 24 differ by up to 0.38 (mean 0.075). Brier skill is 0.193 (first 24), 0.239 (second 24) and 0.224 (all 48); AUC 0.809 / 0.824 / 0.831; Dice of p ≥ 0.5 0.450 / 0.454 / 0.451. So on one fire, 24 members leave about ±0.03 of sampling noise in the Brier skill. Over six fires the mean's noise is about ±0.01: below the gap between 0 and 45°, but not below the gap between 45° and 60°. Use 48 or more members for a single fire you care about.

**Constant vs AR(1)** (chosen spread, ERA5; a sensitivity check, not part of the choice). Brier skill / AUC / Dice of p ≥ 0.5: constant +0.099 / 0.769 / 0.329; AR(1) 24 h +0.093 / 0.729 / 0.309; AR(1) 6 h +0.075 / 0.746 / 0.332. Faster-varying errors spread the outcomes less, as expected, so constant stays the default.

**Held-out, once, for the record** (ERA5 45 / 0.35, 24 members; nothing chosen from it):

| Fire | Free perimeters | Brier ens / plain | Brier skill | AUC ens / plain | Dice p ≥ 0.5 / plain |
|---|---|---|---|---|---|
| Post 2024 | 5 | 0.0518 / 0.0800 | +0.353 | 0.914 / 0.770 | **0.289 / 0.498** |
| Sites 2024 | 5 | 0.1021 / 0.1442 | +0.292 | 0.938 / 0.845 | 0.422 / 0.392 |
| Franklin 2024 | 4 | 0.0676 / 0.0939 | +0.280 | 0.939 / 0.855 | 0.689 / 0.651 |
| Mountain 2024 | 2 | 0.0415 / 0.0466 | +0.110 | 0.941 / 0.870 | 0.749 / 0.747 |
| Borel 2024 | 3 | 0.0185 / 0.0207 | +0.105 | 0.932 / 0.900 | 0.425 / 0.427 |
| Bridge 2024 | 5 | 0.0989 / 0.1071 | +0.077 | 0.835 / 0.760 | 0.105 / 0.170 |
| Basin 2024 | 6 | 0.1002 / 0.1054 | +0.049 | 0.923 / 0.864 | 0.479 / 0.481 |
| York 2023 | 3 | 0.1123 / 0.1460 | +0.231 | 0.871 / 0.674 | 0.378 / 0.336 |
| Lower Sugarloaf 2025 | 2 | 0.0069 / 0.0073 | +0.052 | 0.782 / 0.739 | 0.529 / 0.524 |
| Pearl Hill 2026 | 2 | 0.0327 / 0.0353 | +0.073 | 0.824 / 0.561 | 0.169 / 0.196 |
| **Mean (median)** | | | **+0.162 (+0.108)** | **0.890 / 0.784** | **0.423 / 0.442** |

**A baseline without wind physics** (scripts `blur.py` and `blur2.py`; no new runs). Brier skill against a 0/1 run rewards any hedging, so the same scores were computed for a Gaussian blur of the plain ERA5 footprint (σ in 30 m cells), and for the ensemble's probability blurred the same way. **This took two passes, and the held-out set was scored in both, so it was not "scored once" here.** Pass 1 (`blur.py`, plain footprint only): σ 2, 5, 10, 20 and 40 on the fit set (Brier skill +0.037, +0.072, +0.116, +0.181, +0.245). It picked σ 40, the edge of that grid, and scored the held-out set with it: Brier skill +0.266 (median +0.288), AUC 0.921, Dice of p ≥ 0.5 0.387. Because σ 40 sat at the grid edge, pass 2 (`blur2.py`) widened the grid to σ 0, 10, 20, 40 and 80, added the blurred ensemble, chose again on the fit set (σ 80 for both), and scored the held-out set at every σ (all in `blur2.json`). The table gives the pass-2 choice. Nothing from the held-out scores fed back: the widening followed the fit-set grid edge, as the spread check above did. Both held-out results are reported, and neither changes the conclusion:

| Forecast | Fit Brier skill | Fit AUC | Fit Dice p ≥ 0.5 | Held-out Brier skill | Held-out AUC | Held-out Dice p ≥ 0.5 |
|---|---|---|---|---|---|---|
| Plain ERA5 (0/1) | 0 | 0.653 | 0.325 | 0 | 0.784 | 0.442 |
| Wind ensemble, 45 / 0.35 | +0.099 | 0.769 | 0.329 | +0.162 | 0.890 | 0.423 |
| Plain blurred, σ 10 (300 m) | +0.116 | 0.748 | 0.324 | | | |
| Ensemble blurred, σ 10 | +0.158 | 0.801 | 0.317 | | | |
| Plain blurred, σ 40 (1.2 km; pass 1's choice) | +0.245 | 0.842 | 0.234 | +0.266 | 0.921 | 0.387 |
| Plain blurred, σ 80 (2.4 km; pass 2's choice) | +0.263 | 0.844 | 0.148 | +0.280 | 0.923 | 0.220 |
| Ensemble blurred, σ 80 (pass 2's choice) | +0.235 | 0.836 | 0.160 | +0.283 | 0.932 | 0.225 |

**What it says.**
1. **The ensemble beats the single run as a probability forecast, on both sets.** Brier skill is positive on every held-out fire (+0.162 mean) and on all six fit fires, though barely on Chelan Hills (+0.002). AUC rises 0.65 → 0.77 (fit) and 0.78 → 0.89 (held-out). The gains are largest where N22 found direction misses: Kartar +0.19 and Apple Acres +0.24 on the fit set; Post, Sites, Franklin and York held out. Ember noise alone adds nothing (+0.004).
2. **But it doesn't beat smoothing.** A blurred plain footprint, with no extra runs, scores clearly better than the ensemble on Brier skill and AUC: held-out +0.280 (σ 80) or +0.266 (σ 40) against +0.162, AUC 0.92 against 0.89; fit +0.263 against +0.099. Blurring the ensemble too adds only +0.003 Brier skill and +0.009 AUC on the held-out set (−0.028 Brier skill on the fit set). The ensemble does carry information at a small blur (σ 300 m: +0.158 against the plain run's +0.116 on the fit set), so its spread puts probability in roughly the right places, but a wide enough blur captures the same thing. Both optima sit at the widest bandwidth tried, where the p ≥ 0.5 footprint collapses (Dice 0.15–0.22). Brier skill against an overconfident 0/1 run keeps rewarding more hedging, so on its own it can't pick a useful spread.
3. **Not calibrated above p ≈ 0.2.** Cells forecast at 0.9–1 burn 40–46% of the time. Direction spread can't fix a footprint that is too big (Lake and Kartar overshoot while free; N27) or a fire the runs never reach (Thompson's pocket, Chelan Hills' rate). The "calibrated spread" the item hoped for holds only in the low bins.
4. **The p ≥ 0.5 footprint is no better than one run:** 0.329 vs 0.325 (fit) and 0.423 vs 0.442 (held-out). Post loses most (0.498 → 0.289): its plain run breaches the roads and runs with the real fire, and fewer than half the members do (the barrier sensitivity of N27 point 5).
5. **HRRR + spread is worse than ERA5 + spread** against the current default, at every spread. HRRR's better direction (N28) doesn't make up for its rate.

**Recommendation:** keep it opt-in, defaults unchanged. The `--ensemble` flags default to the chosen 45° / 0.35, and the guide says to read the reliability table, not the Brier skill alone. If a probability product is wanted, a blurred single run is the cheaper baseline to beat. An ensemble earns its cost only once its spread comes from something that varies by fire (wind error statistics per weather source and terrain, or perimeter-informed direction) rather than a fixed sd. Before any of that, the overconfident core (rate overshoot, N27; containment, N30) dominates the Brier score.

**Limits.** 24 members (see the size noise above). Brier skill is pooled over cells and free-phase perimeters, so within a fire, big fires and long free phases weigh more; in the mean, fires weigh equally. The domain still includes burnable cells far from any fire, which inflate both AUCs with the same easy negatives (burned share 1–19% per fire). The plain reference is seed 0 alone, so its Dice differs slightly from N24's 3-seed medians (held-out 0.442 vs 0.435). The blur baseline and the out-of-grid spreads were run after the main study: they are checks, not part of the declared procedure.

**Provenance and cache (review of `73e8ae6`).** The code version in every run key (`…+615c642ba0ed5e21`) hashes the `simfire` Python sources and the compiled engine (`_core`). The engine binary isn't byte-reproducible, so that hash can't be rebuilt from git at `ef04a93`. The link from the runs to the commit rests on `~/.cache/simfire/n25/commit.txt`, written from `git rev-parse` when the study was launched (`ef04a93`; the only uncommitted change then was `docs/guide/replay.md`, which isn't hashed). The out-of-grid and blur scripts ran on the same build before `daa100f`. Since then, `refit.git_state()` (`a4a08d3`) records the HEAD SHA and a dirty flag per stage in both `simfire ensemble-fit`'s and `simfire refit`'s `report.json`. `daa100f` and every later commit change Python sources (the CLI defaults among them), so `simfire ensemble-fit` at the branch head computes another code version and **won't reuse `runs/`**: a rerun recomputes everything (about 1.5 h at 7 workers on this machine). As with `refit`, the run key doesn't cover the cached input data (LANDFIRE clips, weather, perimeters): after a re-fetch, clear `runs/` by hand, or old runs are reused.

### Decisions needed from Cameron
1. ~~**Wind** (N3)~~: decided 2026-12-10, option C.
2. ~~**NASA FIRMS MAP_KEY**~~: done. Cameron got a key, kept locally (`SIMFIRE_FIRMS_KEY` or `firms_map_key` in `~/.config/simfire/config.toml`) and never committed; N28 uses it.
3. **Validation set scope**: is CONUS-only, 6–10 fires enough for a first public skill number, or should the target be 15–20 before quoting results?
4. ~~**Scenario gallery** (N18)~~: decided 2026-12-10, check in small compressed bundles.
