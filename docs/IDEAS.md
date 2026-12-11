# SimFire v3: comparator scan, gaps and ideas (2026-12-09)

_Research pass by a Claude sub-agent, kept as written apart from small edits. Treat ranked items as proposals; decisions live in [PLAN.md](PLAN.md)._

Baseline (from README, docs/PLAN.md, `crates/simfire-core/src/`): Rothermel/Albini surface fire with BehavePlus parity, Scott & Reinhardt crown fire, Albini/Schroeder spotting, event-driven MTT spread (`engine.rs`), weather schedule plus an optional wind grid, deterministic `copy()`, line/wet/retardant treatments with Wilson breaching, LANDFIRE LFPS v2 bundles, about 2M cells/s.

Two things set it apart from every comparator below:
- **Parity-tested physics.** Few tools publish case-level parity against BehavePlus.
- **Deterministic, cloneable state that steps in microseconds.** This makes counterfactual queries cheap.

No other open tool combines both with Python RL bindings and a WASM target. The ideas below build on that.

Sources are cited inline. Items marked (unverified) are late-2026 preprints where I only saw the abstract or an aggregator page.

---

## 1. Comparator matrix

| Tool | Core method | What it has that SimFire lacks | Where SimFire is ahead |
|---|---|---|---|
| **FARSITE / FlamMap / MTT** (USFS) | Huygens wavelets (FARSITE); MTT (FlamMap) | Nelson dead-fuel conditioning from slope, aspect, shading and weather; WindNinja gridded winds; fire acceleration; post-frontal combustion; torching-tree spotting with species and DBH; standard outputs (arrival time, FL, FLI, crown-fire activity, ignition-to-perimeter major paths) [firelab](https://firelab.org/node/1215), [NWCG](https://www.nwcg.gov/publications/pms437/fuel-moisture/dead-fuel-moisture-content) | Open source, scriptable, faster, deterministic clones, time-varying weather inside MTT (FlamMap's MTT holds weather constant [NWS TA](https://www.weather.gov/media/wrh/online_publications/TAs/TA1006.pdf)) |
| **FSPro / FSim** (USFS) | MTT plus stochastic weather (ERC time series), Monte Carlo | Synthetic weather years from historical ERC; ignition-occurrence model; statistical large-fire containment; annual burn probability and conditional flame length; national 270 m products [FSim](https://research.fs.usda.gov/firelab/projects/fsim) | Hourly physics and spotting per fire; supports interactive use |
| **ELMFIRE** | Eulerian level set, Rothermel plus crown | Monte Carlo burn probability; stochastic ember transport; WUI building ignition and urban spread; suppression and initial-attack module; Pyregence operational forecasts [Elmfire.jl docs](https://rallypointone.github.io/Elmfire.jl/dev/) | Exact MTT arrival with no level-set diffusion; validated parity; RL bindings |
| **Pyretechnics** (Pyregence, 2024+) | Python and Cython library of ELMFIRE/GridFire equations | Clean "space-time cube" weather inputs; EPL-licensed reference implementations of surface, crown and spot fire [docs](https://pyregence.github.io/pyretechnics) | Speed (Rust), parity CSVs, determinism. It is a strong cross-check oracle |
| **Prometheus** (Canada) | Wavelets plus the Canadian FBP system | FBP fuel types; FWI integration for Canada. It does *not* model spotting or suppression [NRCan](https://natural-resources.canada.ca/forest-forestry/wildland-fires/canada-fire-behaviour-prediction-system) | Spotting, suppression, crown fire per direction |
| **Cell2Fire** | Cell-based, parallel; FBP and Scott-Burgan | Firebreak optimization with Downstream Protection Value (DPV) plus MIP and stochastic programming; validated against Prometheus [arXiv 1905.09317](https://arxiv.org/pdf/1905.09317), [DPV](https://ieeexplore.ieee.org/document/9981527) | Physics fidelity, MTT accuracy, live interactivity |
| **Spark** (CSIRO) | Level set on GPU, Python | User-written rate-of-spread "speed functions" (pluggable models); vegetation-specific Australian models; GPU ensembles [Spark](https://research.csiro.au/spark/about) | Open license; bundled validated US fuel models |
| **PHOENIX RapidFire** (AU) | Huygens plus empirical models | House-loss probability per cell from ember density, flame and convection; suppression time and efficiency per cell; operational since 2009 [AFAC](https://www.afac.com.au/fire-prediction-simulators), [house loss](https://bushfirecrc.com/node/315) | Open; built for RL |
| **ForeFire** | Front tracking (C++, Python) | Two-way coupling with the MesoNH atmosphere model (pyroconvection); MPI scaling; JOSS 2025 [JOSS](https://www.theoj.org/joss-papers/joss.08680/10.21105.joss.08680.pdf) | Speed; parity validation |
| **WRF-SFIRE / WRF-Fire** | Level set coupled to WRF | Fire-atmosphere feedback; smoke; assimilation of fuel moisture (Kalman filter on RAWS data) and satellite detections [arXiv 1309.0159](https://arxiv.org/pdf/1309.0159), [arXiv 2204.00686](https://arxiv.org/pdf/2204.00686) | Runs about 10^5 times faster; usable for RL and interactive play |
| **QUIC-Fire / FIRETEC** | Fast 3D wind solver plus cellular-automaton fire (QUIC); full CFD (FIRETEC) | 3D fuels; fire-induced winds; prescribed-fire ignition patterns (ring and strip firing) [OSTI](https://www.osti.gov/biblio/1581577) | Landscape scale, speed |
| **Technosylva WFA / FireSight** | Commercial, run at huge ensemble scale | Billions of runs a day; 3-day hourly risk; automatic consequence analysis (structures, population); urban conflagration modelling (2026) [Esri](https://www.esri.com/partners/technosylva-sl-a2T70000000TNfzEAG/wildfire-analyst--a2d70000000XSkDAAW), [press](https://www.utilitydive.com/press-release/20260423-technosylva-introduces-first-of-its-kind-urban-conflagration-modeling-for-t/) | Open, transparent, reproducible |
| **ML emulators** | CNN, ConvLSTM, diffusion, flow matching | Millisecond probabilistic rollouts; learning from VIIRS (WildfireSpreadTS, 607 fires) [NeurIPS'23](https://papers.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf); FireBench LES dataset (117 cases, 1.36 PiB) [Google](https://research.google/blog/firebench-using-high-performance-computing-to-advance-machine-learning-and-wildfire-research/); flow-matching ensembles trained on WRF-SFIRE [arXiv 2603.26975](https://arxiv.org/pdf/2603.26975) | SimFire is already fast enough that an emulator adds little. It is better used as a **training-data generator** for them |
| **RL work** | Gridded cellular automata, mostly toy | MITRE SimHarness and the Burn Mitigation Dataset [fireline.mitre.org](https://fireline.mitre.org/); DQN firebreaks on 40x40 grids [arXiv 2404.08523](https://arxiv.org/abs/2404.08523v1); FireCastRL helitack [arXiv 2601.14238](https://arxiv.org/html/2601.14238v1); FLARE replayable MARL credit (unverified) [arXiv 2611.31499](https://arxiv.org/pdf/2611.31499) | Real physics and real landscapes instead of toy cellular automata. This is the largest opening in the field |

---

## 2. Gaps that matter most for credibility

**G1. Dead fuel moisture dynamics (Nelson model plus terrain conditioning).** *Effort: M.*
- **What:** Per-cell hourly 1-h, 10-h and 100-h moisture driven by temperature, RH, solar radiation (slope, aspect, shading, cloud) and rain. Diurnal recovery at night.
- **Why it matters:** Moisture drives Rothermel ROS more than any other input. Right now a north slope at 3 am burns like a south slope at 3 pm. Every 8-hour or longer run is wrong in a way fire people spot immediately.
- **How others do it:** FARSITE and FlamMap use Nelson (2000) with "conditioning" days. WRF-SFIRE uses a time-lag model with Kalman assimilation.
- **Validation:** Pin against the Nelson reference implementation (C code in firelab repos), or against Pyretechnics or behave if they include it. Compare with RAWS 10-h fuel stick observations.

**G2. Gridded weather plus wind downscaling.** *Effort: M (HRRR ingest), L (native solver).*
- **What:** HRRR or RTMA hourly fields for wind, temperature and RH, then terrain-aware 30 m wind.
- **Why it matters:** Ridge speed-up and lee sheltering dominate spread in complex terrain, and the engine already takes a per-cell wind grid.
- **How others do it:** FlamMap and FARSITE use WindNinja (mass-conserving, or mass plus momentum). QUIC uses QUIC-URB.
- **Fast path:** Shell out to the WindNinja CLI in the data pipeline and cache the result in the bundle. A native mass-conserving solver (about 1 s on a 512² grid) is a stretch goal.
- **Validation:** WindNinja's own Askervein and Bolund hill test cases.

**G3. Historical replay plus calibration harness.** *Effort: M–L.*
- **What:** Perimeters from WFIGS, NIFC and FIRED, arrival times from VIIRS 375 m hotspots, HRRR weather, then Sørensen/Jaccard skill by day and arrival-time RMSE.
- **Why it matters:** Parity proves we ported the equations correctly. It does not prove fires behave this way. Without observed-fire skill numbers, nobody outside the project will trust the ember rate or RL results.
- **How others do it:** ELMFIRE does Tubbs and Camp reconstructions. WRF-SFIRE assimilates detections. FSim was evaluated against observed burn area [USGS 2025](https://pubs.usgs.gov/publication/70261922).
- **Validation:** The harness *is* the validation. Publish a frozen 10–20 fire set and report skill before and after each physics change.

**G4. Fire acceleration and point-source growth.** *Effort: S.*
- **What:** A new ignition or spot fire does not reach equilibrium ROS instantly. FARSITE uses the Alexander (1985) acceleration constant, with different values for point and line sources.
- **Why it matters:** Without it, spotting and RL ignitions grow too fast early on. This inflates the 8.6k ha Julian result and makes "catch it small" strategies look worse than they are.
- **Validation:** Match FARSITE's documented acceleration curves. Add a test that ROS(t) approaches the equilibrium value.

**G5. Torching-tree spotting with terrain correction.** *Effort: S–M.*
- **What:** The known gap. Use behave's torching-tree model with LANDFIRE EVT mapped to a default species and DBH, plus behave's mountain (ridge-valley) correction.
- **Validation:** Extend the 360-case behave spotting parity.

**G6. Treatment decay and suppression production rates.** *Effort: S (decay), M (rates).*
- **What:** Retardant and wetline effectiveness decaying over hours. Line production rates by resource type and fuel model, from NWCG production tables (handline chains/hr per crew, dozer by slope).
- **Why it matters:** RL policies trained with free, instant, permanent lines learn strategies no crew can execute. This was the biggest realism complaint about SimHarness-era work.
- **Validation:** Encode the NWCG fireline production rate tables as a test fixture.

**G7. Post-frontal combustion, residence time and smoke source term.** *Effort: M.*
- **What:** Burnout time from fuel loading (BURNUP or the Albini residence time), giving the emissions and heat release time series.
- **Why it matters:** It gives realistic "active perimeter" versus "black" areas. It enables smoke and PM2.5 source terms (later HYSPLIT or a Gaussian plume), and mop-up modelling.
- **Validation:** Check against FOFEM or BURNUP outputs.

**G8. Values at risk and structure loss.** *Effort: M.*
- **What:** Microsoft or Overture building footprints plus a probability of structure ignition from flame length, ember density and separation distance (PHOENIX and ELMFIRE style), with structure-to-structure spread later.
- **Why it matters:** Decision makers care about homes, not hectares. It is also the most meaningful RL reward.
- **Validation:** DINS (CAL FIRE damage inspection) points for Camp, Tubbs and Marshall.

**G9. Canadian FBP and Australian fuel models as pluggable spread functions.** *Effort: M–L.*
- **What:** A Spark-style trait, `trait SpreadModel`, behind the MTT solver.
- **Why it matters:** It opens the project to international users and cross-model comparison (Cell2Fire and Prometheus as oracles).

**G10. Stochastic weather and ignition generator (FSim-style).** *Effort: M.*
- **What:** ERC-conditioned synthetic seasons plus an ignition density layer (the FPA-FOD record of US wildfire ignitions).
- **Why it matters:** "Burn probability" means nothing without it. It is also the right sampler for RL episode diversity.

---

## 3. Features that would make it uniquely compelling

1. **Counterfactual "what-if" scrubber.** Deterministic clones plus about 0.1 s runs allow live counterfactuals:
   - Drag a dozer line and watch the alternative perimeter, plus a delta map of acres and structures, update in under 100 ms.
   - No operational tool does this interactively.
   - A "rewind to hour 3 and try something else" timeline is the signature demo.
2. **Browser burn-probability ensembles.** Run 500–1,000 perturbed runs in WASM workers (wind ±, moisture ±, ignition jitter). The result is a live probability heatmap with an arrival-time percentile contour (P10/P50/P90). This brings FSPro-style output to a browser tab.
3. **Min-cut / DPV fireline and fuel-treatment planner.**
   - Takes a line budget and protected assets.
   - Works on the arrival-time graph, as a min-cut or as DPV ranking over ensembles, Cell2Fire style.
   - It is a standalone decision-support feature and the classical baseline every RL agent must beat.
4. **Replay theater.** "Replay Caldor / Camp / Marshall": the sim against observed VIIRS arrivals side by side, the day-by-day skill score shown, and a slider for calibrated parameters. Strong for credibility and outreach.
5. **Incident-commander game mode.**
   - Real production rates, travel times from road networks, shift limits, and a budget.
   - Scored on structures saved and cost.
   - Shareable seeds: "beat my score on Julian-25mph". Daily challenge scenarios.
   - The AI advisor (RL or min-cut) is a toggle.
6. **Scenario links.** Encode (bundle hash, seed, weather, actions) in a URL or a small JSON file. Anyone can reproduce a run exactly, which follows from rule 4 (determinism). This is a big deal for papers, classrooms and bug reports.
7. **"Explain this run."** Per-cell provenance:
   - Why did this cell ignite? Spot from cell X, crown run, or surface.
   - Major-path tracing back to the ignition (FlamMap's MTT "major paths").
   - Optional LLM narration over that provenance, not over pixels.
8. **Prescribed-fire planner.** Ignition patterns (strip and ring firing, QUIC-Fire style), prescription windows (finds the hours when FL < 1.2 m and no spotting outside the unit), and holding-line risk.
9. **Emulator data factory.** Ship `simfire dataset` to generate millions of labelled (landscape, weather, arrival-time) tensors with exact provenance. ML-emulator groups currently train on WRF-SFIRE or LES at great cost.
10. **Live incident mode (research toy).** WFIGS perimeter plus the HRRR forecast, projected 24–48 h with ensemble bands. Clearly watermarked as non-operational.
11. **Education pack.** Guided labs for slope vs. wind, moisture of extinction, crowning thresholds (Van Wagner) and spotting, using sliders on the parity-tested equations. It doubles as an S-290 style companion.

---

## 4. RL-specific ideas

**Environment design**
- **Event time instead of fixed ticks.** MTT is exact for any step, so let the agent act at decision epochs (every 15–60 sim-min) or when the fire crosses a trigger. This gives fewer, more meaningful steps.
- **Batched Rust `VectorEnv`.** Each env keeps the cached no-action baseline, so reward is a cheap diff. Optionally keep a clone ring buffer so any state can be replayed (FLARE-style counterfactual credit, unverified [arXiv 2611.31499](https://arxiv.org/pdf/2611.31499)).
- **Observations:**
  - Egocentric crop plus a global downsample.
  - Expected arrival-time channels from a fast "no further action" lookahead. The engine is cheap, so give the agent the forecast.
  - Uncertainty channels from small ensembles.
- **Partial observability option.** Agents see only detected fire (a periodic IR flight, or VIIRS overpass times). This is closer to reality and forces belief-state reasoning.

**Action spaces (escalating)**
1. Place a fixed-length line segment (position plus orientation) as a parametric action. This is better than per-cell dig.
2. Choose anchor plus waypoints, and the engine builds the line at the crew's production rate. The line is "under construction" until finished and can be overrun.
3. Resource dispatch: assign crews, dozers, engines and air tankers to tasks (a hierarchical policy: a high-level IC assigns, low-level units execute).
4. Pre-season fuel treatment: choose the X% of the landscape to treat, evaluated over a stochastic ignition and weather distribution. This is single-step and combinatorial, a good fit for a graph neural network (GNN) or set-based policies.

**Reward shaping**
- Primary reward: structures and value-weighted area saved relative to the cached baseline, minus resource cost and minus a firefighter exposure penalty (line built where FL > 2.4 m, the handline limit, or within spotting range). Safety matters, and it stops degenerate "dig at the flame front" policies.
- Use potential-based shaping on expected arrival time at assets. It preserves the optimal policy.
- Report the unshaped metric in all evaluations.

**Baselines (publish all)**
- Do nothing.
- A scripted heuristic: an anchor-and-flank indirect line at the WUI boundary.
- Min-cut on expected arrival time.
- DPV-greedy.
- Model predictive control (MPC) / cross-entropy method (CEM) over engine clones. A planning baseline is cheap here and will be hard for RL to beat. That is honest and makes a strong paper point.

**Curriculum**
- Order: flat 64² → procedural terrain 128² → LANDFIRE 256² → real fires with HRRR.
- Within each stage, vary weather severity percentile (ERC 50 → 97) and ignition count.
- Use domain randomization over the ember rate and moisture, since those are the least certain parameters.

**Multi-agent**
- PettingZoo with heterogeneous agents (hand crews, dozers, air tankers), each with its own speed, production rate and terrain limits (dozers limited above about 40% slope).
- Cooperative MAPPO.
- Credit assignment through counterfactual replay. This is a genuinely novel experiment that SimFire's deterministic clones make possible.

**Sim-to-real and calibration**
- **Robustness test:** Train on the calibrated-ensemble posterior, not on point estimates. Evaluate on held-out historical fires with observed weather, and report how far performance drops between the training distribution and replayed real fires.
- **Real-world check:** Compare RL line placements with real dozer lines from post-fire GIS (NIFC operational data where public), using a "human plausibility" metric.

**Benchmark ("FireBench-SF", renamed to avoid clashing with Google's FireBench)**
- Frozen scenarios × seeds, three tracks (initial attack, extended attack, pre-season treatment), versioned bundles, and a leaderboard with baselines.
- Port MITRE's Burn Mitigation Dataset scenarios for continuity with the v2 paper.

---

## 5. Ranked top 10 (impact ÷ effort)

| # | Item | Effort | Rationale |
|---|---|---|---|
| 1 | **Nelson fuel moisture + diurnal cycle** (G1) | M | Largest physics error left for any run longer than a few hours; well-specified reference to test against |
| 2 | **Fire acceleration** (G4) | S | A few lines of code; fixes inflated spot-fire and early growth that skews both realism and RL |
| 3 | **Counterfactual what-if scrubber in the viewer** (§3.1) | M | The killer demo; only possible because of deterministic clones plus speed; no comparator offers it |
| 4 | **Min-cut / DPV planner + MPC baseline** (§3.3, §4) | M | Standalone decision-support value, and RL results mean nothing without strong classical baselines |
| 5 | **Historical replay + skill harness** (G3) | M–L | Turns "parity with behave" into "matches real fires"; required for any publication or outside trust |
| 6 | **Production rates + treatment decay + safety penalty** (G6) | S–M | Makes RL policies executable by real crews; the biggest realism fix for the RL story |
| 7 | **Gym/PettingZoo env with event-time actions + benchmark tracks** (§4) | M | The core project goal; event-time stepping and parametric line actions set it apart from toy grids |
| 8 | **Browser burn-probability ensembles** (§3.2) | S–M once WASM lands | FSPro-class output in a browser tab; reuses the engine as is |
| 9 | **Values at risk / structure ignition** (G8) | M | Changes the metric from hectares to homes; best RL reward and decision-support output |
| 10 | **HRRR ingest + WindNinja downscaling** (G2) | M | Needed for replay and live mode; the per-cell wind grid already exists, so it is mostly pipeline work |

Honorable mentions:
- Reproducible scenario URLs (S, high leverage for sharing).
- Torching-tree spotting plus terrain correction (S–M, closes a documented gap).
- `simfire dataset` emulator data factory (S).
- Pluggable `SpreadModel` for FBP (L).
- Pyretechnics as a second parity oracle (S).

Status (2026-12-09): #2 acceleration and #3 what-if compare are done; #1 shipped as an NFDRS 1978 timelag model rather than Nelson (licensing, see PLAN.md). #5 has a first cut: `simfire replay` with Dice/Jaccard per perimeter on one fire (WFIGS + Open-Meteo); calibration, arrival-time error and a multi-fire set are open.

## 6. Backlog additions (2026-12-09)

Ideas from Cameron, plus additions. Effort: S, M or L.

### Real fires: replay, comparison, drift
- **Historical replay in the viewer** (M–L, extends §5 #5). *Python side done (2026-12-09): `simfire replay` (WFIGS perimeters, Open-Meteo weather, Dice/Jaccard per perimeter). Viewer done (2026-12-10): `simfire export-web --replay` and the viewer's Replay mode (observed perimeter outline on the sim clock, misses and false alarms shaded, Dice per perimeter matching `simfire replay`, run or rewind to any perimeter). Arrival-time error against VIIRS (FIRMS) is in Python since N28 (`simfire diagnose --firms`), not yet in the viewer. Still open: FIRMS in the viewer, showing several perimeters at once, a faster fuel spin-up in the browser.*
  - Load observed progression for a past fire and draw it under or beside the simulation on the same clock, with a skill score (Sørensen/Jaccard of burned area per day, arrival-time error) updated live.
  - Sources:
    - NIFC/WFIGS perimeters (public, daily-ish)
    - VIIRS/MODIS active-fire detections from NASA FIRMS (twice-daily overpass windows; client and comparison done in N28, `python/simfire/data/firms.py`)
    - MTBS burn severity
    - FIRED event polygons
    - BurnMD (fires plus documented mitigations)
  - Weather from RAWS stations or the HRRR archive.
- **Drift regression suite** (S). *Done (2026-12-09) with one real fire (Post 2024) and three seeded synthetic runs: `tests/drift_suite.py`. More fires to add.*
  - A pinned set of 5–10 historical fires and synthetic scenarios.
  - CI records burned area, arrival-time quantiles and a skill score per fire, and fails on unexplained changes, like `behave_parity.rs` does for single-point behavior.
  - Protect against overfitting:
    - Calibrate only a few global knobs (e.g., ember rate, wind adjustment).
    - Fit on one set of fires and report skill on held-out fires.
    - Never tune to a single fire.
- **Real historical weather** (M). *Partly done (2026-12-09): hourly Open-Meteo ERA5-based reanalysis for replay. RAWS, HRRR and RL training weather are open.* Hourly RAWS observations and the HRRR archive for replay days, and as *training* weather for RL: real days with wind shifts, afternoon peaks and overnight recovery, instead of the current constant random wind (the moisture model's daily cycle already consumes temperature and RH).
- **Calibration report** (M). Per fire: the parameters that would have matched best, with uncertainty. This shows where the physics is weak (e.g., systematic under-prediction in grass, which suggests fuel-map error, not model error).

### Anywhere, including your own place
- **Simulate any map area from the viewer** (M). Draw a box on a basemap and the page fetches LANDFIRE fuels, terrain and canopy, then runs.
  - LFPS needs a contact email per request, so this goes through a small local or self-hosted proxy with the operator's address, never the visitor's.
  - Alternative: pre-tiled national bundles on object storage.
- **Basemap integration** (M). MapLibre GL with satellite and topo tiles under a semi-transparent sim layer.
  - The bundle's corner coordinates already geolocate the grid.
  - Export runs as GeoJSON isochrones and Cloud-Optimized GeoTIFF for QGIS, Google Earth and ArcGIS.
- **Home and neighborhood what-ifs** (L). Fine-scale fuels at 1–5 m:
  - Classify NAIP (0.6 m aerial) or similar imagery into grass, shrub, tree, structure and bare, map those to fuel models, and add building footprints (Microsoft / Overture).
  - Users then paint defensible space (clear to 30 m or 100 ft, remove a tree, add a gravel strip) and compare runs.
  - Needs structure-ignition modeling (radiant and ember exposure, see §5 #9) to say anything about the house itself.
  - **Caution**: this would be advice to property owners. Ship it as educational, show uncertainty prominently, and point to CAL FIRE / local fire-safe council assessments. Never imply an insurance-grade or official risk rating. Imagery-guessed fuels can be badly wrong, so let users correct them.
- **Community and WUI view** (M). Run burn-probability ensembles around a town and rank parcels or roads by exposure and time to impact. Add evacuation clocks: "fire reaches this road in P10/P50/P90 of X hours".

### Visualization
- **3D terrain** (M).
  - Render the elevation grid as a mesh (three.js or MapLibre terrain), drape the fuel/fire texture the renderer already produces, and add a tilt/orbit camera.
  - Show fire running upslope, ridgeline spotting and smoke columns rising with intensity.
- **Selectable layers** (S–M). One layer menu covering:
  - Inputs: fuel model, canopy cover/height/base height/bulk density, slope, aspect, hillshade.
  - Conditions: dead fuel moisture (now modeled), wind vectors.
  - Outputs: spread rate, flame length, fireline intensity, crown state, arrival-time isochrones every N hours, spotting heatmap, burn probability.
  - Opacity sliders and an identify tool (the hover panel already does this).
- **Day/night lighting** (S). Tie the hillshade sun to the moisture model's clock: shadows sweep across the terrain and the fire glows at night.
- **Smoke** (S–M), cheapest first:
  - Particles emitted in proportion to fireline intensity, carried by the wind, with Briggs plume rise. Draw them as soft sprites in the 3D view.
  - A 2D stable-fluids advection–diffusion grid (Stam 1999) in a WebGL shader, for a ground-level smoke and visibility layer.
  - A Gaussian plume for a PM2.5 estimate downwind. Real smoke forecasting (BlueSky, HYSPLIT) is out of scope.
- **Point-cloud forest** (M). Use LANDFIRE canopy height, base height and cover to place instanced tree sprites or points on the 3D terrain, with crowns that light up on crown fire. Then add real LiDAR: USGS 3DEP point clouds (public COPC/EPT tiles), streamed for a small area so the view can be orbited in full 3D.
- **Time-lapse export** (S). A GIF or MP4 straight from the viewer, with an overlaid clock and stats.

### Resources on the map (fun and useful)
- **Animated suppression resources** (M, a toggle). Small sprites:
  - Crews walk along a hand line as it gets dug, at real production rates.
  - Dozers crawl along dozer lines.
  - Engines drive roads and spray water (wet line).
  - Helicopters bucket-drop, and air tankers fly a pass and lay a retardant streak.
  - This is the visible side of §5 #6 (production rates): a line exists only up to where the crew has reached.
- **Historical resources** (L, research).
  - ICS-209 reports give daily resource counts per incident, but not positions.
  - Aircraft tracks for tankers and helicopters are available from ADS-B archives, e.g. OpenSky (check licensing).
  - Replaying real drops along real tracks, beside the simulation, would show where suppression mattered.
- **Incident-commander game mode** (§3.5) builds on this: a budget of crews and aircraft, and a timer.

### Differentiable fire (research)
- **Gradients through the spread** (M–L). The minimum-travel-time arrival field is a shortest path over spread rates, so arrival times are differentiable almost everywhere with respect to rates, and through Rothermel to wind, moisture and fuel. The gradient follows each cell's fastest path, so it can be computed by backtracking the solver's predecessor tree (an adjoint). Burned area is a step function of arrival time; relax it with a sigmoid.
  - **Calibration** (the best use). Fit moisture, wind adjustment and fuel-map corrections to observed perimeters by gradient descent instead of grid search. Replay currently under-predicts the Post Fire by about half, which is exactly the kind of error to fit.
  - **Line placement.** Treat line as a continuous "line strength" field that scales spread rates down, and minimize relaxed burned area under a length budget. This is a smooth counterpart of the min-cut planner.
- **Learned surrogate** (M, after `simfire dataset`). A network trained on pre-run fires that predicts the arrival field in one pass. The engine is already fast, so the case for one is batched GPU ensembles and a ready-made differentiable model, not raw speed.

### More ideas
- **Shareable scenario links** (S, from §5 honorable mentions): bundle, seed, weather, actions in the URL; the viewer replays exactly.
- **Ensemble "cone of uncertainty"** (M): like hurricane cones, P10/P50/P90 arrival contours from browser ensembles (§3.2).
- **Teach mode** (S–M): side-by-side panes with one slider changed (wind, slope, moisture), explained with the parity-tested equations.
- **Mobile/tablet touch drawing** (S): the pointer events already exist; mainly layout work.
- **Accessibility** (S): colorblind-safe fire and diff palettes, keyboard-only line drawing, and screen-reader stats (already aria-live).
