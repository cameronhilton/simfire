//! Event-driven minimum-travel-time fire spread.
//!
//! The state of a run is a fire *arrival time* per cell. Fire travels between cell
//! centers along a 16-neighbor stencil; the travel time of an edge uses the elliptical
//! Rothermel spread rate of the source and destination cells in that edge's direction
//! (half the distance at each). Ignitions are processed in time order with a priority
//! queue (Dijkstra on a time-dependent graph), so `advance` is exact for any step size.
//!
//! Conditions change piecewise: on a weather change or a new treatment, pending edges
//! keep the fraction of the distance they already covered and finish at the new rate.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::{Arc, OnceLock};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::fuel::{FuelCatalog, Moisture};
use crate::landscape::Landscape;
use crate::surface::{FT_PER_M, Fuelbed};

const M_PER_FT: f64 = 0.3048;
/// m/s -> ft/min
const FTPM_PER_MPS: f64 = FT_PER_M * 60.0;

fn catalog() -> &'static FuelCatalog {
    static CATALOG: OnceLock<FuelCatalog> = OnceLock::new();
    CATALOG.get_or_init(FuelCatalog::standard)
}

/// Spread stencil, in three rings of 8 offsets each ordered around the compass:
/// adjacent cells, knight moves (which remove most of the octagonal bias of 8-neighbor
/// grids), and "breach" jumps over a one-cell-wide barrier (road, fireline, stream).
pub const STENCIL: [(i32, i32); 24] = [
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (1, -2),
    (2, -1),
    (2, 1),
    (1, 2),
    (-1, 2),
    (-2, 1),
    (-2, -1),
    (-1, -2),
    (0, -2),
    (2, -2),
    (2, 0),
    (2, 2),
    (0, 2),
    (-2, 2),
    (-2, 0),
    (-2, -2),
];

/// Index of the stencil offset pointing the opposite way.
#[inline]
const fn opposite(k: usize) -> usize {
    (k & !7) | ((k + 4) & 7)
}

/// LANDFIRE "urban/developed" fuel code: on a 30 m grid, single-cell lines of it are roads.
const NB_URBAN: u8 = 91;

/// Weather applied uniformly (or as a wind grid) from a point in time onward.
#[derive(Debug, Clone, PartialEq)]
pub struct Weather {
    /// 20-ft (6.1 m) open wind speed, m/s.
    pub wind_speed: f64,
    /// Meteorological direction the wind blows *from*, degrees clockwise from north.
    pub wind_from: f64,
    pub moisture: Moisture,
    /// Optional per-cell wind (speed m/s, from-direction degrees) overriding the uniform wind.
    pub wind_grid: Option<Arc<(Vec<f32>, Vec<f32>)>>,
}

impl Default for Weather {
    fn default() -> Self {
        Self {
            wind_speed: 0.0,
            wind_from: 0.0,
            moisture: Moisture::default(),
            wind_grid: None,
        }
    }
}

/// Suppression treatment applied to a cell.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Treatment {
    None = 0,
    /// Hand-dug line to mineral soil, `handline_width` wide.
    Handline = 1,
    /// Water-soaked fuel: spread rate multiplied by `wetline_factor`.
    Wetline = 2,
    /// Long-term retardant: spread rate multiplied by `retardant_factor`.
    Retardant = 3,
    /// Dozer line to mineral soil, `dozer_width` wide.
    DozerLine = 4,
}

impl Treatment {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::None,
            1 => Self::Handline,
            2 => Self::Wetline,
            3 => Self::Retardant,
            4 => Self::DozerLine,
            _ => return None,
        })
    }

    pub fn is_line(self) -> bool {
        matches!(self, Self::Handline | Self::DozerLine)
    }
}

/// Engine options. Barrier widths drive breaching: a one-cell-wide barrier holds only if
/// `width >= breach_factor * flame_length` (Wilson 1988 grass fuel break experiments).
#[derive(Debug, Clone, PartialEq)]
pub struct SimConfig {
    /// Apply Rothermel's wind speed limit (off by default, as in BehavePlus).
    pub wind_limit: bool,
    pub wetline_factor: f64,
    pub retardant_factor: f64,
    /// Effective width (m) of a hand line.
    pub handline_width: f64,
    /// Effective width (m) of a dozer line.
    pub dozer_width: f64,
    /// Effective width (m) of a one-cell-wide LANDFIRE urban/developed feature (a road).
    pub road_width: f64,
    /// Barrier width needed per meter of flame length for a barrier to hold.
    pub breach_factor: f64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            wind_limit: false,
            wetline_factor: 0.25,
            retardant_factor: 0.1,
            handline_width: 1.0,
            dozer_width: 4.0,
            road_width: 8.0,
            breach_factor: 1.5,
        }
    }
}

/// Burn state of a cell at the current time.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BurnState {
    Unburned = 0,
    Burning = 1,
    Burned = 2,
}

/// Per-cell spread ellipse (SI units).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct CellSpread {
    /// Head fire rate of spread, m/min.
    ros: f32,
    heading: f32,
    ecc: f32,
    /// Fireline intensity per unit spread rate, (BTU/ft/s) / (ft/min).
    intensity_per_ros: f32,
    /// Flame residence time, min.
    residence: f32,
}

impl CellSpread {
    #[inline]
    fn ros_at(&self, azimuth: f32) -> f32 {
        if self.ros <= 0.0 {
            return 0.0;
        }
        self.ros * (1.0 - self.ecc) / (1.0 - self.ecc * (azimuth - self.heading).cos())
    }

    /// Byram flame length (m) for a fire spreading at `ros` m/min.
    #[inline]
    fn flame_length(&self, ros: f32) -> f32 {
        let intensity = ros as f64 * FT_PER_M * self.intensity_per_ros as f64; // BTU/ft/s
        if intensity < 1e-7 {
            0.0
        } else {
            (0.45 * intensity.powf(0.46) * M_PER_FT) as f32
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Event {
    time: f64,
    cell: u32,
    stamp: u32,
}

impl PartialEq for Event {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Event {}
impl PartialOrd for Event {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Event {
    // Reversed so BinaryHeap pops the earliest event; ties broken by cell for determinism.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .time
            .total_cmp(&self.time)
            .then_with(|| other.cell.cmp(&self.cell))
    }
}

/// A fire spread simulation on a [`Landscape`]. Cheap to clone for counterfactual runs
/// (the landscape is shared).
#[derive(Debug, Clone)]
pub struct Simulation {
    land: Arc<Landscape>,
    config: SimConfig,
    now: f64,
    weather: Weather,
    schedule: Vec<(f64, Weather)>,
    /// Per-cell wind adjustment factor (static: depends on fuel depth and canopy).
    waf: Vec<f32>,
    /// Fuelbed per fuel model number under the current moisture.
    beds: Vec<Fuelbed>,
    spread: Vec<CellSpread>,
    treatment: Vec<u8>,
    /// Effective width (m) of each barrier cell; 0 where fire can enter the cell.
    barrier_width: Vec<f32>,
    arrival: Vec<f64>,
    tentative: Vec<f64>,
    source: Vec<u32>,
    stamp: Vec<u32>,
    flame_length: Vec<f32>,
    dwell: Vec<f32>,
    /// Burned cells that may still have unburned neighbors.
    frontier: Vec<u32>,
    heap: BinaryHeap<Event>,
    burned_cells: usize,
}

impl Simulation {
    pub fn new(land: Arc<Landscape>, weather: Weather, config: SimConfig) -> Self {
        let n = land.len();
        let cat = catalog();
        let waf = (0..n)
            .map(|i| {
                cat.get(land.fuel[i]).map_or(0.0, |fm| {
                    let bed = Fuelbed {
                        depth: fm.depth,
                        ..Default::default()
                    };
                    bed.wind_adjustment_factor(
                        land.canopy_cover[i] as f64,
                        land.canopy_height[i] as f64 * FT_PER_M,
                    ) as f32
                })
            })
            .collect();
        let mut sim = Self {
            land,
            config,
            now: 0.0,
            weather,
            schedule: Vec::new(),
            waf,
            beds: Vec::new(),
            spread: vec![CellSpread::default(); n],
            treatment: vec![0; n],
            barrier_width: vec![0.0; n],
            arrival: vec![f64::INFINITY; n],
            tentative: vec![f64::INFINITY; n],
            source: vec![u32::MAX; n],
            stamp: vec![0; n],
            flame_length: vec![0.0; n],
            dwell: vec![0.0; n],
            frontier: Vec::new(),
            heap: BinaryHeap::new(),
            burned_cells: 0,
        };
        sim.barrier_width = (0..n).map(|i| sim.compute_barrier_width(i)).collect();
        sim.recompute_all_spread();
        sim
    }

    pub fn landscape(&self) -> &Arc<Landscape> {
        &self.land
    }
    pub fn time(&self) -> f64 {
        self.now
    }
    pub fn weather(&self) -> &Weather {
        &self.weather
    }
    pub fn config(&self) -> &SimConfig {
        &self.config
    }
    /// Fire arrival time per cell in minutes (`inf` where unburned).
    pub fn arrival(&self) -> &[f64] {
        &self.arrival
    }
    /// Flame length (m) at the moment each cell ignited.
    pub fn flame_length(&self) -> &[f32] {
        &self.flame_length
    }
    pub fn treatment(&self) -> &[u8] {
        &self.treatment
    }
    /// Effective barrier width (m) per cell; 0 where fire can enter the cell.
    pub fn barrier_width(&self) -> &[f32] {
        &self.barrier_width
    }
    pub fn burned_cells(&self) -> usize {
        self.burned_cells
    }
    pub fn burned_area_m2(&self) -> f64 {
        self.burned_cells as f64 * self.land.cell_size().powi(2)
    }
    /// True when no further spread is possible (with current conditions).
    pub fn is_extinguished(&self) -> bool {
        self.heap
            .iter()
            .all(|e| e.stamp != self.stamp[e.cell as usize])
            && self.burned_cells > 0
    }

    /// Head fire rate of spread (m/min) under current conditions, per cell.
    pub fn rate_of_spread(&self) -> Vec<f32> {
        self.spread.iter().map(|s| s.ros).collect()
    }

    /// Burn state of every cell at the current time.
    pub fn burn_state(&self) -> Vec<u8> {
        let now = self.now;
        self.arrival
            .iter()
            .zip(&self.dwell)
            .map(|(&t, &d)| {
                if t > now {
                    BurnState::Unburned as u8
                } else if now < t + d as f64 {
                    BurnState::Burning as u8
                } else {
                    BurnState::Burned as u8
                }
            })
            .collect()
    }

    /// Schedule a weather change at absolute time `at` (minutes).
    pub fn schedule_weather(&mut self, at: f64, weather: Weather) {
        let pos = self.schedule.partition_point(|(t, _)| *t <= at);
        self.schedule.insert(pos, (at, weather));
    }

    /// Change weather immediately.
    pub fn set_weather(&mut self, weather: Weather) {
        self.weather = weather;
        let old = self.spread.clone();
        self.recompute_all_spread();
        self.rebuild_frontier(&|i| old[i]);
    }

    /// Ignite a cell at the current time. Returns false if it is unburnable or already burned.
    pub fn ignite(&mut self, x: usize, y: usize) -> bool {
        if x >= self.land.width() || y >= self.land.height() {
            return false;
        }
        let i = self.land.index(x, y);
        if self.arrival[i].is_finite() || self.spread[i].ros <= 0.0 {
            return false;
        }
        self.burn(i, self.now, None);
        true
    }

    /// Apply a treatment to cells. Treatments on burned cells are ignored.
    pub fn apply_treatment(&mut self, cells: &[(usize, usize)], kind: Treatment) {
        let mut old: HashMap<usize, (CellSpread, f32)> = HashMap::new();
        for &(x, y) in cells {
            if x >= self.land.width() || y >= self.land.height() {
                continue;
            }
            let i = self.land.index(x, y);
            if self.arrival[i] <= self.now || self.treatment[i] == kind as u8 {
                continue;
            }
            old.entry(i)
                .or_insert((self.spread[i], self.barrier_width[i]));
            self.treatment[i] = kind as u8;
            self.barrier_width[i] = self.compute_barrier_width(i);
            self.spread[i] = self.cell_spread(i);
        }
        if old.is_empty() {
            return;
        }
        // Edges whose travel time can change: those ending at, or crossing, a changed cell.
        let (w, h) = (self.land.width() as i32, self.land.height() as i32);
        let mut targets: Vec<usize> = Vec::new();
        for &i in old.keys() {
            let (x, y) = ((i % w as usize) as i32, (i / w as usize) as i32);
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx >= 0 && ny >= 0 && nx < w && ny < h {
                        targets.push((ny * w + nx) as usize);
                    }
                }
            }
        }
        targets.sort_unstable();
        targets.dedup();
        let old_spread = |c: usize| old.get(&c).map_or(self.spread[c], |o| o.0);
        let old_width = |c: usize| old.get(&c).map_or(self.barrier_width[c], |o| o.1);
        let updates: Vec<_> = targets
            .into_iter()
            .filter(|&b| self.arrival[b].is_infinite())
            .map(|b| (b, self.best_arrival(b, &old_spread, &old_width)))
            .collect();
        for (b, best) in updates {
            self.set_tentative(b, best);
        }
    }

    /// Advance the simulation by `minutes`, processing every ignition in time order.
    pub fn advance(&mut self, minutes: f64) {
        let target = self.now + minutes.max(0.0);
        loop {
            let next_weather = self.schedule.first().map_or(f64::INFINITY, |(t, _)| *t);
            let next_event = loop {
                match self.heap.peek() {
                    Some(e)
                        if e.stamp != self.stamp[e.cell as usize]
                            || self.arrival[e.cell as usize].is_finite() =>
                    {
                        self.heap.pop();
                    }
                    Some(e) => break e.time,
                    None => break f64::INFINITY,
                }
            };
            if next_event <= target && next_event <= next_weather {
                let e = self.heap.pop().expect("peeked");
                let src = self.source[e.cell as usize];
                self.burn(
                    e.cell as usize,
                    e.time,
                    (src != u32::MAX).then_some(src as usize),
                );
            } else if next_weather <= target {
                let (t, w) = self.schedule.remove(0);
                self.now = self.now.max(t);
                self.set_weather(w);
            } else {
                break;
            }
        }
        self.now = target;
    }

    // ---- internals -------------------------------------------------------------------

    fn spread_of_fuel_is_zero(&self, i: usize) -> bool {
        catalog()
            .get(self.land.fuel[i])
            .is_none_or(|fm| !fm.is_burnable())
    }

    fn compute_barrier_width(&self, i: usize) -> f32 {
        if self.spread_of_fuel_is_zero(i) {
            // Roads are usually much narrower than a cell; other non-burnable land (water,
            // rock, towns) spans the cell.
            let w = if self.land.fuel[i] == NB_URBAN {
                self.config.road_width
            } else {
                self.land.cell_size()
            };
            return w as f32;
        }
        match Treatment::from_u8(self.treatment[i]) {
            Some(Treatment::Handline) => self.config.handline_width as f32,
            Some(Treatment::DozerLine) => self.config.dozer_width as f32,
            _ => 0.0,
        }
    }

    fn cell_spread(&self, i: usize) -> CellSpread {
        let land = &self.land;
        let Some(fm) = catalog().get(land.fuel[i]) else {
            return CellSpread::default();
        };
        let treat = self.treatment[i];
        if Treatment::from_u8(treat).is_some_and(Treatment::is_line) {
            return CellSpread::default();
        }
        let bed = &self.beds[fm.number as usize];
        if !bed.is_burnable() {
            return CellSpread::default();
        }
        let (speed, from) = match &self.weather.wind_grid {
            Some(g) => (g.0[i] as f64, g.1[i] as f64),
            None => (self.weather.wind_speed, self.weather.wind_from),
        };
        let midflame = self.waf[i] as f64 * speed * FTPM_PER_MPS;
        let heading = (from + 180.0).to_radians();
        let s = bed.spread(
            midflame,
            heading,
            land.tan_slope[i] as f64,
            land.upslope[i] as f64,
            self.config.wind_limit,
        );
        let factor = match treat {
            t if t == Treatment::Wetline as u8 => self.config.wetline_factor,
            t if t == Treatment::Retardant as u8 => self.config.retardant_factor,
            _ => 1.0,
        };
        CellSpread {
            ros: (s.ros_head * M_PER_FT * factor) as f32,
            heading: s.heading as f32,
            ecc: s.eccentricity as f32,
            intensity_per_ros: (s.reaction_intensity * s.residence_time / 60.0) as f32,
            residence: s.residence_time as f32,
        }
    }

    fn recompute_all_spread(&mut self) {
        // Fuelbed depends only on (fuel model, moisture): compute it once per model.
        let m = self.weather.moisture;
        self.beds = (0..=255u8)
            .map(|f| {
                catalog()
                    .get(f)
                    .map_or_else(Fuelbed::default, |fm| Fuelbed::new(fm, &m))
            })
            .collect();
        let n = self.land.len();
        let this = &*self;
        #[cfg(feature = "parallel")]
        let spread: Vec<CellSpread> = (0..n)
            .into_par_iter()
            .map(|i| this.cell_spread(i))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let spread: Vec<CellSpread> = (0..n).map(|i| this.cell_spread(i)).collect();
        self.spread = spread;
    }

    /// Travel time (min) from burning cell `a` to cell `b` via stencil offset `k`.
    ///
    /// `width(c)` gives the barrier width of cell `c` (0 if passable). Paths that cross
    /// barrier cells are open only if the source's flame length in that direction is long
    /// enough to breach the barrier.
    #[inline]
    fn travel(
        &self,
        a: usize,
        b: usize,
        k: usize,
        sp: &impl Fn(usize) -> CellSpread,
        width: &impl Fn(usize) -> f32,
    ) -> f64 {
        let (dx, dy) = STENCIL[k];
        let w = self.land.width() as i64;
        let (ax, ay) = ((a as i64) % w, (a as i64) / w);
        let cell = |x: i64, y: i64| (y * w + x) as usize;
        let (sx, sy) = (dx.signum() as i64, dy.signum() as i64);
        // Width of the barrier this edge has to cross (0 = none).
        let crossing = match (dx.abs(), dy.abs()) {
            (1, 1) => width(cell(ax + sx, ay)).min(width(cell(ax, ay + sy))),
            (2, 1) => width(cell(ax + sx, ay)).max(width(cell(ax + sx, ay + sy))),
            (1, 2) => width(cell(ax, ay + sy)).max(width(cell(ax + sx, ay + sy))),
            (0, 2) | (2, 0) | (2, 2) => {
                let mid = width(cell(ax + sx, ay + sy));
                if mid <= 0.0 {
                    return f64::INFINITY; // only used to jump barriers
                }
                mid
            }
            _ => 0.0,
        };
        let azimuth = (dx as f32).atan2(-dy as f32);
        let (sa, sb) = (sp(a), sp(b));
        let (ra, rb) = (sa.ros_at(azimuth), sb.ros_at(azimuth));
        if ra <= 0.0 || rb <= 0.0 {
            return f64::INFINITY;
        }
        if crossing > 0.0
            && (sa.flame_length(ra) as f64) * self.config.breach_factor < crossing as f64
        {
            return f64::INFINITY;
        }
        let half = 0.5 * self.land.cell_size() * ((dx * dx + dy * dy) as f64).sqrt();
        half / ra as f64 + half / rb as f64
    }

    #[inline]
    fn neighbor(&self, i: usize, k: usize) -> Option<usize> {
        let (dx, dy) = STENCIL[k];
        let w = self.land.width() as i32;
        let (x, y) = ((i % w as usize) as i32 + dx, (i / w as usize) as i32 + dy);
        (x >= 0 && y >= 0 && x < w && y < self.land.height() as i32).then(|| (y * w + x) as usize)
    }

    fn burn(&mut self, i: usize, t: f64, src: Option<usize>) {
        self.arrival[i] = t;
        self.burned_cells += 1;
        let s = self.spread[i];
        let ros = match src {
            Some(a) => {
                let (ax, ay) = (
                    (a % self.land.width()) as f32,
                    (a / self.land.width()) as f32,
                );
                let (bx, by) = (
                    (i % self.land.width()) as f32,
                    (i / self.land.width()) as f32,
                );
                s.ros_at((bx - ax).atan2(ay - by))
            }
            None => s.ros,
        };
        self.flame_length[i] = s.flame_length(ros);
        // Display/observation dwell: the longer of flame residence and front crossing time.
        let crossing = if ros > 0.0 {
            self.land.cell_size() as f32 / ros
        } else {
            0.0
        };
        self.dwell[i] = s.residence.max(crossing);
        self.frontier.push(i as u32);

        let sp = |c: usize| self.spread[c];
        let width = |c: usize| self.barrier_width[c];
        let mut pushes = Vec::with_capacity(STENCIL.len());
        for k in 0..STENCIL.len() {
            let Some(b) = self.neighbor(i, k) else {
                continue;
            };
            if self.arrival[b].is_finite() {
                continue;
            }
            let cand = t + self.travel(i, b, k, &sp, &width);
            if cand < self.tentative[b] {
                pushes.push((b, cand));
            }
        }
        for (b, cand) in pushes {
            self.tentative[b] = cand;
            self.source[b] = i as u32;
            self.stamp[b] = self.stamp[b].wrapping_add(1);
            self.heap.push(Event {
                time: cand,
                cell: b as u32,
                stamp: self.stamp[b],
            });
        }
    }

    /// Best arrival time for unburned cell `b` given the current state at `self.now`,
    /// preserving the progress made along each edge under the old conditions.
    fn best_arrival(
        &self,
        b: usize,
        old_spread: &impl Fn(usize) -> CellSpread,
        old_width: &impl Fn(usize) -> f32,
    ) -> (f64, u32) {
        let now = self.now;
        let cur = |c: usize| self.spread[c];
        let cur_width = |c: usize| self.barrier_width[c];
        let mut best = (f64::INFINITY, u32::MAX);
        for k in 0..STENCIL.len() {
            // Reverse edge: neighbor `a = b + STENCIL[k]` reaches `b` via the opposite offset.
            let Some(a) = self.neighbor(b, k) else {
                continue;
            };
            if self.arrival[a] > now {
                continue;
            }
            let kk = opposite(k);
            let new_t = self.travel(a, b, kk, &cur, &cur_width);
            if new_t.is_infinite() {
                continue;
            }
            let old_t = self.travel(a, b, kk, old_spread, old_width);
            let remaining = if old_t.is_infinite() {
                1.0
            } else if self.source[b] == a as u32 && self.tentative[b].is_finite() {
                ((self.tentative[b] - now) / old_t).clamp(0.0, 1.0)
            } else {
                (1.0 - (now - self.arrival[a]) / old_t).clamp(0.0, 1.0)
            };
            let cand = now + remaining * new_t;
            if cand < best.0 {
                best = (cand, a as u32);
            }
        }
        best
    }

    fn set_tentative(&mut self, b: usize, (t, src): (f64, u32)) {
        self.tentative[b] = t;
        self.source[b] = src;
        self.stamp[b] = self.stamp[b].wrapping_add(1);
        if t.is_finite() {
            self.heap.push(Event {
                time: t,
                cell: b as u32,
                stamp: self.stamp[b],
            });
        }
    }

    /// Recompute all pending arrivals after a global change of conditions.
    fn rebuild_frontier(&mut self, old_spread: &impl Fn(usize) -> CellSpread) {
        let mut targets = Vec::new();
        let mut keep = Vec::with_capacity(self.frontier.len());
        for &a in &self.frontier {
            let a = a as usize;
            let mut open = false;
            for k in 0..STENCIL.len() {
                if let Some(b) = self.neighbor(a, k)
                    && self.arrival[b].is_infinite()
                    && !self.spread_of_fuel_is_zero(b)
                {
                    open = true;
                    targets.push(b);
                }
            }
            if open {
                keep.push(a as u32);
            }
        }
        self.frontier = keep;
        targets.sort_unstable();
        targets.dedup();
        let width = |c: usize| self.barrier_width[c];
        let updates: Vec<_> = targets
            .iter()
            .map(|&b| (b, self.best_arrival(b, old_spread, &width)))
            .collect();
        for (b, best) in updates {
            self.set_tentative(b, best);
        }
    }
}
