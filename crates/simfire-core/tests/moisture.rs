//! The dead fuel moisture model in the engine: it follows the daily cycle and the sun over
//! terrain, carries state across weather changes, and stays independent of step size.

use std::sync::Arc;

use simfire_core::{Clock, DiurnalCycle, Landscape, Moisture, SimConfig, Simulation, Weather};

const GR2: u8 = 102;
const TU5: u8 = 165;

const CYCLE: DiurnalCycle = DiurnalCycle {
    temp_min: 12.0,
    temp_max: 32.0,
    rh_min: 12.0,
    rh_max: 65.0,
};

fn flat(w: usize, h: usize, fuel: u8) -> Arc<Landscape> {
    let n = w * h;
    Arc::new(Landscape::new(w, h, 30.0, vec![fuel; n], vec![100.0; n], None, None).unwrap())
}

/// An east-west ridge along the middle row: one half faces north, the other south.
fn ridge(w: usize, h: usize) -> Arc<Landscape> {
    let mid = (h / 2) as f32;
    let elev = (0..w * h)
        .map(|i| 500.0 - 15.0 * ((i / w) as f32 - mid).abs())
        .collect();
    Arc::new(Landscape::new(w, h, 30.0, vec![GR2; w * h], elev, None, None).unwrap())
}

fn weather(wind: f64) -> Weather {
    Weather {
        wind_speed: wind,
        wind_from: 270.0,
        moisture: Moisture::DRY,
        diurnal: Some(CYCLE),
        ..Default::default()
    }
}

fn config(start_hour: f64, day_of_year: f64) -> SimConfig {
    SimConfig {
        spotting: false,
        moisture_model: true,
        clock: Clock {
            latitude: 37.0,
            day_of_year,
            start_hour,
        },
        ..Default::default()
    }
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

#[test]
fn fine_fuels_follow_the_daily_cycle() {
    // Start at 06:00 and step through a day, sampling the 1-h moisture every hour.
    let mut sim = Simulation::new(flat(20, 20, GR2), weather(0.0), config(6.0, 196.0));
    let mut series = vec![mean(&sim.dead_moisture(0))];
    for _ in 0..24 {
        sim.advance(60.0);
        series.push(mean(&sim.dead_moisture(0)));
    }
    let (lo, hi) = series.iter().enumerate().fold((0, 0), |(lo, hi), (h, &m)| {
        (
            if m < series[lo] { h } else { lo },
            if m > series[hi] { h } else { hi },
        )
    });
    // Driest in the afternoon, wettest around dawn.
    assert!(
        (8..=11).contains(&lo),
        "driest at hour {} ({series:?})",
        6 + lo
    );
    assert!(
        hi <= 1 || hi >= 22,
        "wettest at hour {} ({series:?})",
        6 + hi
    );
    assert!(series[hi] > 2.0 * series[lo], "{series:?}");
    // 10-h fuels move far less than 1-h fuels over the day.
    let ten = sim.dead_moisture(1);
    assert!((mean(&ten) - 0.07).abs() < 0.04);
}

#[test]
fn afternoon_fires_run_faster_than_night_fires() {
    let ros_at = |hour: f64| {
        let sim = Simulation::new(flat(20, 20, GR2), weather(4.0), config(hour, 196.0));
        // 1-h fuels start at their equilibrium for the hour.
        sim.rate_of_spread()[210]
    };
    let (day, night) = (ros_at(14.0), ros_at(3.0));
    assert!(day > 1.5 * night, "day {day} vs night {night}");
}

#[test]
fn south_slopes_dry_out_more_than_north_slopes() {
    // October, so the sun favors south slopes over flat ground too; run through midday.
    let land = ridge(10, 41);
    let mut sim = Simulation::new(land.clone(), weather(0.0), config(8.0, 288.0));
    sim.advance(6.0 * 60.0);
    let m = sim.dead_moisture(0);
    let (mut south, mut north) = (Vec::new(), Vec::new());
    for (i, (&tan, &up)) in land.tan_slope().iter().zip(land.upslope()).enumerate() {
        if tan > 0.4 {
            // A slope that rises to the north faces south.
            if up.cos() > 0.9 {
                south.push(m[i]);
            } else if up.cos() < -0.9 {
                north.push(m[i]);
            }
        }
    }
    assert!(!south.is_empty() && !north.is_empty());
    let (s, n) = (mean(&south), mean(&north));
    // At 12% RH every equilibrium is low, so compare relatively.
    assert!(s * 1.15 < n, "south {s} vs north {n}");
}

#[test]
fn canopy_shade_keeps_fuels_moister() {
    let (w, h) = (10, 10);
    let n = w * h;
    let shaded = Arc::new(
        Landscape::new(
            w,
            h,
            30.0,
            vec![TU5; n],
            vec![100.0; n],
            Some(vec![0.8; n]),
            Some(vec![15.0; n]),
        )
        .unwrap(),
    );
    let open = flat(w, h, TU5);
    let at_noon = |land| {
        let mut sim = Simulation::new(land, weather(0.0), config(9.0, 196.0));
        sim.advance(4.0 * 60.0);
        mean(&sim.dead_moisture(0))
    };
    let (s, o) = (at_noon(shaded), at_noon(open));
    assert!(s > o + 0.01, "shaded {s} vs open {o}");
}

#[test]
fn moisture_state_survives_weather_changes_and_step_size() {
    let land = ridge(120, 61);
    let run = |step: f64| {
        let mut sim = Simulation::new(land.clone(), weather(5.0), config(10.0, 220.0));
        sim.ignite(10, 30);
        let mut wet = weather(5.0);
        wet.wind_from = 250.0;
        wet.diurnal = None;
        wet.air_temperature = 15.0;
        wet.relative_humidity = 80.0;
        wet.moisture = Moisture::WET;
        sim.schedule_weather(250.0, wet);
        let mut t = 0.0;
        while t < 600.0 {
            sim.advance(step);
            t += step;
        }
        sim
    };
    let (big, small) = (run(600.0), run(7.0));
    assert_eq!(big.arrival(), small.arrival());
    assert_eq!(big.dead_moisture(0), small.dead_moisture(0));
    // The humid spell wets the fine fuels but the 10-h class keeps most of its dryness:
    // the weather's own (wet) dead moisture values do not reset the modeled state.
    let ten = mean(&big.dead_moisture(1));
    assert!(ten < 0.11, "10-h {ten}");
    assert!(mean(&big.dead_moisture(0)) > 0.12);
    assert!(big.burned_cells() > 100);
}

#[test]
fn model_off_matches_the_weather_values() {
    let mut cfg = config(14.0, 196.0);
    cfg.moisture_model = false;
    let sim = Simulation::new(flat(5, 5, GR2), weather(0.0), cfg);
    assert!(sim.dead_moisture(0).iter().all(|&m| m == 0.06));
    assert!(sim.dead_moisture(2).iter().all(|&m| m == 0.08));
}
