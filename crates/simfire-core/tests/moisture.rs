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

// ---- rain (Cohen and Deeming 1985, NFDRS 1978 rain values) ---------------------------

/// Steady overcast weather: no sun, a fixed EMC, so only rain moves the fuels.
fn overcast(wind: f64, rain: f64) -> Weather {
    Weather {
        wind_speed: wind,
        wind_from: 270.0,
        moisture: Moisture::DRY,
        air_temperature: 25.0,
        relative_humidity: 20.0,
        cloud_cover: 1.0,
        precipitation: rain,
        ..Default::default()
    }
}

#[test]
fn rain_wets_fine_fuels_first_and_they_dry_back() {
    let mut sim = Simulation::new(flat(10, 10, GR2), overcast(0.0, 0.0), config(13.0, 196.0));
    sim.advance(60.0);
    let before = [0, 1, 2].map(|k| mean(&sim.dead_moisture(k)) as f64);
    sim.set_weather(overcast(0.0, 2.0));
    sim.advance(60.0);
    let after_1h = [0, 1, 2].map(|k| mean(&sim.dead_moisture(k)) as f64);
    let rise = [0, 1, 2].map(|k| after_1h[k] - before[k]);
    assert!(
        rise[0] > rise[1] && rise[1] > rise[2] && rise[2] > 0.0,
        "{rise:?}"
    );
    // 1-h fuels relax toward MC1 = 35 % (Cohen and Deeming 1985, p. 4) with a 1 h timelag.
    let one = 0.35 + (before[0] - 0.35) * (-1.0f64).exp();
    assert!((after_1h[0] - one).abs() < 1e-5, "{} vs {one}", after_1h[0]);
    // 10-h fuels follow w(s) = 76 % + 5.4 % / h * s, sampled at mid-hour (78.7 %).
    let ten = 0.787 + (before[1] - 0.787) * (-0.1f64).exp();
    assert!((after_1h[1] - ten).abs() < 1e-5, "{} vs {ten}", after_1h[1]);

    sim.advance(5.0 * 60.0);
    let wet = [0, 1, 2].map(|k| mean(&sim.dead_moisture(k)) as f64);
    assert!(wet[0] > 0.34 && wet[1] > 0.4, "{wet:?}");
    // Rain stops: fuels dry back toward the EMC through their timelags.
    sim.set_weather(overcast(0.0, 0.0));
    sim.advance(6.0 * 60.0);
    let dry = [0, 1, 2].map(|k| mean(&sim.dead_moisture(k)) as f64);
    assert!(dry[0] < before[0] + 0.01, "1-h {} vs {}", dry[0], before[0]);
    assert!(dry[1] < wet[1] && dry[1] > before[1], "{dry:?}");
    assert!(dry[2] <= wet[2] + 1e-6 && dry[2] > before[2], "{dry:?}");
}

#[test]
fn rain_from_the_start_sets_fine_fuels_wet() {
    let sim = Simulation::new(flat(5, 5, GR2), overcast(0.0, 1.0), config(13.0, 196.0));
    assert!(sim.dead_moisture(0).iter().all(|&m| m == 0.35));
}

/// FNV-1a over the bits of every arrival time and modeled moisture value.
fn fingerprint(sim: &Simulation) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bits: u64| {
        h ^= bits;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for &t in sim.arrival() {
        eat(t.to_bits());
    }
    for k in 0..3 {
        for m in sim.dead_moisture(k) {
            eat(m.to_bits() as u64);
        }
    }
    h
}

#[test]
fn no_rain_is_bit_identical_to_the_model_without_rain() {
    // Pinned on `v3` at c3d3e49, before precipitation existed (same scenario, no
    // `precipitation` field): adding rain must not move dry-weather results at all.
    // Re-pinned for backlog N8 (piecewise edge progress across condition changes, long
    // edges charged through the cells they cross): the same 7,225 cells burn, 1,369
    // arrivals move, by +0.37 min on average and at most 5.9 min.
    let land = ridge(120, 61);
    let mut sim = Simulation::new(land, weather(5.0), config(10.0, 220.0));
    sim.ignite(10, 30);
    let mut humid = weather(3.0);
    humid.diurnal = None;
    humid.relative_humidity = 70.0;
    humid.cloud_cover = 0.6;
    sim.schedule_weather(300.0, humid);
    sim.advance(900.0);
    assert_eq!(fingerprint(&sim), PINNED_DRY_FINGERPRINT);
}
const PINNED_DRY_FINGERPRINT: u64 = 6_542_536_496_929_534_402;

#[test]
fn rain_schedule_is_independent_of_step_size() {
    let land = ridge(120, 61);
    let run = |step: f64| {
        let mut sim = Simulation::new(land.clone(), weather(5.0), config(10.0, 220.0));
        sim.ignite(10, 30);
        let mut rain = weather(5.0);
        rain.precipitation = 1.5;
        sim.schedule_weather(130.0, rain.clone());
        rain.precipitation = 4.0;
        sim.schedule_weather(200.0, rain);
        sim.schedule_weather(310.0, weather(5.0));
        let mut t = 0.0;
        while t < 900.0 {
            sim.advance(step);
            t += step;
        }
        sim
    };
    let (big, small) = (run(900.0), run(7.0));
    assert_eq!(big.arrival(), small.arrival());
    for k in 0..3 {
        assert_eq!(big.dead_moisture(k), small.dead_moisture(k));
    }
    assert!(big.burned_cells() > 100);
}

#[test]
fn sustained_rain_stops_a_fire_that_resumes_after_drying() {
    let land = flat(200, 40, GR2);
    let mut sim = Simulation::new(land.clone(), overcast(4.0, 0.0), config(13.0, 196.0));
    sim.ignite(5, 20);
    sim.advance(30.0);
    let at_rain = sim.burned_cells();
    assert!(at_rain > 10, "{at_rain}");
    // Without rain the fire keeps running.
    let mut dry = sim.clone();
    dry.advance(6.0 * 60.0);
    // Six hours of rain.
    sim.set_weather(overcast(4.0, 2.0));
    sim.advance(60.0);
    let after_1h = sim.burned_cells();
    sim.advance(5.0 * 60.0);
    let after_6h = sim.burned_cells();
    assert!(
        dry.burned_cells() > 3 * at_rain,
        "{} vs {at_rain}",
        dry.burned_cells()
    );
    assert_eq!(after_6h, after_1h, "the fire kept spreading in the rain");
    assert!(after_6h < dry.burned_cells() / 2);
    // Rain stops; once the fine fuels dry the fire runs again.
    sim.set_weather(overcast(4.0, 0.0));
    sim.advance(6.0 * 60.0);
    assert!(
        sim.burned_cells() > 2 * after_6h,
        "{} vs {after_6h}",
        sim.burned_cells()
    );
}

/// A ridge sim with a changing, partly rainy schedule, as a replay builds one.
fn spinup_sim(spotting: bool, seed: u64) -> Simulation {
    let mut cfg = config(5.0, 200.0);
    cfg.spotting = spotting;
    cfg.seed = seed;
    let mut sim = Simulation::new(ridge(48, 48), weather(3.0), cfg);
    for h in 1..80 {
        let mut w = weather(2.0 + (h % 7) as f64);
        w.diurnal = None;
        w.air_temperature = 15.0 + (h % 24) as f64;
        w.relative_humidity = 70.0 - (h % 24) as f64 * 2.0;
        w.cloud_cover = if h % 11 == 0 { 0.8 } else { 0.1 };
        w.precipitation = if (30..36).contains(&h) { 1.5 } else { 0.0 };
        sim.schedule_weather(h as f64 * 60.0 + 7.0, w);
    }
    sim
}

#[test]
fn a_saved_spin_up_resumes_exactly() {
    // Spin up in uneven steps, stopping inside the rain and away from any update.
    let spin = 60.0 * 33.0 + 25.0;
    let mut a = spinup_sim(false, 0);
    a.advance(100.0);
    a.advance(spin - 100.0);
    let state = a.moisture_state().expect("moisture model on");
    assert!(state.rain_start.is_some(), "the state should be mid-rain");
    assert_eq!(state.time, spin);
    // A fresh sim with other fire options picks it up and matches from there.
    let mut b = spinup_sim(true, 9);
    b.try_resume_moisture(state.clone()).unwrap();
    assert_eq!(b.moisture_state().unwrap(), state);
    assert_eq!(b.rate_of_spread(), a.rate_of_spread());
    let mut a2 = spinup_sim(true, 9);
    a2.advance(spin);
    // Dry out after the rain, then burn.
    for s in [&mut a2, &mut b] {
        s.advance(60.0 * 20.0);
        assert!(s.ignite(24, 24));
        s.advance(60.0 * 30.0);
    }
    assert!(a2.burned_cells() > 50);
    assert_eq!(a2.arrival(), b.arrival());
    assert_eq!(a2.moisture_state(), b.moisture_state());
    // Once a fire is burning (or with the model off) there is nothing to resume into.
    let mut later = state.clone();
    later.time = a2.time() + 1.0;
    later.updated = later.time;
    later.next_update = later.time + 60.0;
    assert!(a2.try_resume_moisture(later).is_err());
    let mut off = Simulation::new(ridge(48, 48), weather(3.0), SimConfig::default());
    assert!(off.moisture_state().is_none());
    assert!(off.try_resume_moisture(state.clone()).is_err());
    let mut short = state.clone();
    short.dead.pop();
    assert!(spinup_sim(false, 0).try_resume_moisture(short).is_err());
    let mut stale = state;
    stale.next_update = stale.time;
    assert!(spinup_sim(false, 0).try_resume_moisture(stale).is_err());
}
