//! Ember spotting from surface fires.
//!
//! Two pieces are ported from the USFS `behave` library (public domain), the engine of
//! BehavePlus:
//! - maximum spotting distance from a surface fire on flat terrain (Albini 1979, 1983;
//!   `Spot::calculateSpottingDistanceFromSurfaceFire`)
//! - the probability that a firebrand ignites the fuel it lands in (Schroeder 1969;
//!   `Ignite::calculateFirebrandIgnitionProbability`)
//!
//! How many embers a burning cell launches and how far short of the maximum they land is
//! not in BehavePlus: the engine draws those from `SimConfig` parameters (see `engine.rs`).

use crate::surface::FT_PER_M;

const MPH_PER_MPS: f64 = 3600.0 / 1609.344;
const M_PER_MILE: f64 = 1609.344;

/// Maximum flat-terrain spotting distance (m) for embers lofted by a surface fire.
///
/// `flame_length` in m, `wind_20ft` the 20-ft open wind in m/s, `cover_height` the height
/// (m) of the vegetation downwind that embers must clear.
pub fn surface_fire_max_spot_distance(flame_length: f64, wind_20ft: f64, cover_height: f64) -> f64 {
    let wind = wind_20ft * MPH_PER_MPS;
    let flame = flame_length * FT_PER_M;
    if wind <= 1e-7 || flame <= 1e-7 {
        return 0.0;
    }
    // Thermal energy as a function of wind, and Byram's intensity back from flame length.
    let f = 322.0 * (0.474 * wind).powf(-1.01);
    let byrams = (flame / 0.45).powf(1.0 / 0.46);
    if f * byrams < 1e-7 {
        return 0.0;
    }
    let firebrand_height = 1.055 * (f * byrams).sqrt(); // ft
    let critical = 2.2 * firebrand_height.powf(0.337) - 4.0;
    let cover = (cover_height * FT_PER_M).max(critical);
    if cover <= 1e-7 {
        return 0.0;
    }
    let drift = 0.000278 * wind * firebrand_height.powf(0.643);
    let ratio = firebrand_height / cover;
    let flat = 0.000718 * wind * cover.sqrt() * (0.362 + ratio.sqrt() / 2.0 * ratio.ln()) + drift;
    flat.max(0.0) * M_PER_MILE
}

/// Probability (0-1) that a firebrand ignites fine fuel with 1-h moisture `dead_1h`
/// (fraction), at `air_temperature` (°C) with `sun_shade` (fraction of fuel shaded, 0-1).
pub fn firebrand_ignition_probability(air_temperature: f64, sun_shade: f64, dead_1h: f64) -> f64 {
    // Fuel is warmer than air in the sun: +25 °F unshaded, +5 °F fully shaded.
    let air_f = air_temperature * 9.0 / 5.0 + 32.0;
    let fuel_f = air_f + 25.0 - 20.0 * sun_shade.clamp(0.0, 1.0);
    let t = (fuel_f - 32.0) * 5.0 / 9.0;
    let m = dead_1h;
    let heat_of_ignition = (144.51 - 0.26600 * t - 0.00058 * t * t - t * m
        + 18.5400 * (1.0 - (-15.1 * m).exp())
        + 640.000 * m)
        .min(400.0);
    let x = 0.1 * (400.0 - heat_of_ignition);
    (0.000048 * x.powf(4.3) / 50.0).clamp(0.0, 1.0)
}
