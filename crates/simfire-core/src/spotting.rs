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

/// Maximum flat-terrain spotting distance (m) from an active crown fire (Albini 1979 plume
/// model, behave `CrownFirebrandProcessor` with a 0.5 mm ember and 20-ft wind).
///
/// `canopy_height` in m, `intensity` the crown fireline intensity in kW/m (at least
/// 1000 kW/m, otherwise 0), `wind_20ft` in m/s.
pub fn active_crown_max_spot_distance(canopy_height: f64, intensity: f64, wind_20ft: f64) -> f64 {
    const WIND_HEIGHT: f64 = 6.096;
    const EMBER_DIAM_MM: f64 = 0.5;
    const DELTA_STEP: f64 = 0.2;
    let wind_kmh = wind_20ft * 3.6;
    let h = canopy_height;
    if !(h > 0.1 && wind_kmh > 0.1 && intensity >= 1000.0) {
        return 0.0;
    }
    // Wind at the canopy top (m/s).
    let canopy_wind = wind_kmh / (3.6 * (1.0 + (1.0 + 2.94 * (WIND_HEIGHT / h)).ln()));

    // Flame height above the canopy: solve y ln y = con by bisection.
    let con = 7.791e-03 * intensity / (h * canopy_wind);
    let (mut ylo, mut yhi) = (1.0_f64, con.exp());
    let flame_ht = loop {
        let y = 0.5 * (ylo + yhi);
        let test = y * y.ln();
        if (test - con).abs() <= 1.0e-06 {
            break h * (y - 1.0) / 2.94;
        }
        if test >= con {
            yhi = y;
        } else {
            ylo = y;
        }
        if yhi - ylo < 1e-15 {
            break h * (y - 1.0) / 2.94; // converged as far as f64 allows
        }
    };

    // Plume boundary conditions at the flame tip (normalized by canopy height).
    let hf = flame_ht / h;
    let uc = canopy_wind / (9.82 * h).sqrt();
    let qfac = 0.00838 / (uc * uc);
    let rfc = 1.0 + 2.94 * hf;
    let log_rfc = rfc.ln();
    let fm0 = 0.468 * rfc * log_rfc;
    let uf = 1.3765 * (hf + rfc * log_rfc * log_rfc) / fm0;
    let ctn2f = rfc - 1.0 + rfc * log_rfc * log_rfc;
    let tang = 1.40 * hf / (uc * ctn2f.sqrt());
    let ang = tang.atan();
    let wf = tang * uf;
    let vf = (uf * uf + wf * wf).sqrt();
    let rhof = 0.6;
    let bf = fm0 / (rhof * vf);

    // Loft: climb plume layers until the vertical flow can no longer hold the ember.
    let dlosmm = 0.064 * h;
    let eta = (EMBER_DIAM_MM + dlosmm) / dlosmm;
    let xc2 = hf / ang.tan();
    let fmadd = 0.2735 * fm0;
    let hfarg = 1.0 + 2.94 * hf;
    let fmuadd = 0.3765 * (hf + hfarg * hfarg.ln() * hfarg.ln());
    let dmwfac = 2.0 * fm0 / (3.0 * uc * uc);
    let tratf = 2.0 * fm0 / 3.0;
    let (mut sing, mut cosg) = (ang.sin(), ang.cos());
    let (mut delx, mut delz) = (0.5 * bf * sing, 0.5 * bf * cosg);
    let (mut x, mut z, mut v) = (xc2, hf, vf);
    let mut fmw = fm0 * wf;
    let (mut xb_lo, mut zb_lo) = (delx, 0.0);
    let (mut xb_hi, mut zb_hi) = (xc2 + delx, hf - delz);
    let mut q_hi = 0.5 * rhof * wf * wf;
    let mut layer = 1u32;
    let (loft_x, loft_z) = loop {
        if q_hi < qfac * (zb_hi + eta) {
            break (xb_lo, zb_lo);
        }
        layer += 1;
        x += DELTA_STEP * cosg;
        let dz = DELTA_STEP * sing;
        z += dz;
        let zarg = 1.0 + 2.94 * z;
        let lz = zarg.ln();
        let fm = 0.34 * zarg * lz + fmadd;
        let fmu = z + 0.34 * zarg * lz * lz + fmuadd;
        let u = fmu / fm;
        fmw += (dmwfac / v) * dz;
        let w = fmw / fm;
        v = (u * u + w * w).sqrt();
        let trat = 1.0 + tratf / fm;
        let b = fm * trat / v;
        sing = w / v;
        cosg = u / v;
        delx = 0.5 * b * sing;
        delz = 0.5 * b * cosg;
        q_hi = 0.5 * w * w / trat;
        xb_lo = xb_hi;
        xb_hi = x + delx;
        zb_lo = zb_hi;
        zb_hi = z - delz;
        if layer as f64 * DELTA_STEP > 10000.0 {
            // behave stops here without setting the loft point; drift is from (0, 0).
            break (0.0, 0.0);
        }
    };

    // Downwind drift from the loft point.
    let f0 = 1.0 + 2.94 * loft_z;
    let f1 = (eta / (eta + loft_z)).sqrt();
    let f2 = (eta / (eta - 0.34)).sqrt();
    let f3 = f2 / f1;
    let f2log = ((f2 + 1.0) / (f2 - 1.0)).ln();
    let f3log = ((f3 + 1.0) / (f3 - 1.0)).ln();
    let f = 1.0 + f0.ln() - f1 + (f3log - f2log) / f3;
    let drift_x = 10.9 * f * uc * (loft_z + eta).sqrt();
    h * (loft_x + drift_x)
}
