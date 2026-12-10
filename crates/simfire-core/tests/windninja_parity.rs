//! Parity of the terrain wind solver (`simfire_core::wind`) with WindNinja.
//!
//! References in `tests/data/windninja/` come from WindNinja's own CLI
//! (`tools/windninja_oracle/`): an idealized hill (strong and light wind), a ridge with a
//! saddle, and two real 30 m LANDFIRE DEM crops (Post Fire near Gorman, CA, and the slopes
//! above Lake Chelan, WA). Each case runs the mass-conserving solver with domain-average
//! initialization, grass roughness and the mesh on the DEM cells, so both solvers see the
//! same mesh and equations.
//!
//! Tolerances. The port follows WindNinja's algorithm step by step (mesh, one-point
//! quadrature, boundary conditions, SSOR-preconditioned CG from zero with its 0.1 relative
//! residual stopping rule, stress smoothing, output interpolation), so differences come
//! only from floating-point summation order, WindNinja's float32 output and the 4-decimal
//! reference files. With a loose stopping rule, a different summation order could stop CG
//! one iteration earlier or later, which would move the field visibly; the test would show
//! that as a large error, not hide it. The bounds below are a few times the observed errors
//! (printed with `cargo test --test windninja_parity -- --nocapture`), well below what
//! matters for fire spread (a 20-ft wind error of 0.05 m/s is about 0.1 mph).

use simfire_core::wind::{TerrainWind, WindConfig};

struct Case {
    name: &'static str,
    nx: usize,
    ny: usize,
    cell_size: f64,
    latitude: f64,
    speed: f64,
    from: f64,
    height: f64,
    elevation: Vec<f32>,
    u: Vec<f64>,
    v: Vec<f64>,
}

fn load(name: &'static str) -> Case {
    let path = format!(
        "{}/tests/data/windninja/{name}.txt",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let mut header = std::collections::BTreeMap::new();
    for _ in 0..7 {
        let l = lines.next().unwrap();
        let (k, v) = l.split_once(' ').unwrap();
        header.insert(k.to_string(), v.parse::<f64>().unwrap());
    }
    let nx = header["nx"] as usize;
    let ny = header["ny"] as usize;
    let mut grid = |label: &str| -> Vec<f64> {
        assert_eq!(
            lines.next(),
            Some(label),
            "{name}: expected section {label}"
        );
        let mut out = Vec::with_capacity(nx * ny);
        for _ in 0..ny {
            out.extend(
                lines
                    .next()
                    .unwrap()
                    .split(' ')
                    .map(|x| x.parse::<f64>().unwrap()),
            );
        }
        assert_eq!(out.len(), nx * ny);
        out
    };
    let elevation = grid("elevation").into_iter().map(|e| e as f32).collect();
    let u = grid("u");
    let v = grid("v");
    Case {
        name,
        nx,
        ny,
        cell_size: header["cell_size"],
        latitude: header["latitude"],
        speed: header["speed"],
        from: header["from"],
        height: header["height"],
        elevation,
        u,
        v,
    }
}

fn quantile(mut xs: Vec<f64>, q: f64) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[((xs.len() - 1) as f64 * q).round() as usize]
}

/// Absolute angle difference in degrees, in [0, 180].
fn angle_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

struct Errors {
    speed_median: f64,
    speed_p95: f64,
    speed_max: f64,
    dir_median: f64,
    dir_p95: f64,
    dir_max: f64,
    iterations: usize,
}

fn compare(name: &'static str) -> Errors {
    let c = load(name);
    let config = WindConfig {
        latitude: c.latitude,
        input_height: c.height,
        output_height: c.height,
        ..WindConfig::default()
    };
    let solver = TerrainWind::new(&c.elevation, c.nx, c.ny, c.cell_size, config).unwrap();
    let field = solver.solve(c.speed, c.from).unwrap();
    let mut ds = Vec::new();
    let mut dd = Vec::new();
    for i in 0..c.nx * c.ny {
        let ref_speed = c.u[i].hypot(c.v[i]);
        let ref_from = (-(c.u[i].atan2(-c.v[i]))).to_degrees().rem_euclid(360.0);
        ds.push((field.speed[i] as f64 - ref_speed).abs());
        dd.push(angle_diff(field.direction[i] as f64, ref_from));
    }
    let e = Errors {
        speed_median: quantile(ds.clone(), 0.5),
        speed_p95: quantile(ds.clone(), 0.95),
        speed_max: quantile(ds, 1.0),
        dir_median: quantile(dd.clone(), 0.5),
        dir_p95: quantile(dd.clone(), 0.95),
        dir_max: quantile(dd, 1.0),
        iterations: field.iterations,
    };
    println!(
        "{:20} speed |err| median {:.4} p95 {:.4} max {:.4} m/s; direction |err| median {:.3} \
         p95 {:.3} max {:.3} deg; {} CG iterations",
        c.name,
        e.speed_median,
        e.speed_p95,
        e.speed_max,
        e.dir_median,
        e.dir_p95,
        e.dir_max,
        e.iterations
    );
    e
}

fn check(name: &'static str) {
    let e = compare(name);
    assert!(
        e.speed_p95 <= 0.02,
        "{name}: speed p95 error {}",
        e.speed_p95
    );
    assert!(
        e.speed_max <= 0.05,
        "{name}: speed max error {}",
        e.speed_max
    );
    assert!(
        e.dir_p95 <= 0.1,
        "{name}: direction p95 error {}",
        e.dir_p95
    );
    assert!(
        e.dir_max <= 0.5,
        "{name}: direction max error {}",
        e.dir_max
    );
}

#[test]
fn gaussian_hill() {
    check("gaussian_hill");
}

#[test]
fn gaussian_hill_light_wind() {
    check("gaussian_hill_light");
}

#[test]
fn ridge_with_saddle() {
    check("ridge");
}

#[test]
fn post_fire_terrain() {
    check("post_2024");
}

#[test]
fn chelan_hills_terrain() {
    check("chelan_hills");
}

/// How far WindNinja's loose stopping rule (0.1) leaves the field from a converged solve.
/// Informational: `cargo test --release --test windninja_parity -- --ignored --nocapture`.
#[test]
#[ignore]
fn stopping_rule_effect() {
    for name in ["gaussian_hill", "ridge", "post_2024", "chelan_hills"] {
        let c = load(name);
        let solve = |tolerance: f64| {
            let config = WindConfig {
                latitude: c.latitude,
                tolerance,
                ..WindConfig::default()
            };
            TerrainWind::new(&c.elevation, c.nx, c.ny, c.cell_size, config)
                .unwrap()
                .solve(c.speed, c.from)
                .unwrap()
        };
        let (a, b) = (solve(0.1), solve(1e-8));
        let ds: Vec<f64> = a
            .speed
            .iter()
            .zip(&b.speed)
            .map(|(x, y)| (x - y).abs() as f64)
            .collect();
        let dd: Vec<f64> = (a.direction.iter().zip(&b.direction))
            .map(|(x, y)| angle_diff(*x as f64, *y as f64))
            .collect();
        println!(
            "{name}: tolerance 0.1 vs 1e-8 ({} vs {} iterations): speed |diff| median {:.3} p95 \
             {:.3} max {:.3} m/s; direction median {:.2} p95 {:.2} max {:.2} deg",
            a.iterations,
            b.iterations,
            quantile(ds.clone(), 0.5),
            quantile(ds.clone(), 0.95),
            quantile(ds, 1.0),
            quantile(dd.clone(), 0.5),
            quantile(dd.clone(), 0.95),
            quantile(dd, 1.0)
        );
    }
}
