//! Inspect an executed trajectory and score it with the current Map metric.
//!
//! cargo run -p runtime_core --example trajectory_probe -- score.json 1001
//! Add `map` as the third argument to use the default Map provider profile.
//! The default `manual-flight` profile uses its existing exterior geometry
//! continuation. Neither profile applies gravity, friction, or bowl forces.
//! Quadrature is a sampled diagnostic, not a length/error certificate.

use num_complex::Complex64;
use runtime_core::manifold::{induced_metric, ManifoldConfig};
use runtime_core::trajectory::{Jet, TRAJECTORY_VERSION};
use runtime_core::trajectory_io::{decode_score, jet_values};
use serde::Serialize;
use std::{env, fs, io};

#[derive(Serialize)]
struct Sample {
    time: f64,
    values: [f64; 8],
    euclidean_speed: f64,
    metric_speed: Option<f64>,
    geometry_error: Option<String>,
}

#[derive(Serialize)]
struct Refusal {
    time: f64,
    position: [f64; 2],
    reason: String,
}

#[derive(Serialize)]
struct Report {
    trajectory_version: &'static str,
    metric_authority: &'static str,
    metric_profile: String,
    metric_epsilon: f64,
    metric_d_ref: f64,
    metric_lambda_sq: f64,
    geometry_initialization_error: Option<String>,
    execution_changed_by_metric: bool,
    forces_applied: bool,
    length_method: &'static str,
    requested_uniform_samples: usize,
    sample_count: usize,
    interval: [f64; 2],
    euclidean_length_estimate: f64,
    intrinsic_length_estimate: Option<f64>,
    covered_intrinsic_length_estimate: f64,
    metric_covered_seconds: f64,
    geometry_refusal_count: usize,
    geometry_refusal_examples: Vec<Refusal>,
    samples: Vec<Sample>,
}

fn metric_speed(jet: Jet, config: &ManifoldConfig) -> Result<f64, String> {
    let g = induced_metric(Complex64::new(jet.position[0], jet.position[1]), config)?;
    if g.into_iter().flatten().any(|x| !x.is_finite()) {
        return Err("metric returned nonfinite coefficients".to_owned());
    }
    let [x, y] = jet.velocity;
    let square = x * (g[0][0] * x + g[0][1] * y) + y * (g[1][0] * x + g[1][1] * y);
    if !square.is_finite() || square < 0.0 {
        return Err("metric speed is negative or not representable".to_owned());
    }
    Ok(square.sqrt())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let path = args
        .next()
        .ok_or("expected trajectory JSON path and sample count")?;
    let sample_count: usize = args
        .next()
        .ok_or("expected sample count (at least 2)")?
        .parse()?;
    if !(2..=1_000_001).contains(&sample_count) {
        return Err("diagnostic sample count must be between 2 and 1000001".into());
    }
    let profile = args.next().unwrap_or_else(|| "manual-flight".to_owned());
    let config = match profile.as_str() {
        "manual-flight" => ManifoldConfig::manual_flight_bowl(),
        "map" => ManifoldConfig::default(),
        _ => return Err("metric profile must be manual-flight or map".into()),
    };
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    let score = decode_score(&fs::read_to_string(path)?)?;
    let start = score.knots()[0].time;
    let end = score.knots().last().unwrap().time;
    let span = end - start;
    if !span.is_finite() {
        return Err("uniform diagnostic sampling requires a representable total time span".into());
    }
    let mut times: Vec<_> = (0..sample_count)
        .map(|i| {
            if i == sample_count - 1 {
                end
            } else {
                start + span * (i as f64 / (sample_count - 1) as f64)
            }
        })
        .chain(score.knots().iter().map(|knot| knot.time))
        .collect();
    times.sort_by(f64::total_cmp);
    times.dedup();

    // Compile/evaluate the curve before asking the metric anything. Missing or
    // refused geometry never becomes a motion clamp, hold, or fallback path.
    let evaluated = times
        .iter()
        .map(|&time| score.sample(time))
        .collect::<Result<Vec<_>, _>>()?;
    let geometry_initialization_error =
        runtime_core::distance_field::load_builtin_distance_field("mandelbrot_default").err();
    let mut refusal_count = 0;
    let mut refusals = Vec::new();
    let mut samples = Vec::with_capacity(times.len());
    for (&time, jet) in times.iter().zip(evaluated) {
        let euclidean_speed = jet.velocity[0].hypot(jet.velocity[1]);
        if !euclidean_speed.is_finite() {
            return Err("Euclidean speed is not representable for this diagnostic".into());
        }
        let metric = metric_speed(jet, &config);
        if let Err(reason) = &metric {
            refusal_count += 1;
            if refusals.len() < 5 {
                refusals.push(Refusal {
                    time,
                    position: jet.position,
                    reason: reason.clone(),
                });
            }
        }
        let (metric_speed, geometry_error) = match metric {
            Ok(speed) => (Some(speed), None),
            Err(error) => (None, Some(error)),
        };
        samples.push(Sample {
            time,
            values: jet_values(jet),
            euclidean_speed,
            metric_speed,
            geometry_error,
        });
    }
    let mut euclidean_length = 0.0;
    let mut covered_length = 0.0;
    let mut covered_time = 0.0;
    for pair in samples.windows(2) {
        let dt = pair[1].time - pair[0].time;
        euclidean_length += (pair[0].euclidean_speed * 0.5 + pair[1].euclidean_speed * 0.5) * dt;
        if let (Some(a), Some(b)) = (pair[0].metric_speed, pair[1].metric_speed) {
            covered_length += (a * 0.5 + b * 0.5) * dt;
            covered_time += dt;
        }
    }
    if !euclidean_length.is_finite() || !covered_length.is_finite() {
        return Err("quadrature total is not representable".into());
    }
    let report = Report {
        trajectory_version: TRAJECTORY_VERSION,
        metric_authority: "runtime_core::manifold::induced_metric",
        metric_profile: profile,
        metric_epsilon: config.epsilon,
        metric_d_ref: config.d_ref,
        metric_lambda_sq: config.lambda_sq,
        geometry_initialization_error,
        execution_changed_by_metric: false,
        forces_applied: false,
        length_method: "trapezoid estimates on sampled analytic velocities; knots included; no certificate of geometry or quadrature between samples; missing geometry leaves total intrinsic length unavailable",
        requested_uniform_samples: sample_count,
        sample_count: samples.len(),
        interval: [start, end],
        euclidean_length_estimate: euclidean_length,
        intrinsic_length_estimate: (refusal_count == 0).then_some(covered_length),
        covered_intrinsic_length_estimate: covered_length,
        metric_covered_seconds: covered_time,
        geometry_refusal_count: refusal_count,
        geometry_refusal_examples: refusals,
        samples,
    };
    serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    Ok(())
}
