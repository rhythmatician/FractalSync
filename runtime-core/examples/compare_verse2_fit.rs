//! Make an explicit A/B candidate by substituting the metric-grid fit for the
//! recovered Verse 2 baseline while keeping recorded Drive and presentation.
use num_complex::Complex64 as C;
use runtime_core::choreography_path::{map_metric_grid_route, sample_metric_route, PathPoint};
use runtime_core::manifold::ManifoldConfig;
use serde_json::Value;
use std::{error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [score_path, trace_path, plan_path, output_path, original_path, candidate_path] =
        args.as_slice()
    else {
        return Err("expected score, original component trace, fit plan, full candidate, original baseline, fitted baseline".into());
    };
    let mut score: Value = serde_json::from_slice(&fs::read(score_path)?)?;
    let trace: Value = serde_json::from_slice(&fs::read(trace_path)?)?;
    let plan: Value = serde_json::from_slice(&fs::read(plan_path)?)?;
    let points: Vec<PathPoint> = serde_json::from_value(plan["points"].clone())?;
    let signals = trace["signals"].as_array().ok_or("missing trace signals")?;
    let values = |name: &str| -> Result<Vec<f64>, Box<dyn Error>> {
        let signal = signals
            .iter()
            .find(|s| s["id"] == name)
            .ok_or("missing trace signal")?;
        Ok(serde_json::from_value(signal["values"].clone())?)
    };
    let base_re = values("seed_base_re")?;
    let base_im = values("seed_base_im")?;
    let first = (trace["start_seconds"].as_f64().ok_or("missing clock")? * 60.).round() as usize;
    let config = ManifoldConfig::default();
    let mut routes = Vec::with_capacity(points.len() - 1);
    for pair in points.windows(2) {
        routes.push(map_metric_grid_route(
            C::new(pair[0].c_re, pair[0].c_im),
            C::new(pair[1].c_re, pair[1].c_im),
            &config,
        )?);
    }
    let mut original_score = score.clone();
    let mut candidate_score = score.clone();
    let frames = score["frames"]
        .as_array_mut()
        .ok_or("missing score frames")?;
    let mut max_error = 0_f64;
    let mut max_at = 0_f64;
    let mut squared = 0_f64;
    for j in 0..base_re.len() {
        let index = first + j;
        let t = index as f64 / 60.;
        let segment = points
            .partition_point(|p| p.time <= t)
            .saturating_sub(1)
            .min(routes.len() - 1);
        let u = (t - points[segment].time) / (points[segment + 1].time - points[segment].time);
        let candidate = sample_metric_route(&routes[segment], u)?;
        let delta = candidate - C::new(base_re[j], base_im[j]);
        let original_frame = original_score["frames"][index]
            .as_array_mut()
            .ok_or("invalid original frame")?;
        original_frame[0] = Value::from(base_re[j]);
        original_frame[1] = Value::from(base_im[j]);
        let candidate_frame = candidate_score["frames"][index]
            .as_array_mut()
            .ok_or("invalid candidate frame")?;
        candidate_frame[0] = Value::from(candidate.re);
        candidate_frame[1] = Value::from(candidate.im);
        let frame = frames[index].as_array_mut().ok_or("invalid frame")?;
        frame[0] = Value::from(frame[0].as_f64().ok_or("invalid seed")? + delta.re);
        frame[1] = Value::from(frame[1].as_f64().ok_or("invalid seed")? + delta.im);
        squared += delta.norm_sqr();
        if delta.norm() > max_error {
            max_error = delta.norm();
            max_at = t;
        }
    }
    fs::write(output_path, serde_json::to_vec(&score)?)?;
    fs::write(original_path, serde_json::to_vec(&original_score)?)?;
    fs::write(candidate_path, serde_json::to_vec(&candidate_score)?)?;
    println!("{} frames; max complex error {:.9} at {:.3}s; RMS complex error {:.9}; {} fitted waypoints",base_re.len(),max_error,max_at,(squared/base_re.len() as f64).sqrt(),points.len());
    Ok(())
}
