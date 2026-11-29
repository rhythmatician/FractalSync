//! Replay known-destination passage windows without relying on audio inference.
use num_complex::Complex64;
use runtime_core::direct_steering::{SteeringPath, SteeringState};
use runtime_core::manifold::ManifoldConfig;
use serde_json::json;
use std::{env, fs};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let source = args.next().ok_or("expected navigation-gate.json")?;
    let output = args.next().ok_or("expected output path")?;
    let evidence: serde_json::Value = serde_json::from_slice(&fs::read(source)?)?;
    let passages = evidence["supported_studio_transitions"]
        .as_array()
        .ok_or("expected studio transitions")?;
    let config = ManifoldConfig::default();
    let mut results = Vec::new();
    for passage in passages {
        let source_period = passage["source"].as_u64().ok_or("expected source period")?;
        let target_period = passage["destination"]
            .as_u64()
            .ok_or("expected target period")?;
        let gap = passage["gap_seconds"].as_f64().ok_or("expected gap")?;
        let duration = passage["next_phrase_duration_seconds"]
            .as_f64()
            .ok_or("expected duration")?;
        let direction = if source_period == 1 { 1.0 } else { -1.0 };
        for separation in [None, Some(0.025), Some(0.005), Some(0.001)] {
            let (start, goal, radius) = if let Some(delta) = separation {
                (
                    -0.75 + direction * delta,
                    -0.75 - direction * delta,
                    delta * 0.25,
                )
            } else if source_period == 1 {
                (-0.1, -1.0, 0.015)
            } else {
                (-1.0, -0.1, 0.015)
            };
            for speed in [30.0, 100.0, 300.0] {
                let goal = Complex64::new(goal, 0.0);
                let state = SteeringState {
                    position: Complex64::new(start, 0.0),
                    velocity: Complex64::default(),
                };
                let mut row = json!({
                    "source_period": source_period, "target_period": target_period,
                    "separation_from_join": separation, "speed_budget": speed,
                    "start": [start, 0], "goal": [goal.re, goal.im], "target_radius": radius,
                    "next_phrase_start": passage["next_start"], "gap_seconds": gap,
                    "phrase_seconds": duration,
                });
                let measurement =
                    SteeringPath::plan(state, goal, speed, &config).and_then(|path| {
                        let peak_speed = path.sampled_peak_speed(4096, &config)?;
                        let mut lower = 0.0;
                        let mut upper = path.duration();
                        for _ in 0..36 {
                            let middle = (lower + upper) / 2.0;
                            if (path.sample(middle).position - goal).norm() <= radius {
                                upper = middle;
                            } else {
                                lower = middle;
                            }
                        }
                        row["target_entry_seconds"] = json!(upper);
                        row["settled_seconds"] = json!(path.duration());
                        row["arrived_by_phrase_start"] = json!(upper <= gap);
                        row["phrase_occupancy"] =
                            json!(((gap + duration - upper) / duration).clamp(0.0, 1.0));
                        row["sampled_peak_speed"] = json!(peak_speed);
                        row["passed_dense_speed_screen"] = json!(peak_speed <= speed);
                        row["render_seeds_60hz"] = json!((0..=((gap + duration) * 60.0).ceil()
                            as u32)
                            .map(|frame| {
                                let p = path.sample(f64::from(frame) / 60.0).position;
                                [p.re, p.im]
                            })
                            .collect::<Vec<_>>());
                        Ok(())
                    });
                if let Err(error) = measurement {
                    row["error"] = json!(error);
                }
                results.push(row);
            }
        }
    }
    fs::write(output, serde_json::to_vec_pretty(&results)?)?;
    Ok(())
}
