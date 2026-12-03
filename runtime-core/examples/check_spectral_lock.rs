//! Compare unlocked, partial-bias, and spectral-lock reference gestures.
//! Usage: cargo run --release -p runtime_core --example check_spectral_lock -- output.json
//! The fixture is deliberately synthetic; it is not detected music or a
//! canonical renderer/Player replay. Provider errors are preserved per mode.
use num_complex::Complex64;
use runtime_core::{
    cycle_bank::{CycleMode, CycleRelation},
    direct_steering::SteeringState,
    manifold::ManifoldConfig,
    spectral_lock::{effect_position, EvidenceGate, SpectralPath},
};
use serde_json::{json, Value};
use std::f64::consts::PI;

fn mode(id: u64, frequency_hz: f64) -> CycleMode {
    CycleMode {
        id, frequency_hz, phase: 0.0, strength: 1.0, confidence: 0.95,
        channel_support: 1.0, age: 50, missing_observations: 0,
        frequency_slope: 0.0, frequency_uncertainty: 0.0,
    }
}

fn trace(path: &SpectralPath, cfg: &ManifoldConfig) -> Result<Value, String> {
    let mut rows = Vec::new();
    for i in 0..=240 {
        let time = path.duration() * f64::from(i) / 240.0;
        let state = path.sample(time)?;
        rows.push(json!({
            "time_seconds": time,
            "position": [state.position.re, state.position.im],
            "velocity": [state.velocity.re, state.velocity.im],
        }));
    }
    Ok(json!({
        "duration_seconds": path.duration(),
        "sampled_peak_speed": path.sampled_peak_speed(8191, cfg)?,
        "frames": rows,
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args().nth(1).ok_or("expected output JSON path")?;
    let cfg = ManifoldConfig::default();
    let first = mode(10, 2.0);
    let second = mode(20, 3.0);
    let relation = CycleRelation {
        i_id: 10, j_id: 20, m: 3, n: 2, freq_residual: 0.0,
        generalized_phase: 0.0, phase_stability: 0.03,
    };
    let target = EvidenceGate::default().target(&relation, &first, &second)
        .ok_or("fixture relationship rejected")?;
    let start = SteeringState {
        position: effect_position(-0.10, PI).ok_or("invalid fixture start")?,
        velocity: Complex64::default(),
    };
    let budget = 100.0;
    let mut cases = Vec::new();
    for (label, blend) in [("off", 0.0), ("partial_bias", 0.5), ("locked", 1.0)] {
        let planned = (|| -> Result<Value, String> {
            let acquire = SpectralPath::acquire(start, target, blend, budget, &cfg)?;
            let settled = acquire.sample(acquire.duration())?;
            let sweep = if blend == 1.0 {
                SpectralPath::locked_scale(settled, target, -0.615, budget, &cfg)?
            } else {
                SpectralPath::scale_excursion(settled, -0.615, budget, &cfg)?
            };
            let settled = sweep.sample(sweep.duration())?;
            let back = SpectralPath::scale_excursion(settled, -0.10, budget, &cfg)?;
            let legs = [trace(&acquire, &cfg)?, trace(&sweep, &cfg)?, trace(&back, &cfg)?];
            Ok(json!({
                "legs": legs,
                "dense_speed_screen_passed": legs.iter().all(|l|
                    l["sampled_peak_speed"].as_f64().is_some_and(|v| v <= budget)),
            }))
        })();
        cases.push(match planned {
            Ok(value) => json!({"mode": label, "blend": blend, "reference": value}),
            Err(error) => json!({"mode": label, "blend": blend, "error": error}),
        });
    }
    let result = json!({
        "source": "synthetic selected pair (2 Hz, 3 Hz)",
        "numerator": target.numerator(), "order": target.order(),
        "target_turn_rad": target.turn(),
        "scale_start": -0.10, "scale_end": -0.615, "intrinsic_speed_budget": budget,
        "cases": cases,
    });
    std::fs::write(output, serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}
