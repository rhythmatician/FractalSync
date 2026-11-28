use num_complex::Complex64;
use runtime_core::controls::{MotionControls, integrate_motion_controls};
use runtime_core::manifold::ManifoldConfig;
use runtime_core::patchbay_tutorial::{
    ExcursionFeedback, RelationshipArticulation, RelationshipShape, location_command,
    relationship_shaped_location_command, rotating_location_command, tracking_controls,
};
use serde::Deserialize;
use serde_json::json;
use std::{env, fs};

#[derive(Deserialize)]
struct Report {
    replay: Vec<Passage>,
    reference: Reference,
}

#[derive(Deserialize)]
struct Reference {
    dt: f64,
    max_speed: f64,
}

#[derive(Deserialize)]
struct Passage {
    active: [u8; 2],
    gains: [f64; 2],
    samples: Vec<Sample>,
    acquire_relationship_reference: Option<RelationshipAcquisition>,
}

#[derive(Clone, Copy, Deserialize)]
struct RelationshipAcquisition {
    coefficients: [u32; 2],
    depth: f64,
}

#[derive(Deserialize)]
struct Sample {
    position: [f64; 2],
    phases: PhaseInput,
    gains: Option<[f64; 2]>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PhaseInput {
    Distinct([f64; 2]),
    Rotating([[f64; 2]; 2]),
    Relationship {
        vectors: [[f64; 2]; 2],
        shape: RelationshipShape,
    },
}
fn multiplier(c: Complex64) -> Complex64 {
    Complex64::ONE - (Complex64::ONE - c * 4.0).sqrt()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let usage =
        "usage: patchbay_physics_replay INPUT_REPORT OUTPUT_REPORT [EXCURSION] [--adaptive]";
    let input = args.next().ok_or(usage)?;
    let output = args.next().ok_or(usage)?;
    let excursion: f64 = args.next().map_or(Ok(1.0), |arg| arg.parse())?;
    let mode = args.next();
    let adaptive = mode.as_deref() == Some("--adaptive");
    if !(0.0..=1.0).contains(&excursion) || (mode.is_some() && !adaptive) || args.next().is_some() {
        return Err(usage.into());
    }
    let report: Report = serde_json::from_slice(&fs::read(input)?)?;
    let config = ManifoldConfig::default();
    let mut replay = Vec::new();
    for passage in report.replay {
        let first = passage.samples.first().ok_or("empty replay passage")?;
        let mut totals = Vec::new();
        for tracking in [false, true] {
            let mut c = Complex64::new(first.position[0], first.position[1]);
            let mut v = (0.0, 0.0);
            let mut samples = Vec::new();
            let mut errors = [0.0; 2];
            let mut saturated = 0;
            let mut excursion_feedback = ExcursionFeedback::default();
            let mut articulation = passage
                .acquire_relationship_reference
                .map(|settings| {
                    RelationshipArticulation::new(settings.coefficients, settings.depth)
                        .ok_or("invalid relationship acquisition settings")
                })
                .transpose()?;
            for (tick, sample) in passage.samples.iter().enumerate() {
                let excursion = excursion * excursion_feedback.fraction();
                let gains = sample.gains.unwrap_or(passage.gains);
                let mut applied_flattening = None;
                let command = match sample.phases {
                    PhaseInput::Distinct(phases) => location_command(
                        c,
                        phases.map(|phase| phase * excursion),
                        gains,
                        report.reference.max_speed,
                    ),
                    PhaseInput::Rotating(vectors) => rotating_location_command(
                        c,
                        vectors.map(|vector| vector.map(|phase| phase * excursion)),
                        gains,
                        report.reference.max_speed,
                    ),
                    PhaseInput::Relationship { vectors, shape } => {
                        if let Some(articulation) = &mut articulation {
                            let flattening = articulation.update(shape.phases);
                            applied_flattening = Some(flattening);
                            rotating_location_command(
                                c,
                                vectors.map(|[x, y]| [x * excursion, y * excursion * flattening]),
                                gains,
                                report.reference.max_speed,
                            )
                        } else {
                            applied_flattening = shape.flattening();
                            relationship_shaped_location_command(
                                c,
                                vectors.map(|vector| vector.map(|phase| phase * excursion)),
                                gains,
                                report.reference.max_speed,
                                shape,
                            )
                        }
                    }
                }
                .filter(|command| command.available);
                let Some(command) = command else {
                    if tracking {
                        return Err(format!(
                            "unavailable tracked effect at tick {tick}, active={:?}, c={c}",
                            passage.active,
                        )
                        .into());
                    }
                    break;
                };
                let controls = if tracking {
                    tracking_controls(c, [v.0, v.1], &command, report.reference.dt, &config)
                        .ok_or("unavailable tracking controls")?
                } else {
                    MotionControls::default()
                };
                saturated += usize::from(controls.throttle >= 0.999999);
                if tracking && adaptive {
                    excursion_feedback.observe(
                        controls.throttle,
                        command.limited,
                        report.reference.dt,
                    );
                }
                let (end, new_v, _) =
                    integrate_motion_controls(c, v, &controls, report.reference.dt, &config)?;
                let rate = (multiplier(c) / multiplier(end)).ln() / report.reference.dt;
                let measured = [rate.re, rate.im];
                for axis in 0..2 {
                    errors[axis] += (command.requested[axis] - measured[axis]).powi(2);
                }
                samples.push(json!({
                    "position": [c.re, c.im],
                    "end": [end.re, end.im],
                    "requested": command.requested,
                    "measured": measured,
                    "throttle": controls.throttle,
                    "effective_excursion": excursion,
                    "flattening": applied_flattening,
                    "rotating": !matches!(sample.phases, PhaseInput::Distinct(_)),
                }));
                (c, v) = (end, new_v);
            }
            totals.push(json!({
                "rms_error": (!samples.is_empty()).then(|| errors.map(|error| (error / samples.len() as f64).sqrt())),
                "complete": samples.len() == passage.samples.len(),
                "saturated_ticks": saturated,
                "samples": samples,
            }));
        }
        replay.push(json!({
            "active": passage.active,
            "passive": totals[0],
            "tracking": totals[1],
            "samples": totals[1]["samples"],
        }));
    }
    fs::write(
        output,
        serde_json::to_vec_pretty(&json!({ "excursion": excursion, "replay": replay }))?,
    )?;
    Ok(())
}
