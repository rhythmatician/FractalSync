//! Golden-vector generator: the mechanical parity contract.
//!
//! Run from the repo root:
//!
//! ```text
//! cargo run --release -p runtime_core --bin generate_golden_vectors
//! ```
//!
//! Writes `shared/golden_vectors.json` — a deterministic record of the
//! canonical Rust math (controller, geometry, proxies). Every mirror of that
//! math (PyTorch trainer, TypeScript mock, any future port) must reproduce
//! these vectors bit-for-bit within tolerance, enforced by parity tests in
//! each language. If you change the canonical math, regenerate this file and
//! update every mirror in the same commit — otherwise the tests fail.
//!
//! Authority: docs/adr/0001-rust-first-parity.md

use num_complex::Complex64;
use runtime_core::controller::{OrbitState, PlayerState, ResidualParams};
use runtime_core::cycle_bank::{
    CycleBank, CycleBankConfig, CycleEvidenceChannel, CycleMode, CycleObservation, CycleRelation,
    CYCLE_BANK_VERSION,
};
use runtime_core::features::{FeatureExtractor, FEATURE_VERSION};
use runtime_core::geometry::lobe_point_at_angle;
use runtime_core::proxies::mandelbrot_cardioid_proximity;
use runtime_core::trajectory::{Jet, TrajectoryExecutor, TrajectoryKnot, TRAJECTORY_VERSION};
use runtime_core::trajectory_io::{jet_values, TrajectoryDocument};
use serde::Serialize;

#[derive(Serialize)]
struct OrbitCase {
    lobe: u32,
    sub_lobe: u32,
    theta: f64,
    omega: f64,
    s: f64,
    alpha: f64,
    seed: u64,
    band_gates: Vec<f64>,
    /// c = synthesize(state, params, gates)
    c_re: f64,
    c_im: f64,
}

#[derive(Serialize)]
struct PlayerStepCase {
    s0: f64,
    alpha0: f64,
    dt: f64,
    h: f64,
    max_step: f64,
    /// Per-step controls applied before each step.
    controls: Vec<[f64; 3]>, // [s, alpha, omega_scale]
    band_gates: Option<Vec<f64>>,
    /// c after N steps.
    c_re: f64,
    c_im: f64,
}

#[derive(Serialize)]
struct GoldenVectors {
    generator: String,
    authority: String,
    /// Contract version of the controller that generated these vectors.
    /// The preflight and cargo tests assert this matches the runtime's
    /// CONTROLLER_VERSION, so stale goldens cannot masquerade as current.
    controller_version: String,
    /// Contract version of the feature-extraction pipeline that generated
    /// the feature_cases. Same staleness guard as controller_version.
    feature_version: String,
    cycle_bank_version: String,
    trajectory_version: String,
    trajectory: TrajectoryCase,
    carrier_cases: Vec<CarrierCase>,
    orbit_cases: Vec<OrbitCase>,
    player_step_cases: Vec<PlayerStepCase>,
    proximity_cases: Vec<ProximityCase>,
    feature_cases: Vec<FeatureCase>,
    hyperbolic_cases: Vec<HyperbolicCase>,
    cycle_bank_cases: Vec<CycleBankCase>,
    cycle_tick_case: CycleTickCase,
}

/// Inputs are recorded explicitly so binding tests do not reproduce DSP or
/// fixture-generation formulas. Both surfaces replay these same observations.
#[derive(Serialize)]
struct CycleBankCase {
    name: String,
    config: CycleBankConfig,
    dt_seconds: f64,
    hop_samples: u64,
    stream_epoch: u64,
    channels: [String; 2],
    inputs: Vec<[f64; 2]>,
    snapshots: Vec<CycleBankSnapshot>,
}

#[derive(Serialize)]
struct CycleBankSnapshot {
    observation_count: usize,
    modes: Vec<CycleMode>,
    relations: Vec<CycleRelation>,
    /// Predictions in the same order as modes, evaluated by canonical Rust.
    phase_after_200ms: Vec<f64>,
    seconds_to_phase_zero: Vec<Option<f64>>,
}

fn cycle_bank_cases() -> Vec<CycleBankCase> {
    use runtime_core::controller::{HOP_LENGTH, SAMPLE_RATE};
    use std::f64::consts::TAU;

    let dt = HOP_LENGTH as f64 / SAMPLE_RATE as f64;
    ["offset_cosines", "drift_and_missing_evidence"]
        .into_iter()
        .map(|name| {
            // Browser construction uses the canonical defaults, so these
            // vectors exercise exactly the same config on all three surfaces.
            let config = CycleBankConfig::default();
            let mut bank = CycleBank::new(config.clone());
            let mut inputs = Vec::new();
            let mut snapshots = Vec::new();
            for j in 1..=960 {
                let t = j as f64 * dt;
                let theta = TAU * 0.64 * t
                    + if name == "drift_and_missing_evidence" {
                        0.04 * 18.0 * (1.0 - (TAU * t / 18.0).cos())
                    } else {
                        0.0
                    };
                let missing = name == "drift_and_missing_evidence" && (11.0..12.0).contains(&t);
                let values = if missing {
                    [0.0; 2]
                } else {
                    [
                        0.5 + 0.4 * (3.0 * theta + 0.2).cos(),
                        0.5 + 0.4 * (4.0 * theta - 0.4).cos(),
                    ]
                };
                inputs.push(values);
                bank.observe(&CycleObservation {
                    sample_index: j as u64 * HOP_LENGTH as u64,
                    dt_seconds: dt,
                    stream_epoch: 1,
                    channels: vec![
                        CycleEvidenceChannel::new("first", values[0]),
                        CycleEvidenceChannel::new("second", values[1]),
                    ],
                })
                .expect("valid golden observation");
                if [192, 480, 576, 720, 960].contains(&j) {
                    let modes = bank.modes();
                    snapshots.push(CycleBankSnapshot {
                        observation_count: j,
                        phase_after_200ms: modes.iter().map(|m| m.phase_at(0.2)).collect(),
                        seconds_to_phase_zero: modes.iter().map(|m| m.time_to_next(0.0)).collect(),
                        modes,
                        relations: bank.latest_relations(),
                    });
                }
            }
            CycleBankCase {
                name: name.into(),
                config,
                dt_seconds: dt,
                hop_samples: HOP_LENGTH as u64,
                stream_epoch: 1,
                channels: ["first".into(), "second".into()],
                inputs,
                snapshots,
            }
        })
        .collect()
}

/// A native PCM-to-timing fixture, using exact binary32 square-wave samples.
/// The binding tests replay the integer recipe, not an implementation of DSP.
#[derive(Serialize)]
struct CycleTickCase {
    sample_rate: usize,
    sample_count: usize,
    carrier_periods: [usize; 2],
    modulation_periods: [usize; 2],
    high_amplitudes: [f32; 2],
    low_amplitudes: [f32; 2],
    snapshots: Vec<CycleTickSnapshot>,
}

#[derive(Serialize)]
struct CycleTickSnapshot {
    observation: CycleObservation,
    envelopes: Vec<f64>,
    previous_envelopes: Vec<f64>,
    legacy_envelopes: Vec<f64>,
    modes: Vec<CycleMode>,
    relations: Vec<CycleRelation>,
}

fn cycle_tick_case() -> CycleTickCase {
    use runtime_core::controller::SAMPLE_RATE;
    use runtime_core::timebase::{AnalysisTimebase, cycle_observation_from_tick};
    let mut case = CycleTickCase {
        sample_rate: SAMPLE_RATE,
        sample_count: SAMPLE_RATE * 12,
        carrier_periods: [256, 4],
        modulation_periods: [24_000, 16_000],
        high_amplitudes: [0.25, 0.125],
        low_amplitudes: [0.0625, 0.03125],
        snapshots: Vec::new(),
    };
    let mut timebase = AnalysisTimebase::new();
    let mut bank = CycleBank::new(CycleBankConfig::default());
    for start in (0..case.sample_count).step_by(4096) {
        let pcm: Vec<f32> = (start..(start + 4096).min(case.sample_count))
            .map(|i| (0..2).map(|j| {
                let amp = if i % case.modulation_periods[j] < case.modulation_periods[j]/2 {
                    case.high_amplitudes[j]
                } else { case.low_amplitudes[j] };
                if i % case.carrier_periods[j] < case.carrier_periods[j]/2 { amp } else { -amp }
            }).sum()).collect();
        for tick in timebase.ingest(&pcm, case.sample_rate, start as u64).unwrap() {
            let observation = cycle_observation_from_tick(&tick).unwrap();
            bank.observe(&observation).unwrap();
            if [32, 128, 256, 400, 560].contains(&(tick.sample_index / runtime_core::controller::HOP_LENGTH as u64)) {
                case.snapshots.push(CycleTickSnapshot {
                    observation,
                    envelopes: tick.cycle_envelopes.to_vec(),
                    previous_envelopes: tick.previous_cycle_envelopes.to_vec(),
                    legacy_envelopes: tick.band_envelopes.to_vec(),
                    modes: bank.modes(),
                    relations: bank.latest_relations(),
                });
            }
        }
    }
    case
}

#[derive(Serialize)]
struct HyperbolicCase {
    point: [f64; 3],
    camera: [f64; 3],
    direction: [f64; 3],
    projected: [f64; 3],
    tangent: [f64; 3],
}

#[derive(Serialize)]
struct TrajectorySample {
    time: f64,
    values: [f64; 8],
}

#[derive(Serialize)]
struct TrajectoryEvent {
    time: f64,
    target: Option<[f64; 2]>,
    duration: Option<f64>,
    values: [f64; 8],
}

#[derive(Serialize)]
struct TrajectoryCase {
    document: TrajectoryDocument,
    samples: Vec<TrajectorySample>,
    initial_time: f64,
    initial_position: [f64; 2],
    events: Vec<TrajectoryEvent>,
}

fn trajectory_case() -> TrajectoryCase {
    let document = TrajectoryDocument {
        version: TRAJECTORY_VERSION.to_owned(),
        knots: vec![
            TrajectoryKnot {
                time: 0.0,
                jet: Jet::at_rest([-0.5, 0.2]),
            },
            TrajectoryKnot {
                time: 2.0,
                jet: Jet {
                    position: [-2.0, 0.0],
                    velocity: [-0.1, 0.25],
                    acceleration: [0.02, -0.04],
                    jerk: [0.003, 0.005],
                },
            },
            TrajectoryKnot {
                time: 5.0,
                jet: Jet::at_rest([-10.0, 0.0]),
            },
        ],
    };
    let score = document.clone().compile().expect("golden trajectory score");
    let samples = [
        0.0, 0.00013, 0.317, 1.9999, 2.0, 2.0001, 2.5317, 4.99, 5.0, 8.0,
    ]
    .into_iter()
    .map(|time| TrajectorySample {
        time,
        values: jet_values(score.sample(time).expect("golden sample")),
    })
    .collect();
    let initial_time = 0.0;
    let initial_position = [-0.5, 0.2];
    let mut executor =
        TrajectoryExecutor::new(initial_time, Jet::at_rest(initial_position)).unwrap();
    let commands = [
        (0.0, Some(([-2.125, 0.0], 2.0))),
        (0.317, None),
        (0.999, None),
        (1.125, Some(([-1.875, 0.125], 0.75))),
        (1.4, None),
        (1.875, None),
        (1.875, Some(([-10.0, 0.0], 3.125))),
        (2.04231415, None),
        (4.8, None),
        (5.0, None),
        (5.5, None),
    ];
    let events = commands
        .into_iter()
        .map(|(time, target)| {
            let jet = match target {
                Some((position, duration)) => executor.retarget(time, position, duration),
                None => executor.advance(time),
            }
            .expect("golden causal execution");
            TrajectoryEvent {
                time,
                target: target.map(|(p, _)| p),
                duration: target.map(|(_, d)| d),
                values: jet_values(jet),
            }
        })
        .collect();
    TrajectoryCase {
        document,
        samples,
        initial_time,
        initial_position,
        events,
    }
}

#[derive(Serialize)]
struct CarrierCase {
    lobe: u32,
    sub_lobe: u32,
    theta: f64,
    s: f64,
    c_re: f64,
    c_im: f64,
}

#[derive(Serialize)]
struct ProximityCase {
    c_re: f64,
    c_im: f64,
    proximity: f64,
}

#[derive(Serialize)]
struct FeatureCase {
    /// Deterministic seed for the synthetic audio signal.
    seed: u64,
    window_frames: usize,
    /// Flattened frame-major feature window from the canonical extractor.
    features: Vec<f64>,
}

fn main() {
    let mut g = GoldenVectors {
        generator: format!("runtime_core {}", env!("CARGO_PKG_VERSION")),
        authority: "docs/adr/0001-rust-first-parity.md".to_string(),
        controller_version: runtime_core::controller::CONTROLLER_VERSION.to_string(),
        feature_version: FEATURE_VERSION.to_string(),
        cycle_bank_version: CYCLE_BANK_VERSION.to_string(),
        trajectory_version: TRAJECTORY_VERSION.to_owned(),
        trajectory: trajectory_case(),
        carrier_cases: Vec::new(),
        orbit_cases: Vec::new(),
        player_step_cases: Vec::new(),
        proximity_cases: Vec::new(),
        feature_cases: Vec::new(),
        hyperbolic_cases: Vec::new(),
        cycle_bank_cases: cycle_bank_cases(),
        cycle_tick_case: cycle_tick_case(),
    };

    // ---- Carrier: lobe_point_at_angle over a deterministic grid ----
    for i in 0..8 {
        for j in 0..8 {
            let theta = 2.0 * std::f64::consts::PI * (i as f64) / 8.0;
            let s = 0.5 + 1.5 * (j as f64) / 7.0;
            let c = lobe_point_at_angle(1, 0, theta, s);
            g.carrier_cases.push(CarrierCase {
                lobe: 1,
                sub_lobe: 0,
                theta,
                s,
                c_re: c.re,
                c_im: c.im,
            });
        }
    }

    // ---- Full synthesis: OrbitState with residuals + gates ----
    let rp = ResidualParams {
        k_residuals: 6,
        residual_cap: 0.5,
        radius_scale: 1.0,
    };
    let mut idx = 0u64;
    for &theta_i in &[0.0f64, 0.7, 1.9, 3.1, 4.4, 5.5] {
        for &s in &[0.6f64, 1.02, 1.7, 2.4] {
            for &alpha in &[0.0f64, 0.35, 0.95] {
                let seed = 1337 + idx;
                idx += 1;
                let state = OrbitState::new_with_seed(1, 0, theta_i, 1.0, s, alpha, 6, 2.0, seed);
                // Vary gates deterministically per case.
                let gates: Vec<f64> = (0..6)
                    .map(|k| ((seed as f64) * 0.37 + k as f64 * 0.61).fract().abs())
                    .collect();
                let c = runtime_core::controller::synthesize(&state, rp, Some(&gates));
                g.orbit_cases.push(OrbitCase {
                    lobe: 1,
                    sub_lobe: 0,
                    theta: theta_i,
                    omega: 1.0,
                    s,
                    alpha,
                    seed,
                    band_gates: gates,
                    c_re: c.re,
                    c_im: c.im,
                });
            }
        }
    }

    // ---- PlayerState momentum integrator: multi-step trajectories ----
    // Case A: saturated constant controls (the frozen-c scenario) — must
    // settle at an equilibrium offset, NOT park exactly at start.
    // Case B: slowly varying controls (real model output) — must wander.
    let scenarios: Vec<(&str, fn(f64) -> [f64; 3])> = vec![
        ("saturated_constant", |_i| [2.69, 0.951, 4.008]),
        ("varying", |i| {
            [
                2.7 + 0.03 * (i * 0.05).sin(),
                (0.95 + 0.002 * (i * 0.03).cos()).clamp(0.0, 1.0),
                4.0,
            ]
        }),
    ];
    for (name, ctrl) in scenarios {
        let mut p = PlayerState::new(1, 0, 2.7, 0.95);
        p.max_step = 0.05;
        let gates = vec![0.95f64; 6];
        let mut controls = Vec::with_capacity(120);
        for i in 0..120u32 {
            let [s, a, w] = ctrl(i as f64);
            p.apply_controls(s, a, w);
            controls.push([s, a, w]);
            p.step(1.0 / 60.0, 0.0, Some(&gates)); // advance with gates applied
        }
        let final_c = p.c;
        g.player_step_cases.push(PlayerStepCase {
            s0: 2.7,
            alpha0: 0.95,
            dt: 1.0 / 60.0,
            h: 0.0,
            max_step: 0.05,
            controls,
            band_gates: Some(vec![0.95; 6]),
            c_re: final_c.re,
            c_im: final_c.im,
        });
        let _ = name; // names are implicit by order; keep JSON lean
    }

    // ---- Cardioid proximity ----
    for i in 0..16 {
        let re = -1.5 + 2.5 * (i as f64) / 15.0;
        let im = -0.75 + 1.5 * ((i * 7) % 16) as f64 / 15.0;
        let prox = mandelbrot_cardioid_proximity(Complex64::new(re, im));
        g.proximity_cases.push(ProximityCase {
            c_re: re,
            c_im: im,
            proximity: prox,
        });
    }

    // ---- Feature extraction: deterministic synthetic audio windows ----
    // Each case synthesizes ~1 second of seeded pseudo-random tonal audio
    // (LCG noise + a fixed harmonic stack), runs it through the canonical
    // extractor, and records one flattened frame-major window. Mirrors
    // (Python preflight, browser tests) must reproduce these bit-for-bit
    // within tolerance.
    for &seed in &[42u64, 1337, 90210] {
        let n_samples = 48_000usize; // 1 s at 48 kHz
        let mut lcg = seed;
        let mut audio = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            let t = i as f64 / 48_000.0;
            // Fixed harmonic stack: A3/A4/A5 like the parity test signal.
            let mut v = 0.3 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()
                + 0.2 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                + 0.1 * (2.0 * std::f64::consts::PI * 880.0 * t).sin();
            // Seeded LCG noise for spectral flux / ZCR variation.
            lcg = lcg
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = ((lcg >> 33) as i64 as f64 / (1i64 << 30) as f64 - 1.0) * 0.05;
            v += noise;
            audio.push(v.clamp(-1.0, 1.0) as f32);
        }
        let fe = FeatureExtractor::default();
        let windows = fe.extract_windowed_features(&audio, 10);
        if let Some(w) = windows.into_iter().next() {
            g.feature_cases.push(FeatureCase {
                seed,
                window_frames: 10,
                features: w,
            });
        }
    }

    for scale in [1e-6, 0.01, 1.0, 100.0] {
        for point in [
            [0.0, 0.0, 1.0],
            [0.2, -0.3, 0.4],
            [-3.0, 2.0, 0.01],
            [1.0, -2.0, 8.0],
        ] {
            let point = point.map(|v| v * scale);
            let camera = [-0.1 * scale, 0.4 * scale, 0.7 * scale];
            let direction = [0.3 * scale, -0.1 * scale, 0.2 * scale];
            g.hyperbolic_cases.push(HyperbolicCase {
                point,
                camera,
                direction,
                projected: runtime_core::hyperbolic::project(point, camera),
                tangent: runtime_core::hyperbolic::tangent(point, direction, camera),
            });
        }
    }
    let json = serde_json::to_string_pretty(&g).expect("serialize golden vectors");
    std::fs::create_dir_all("../shared").expect("create shared dir");
    std::fs::write("../shared/golden_vectors.json", json).expect("write golden vectors");
    println!(
        "Wrote ../shared/golden_vectors.json: {} carrier, {} orbit, {} player, {} proximity, {} feature cases",
        g.carrier_cases.len(),
        g.orbit_cases.len(),
        g.player_step_cases.len(),
        g.proximity_cases.len(),
        g.feature_cases.len()
    );
}
