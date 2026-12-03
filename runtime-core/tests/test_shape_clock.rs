//! Focused contract checks and diagnostic ablations for the shape clock.
#[path = "support/joint_cycle_clock.rs"]
#[allow(dead_code)]
mod joint_cycle_clock;
#[path = "support/shape_clock.rs"]
#[allow(dead_code)]
mod shape_clock;

use joint_cycle_clock::{Policy, ProfileClock};
use runtime_core::controller::{HOP_LENGTH, SAMPLE_RATE};
use serde_json::json;
use shape_clock::{ConsensusClock, ShapeClock, ShapePolicy};
use std::f64::consts::TAU;
use std::io::Write;

const DT: f64 = HOP_LENGTH as f64 / SAMPLE_RATE as f64;

#[test]
fn shape_clock_contract() {
    let mut clock = ShapeClock::new(0.0, 0.62, DT, ShapePolicy { blocks: 4 });
    let mut same = clock.clone();
    assert!(!clock.observe(0.0, Some([0.0, 0.0])));
    assert!(!clock.observe(2.0 * DT, Some([0.0, 0.0])));
    assert!(!clock.observe(DT, Some([f64::NAN, 0.0])));
    for n in 1..=420 {
        let t = n as f64 * DT;
        let x = Some([
            0.5 + 0.4 * (TAU * 1.92 * t).cos(),
            0.5 + 0.4 * (TAU * 2.56 * t).cos(),
        ]);
        assert!(clock.observe(t, x));
        assert!(same.observe(t, x));
        assert_eq!(clock.theta, same.theta);
        assert_eq!(clock.hz, same.hz);
    }
    assert!(clock.supported());
    assert!((clock.hz - 0.64).abs() < 0.001);
    assert!(clock.last_rate_curvature > 0.0);
    assert!(clock.phase_at(f64::NAN).is_none());
    assert!(clock.phase_at(-1.0).is_none());
    let checkpoint = (clock.theta, clock.hz, clock.waveform_forecast(0.256));
    for n in 421..=500 {
        assert!(same.observe(n as f64 * DT, Some([0.1, 0.7])));
    }
    assert_eq!(
        checkpoint,
        (clock.theta, clock.hz, clock.waveform_forecast(0.256))
    );
    for n in 421..=600 {
        assert!(clock.observe(n as f64 * DT, None));
    }
    assert!(!clock.supported());
}

#[test]
fn shape_clock_without_fundamentals_abstains() {
    let mut clock = ShapeClock::new(0.0, 0.62, DT, ShapePolicy { blocks: 4 });
    for n in 1..=500 {
        let t = n as f64 * DT;
        let theta = TAU * 0.64 * t;
        let x = std::array::from_fn(|j| {
            let p = (j as f64 + 3.0) * theta;
            0.5 + 0.3 * (2.0 * p).cos() + 0.1 * (3.0 * p).sin()
        });
        assert!(clock.observe(t, Some(x)));
    }
    assert!(!clock.supported());
    assert!(clock.weak_fundamental_fits > 0);
}

#[test]
fn shape_clock_one_block_matches_global_profile() {
    let mut original = ProfileClock::new(
        0.0,
        0.62,
        DT,
        Policy {
            harmonics: 4,
            chirp: true,
        },
    );
    let mut blocked = ShapeClock::new(0.0, 0.62, DT, ShapePolicy { blocks: 1 });
    for n in 1..=420 {
        let t = n as f64 * DT;
        let theta = TAU * (0.62 * t + 0.005 * t * t);
        let x = Some(std::array::from_fn(|j| {
            let p = (j as f64 + 3.0) * theta;
            0.5 + 0.3 * p.cos() + 0.1 * (2.0 * p + 0.7).sin() + 0.04 * (4.0 * p).cos()
        }));
        assert!(original.observe(t, x));
        assert!(blocked.observe(t, x));
        assert_eq!(original.supported(), blocked.supported());
        assert!((original.hz - blocked.hz).abs() < 1e-10);
        assert!((original.theta - blocked.theta).abs() < 1e-10);
    }
}

#[test]
fn consensus_clock_causal_continuity_and_expiry() {
    let mut a = ConsensusClock::new(0.0, 0.62, DT, ShapePolicy { blocks: 4 });
    let mut b = a.clone();
    assert!(!a.observe(2.0 * DT, Some([0.0, 0.0])));
    assert!(!a.observe(DT, Some([0.0, f64::INFINITY])));
    for n in 1..=420 {
        let t = n as f64 * DT;
        let theta = TAU * 0.64 * t;
        let x = Some(std::array::from_fn(|j| {
            let p = (j as f64 + 3.0) * theta;
            0.5 + 0.3 * p.cos() + 0.14 * (2.0 * p).cos() + 0.08 * (3.0 * p).sin()
        }));
        let previous = (a.theta, a.hz);
        assert!(a.observe(t, x));
        assert!(b.observe(t, x));
        assert_eq!(a.theta, b.theta);
        assert_eq!(a.selected_carrier, b.selected_carrier);
        assert!((a.theta - previous.0 - TAU * 0.5 * (previous.1 + a.hz) * DT).abs() < 1e-10);
    }
    assert!(a.supported());
    assert!(a.phase_at(f64::INFINITY).is_none());
    for n in 421..=600 {
        assert!(a.observe(n as f64 * DT, None));
    }
    assert!(!a.supported());
    assert!(a.waveform_forecast(0.256).is_none());
}

#[test]
#[ignore = "Exploratory block-count sweep; comprehensive robustness harness records final selected policies"]
fn measure_shape_block_ablation() {
    for name in [
        "steady",
        "shape",
        "drift",
        "step",
        "shape_drift",
        "shape_step",
        "fundamental_phase",
    ] {
        // A fixed off-truth initialization isolates continuation from the
        // independently measured bank/acquisition problem.
        let mut baseline = ProfileClock::new(
            0.0,
            0.62,
            DT,
            Policy {
                harmonics: 4,
                chirp: true,
            },
        );
        let mut clocks: Vec<_> = [1, 3, 4, 6]
            .into_iter()
            .map(|blocks| ShapeClock::new(0.0, 0.62, DT, ShapePolicy { blocks }))
            .collect();
        let mut sums = [[0.0f64; 5]; 5];
        let mut gauges = [None; 5];
        for n in 1..=(52.0 / DT) as usize {
            let t = n as f64 * DT;
            let drift = name.contains("drift");
            let step = name.contains("step");
            let event = 26.173;
            let theta = TAU * 0.64 * t
                + if drift {
                    28.0 * 0.08 * (1.0 - (TAU * t / 28.0).cos())
                } else if step {
                    TAU * 0.08 * (t - event).max(0.0)
                } else {
                    0.0
                };
            let hz = 0.64
                + if drift {
                    0.08 * (TAU * t / 28.0).sin()
                } else if step && t >= event {
                    0.08
                } else {
                    0.0
                };
            let x = std::array::from_fn(|j| {
                let p = (j as f64 + 3.0) * theta + if j == 0 { 0.2 } else { -0.4 };
                let shift = if t >= event && name.contains("shape") {
                    1.6
                } else {
                    0.0
                };
                let fundamental = if t >= event && name == "fundamental_phase" {
                    0.5
                } else {
                    0.0
                };
                0.65 + 0.32 * (p + fundamental).cos()
                    + 0.14 * (2.0 * p + shift).cos()
                    + 0.06 * (3.0 * p - shift).sin()
            });
            assert!(baseline.observe(t, Some(x)));
            for clock in &mut clocks {
                assert!(clock.observe(t, Some(x)));
            }
            if t >= 12.0 {
                let estimates: Vec<_> =
                    std::iter::once((baseline.hz, baseline.theta, baseline.supported()))
                        .chain(clocks.iter().map(|c| (c.hz, c.theta, c.supported())))
                        .collect();
                for (i, (f, p, valid)) in estimates.into_iter().enumerate() {
                    let gauge = *gauges[i].get_or_insert(p - theta);
                    sums[i][0] += 1.0;
                    sums[i][1] += (f - hz).powi(2);
                    sums[i][2] += (p - theta - gauge).powi(2);
                    sums[i][3] += if valid { 1.0 } else { 0.0 };
                    if t >= event && t < event + 4.0 {
                        sums[i][4] = sums[i][4].max((f - hz).abs());
                    }
                }
            }
        }
        for (i, name_method) in ["global", "block1", "block3", "block4", "block6"]
            .into_iter()
            .enumerate()
        {
            writeln!(std::io::stdout().lock(),"SHAPE_ABLATION_RESULT {}",json!({
                "fixture":name,"method":name_method,"frequency_rmse":(sums[i][1]/sums[i][0]).sqrt(),
                "phase_rmse":(sums[i][2]/sums[i][0]).sqrt(),"supported":sums[i][3],"max_event_error":sums[i][4]
            })).unwrap();
        }
    }
}

#[test]
#[ignore = "Exploratory cross-harmonic consensus, including same-direction shape changes"]
fn measure_shape_consensus() {
    for name in [
        "opposite_shape",
        "same_shape",
        "fundamental_phase",
        "amplitude_noise",
        "drift",
        "step",
    ] {
        let mut baseline = ProfileClock::new(
            0.0,
            0.62,
            DT,
            Policy {
                harmonics: 4,
                chirp: true,
            },
        );
        let mut blocked = ShapeClock::new(0.0, 0.62, DT, ShapePolicy { blocks: 4 });
        let mut consensus = ConsensusClock::new(0.0, 0.62, DT, ShapePolicy { blocks: 4 });
        let mut sums = [[0.0f64; 5]; 3];
        let mut gauges = [None; 3];
        for n in 1..=(52.0 / DT) as usize {
            let t = n as f64 * DT;
            let event = 26.173;
            let theta = TAU * 0.64 * t
                + if name == "drift" {
                    28.0 * 0.08 * (1.0 - (TAU * t / 28.0).cos())
                } else if name == "step" {
                    TAU * 0.08 * (t - event).max(0.0)
                } else {
                    0.0
                };
            let hz = 0.64
                + if name == "drift" {
                    0.08 * (TAU * t / 28.0).sin()
                } else if name == "step" && t >= event {
                    0.08
                } else {
                    0.0
                };
            let x = std::array::from_fn(|j| {
                let p = (j as f64 + 3.0) * theta + if j == 0 { 0.2 } else { -0.4 };
                let active = t >= event;
                let shift = if active && name.contains("shape") {
                    1.6
                } else {
                    0.0
                };
                let fundamental = if active && name == "fundamental_phase" {
                    0.5
                } else {
                    0.0
                };
                let sign = if name == "same_shape" { 1.0 } else { -1.0 };
                let amplitude = if active && name == "amplitude_noise" {
                    0.18
                } else {
                    0.32
                };
                let noise = if name == "amplitude_noise" {
                    0.03 * (71.173 * t + j as f64 * 0.7).sin()
                } else {
                    0.0
                };
                0.65 + amplitude * (p + fundamental).cos()
                    + 0.14 * (2.0 * p + shift).cos()
                    + 0.06 * (3.0 * p + sign * shift).sin()
                    + noise
            });
            assert!(baseline.observe(t, Some(x)));
            assert!(blocked.observe(t, Some(x)));
            assert!(consensus.observe(t, Some(x)));
            if t >= 12.0 {
                for (i, (f, p, valid)) in [
                    (baseline.hz, baseline.theta, baseline.supported()),
                    (blocked.hz, blocked.theta, blocked.supported()),
                    (consensus.hz, consensus.theta, consensus.supported()),
                ]
                .into_iter()
                .enumerate()
                {
                    let gauge = *gauges[i].get_or_insert(p - theta);
                    sums[i][0] += 1.0;
                    sums[i][1] += (f - hz).powi(2);
                    sums[i][2] += (p - theta - gauge).powi(2);
                    sums[i][3] += if valid { 1.0 } else { 0.0 };
                    if t >= event && t < event + 4.0 {
                        sums[i][4] = sums[i][4].max((f - hz).abs());
                    }
                }
            }
        }
        for (i, method) in ["global", "block4", "consensus4"].into_iter().enumerate() {
            writeln!(
                std::io::stdout().lock(),
                "SHAPE_CONSENSUS_RESULT {}",
                json!({
                    "fixture":name,"method":method,"frequency_rmse":(sums[i][1]/sums[i][0]).sqrt(),
                    "phase_rmse":(sums[i][2]/sums[i][0]).sqrt(),"supported":sums[i][3],
                    "max_event_error":sums[i][4],
                    "carrier_support":(i==2).then_some(consensus.carrier_support),
                    "carrier_selected":(i==2).then_some(consensus.carrier_selected),
                })
            )
            .unwrap();
        }
    }
}
