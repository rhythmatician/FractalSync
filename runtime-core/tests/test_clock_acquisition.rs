//! Causal bounded acquisition experiment for #343.
//! cargo test -p runtime_core --release --test test_clock_acquisition -- --nocapture
#[path = "support/clock_acquisition.rs"]
mod clock_acquisition;
#[path = "support/joint_cycle_clock.rs"]
#[allow(dead_code)]
mod joint_cycle_clock;

use clock_acquisition::ClockAcquisition;
use joint_cycle_clock::{Policy, ProfileClock};
use runtime_core::controller::{HOP_LENGTH, SAMPLE_RATE};
use serde_json::{json, Value};
use std::f64::consts::TAU;
use std::io::Write;

const DT: f64 = HOP_LENGTH as f64 / SAMPLE_RATE as f64;

#[derive(Clone, Copy)]
enum Kind {
    Cosine,
    Rectangle(f64),
    Pulse,
    Drift,
    Noise,
    Silence,
    OneSilent,
    Split,
    WrongRoles,
    Alias,
    Missing,
    ShapeDuringValidation,
}

#[derive(Clone, Copy)]
struct Fixture {
    name: &'static str,
    hz: f64,
    phase: f64,
    noise: f64,
    kind: Kind,
}

impl Fixture {
    fn has_reference(self) -> bool {
        !matches!(
            self.kind,
            Kind::Noise
                | Kind::Silence
                | Kind::OneSilent
                | Kind::Split
                | Kind::WrongRoles
                | Kind::Alias
        )
    }
    fn truth(self, t: f64) -> (f64, f64) {
        match self.kind {
            Kind::Drift => (
                TAU * self.hz * t + 28.0 * 0.08 * (1.0 - (TAU * t / 28.0).cos()),
                self.hz + 0.08 * (TAU * t / 28.0).sin(),
            ),
            _ => (TAU * self.hz * t, self.hz),
        }
    }
    fn samples(self, t: f64, tick: usize) -> Option<[f64; 2]> {
        if matches!(self.kind, Kind::Missing) && (4.1..5.3).contains(&t) {
            return None;
        }
        let (theta, _) = self.truth(t);
        Some(std::array::from_fn(|j| {
            let role = if matches!(self.kind, Kind::WrongRoles) {
                4.0 - j as f64
            } else {
                3.0 + j as f64
            };
            let mut p = role * theta
                + if j == 0 {
                    self.phase
                } else {
                    -2.0 * self.phase
                };
            if matches!(self.kind, Kind::Split) && j == 1 {
                p += TAU * 0.31 * t;
            }
            // Identical observable frequencies 4.5 and 6 Hz admit common .5Hz
            // with harmonic3 and .75Hz with harmonic2 inside the supplied prior.
            if matches!(self.kind, Kind::Alias) {
                p = TAU * role * 1.5 * t + self.phase;
            }
            let value = match self.kind {
                Kind::Rectangle(duty) => f64::from(p.rem_euclid(TAU) < duty * TAU),
                Kind::Pulse => (5.0 * (p.cos() - 1.0)).exp(),
                Kind::Noise | Kind::Silence => 0.5,
                Kind::OneSilent if j == 1 => 0.5,
                Kind::ShapeDuringValidation => {
                    let shift = if t >= 4.2 { 1.6 } else { 0.0 };
                    0.65 + 0.32 * p.cos()
                        + 0.14 * (2.0 * p + shift).cos()
                        + 0.06 * (3.0 * p - shift).sin()
                }
                _ => 0.5 + 0.4 * p.cos(),
            };
            let mut z = (tick as u64)
                .wrapping_mul(0x9e3779b97f4a7c15)
                .wrapping_add((j as u64 + 1) * 7919);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            let noise = 2.0 * (z >> 11) as f64 / (1u64 << 53) as f64 - 1.0;
            value + self.noise * noise
        }))
    }
}

fn run(f: Fixture) -> Value {
    let mut acquisition = ClockAcquisition::new(0.0, DT);
    let mut continuation: Option<ProfileClock> = None;
    let mut supported = 0usize;
    let mut ticks = 0usize;
    let mut eligible_ticks = 0usize;
    let mut sse = 0.0;
    let mut phase_sse = 0.0;
    let mut gauge = None;
    let start = std::time::Instant::now();
    for n in 1..=(20.0 / DT).floor() as usize {
        let t = n as f64 * DT;
        let x = f.samples(t, n);
        eligible_ticks += usize::from(t >= 12.0);
        assert!(acquisition.observe(t, x));
        if let Some(clock) = continuation.as_mut() {
            assert!(clock.observe(t, x));
            if t >= 12.0 {
                let (true_phase, true_hz) = f.truth(t);
                let offset = *gauge.get_or_insert(clock.theta - true_phase);
                sse += (clock.hz - true_hz).powi(2);
                phase_sse += (clock.theta - true_phase - offset).powi(2);
                ticks += 1;
                supported += usize::from(clock.supported());
            }
        } else if let Some(seed) = acquisition.acquired() {
            // Same original local continuation, only its seed changes. The
            // acquisition slope is recorded but intentionally not injected.
            continuation = Some(ProfileClock::new(
                t,
                seed.hz,
                DT,
                Policy {
                    harmonics: 4,
                    chirp: true,
                },
            ));
        }
    }
    let seed = acquisition.acquired();
    json!({
        "fixture":f.name,"duration_seconds":20.0,"hop_seconds":DT,
        "seed":seed.map(|s|json!({"time":s.time,"hz":s.hz,"slope":s.slope,
            "frequency_error_hz":f.has_reference().then(||s.hz-f.truth(s.time).1),
            "train_residual_fraction":s.train_residual_fraction,"validation_residual_fraction":s.validation_residual_fraction,
            "alternate_hz":s.alternate_hz,"alternate_cost":s.alternate_cost})),
        "attempts":acquisition.attempts.iter().map(|a|json!({"time":a.time,"best_hz":a.best_hz,"best_cost":a.best_cost,
            "alternate_hz":a.alternate_hz,"alternate_cost":a.alternate_cost,"ambiguous":a.ambiguous,"entered_validation":a.entered_validation})).collect::<Vec<_>>(),
        "validation_rejections":acquisition.validation_rejections,
        "reference_clock_defined":f.has_reference(),"eligible_ticks_after12":eligible_ticks,
        "continuation_scored_ticks":ticks,"continuation_supported_ticks":supported,
        "continuation_frequency_rmse_hz":(ticks>0 && f.has_reference()).then(||(sse/ticks as f64).sqrt()),
        "continuation_phase_rmse_rad":(ticks>0 && f.has_reference()).then(||(phase_sse/ticks as f64).sqrt()),
        "elapsed_seconds":start.elapsed().as_secs_f64()
    })
}

#[test]
fn measured_clock_acquisition() {
    let fixtures = [
        Fixture {
            name: "steady_cosines_064",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::Cosine,
        },
        Fixture {
            name: "rectangular_064_d18",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::Rectangle(0.18),
        },
        Fixture {
            name: "rectangular_053_d13",
            hz: 0.53,
            phase: 1.13,
            noise: 0.0,
            kind: Kind::Rectangle(0.13),
        },
        Fixture {
            name: "rectangular_071_d27",
            hz: 0.71,
            phase: -0.73,
            noise: 0.0,
            kind: Kind::Rectangle(0.27),
        },
        Fixture {
            name: "rectangular_079_d18",
            hz: 0.79,
            phase: 2.19,
            noise: 0.0,
            kind: Kind::Rectangle(0.18),
        },
        Fixture {
            name: "rectangular_0673_d21_off_grid",
            hz: 0.673,
            phase: -1.19,
            noise: 0.0,
            kind: Kind::Rectangle(0.21),
        },
        Fixture {
            name: "smooth_pulse_064",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::Pulse,
        },
        Fixture {
            name: "tempo_drift_064",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::Drift,
        },
        Fixture {
            name: "noisy_rectangle_064_d18",
            hz: 0.64,
            phase: 0.2,
            noise: 0.08,
            kind: Kind::Rectangle(0.18),
        },
        Fixture {
            name: "narrow_rectangle_064_d04",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::Rectangle(0.04),
        },
        Fixture {
            name: "noise_only",
            hz: 0.64,
            phase: 0.2,
            noise: 0.4,
            kind: Kind::Noise,
        },
        Fixture {
            name: "silent",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::Silence,
        },
        Fixture {
            name: "one_channel_silent",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::OneSilent,
        },
        Fixture {
            name: "split_relation",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::Split,
        },
        Fixture {
            name: "wrong_roles",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::WrongRoles,
        },
        Fixture {
            name: "harmonic_alias_050_or_075",
            hz: 0.5,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::Alias,
        },
        Fixture {
            name: "missing_holdout",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::Missing,
        },
        Fixture {
            name: "shape_change_during_holdout",
            hz: 0.64,
            phase: 0.2,
            noise: 0.0,
            kind: Kind::ShapeDuringValidation,
        },
    ];
    for fixture in fixtures {
        writeln!(
            std::io::stdout().lock(),
            "CLOCK_ACQUISITION_RESULT {}",
            run(fixture)
        )
        .unwrap();
    }
}

#[test]
fn acquisition_causal_contracts_and_alias_abstention() {
    let fixture = Fixture {
        name: "contract",
        hz: 0.64,
        phase: 0.37,
        noise: 0.0,
        kind: Kind::Cosine,
    };
    let mut a = ClockAcquisition::new(0.0, DT);
    let mut b = a.clone();
    assert!(!a.observe(0.0, Some([0.0; 2])));
    assert!(!a.observe(2.0 * DT, Some([0.0; 2])));
    assert!(!a.observe(DT, Some([f64::NAN, 0.0])));
    for n in 1..=188 {
        let t = n as f64 * DT;
        let x = fixture.samples(t, n);
        assert!(a.observe(t, x));
        assert!(b.observe(t, x));
        assert_eq!(
            a.acquired().map(|s| (s.time, s.hz)),
            b.acquired().map(|s| (s.time, s.hz))
        );
        if t < 4.0 + 0.75 {
            assert!(a.acquired().is_none(), "holdout data has not arrived");
        }
    }
    // Identical training prefix, then different observations in the held-out
    // block: b must reject its frozen prediction instead of accepting on fit.
    for n in 189..=240 {
        let t = n as f64 * DT;
        assert!(a.observe(t, fixture.samples(t, n)));
        assert!(b.observe(t, Some([0.0; 2])));
    }
    assert!(b.acquired().is_none());
    assert!(b.validation_rejections > 0);
    let seed = a.acquired().expect("identified stationary reference");
    assert!((seed.hz - 0.64).abs() < 0.001);
    let recorded = (seed.time, seed.hz, a.attempts.len());
    for n in 241..=280 {
        assert!(b.observe(n as f64 * DT, Some([0.0; 2])));
    }
    assert_eq!(
        recorded,
        (
            a.acquired().unwrap().time,
            a.acquired().unwrap().hz,
            a.attempts.len()
        )
    );

    let mut alias = ClockAcquisition::new(0.0, DT);
    let fixture = Fixture {
        kind: Kind::Alias,
        ..fixture
    };
    for n in 1..=350 {
        assert!(alias.observe(n as f64 * DT, fixture.samples(n as f64 * DT, n)));
    }
    assert!(
        alias.acquired().is_none(),
        "two in-prior harmonic explanations must abstain"
    );
    assert!(alias.attempts.iter().any(|a| a.ambiguous));
}
