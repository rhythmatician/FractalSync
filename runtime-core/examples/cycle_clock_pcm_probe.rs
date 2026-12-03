//! Known-clock audio controls through the real PCM -> timebase -> CycleBank path.
//!
//! Fixture truth is used to generate PCM and score emitted modes. It is never
//! supplied to CycleBank. A single identity is selected for each known-frequency
//! fixture, and a phase convention is calibrated once before held-out scoring.
//! This is diagnostic orchestration, not a runtime beat estimator.

use runtime_core::cycle_bank::{CycleBank, CycleBankConfig, CycleMode};
use runtime_core::timebase::AnalysisTimebase;
#[path = "support/cycle_evidence_candidates.rs"]
mod candidates;
use candidates::Candidate;
use serde_json::{json, Value};
use std::f64::consts::{PI, TAU};
use std::time::Instant;

const SOURCE_RATE: usize = 44_100;
const DURATION: f64 = 48.0;
const HORIZON: f64 = 0.2;

fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(TAU) - PI
}

#[derive(Clone, Copy, Debug)]
enum Fixture {
    Steady,
    Drift,
    Step,
    Shape,
    Missing,
    Syncopated,
}

impl Fixture {
    fn name(self) -> &'static str {
        match self {
            Self::Steady => "steady_pulses",
            Self::Drift => "frequency_modulation",
            Self::Step => "rate_step",
            Self::Shape => "timbre_and_decay_change",
            Self::Missing => "missing_pulses",
            Self::Syncopated => "accent_pattern",
        }
    }

    fn clock(self, t: f64) -> (f64, f64) {
        match self {
            Self::Drift => (
                TAU * 2.0 * t + 0.14 * 24.0 * (1.0 - (TAU * t / 24.0).cos()),
                2.0 + 0.14 * (TAU * t / 24.0).sin(),
            ),
            Self::Step => (
                TAU * (2.0 * t + 0.3 * (t - 24.0).max(0.0)),
                if t < 24.0 { 2.0 } else { 2.3 },
            ),
            _ => (TAU * 2.0 * t, 2.0),
        }
    }

    fn sample(self, t: f64) -> f32 {
        if matches!(self, Self::Missing) && (22.0..24.0).contains(&t) {
            return 0.0;
        }
        let (theta, _) = self.clock(t);
        let cycle = theta / TAU;
        let u = cycle.fract();
        let changed = matches!(self, Self::Shape) && t >= 24.0;
        let width = if changed { 0.25 } else { 0.09 };
        let carrier = if changed { 660.0 } else { 220.0 };
        let accent = if matches!(self, Self::Syncopated) {
            [1.0, 0.25, 0.6, 0.25][cycle.floor() as usize % 4]
        } else {
            1.0
        };
        let envelope = (u / 0.008).min(1.0) * (-u / width).exp();
        (0.7 * accent
            * envelope
            * ((TAU * carrier * t).sin() + 0.25 * (TAU * 3.0 * carrier * t).sin())) as f32
    }
}

#[derive(Default)]
struct Moments {
    count: usize,
    sum: f64,
    ss: f64,
    max_abs: f64,
}
impl Moments {
    fn add(&mut self, x: f64) {
        self.count += 1;
        self.sum += x;
        self.ss += x * x;
        self.max_abs = self.max_abs.max(x.abs());
    }
    fn record(&self) -> Value {
        json!({"count": self.count,
            "mean": (self.count > 0).then(|| self.sum / self.count as f64),
            "rms": (self.count > 0).then(|| (self.ss / self.count as f64).sqrt()),
            "max_abs": (self.count > 0).then_some(self.max_abs)})
    }
}

fn eligible(mode: &CycleMode) -> bool {
    mode.missing_observations == 0 && mode.confidence >= 0.15
}

fn run(fixture: Fixture) -> Value {
    run_with(fixture, Candidate::Canonical)
}

fn run_with(fixture: Fixture, candidate: Candidate) -> Value {
    let mut timebase = AnalysisTimebase::new();
    let mut bank = CycleBank::new(CycleBankConfig::default());
    let mut evidence_previous = None;
    let mut selected = None;
    let mut selected_at = None;
    let mut cal_sum = [0.0; 2];
    let mut cal_count = 0;
    let mut reference = None;
    let mut opportunities = 0;
    let mut present = 0;
    let mut direct = 0;
    let mut phase = Moments::default();
    let mut frequency = Moments::default();
    let mut prediction = Moments::default();
    let mut innovation = Moments::default();
    let mut previous: Option<(f64, f64, f64)> = None;
    let mut trace = Vec::<Value>::new();
    let mut index = 0usize;
    let total = (DURATION * SOURCE_RATE as f64) as usize;
    let started = Instant::now();
    while index < total {
        let end = (index + 4096).min(total);
        let pcm: Vec<f32> = (index..end)
            .map(|n| fixture.sample(n as f64 / SOURCE_RATE as f64))
            .collect();
        let mut ticks = timebase.ingest(&pcm, SOURCE_RATE, index as u64).unwrap();
        if end == total {
            ticks.extend(timebase.flush());
        }
        index = end;
        for tick in ticks {
            bank.observe(&candidate.observe(&tick,&mut evidence_previous))
                .unwrap();
            let t = tick.time_seconds;
            let (theta, hz) = fixture.clock(t);
            let modes = bank.modes();
            // Known-frequency nomination is an evaluation-only fixture query.
            // Never replace this identity to hide a loss of tracking.
            if selected.is_none() && (8.0..12.0).contains(&t) {
                if let Some(mode) = modes
                    .iter()
                    .filter(|m| eligible(m) && (m.frequency_hz / hz - 1.0).abs() <= 0.15)
                    .min_by(|a, b| {
                        (a.frequency_hz - hz)
                            .abs()
                            .total_cmp(&(b.frequency_hz - hz).abs())
                    })
                {
                    selected = Some(mode.id);
                    selected_at = Some(t);
                }
            }
            let mode = modes.iter().find(|m| Some(m.id) == selected);
            if (12.0..16.0).contains(&t) {
                if let Some(mode) = mode.filter(|m| eligible(m)) {
                    let offset = mode.phase - theta;
                    cal_sum[0] += offset.cos();
                    cal_sum[1] += offset.sin();
                    cal_count += 1;
                }
            }
            if t < 16.0 {
                continue;
            }
            if reference.is_none() && cal_count >= 32 {
                reference = Some(cal_sum[1].atan2(cal_sum[0]));
            }
            opportunities += 1;
            if let (Some(mode), Some(reference)) = (mode, reference) {
                present += 1;
                if eligible(mode) {
                    direct += 1;
                    phase.add(wrap(mode.phase - theta - reference));
                    frequency.add(mode.frequency_hz - hz);
                    prediction.add(wrap(
                        mode.phase_at(HORIZON) - fixture.clock(t + HORIZON).0 - reference,
                    ));
                }
                if let Some((last_time, last_phase, last_hz)) = previous {
                    if (t - last_time - tick.dt_seconds).abs() < 1e-8 {
                        innovation.add(wrap(
                            mode.phase - last_phase - TAU * last_hz * tick.dt_seconds,
                        ));
                    }
                }
                previous = Some((t, mode.phase, mode.frequency_hz));
                if opportunities % 8 == 0 {
                    trace.push(json!([
                        t,
                        hz,
                        mode.frequency_hz,
                        wrap(mode.phase - theta - reference),
                        eligible(mode)
                    ]));
                }
            } else {
                previous = None;
            }
        }
    }
    json!({"fixture": fixture.name(), "selected_id": selected, "selected_at_seconds": selected_at,
        "calibration_observations": cal_count, "reference_phase_rad": reference,
        "opportunities": opportunities, "present": present, "direct": direct,
        "direct_frequency_error_hz": frequency.record(), "direct_phase_error_rad": phase.record(),
        "direct_200ms_phase_forecast_error_rad": prediction.record(),
        "one_hop_phase_innovation_rad": innovation.record(),
        "trace_columns": ["seconds", "true_hz", "reported_hz", "phase_error_rad", "direct"],
        "trace": trace, "elapsed_seconds": started.elapsed().as_secs_f64()})
}

fn main() {
    if std::env::args().any(|arg| arg == "--evidence-ablation") {
        for candidate in Candidate::ALL {
            for fixture in [Fixture::Steady,Fixture::Drift,Fixture::Step,Fixture::Shape,Fixture::Missing,Fixture::Syncopated] {
                let mut row = run_with(fixture,candidate);
                row.as_object_mut().unwrap().remove("trace");
                row["evidence"] = json!(candidate.name());
                println!("PCM_ABLATION {}",row);
            }
        }
        return;
    }
    let cases = [
        Fixture::Steady,
        Fixture::Drift,
        Fixture::Step,
        Fixture::Shape,
        Fixture::Missing,
        Fixture::Syncopated,
    ]
    .map(run);
    println!("{}", serde_json::to_string_pretty(&json!({
        "schema": "cycle-clock-pcm-controls/1", "cycle_bank_version": runtime_core::cycle_bank::CYCLE_BANK_VERSION,
        "source_rate": SOURCE_RATE, "duration_seconds": DURATION, "forecast_horizon_seconds": HORIZON,
        "nomination_seconds": [8, 12], "calibration_seconds": [12, 16],
        "scoring_seconds": [16, 48], "config": CycleBankConfig::default(),
        "cases": cases,
    })).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_audio_clocks_retain_coverage_without_false_subdivision_wobble() {
        // These bounds protect the production pipeline, including causal
        // feature extraction. A smoother clock alone cannot pass the drift
        // and step controls. Each fixture retains its initially selected id.
        for (fixture, phase_limit, prediction_limit) in [
            (Fixture::Steady, 0.01, 0.012),
            (Fixture::Drift, 0.85, 0.90),
            (Fixture::Step, 0.58, 0.62),
            (Fixture::Shape, 0.31, 0.32),
            (Fixture::Missing, 0.03, 0.035),
            (Fixture::Syncopated, 0.05, 0.055),
        ] {
            let result = run(fixture);
            assert_eq!(result["direct"], result["opportunities"], "{fixture:?}: {result}");
            assert!(result["direct_phase_error_rad"]["rms"].as_f64().unwrap() < phase_limit,
                "{fixture:?}: {result}");
            assert!(result["direct_200ms_phase_forecast_error_rad"]["rms"].as_f64().unwrap() < prediction_limit,
                "{fixture:?}: {result}");
        }
    }
}
