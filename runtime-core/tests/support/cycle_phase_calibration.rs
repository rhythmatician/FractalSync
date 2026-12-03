//! Native regression and measurement matrix for transfer-phase calibration.
//! All estimators consume the same causal scale state. Generating phase appears
//! only in the synthetic source and the evaluator, never in calibration.

use super::*;
use crate::controller::{HOP_LENGTH, SAMPLE_RATE};
use serde_json::{json, Value};
use std::io::Write;

const DT: f64 = HOP_LENGTH as f64 / SAMPLE_RATE as f64;

fn scale(fc: f64, cfg: &CycleBankConfig) -> ScaleState {
    let mut local = cfg.clone();
    local.f_min_hz = fc;
    local.f_max_hz = fc * 1.001;
    build_grid(&local, DT).remove(0)
}

#[test]
fn fractional_period_calibration_preserves_constants_and_linear_trends() {
    for period in [7.0 * DT, 7.375 * DT, 1.0 / 1.953125, 1.0 / 0.125] {
        let mut first = PeriodMean::default();
        let mut second = PeriodMean::default();
        let mut checked = 0;
        for n in 1..=5000 {
            let value = 0.8 + 0.003 * n as f64 * DT;
            if let Some(a) = first.observe(value, DT, period) {
                if let Some(b) = second.observe(a, DT, period) {
                    assert!((2.0 * a - b - value).abs() < 2.0e-11);
                    checked += 1;
                }
            }
        }
        assert!(checked > 4000);
    }
}

#[test]
fn trend_correction_step_overshoot_is_explicit_and_finite() {
    let mut first = PeriodMean::default();
    let mut second = PeriodMean::default();
    let period = 24.0 * DT;
    let mut peak: f64 = 0.0;
    let mut last = None;
    for n in 0..200 {
        let value = if n < 100 { 1.0 } else { 2.0 };
        if let Some(a) = first.observe(value, DT, period) {
            if let Some(b) = second.observe(a, DT, period) {
                let corrected = 2.0 * a - b;
                peak = peak.max(corrected);
                last = Some(corrected);
                assert!(corrected.is_finite());
            }
        }
    }
    // This signed FIR deliberately is not a convex average. A unit step has
    // a maximum overshoot 1/2 - 1/(2N), not zero delay for arbitrary signals.
    assert!((peak - (2.5 - 0.5 / 24.0)).abs() < 1.0e-10);
    assert!((last.unwrap() - 2.0).abs() < 1.0e-10);
}

#[test]
fn calibration_history_is_bounded_even_for_sub_resolution_durations() {
    let mut mean = PeriodMean::default();
    assert_eq!(mean.observe(2.0, 1.0, 1.0), Some(2.0));
    for _ in 0..3 * MAX_CALIBRATION_WINDOW_OBSERVATIONS {
        let estimate = mean.observe(2.0, 1.0e-30, 1.0);
        assert!(mean.samples.len() <= MAX_CALIBRATION_WINDOW_OBSERVATIONS);
        assert!(estimate.is_none_or(f64::is_finite));
    }
    mean.clear();
    assert!(mean.samples.is_empty());
    assert_eq!(mean.observe(3.0, 1.0, 1.0), Some(3.0));

    mean.clear();
    let full_window = MAX_CALIBRATION_WINDOW_OBSERVATIONS as f64;
    for n in 1..=MAX_CALIBRATION_WINDOW_OBSERVATIONS + 100 {
        let estimate = mean.observe(3.0, 1.0, full_window);
        assert!(mean.samples.len() <= MAX_CALIBRATION_WINDOW_OBSERVATIONS);
        if n >= MAX_CALIBRATION_WINDOW_OBSERVATIONS {
            assert_eq!(estimate, Some(3.0), "exact-capacity window must advance");
        }
    }
}

#[test]
fn weak_measurements_and_cadence_changes_restart_calibration() {
    let cfg = CycleBankConfig {
        f_min_hz: 0.2,
        f_max_hz: 6.0,
        ..CycleBankConfig::default()
    };
    let mut s = scale(1.953125, &cfg);
    for n in 1..=4000 {
        let t = n as f64 * DT;
        let x = 0.5 + 0.4 * (TAU * s.f_center * t).cos();
        step_grid(std::slice::from_mut(&mut s), x, DT, &cfg);
    }
    assert!(s.calibration_frequency_hz.is_some());
    step_grid(std::slice::from_mut(&mut s), 0.9, DT / 2.0, &cfg);
    assert!(s.calibration_frequency_hz.is_none());
    assert!(s.calibration_mean_twice.samples.is_empty());
    assert!(s.calibration_mean.samples.len() <= 1);

    s.lowpass.fill(Complex64::new(0.0, 0.0));
    step_grid(std::slice::from_mut(&mut s), 0.0, DT / 2.0, &cfg);
    assert!(s.calibration_frequency_hz.is_none());
    assert!(s.calibration_mean.samples.is_empty());
    assert!(s.calibration_mean_twice.samples.is_empty());
}

#[derive(Clone, Copy)]
struct Case {
    kind: &'static str,
    fc: f64,
    ratio: f64,
    q: f64,
    rate_amplitude: f64,
    modulation_cycles: f64,
}

impl Case {
    fn new(kind: &'static str, fc: f64) -> Self {
        Self {
            kind,
            fc,
            ratio: 1.0,
            q: 4.0,
            rate_amplitude: 0.06,
            modulation_cycles: 32.0,
        }
    }

    fn source(self, t: f64) -> (f64, f64, f64) {
        let hz = self.fc * self.ratio;
        let event = 50.0 / self.fc;
        let mut theta = TAU * hz * t;
        let mut rate = hz;
        if self.kind == "fm" {
            let period = self.modulation_cycles / self.fc;
            theta += self.rate_amplitude * self.fc * period * (1.0 - (TAU * t / period).cos());
            rate += self.rate_amplitude * self.fc * (TAU * t / period).sin();
        }
        if self.kind == "rate_step" {
            theta += TAU * self.rate_amplitude * self.fc * (t - event).max(0.0);
            if t >= event {
                rate += self.rate_amplitude * self.fc;
            }
        }
        let x = match self.kind {
            "zero_mean_cosine" => 0.4 * theta.cos(),
            "rectangle" => f64::from(wrap_phase(theta).abs() < PI / 8.0),
            "pulse" => (5.0 * (theta.cos() - 1.0)).exp(),
            "dc_step" => 0.5 + 0.4 * theta.cos() + if t >= event { 2.0 } else { 0.0 },
            "amplitude_step" => 0.5 + if t < event { 0.4 } else { 0.04 } * theta.cos(),
            "shape_step" => {
                0.5 + 0.4 * theta.cos()
                    + 0.3 * (2.0 * theta + if t < event { 0.0 } else { 1.5 }).cos()
            }
            _ => 0.5 + 0.4 * theta.cos(),
        };
        (x, theta, rate)
    }
}

#[derive(Default)]
struct ErrorMoments {
    count: usize,
    sum: f64,
    square_sum: f64,
    peak: f64,
}

impl ErrorMoments {
    fn add(&mut self, error: f64) {
        self.count += 1;
        self.sum += error;
        self.square_sum += error * error;
        self.peak = self.peak.max(error.abs());
    }

    fn rms(&self) -> f64 {
        (self.square_sum / self.count as f64).sqrt()
    }

    fn record(&self) -> Value {
        assert!(self.count > 0);
        let mean = self.sum / self.count as f64;
        json!({"count":self.count,"rms":self.rms(),"mean":mean,
            "sd":(self.square_sum / self.count as f64 - mean * mean).max(0.0).sqrt(),"peak":self.peak})
    }
}

fn legacy_phase(s: &ScaleState, frequency: f64) -> f64 {
    let delta = TAU * (frequency - s.f_center) * DT;
    let h = Complex64::new(1.0 - s.rho, 0.0)
        / (Complex64::new(1.0, 0.0) - s.rho * Complex64::from_polar(1.0, -delta));
    wrap_phase(s.output().arg() + s.demod_phase - h.powu(ANALYTIC_STAGES as u32).arg())
}

fn measure(case: Case) -> Value {
    // A diagnostic range wider than the configured production default permits
    // scoring the 8 Hz and modulated upper-edge stress controls without hiding
    // samples merely because their generating frequency passes above 8 Hz.
    let cfg = CycleBankConfig {
        f_min_hz: 0.01,
        f_max_hz: 20.0,
        q_cycles: case.q,
        ..CycleBankConfig::default()
    };
    let mut s = scale(case.fc, &cfg);
    let mut old = [ErrorMoments::default(), ErrorMoments::default()];
    let mut new = [ErrorMoments::default(), ErrorMoments::default()];
    let mut raw_rate = [ErrorMoments::default(), ErrorMoments::default()];
    let mut fallback = [0usize; 2];
    let mut invalid = [0usize; 2];
    for n in 1..=(100.0 / case.fc / DT).floor() as usize {
        let t = n as f64 * DT;
        let (x, theta, rate) = case.source(t);
        step_grid(std::slice::from_mut(&mut s), x, DT, &cfg);
        let scored = [
            t > 60.0 / case.fc,
            t >= 50.0 / case.fc && t < 58.0 / case.fc,
        ];
        let Some(m) = scale_measurement(&s, DT, &cfg) else {
            for i in 0..2 {
                invalid[i] += usize::from(scored[i]);
            }
            continue;
        };
        for i in 0..2 {
            if scored[i] {
                old[i].add(wrap_phase(legacy_phase(&s, m.frequency_hz) - theta));
                new[i].add(wrap_phase(m.phase - theta));
                raw_rate[i].add(m.frequency_hz - rate);
                fallback[i] += usize::from(s.calibration_frequency_hz.is_none());
            }
        }
    }
    json!({"schema":"cycle-phase-calibration/1","cycle_bank_version":CYCLE_BANK_VERSION,
        "case":case.kind,"center_hz":case.fc,"frequency_ratio":case.ratio,"q_cycles":case.q,
        "rate_amplitude_fraction":case.rate_amplitude,"modulation_period_cycles":case.modulation_cycles,
        "hop_seconds":DT,"total_center_cycles":100,"late_window_center_cycles":[60,100],
        "event_window_center_cycles":[50,58],"diagnostic_range_hz":[cfg.f_min_hz,cfg.f_max_hz],
        "old_raw_detuning_phase":{"late":old[0].record(),"event_window":old[1].record()},
        "trend_corrected_phase":{"late":new[0].record(),"event_window":new[1].record()},
        "unchanged_raw_frequency_error_hz":{"late":raw_rate[0].record(),"event_window":raw_rate[1].record()},
        "fallback_samples":{"late":fallback[0],"event_window":fallback[1]},
        "invalid_samples":{"late":invalid[0],"event_window":invalid[1]}})
}

#[test]
fn native_calibration_matrix_preserves_rate_changes_and_records_waveform_limits() {
    let mut cases = Vec::new();
    for fc in [0.125, 0.5, 1.953125, 6.0, 8.0] {
        for kind in [
            "steady",
            "pulse",
            "rectangle",
            "dc_step",
            "amplitude_step",
            "shape_step",
            "rate_step",
        ] {
            cases.push(Case::new(kind, fc));
        }
    }
    for cycles in [2.0, 4.0, 8.0, 16.0, 32.0, 64.0] {
        for amplitude in [0.02, 0.06, 0.12] {
            let mut case = Case::new("fm", 1.953125);
            case.modulation_cycles = cycles;
            case.rate_amplitude = amplitude;
            cases.push(case);
        }
    }
    for ratio in [0.90, 0.97, 1.03, 1.10] {
        for kind in ["steady", "pulse", "rectangle"] {
            let mut case = Case::new(kind, 1.953125);
            case.ratio = ratio;
            cases.push(case);
        }
    }
    for q in [2.0, 6.0] {
        for kind in ["steady", "fm"] {
            let mut case = Case::new(kind, 1.953125);
            case.q = q;
            cases.push(case);
        }
    }
    assert_eq!(cases.len(), 69);
    for case in cases {
        let record = measure(case);
        let old = record["old_raw_detuning_phase"]["late"]["rms"]
            .as_f64()
            .unwrap();
        let new = record["trend_corrected_phase"]["late"]["rms"]
            .as_f64()
            .unwrap();
        if case.kind == "steady" && case.ratio == 1.0 {
            assert!(new < 0.15 * old, "steady clock regression: {record}");
        }
        if case.kind == "fm" {
            assert!(new <= 1.05 * old, "real rate-change regression: {record}");
        }
        writeln!(
            std::io::stdout().lock(),
            "CYCLE_PHASE_CALIBRATION_RESULT {record}"
        )
        .unwrap();
    }
}

#[test]
fn steady_nonnegative_channels_keep_a_continuous_three_four_relation() {
    let cfg = CycleBankConfig {
        f_min_hz: 0.35,
        f_max_hz: 6.0,
        ..CycleBankConfig::default()
    };
    let mut bank = CycleBank::new(cfg);
    let mut chosen = None;
    let mut count = 0;
    let mut phase_error = ErrorMoments::default();
    for n in 1..=(52.0 / DT).floor() as usize {
        let theta = TAU * 0.64 * n as f64 * DT;
        bank.observe(&CycleObservation {
            sample_index: n as u64 * HOP_LENGTH as u64,
            dt_seconds: DT,
            stream_epoch: 1,
            channels: vec![
                CycleEvidenceChannel::new("a", 0.5 + 0.4 * (3.0 * theta + 0.2).cos()),
                CycleEvidenceChannel::new("b", 0.5 + 0.4 * (4.0 * theta - 0.4).cos()),
            ],
        })
        .unwrap();
        if n as f64 * DT < 12.0 {
            continue;
        }
        let modes = bank.modes();
        if chosen.is_none() {
            let low = modes
                .iter()
                .min_by(|a, b| {
                    (a.frequency_hz - 1.92)
                        .abs()
                        .total_cmp(&(b.frequency_hz - 1.92).abs())
                })
                .unwrap();
            let high = modes
                .iter()
                .min_by(|a, b| {
                    (a.frequency_hz - 2.56)
                        .abs()
                        .total_cmp(&(b.frequency_hz - 2.56).abs())
                })
                .unwrap();
            chosen = Some((low.id, high.id));
        }
        let (low_id, high_id) = chosen.unwrap();
        let low = modes
            .iter()
            .find(|m| m.id == low_id)
            .expect("low clock continuity");
        let high = modes
            .iter()
            .find(|m| m.id == high_id)
            .expect("high clock continuity");
        let relations = bank.latest_relations();
        let relation = relations
            .iter()
            .find(|r| {
                (r.i_id, r.j_id, r.m, r.n) == (low_id, high_id, 4, 3)
                    || (r.i_id, r.j_id, r.m, r.n) == (high_id, low_id, 3, 4)
            })
            .expect("continuous observed 3:4 relation");
        assert_eq!(low.missing_observations, 0);
        assert_eq!(high.missing_observations, 0);
        assert!(relation.phase_stability < 0.15);
        phase_error.add(wrap_phase(high.phase - low.phase - theta + 0.6));
        count += 1;
    }
    assert_eq!(count, 1875);
    assert!(phase_error.rms() < 0.025);
}
