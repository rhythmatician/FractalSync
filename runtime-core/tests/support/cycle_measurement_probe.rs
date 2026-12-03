//! Research-only instrumentation of the actual CycleBank implementation (#343).
//! Reproduce with `cargo test -p runtime_core --release --lib cycle_measurement_probe -- --nocapture`.
//! Truth is used only to generate inputs and score diagnostics, never to correct
//! the production bank. The extra smoothed-detuning phase is an isolated ablation.

use super::*;
use crate::controller::{HOP_LENGTH, SAMPLE_RATE};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::io::Write;

const DT: f64 = HOP_LENGTH as f64 / SAMPLE_RATE as f64;

#[derive(Default)]
struct Moments {
    n: usize,
    sum: f64,
    ss: f64,
    min: Option<f64>,
    max: Option<f64>,
}

impl Moments {
    fn add(&mut self, x: f64) {
        assert!(x.is_finite());
        self.n += 1;
        self.sum += x;
        self.ss += x * x;
        self.min = Some(self.min.map_or(x, |v| v.min(x)));
        self.max = Some(self.max.map_or(x, |v| v.max(x)));
    }

    fn record(&self) -> Value {
        let mean = (self.n > 0).then(|| self.sum / self.n as f64);
        let rms = (self.n > 0).then(|| (self.ss / self.n as f64).sqrt());
        let sd = mean.map(|m| (self.ss / self.n as f64 - m * m).max(0.0).sqrt());
        json!({"count": self.n, "mean": mean, "rms": rms, "sd": sd,
            "min": self.min, "max": self.max})
    }
}

#[derive(Default)]
struct PhaseDiagnostics {
    error: Moments,
    velocity_defect: Moments,
    intervals: Moments,
    backwards_steps: usize,
    previous: Option<(f64, f64, f64)>,
    last_crossing: Option<f64>,
}

impl PhaseDiagnostics {
    fn add(&mut self, time: f64, phase: f64, truth: f64, frequency: f64) {
        self.error.add(wrap_phase(phase - truth));
        let mut unwrapped = phase;
        if let Some((last_time, last_phase, last_unwrapped)) = self.previous {
            let step = wrap_phase(phase - last_phase);
            self.velocity_defect.add(step / (TAU * DT) - frequency);
            unwrapped = last_unwrapped + step;
            if step <= 0.0 {
                self.backwards_steps += 1;
            } else {
                let first = (last_unwrapped / PI).floor() as i64 + 1;
                let last = (unwrapped / PI).floor() as i64;
                for k in first..=last {
                    let t = last_time + (k as f64 * PI - last_unwrapped) / step * DT;
                    if let Some(old) = self.last_crossing {
                        self.intervals.add(t - old);
                    }
                    self.last_crossing = Some(t);
                }
            }
        }
        self.previous = Some((time, phase, unwrapped));
    }

    fn record(&self) -> Value {
        json!({"wrapped_phase_error_rad": self.error.record(),
            "phase_rate_minus_reported_frequency_hz": self.velocity_defect.record(),
            "half_turn_crossing_interval_seconds": self.intervals.record(),
            "nonpositive_phase_steps": self.backwards_steps})
    }
}

#[derive(Clone, Copy)]
enum Wave {
    Cosine(f64),
    Rectangle,
    SmoothPulse,
}

impl Wave {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine(0.0) => "zero_mean_cosine",
            Self::Cosine(_) => "offset_cosine",
            Self::Rectangle => "rectangular_pulse",
            Self::SmoothPulse => "smooth_pulse",
        }
    }

    fn value(self, theta: f64) -> f64 {
        match self {
            Self::Cosine(dc) => dc + 0.4 * theta.cos(),
            // Edges lie halfway between hops in the 24-hop fixture. This
            // avoids floating-point edge classification changing pulse width.
            Self::Rectangle => f64::from(wrap_phase(theta).abs() < PI / 8.0),
            Self::SmoothPulse => (5.0 * (theta.cos() - 1.0)).exp(),
        }
    }
}

fn emit(value: Value) {
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "CYCLE_MEASUREMENT_RESULT {value}").unwrap();
}

fn compensated_phase(scale: &ScaleState, frequency: f64) -> f64 {
    let delta = TAU * (frequency - scale.f_center) * DT;
    let h = Complex64::new(1.0 - scale.rho, 0.0)
        / (Complex64::new(1.0, 0.0) - scale.rho * Complex64::from_polar(1.0, -delta));
    wrap_phase(scale.output().arg() + scale.demod_phase - h.powu(ANALYTIC_STAGES as u32).arg())
}

fn scale_probe(wave: Wave, center: bool, hz: f64, fc: f64, q: f64, modulation: f64) -> Value {
    let cfg = CycleBankConfig {
        f_min_hz: 0.2,
        f_max_hz: 6.0,
        q_cycles: q,
        ..CycleBankConfig::default()
    };
    let mut scale = ScaleState {
        f_center: fc,
        omega_center: TAU * fc,
        demod_phase: 0.0,
        lowpass: [Complex64::new(0.0, 0.0); ANALYTIC_STAGES],
        prev_output: Complex64::new(0.0, 0.0),
        rho: (-DT * fc / q).exp(),
        has_previous_output: false,
        calibration_mean: PeriodMean::default(),
        calibration_mean_twice: PeriodMean::default(),
        calibration_frequency_hz: None,
        calibration_dt_seconds: DT,
    };
    let mut mean = None;
    let mut smooth_frequency = None;
    let mut frequency = Moments::default();
    let mut frequency_error = Moments::default();
    let mut raw = PhaseDiagnostics::default();
    let mut corrected = PhaseDiagnostics::default();
    let mut smooth = PhaseDiagnostics::default();
    let mut sample_trace = Vec::new();
    let mut invalid = 0;
    let mut identity_error: f64 = 0.0;
    // Long settling period deliberately excludes acquisition. The final 2400
    // hops cover exactly 100 cycles in the matched 24-hop fixture.
    for j in 1..=24000 {
        let t = j as f64 * DT;
        let theta = TAU * hz * t + modulation * 16.0 * (1.0 - (TAU * t / 16.0).cos());
        let true_hz = hz + modulation * (TAU * t / 16.0).sin();
        let mut x = wave.value(theta);
        if center {
            let m = mean.get_or_insert(x);
            *m += -(-DT / 4.0).exp_m1() * (x - *m);
            x -= *m;
        }
        step_grid(std::slice::from_mut(&mut scale), x, DT, &cfg);
        let Some(m) = scale_measurement(&scale, DT, &cfg) else {
            if j > 21600 {
                invalid += 1;
            }
            continue;
        };
        let f = smooth_frequency.get_or_insert(m.frequency_hz);
        // Isolated ablation: one-cycle causal detuning estimate used ONLY in
        // phase compensation. This is not a production change or clock fix.
        *f += -(-DT * fc).exp_m1() * (m.frequency_hz - *f);
        let raw_phase = wrap_phase(scale.output().arg() + scale.demod_phase);
        let smooth_phase = compensated_phase(&scale, *f);
        identity_error = identity_error.max(
            wrap_phase(
                compensated_phase(
                    &scale,
                    scale.calibration_frequency_hz.unwrap_or(m.frequency_hz),
                ) - m.phase,
            )
            .abs(),
        );
        if j > 21600 {
            frequency.add(m.frequency_hz);
            frequency_error.add(m.frequency_hz - true_hz);
            raw.add(t, raw_phase, theta, m.frequency_hz);
            corrected.add(t, m.phase, theta, m.frequency_hz);
            smooth.add(t, smooth_phase, theta, m.frequency_hz);
            if j > 23976 {
                sample_trace.push(json!({"t": t, "true_phase": theta.rem_euclid(TAU),
                    "true_hz": true_hz, "input": x, "frequency_hz": m.frequency_hz,
                    "raw_phase_error": wrap_phase(raw_phase - theta),
                    "corrected_phase_error": wrap_phase(m.phase - theta),
                    "smoothed_detuning_phase_error": wrap_phase(smooth_phase - theta)}));
            }
        }
    }
    assert!(
        identity_error < 1e-12,
        "diagnostic transfer formula must match the production measurement"
    );
    assert!(frequency.n > 2000);
    assert!(
        raw.velocity_defect
            .max
            .unwrap()
            .abs()
            .max(raw.velocity_defect.min.unwrap().abs())
            < 1e-9,
        "uncompensated phase increments must reproduce canonical IF without aliasing"
    );
    json!({"schema":"cycle-measurement-probe/1", "kind":"single_scale",
        "waveform":wave.name(), "causal_center":center, "nominal_hz":hz,
        "scale_center_hz":fc, "q_cycles":q, "true_modulation_hz":modulation,
        "modulation_period_seconds":16.0, "hop_seconds":DT,
        "scored_hops":2400, "invalid_measurements":invalid,
        "frequency_hz":frequency.record(), "frequency_error_hz":frequency_error.record(),
        "raw_remodulated_phase":raw.record(), "canonical_corrected_phase":corrected.record(),
        "one_cycle_smoothed_detuning_phase":smooth.record(),
        "transfer_formula_max_error_rad":identity_error, "last_24_hops":sample_trace})
}

#[test]
fn measured_canonical_scale_wobble() {
    let hz = 1.0 / (24.0 * DT);
    for q in [2.0, 4.0] {
        for wave in [
            Wave::Cosine(0.0),
            Wave::Cosine(0.5),
            Wave::Rectangle,
            Wave::SmoothPulse,
        ] {
            emit(scale_probe(wave, false, hz, hz, q, 0.0));
            if !matches!(wave, Wave::Cosine(0.0)) {
                emit(scale_probe(wave, true, hz, hz, q, 0.0));
            }
        }
    }
    for center in [false, true] {
        emit(scale_probe(
            Wave::Cosine(0.5),
            center,
            2.1667,
            2.1875,
            4.0,
            0.0,
        ));
        emit(scale_probe(Wave::Cosine(0.5), center, hz, hz, 4.0, 0.12));
    }
}

const GATES: [&str; 6] = [
    "no_3_4_ratio_relation",
    "common_range",
    "missing_observation",
    "confidence",
    "phase_variance",
    "accepted",
];

struct PairView<'a> {
    low: &'a CycleMode,
    high: &'a CycleMode,
    relation: &'a CycleRelation,
}

fn nominate_stage<'a>(
    modes: &'a [CycleMode],
    relations: &'a [CycleRelation],
    preferred: Option<(u64, u64)>,
) -> (usize, Option<PairView<'a>>) {
    let mut pairs: Vec<PairView> = relations
        .iter()
        .filter_map(|r| {
            let (low_id, high_id) = match (r.m, r.n) {
                (4, 3) => (r.i_id, r.j_id),
                (3, 4) => (r.j_id, r.i_id),
                _ => return None,
            };
            Some(PairView {
                low: modes.iter().find(|m| m.id == low_id)?,
                high: modes.iter().find(|m| m.id == high_id)?,
                relation: r,
            })
        })
        .collect();
    if pairs.is_empty() {
        return (0, None);
    }
    pairs.retain(|p| {
        (0.45..=0.85).contains(&((p.low.frequency_hz / 3.0 + p.high.frequency_hz / 4.0) / 2.0))
    });
    if pairs.is_empty() {
        return (1, None);
    }
    pairs.retain(|p| p.low.missing_observations == 0 && p.high.missing_observations == 0);
    if pairs.is_empty() {
        return (2, None);
    }
    pairs.retain(|p| p.low.confidence.min(p.high.confidence) >= 0.15);
    if pairs.is_empty() {
        return (3, None);
    }
    pairs.retain(|p| p.relation.phase_stability <= 0.15 && p.relation.freq_residual <= 0.02);
    if pairs.is_empty() {
        return (4, None);
    }
    let quality = |p: &PairView| {
        p.low.confidence.min(p.high.confidence)
            * p.low.strength.min(p.high.strength)
            * (1.0 - p.relation.phase_stability)
    };
    pairs.sort_by(|a, b| {
        let ak = (a.low.id, a.high.id);
        let bk = (b.low.id, b.high.id);
        (Some(bk) == preferred)
            .cmp(&(Some(ak) == preferred))
            .then(quality(b).total_cmp(&quality(a)))
            .then(ak.cmp(&bk))
    });
    (5, pairs.into_iter().next())
}

fn full_bank_probe(center: bool, drift: f64, phase_gain: f64) -> Value {
    let cfg = CycleBankConfig {
        f_min_hz: 0.35,
        f_max_hz: 6.0,
        q_cycles: 4.0,
        phase_correction_gain: phase_gain,
        ..CycleBankConfig::default()
    };
    let mut bank = CycleBank::new(cfg);
    let mut means = None;
    let mut counts = [0usize; 6];
    let mut bins = [[0usize; 6]; 16];
    let mut unique_ids = BTreeSet::new();
    let mut pair_ids = BTreeSet::new();
    let mut previous_modes: Vec<CycleMode> = Vec::new();
    let mut preferred = None;
    let mut accepted_run = 0;
    let mut longest_run = 0;
    let mut interrupted_runs = 0;
    let mut identity_changes = 0;
    let mut observed_phase_defect = Moments::default();
    let mut nominated_phase_error = Moments::default();
    let mut nominated_frequency_error = Moments::default();
    let mut ridge_count = Moments::default();
    let mut pair_phase_error = Moments::default();
    let mut relation_history_lengths = Moments::default();
    // Diagnostic identity selected from the first accepted post-warmup pair.
    // Once selected, these counters include rejected nomination ticks too;
    // they never influence nomination, tracking, or input generation.
    let mut fixed_key = None;
    let mut fixed_start_time = None;
    let mut fixed_ticks = 0;
    let mut fixed_both_exist = 0;
    let mut fixed_both_direct = 0;
    let mut fixed_relation_exists = 0;
    let mut fixed_phase_variance_rejected = 0;
    let mut fixed_history_lengths = Moments::default();
    let mut fixed_phase_variances = Moments::default();
    let mut fixed_frequency_error = Moments::default();
    let mut fixed_phase_error = Moments::default();
    let mut trace = Vec::new();
    let mut eligible = 0;
    for j in 1..=(52.0 / DT).floor() as usize {
        let t = j as f64 * DT;
        let theta = TAU * 0.64 * t + 28.0 * drift * (1.0 - (TAU * t / 28.0).cos());
        let hz = 0.64 + drift * (TAU * t / 28.0).sin();
        let mut values = [
            0.5 + 0.4 * (3.0 * theta + 0.2).cos(),
            0.5 + 0.4 * (4.0 * theta - 0.4).cos(),
        ];
        if center {
            let m = means.get_or_insert(values);
            for (mean, value) in m.iter_mut().zip(values.iter_mut()) {
                *mean += -(-DT / 4.0).exp_m1() * (*value - *mean);
                *value -= *mean;
            }
        }
        bank.observe(&CycleObservation {
            sample_index: j as u64 * HOP_LENGTH as u64,
            dt_seconds: DT,
            stream_epoch: 1,
            channels: vec![
                CycleEvidenceChannel::new("anchor_a", values[0]),
                CycleEvidenceChannel::new("anchor_b", values[1]),
            ],
        })
        .unwrap();
        let modes = bank.modes();
        let relations = bank.latest_relations();
        let (stage, pair) = nominate_stage(&modes, &relations, preferred);
        let key = pair.as_ref().map(|p| (p.low.id, p.high.id));
        if t >= 12.0 {
            if fixed_key.is_none() && key.is_some() {
                fixed_key = key;
                fixed_start_time = Some(t);
            }
            let mut fixed_pair_trace = Value::Null;
            if let Some((low_id, high_id)) = fixed_key {
                fixed_ticks += 1;
                let low = modes.iter().find(|m| m.id == low_id);
                let high = modes.iter().find(|m| m.id == high_id);
                let both_exist = low.is_some() && high.is_some();
                let both_direct = low.zip(high).is_some_and(|(a, b)| {
                    a.missing_observations == 0 && b.missing_observations == 0
                });
                fixed_both_exist += usize::from(both_exist);
                fixed_both_direct += usize::from(both_direct);
                let mut frequency_error = None;
                let mut phase_error = None;
                if let Some((a, b)) = low.zip(high) {
                    let fe = (a.frequency_hz / 3.0 + b.frequency_hz / 4.0) / 2.0 - hz;
                    let pe = wrap_phase(b.phase - a.phase - theta + 0.6);
                    fixed_frequency_error.add(fe);
                    fixed_phase_error.add(pe);
                    frequency_error = Some(fe);
                    phase_error = Some(pe);
                }
                let relation = relations.iter().find(|r| {
                    (r.i_id, r.j_id, r.m, r.n) == (low_id, high_id, 4, 3)
                        || (r.i_id, r.j_id, r.m, r.n) == (high_id, low_id, 3, 4)
                });
                let mut history_hops = 0;
                let variance = relation.map(|r| r.phase_stability);
                if let Some(r) = relation {
                    fixed_relation_exists += 1;
                    fixed_phase_variances.add(r.phase_stability);
                    fixed_phase_variance_rejected += usize::from(r.phase_stability > 0.15);
                    let k = RelationKey {
                        i_id: r.i_id,
                        j_id: r.j_id,
                        m: r.m,
                        n: r.n,
                    };
                    history_hops = bank.relation_phase_history.get(&k).map_or(0, |h| h.len());
                }
                // Zero records absent history, rather than excluding that tick.
                fixed_history_lengths.add(history_hops as f64);
                fixed_pair_trace = json!({"key":fixed_key,"both_modes_exist":both_exist,
                    "both_directly_observed":both_direct,"relation_exists":relation.is_some(),
                    "history_hops":history_hops,"phase_variance":variance,
                    "common_frequency_error_hz":frequency_error,"common_phase_error_rad":phase_error});
            }
            eligible += 1;
            counts[stage] += 1;
            let bin = (16.0 * theta.rem_euclid(TAU) / TAU).floor() as usize;
            bins[bin][stage] += 1;
            unique_ids.extend(modes.iter().map(|m| m.id));
            ridge_count.add(bank.collect_ridge_candidates(DT).len() as f64);
            for m in &modes {
                if m.missing_observations == 0 {
                    if let Some(old) = previous_modes.iter().find(|old| old.id == m.id) {
                        observed_phase_defect
                            .add(wrap_phase(m.phase - old.phase) / (TAU * DT) - old.frequency_hz);
                    }
                }
            }
            if let Some(p) = pair.as_ref() {
                pair_ids.insert((p.low.id, p.high.id));
                nominated_phase_error.add(wrap_phase(p.high.phase - p.low.phase - theta + 0.6));
                nominated_frequency_error
                    .add((p.low.frequency_hz / 3.0 + p.high.frequency_hz / 4.0) / 2.0 - hz);
                pair_phase_error.add(wrap_phase(4.0 * p.low.phase - 3.0 * p.high.phase - 2.0));
                let r = p.relation;
                let k = RelationKey {
                    i_id: r.i_id,
                    j_id: r.j_id,
                    m: r.m,
                    n: r.n,
                };
                relation_history_lengths
                    .add(bank.relation_phase_history.get(&k).map_or(0, |h| h.len()) as f64);
                if preferred == key {
                    accepted_run += 1;
                } else {
                    if preferred.is_some() {
                        identity_changes += 1;
                    }
                    accepted_run = 1;
                }
                longest_run = longest_run.max(accepted_run);
            } else if accepted_run > 0 {
                interrupted_runs += 1;
                accepted_run = 0;
            }
            if (12.0..15.2).contains(&t) {
                trace.push(
                    json!({"t":t,"true_phase":theta.rem_euclid(TAU), "stage":GATES[stage],
                    "selected_pair":key,"fixed_pair":fixed_pair_trace,
                    "modes":modes.iter().map(|m| json!({"id":m.id,"hz":m.frequency_hz,
                        "phase":m.phase,"missing":m.missing_observations})).collect::<Vec<_>>() }),
                );
            }
        }
        preferred = key;
        previous_modes = modes;
    }
    assert_eq!(counts.iter().sum::<usize>(), eligible);
    json!({"schema":"cycle-measurement-probe/1", "kind":"full_bank",
        "causal_center":center,"true_drift_hz":drift,"q_cycles":4.0,
        "phase_correction_gain":phase_gain,
        "hop_seconds":DT,"eligible_ticks":eligible,
        "gate_order":GATES,"gate_counts":counts,"gate_counts_by_true_phase_bin":bins,
        "unique_mode_ids":unique_ids.len(),"unique_accepted_pairs":pair_ids.len(),
        "longest_same_pair_accepted_run_hops":longest_run,
        "accepted_to_rejected_transitions":interrupted_runs,
        "consecutive_accepted_identity_changes":identity_changes,
        "ridge_candidates_per_hop":ridge_count.record(),
        "observed_mode_phase_rate_minus_previous_frequency_hz":observed_phase_defect.record(),
        "nominated_common_phase_error_rad":nominated_phase_error.record(),
        "nominated_common_frequency_error_hz":nominated_frequency_error.record(),
        "nominated_4phi3_minus_3phi4_error_rad":pair_phase_error.record(),
        "nominated_relation_history_hops":relation_history_lengths.record(),
        "fixed_first_accepted_pair":{"key":fixed_key,"start_time_seconds":fixed_start_time,
            "ticks_including_rejected_nominations":fixed_ticks,
            "both_modes_exist_ticks":fixed_both_exist,"both_directly_observed_ticks":fixed_both_direct,
            "relation_exists_ticks":fixed_relation_exists,
            "phase_variance_above_gate_ticks":fixed_phase_variance_rejected,
            "history_hops_including_zero_when_absent":fixed_history_lengths.record(),
            "phase_variance_when_relation_exists":fixed_phase_variances.record(),
            "common_frequency_error_hz_when_both_exist":fixed_frequency_error.record(),
            "common_phase_error_rad_when_both_exist":fixed_phase_error.record()},
        "trace_12_to_15_2_seconds":trace})
}

#[test]
fn measured_full_bank_clock_gate_failures() {
    for drift in [0.0, 0.08] {
        for center in [false, true] {
            emit(full_bank_probe(center, drift, 0.65));
        }
        // Existing configuration only: tests whether following measured phase
        // drives instability. It is not proposed as a general production fix.
        emit(full_bank_probe(false, drift, 0.0));
    }
}
