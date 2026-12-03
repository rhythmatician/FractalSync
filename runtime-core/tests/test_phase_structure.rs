//! Causal, isolated synthetic research fixture (#343).
//! Reproduce: cargo test -p runtime_core --release --test test_phase_structure -- --nocapture
//! Output lines beginning PHASE_STRUCTURE_RESULT are the evidence record.
#[path = "support/phase_structure.rs"]
mod phase_structure;

use phase_structure::{basis, denominator, grouped_energy, Fit};
use runtime_core::controller::{HOP_LENGTH, SAMPLE_RATE};
use runtime_core::cycle_bank::{CycleBank, CycleBankConfig, CycleEvidenceChannel, CycleMode, CycleObservation};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::f64::consts::{PI, SQRT_2, TAU};
use std::io::Write;
use std::time::Instant;

const DT: f64 = HOP_LENGTH as f64 / SAMPLE_RATE as f64;
const FULL: [usize; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
const PAIR: [usize; 2] = [3, 4];
const HOPS: usize = 12;
const NOMINAL: f64 = 0.64;
const N: usize = 11;
const NAMES: [&str; N] = [
    "oracle_full", "oracle_pair", "fixed_time", "double_clock",
    "half_clock", "oracle_naive", "persistence", "bank_full",
    "bank_pair", "bank_all_modes", "bank_naive",
];

fn emit(record: &Value) {
    // Direct stdout rather than libtest's captured print macros so CI logs
    // retain successful test results, even without --nocapture.
    let mut out = std::io::stdout().lock();
    writeln!(out, "PHASE_STRUCTURE_RESULT {}", record).unwrap();
}

fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(TAU) - PI
}

#[derive(Clone, Copy)]
struct Fixture {
    name: &'static str,
    drift: f64,
    shift: bool,
    masked: bool,
    anchor_loss: bool,
    split: bool,
}

fn phase(f: Fixture, t: f64) -> (f64, f64) {
    let rate = NOMINAL + f.drift * (TAU * t / 28.0).sin();
    let theta = TAU * NOMINAL * t + 28.0 * f.drift * (1.0 - (TAU * t / 28.0).cos());
    (theta, rate)
}

fn accent(theta: f64, offset: f64) -> f64 {
    // Nonnegative periodic evidence, with accent information that is not
    // captured by the two anchor harmonics alone.
    0.80 + 0.24 * (theta + offset).cos() + 0.12 * (2.0 * theta - offset).sin()
        + 0.18 * (3.0 * theta + 0.2).cos() + 0.16 * (4.0 * theta - 0.4).cos()
}

fn evidence(f: Fixture, t: f64) -> (f64, f64, Option<f64>, f64) {
    let (theta, rate) = phase(f, t);
    let second = if f.split && t >= 26.0 {
        4.0 * theta + TAU * 0.31 * (t - 26.0)
    } else {
        4.0 * theta
    };
    let anchors_present = !(f.anchor_loss && (26.0..32.0).contains(&t));
    let a = if anchors_present { 0.5 + 0.40 * (3.0 * theta + 0.2).cos() } else { 0.5 };
    let b = if anchors_present { 0.5 + 0.40 * (second - 0.4).cos() } else { 0.5 };
    let offset = if f.shift && t >= 26.0 { PI / 2.0 } else { 0.0 };
    let mut x = accent(theta, offset);
    // An omitted accent is a real changed observation, distinct from a mask.
    if f.masked && (22.0..28.0).contains(&t) && theta.rem_euclid(TAU) < 0.25 {
        x = 0.0;
    }
    let target = if f.masked && (30.0..33.0).contains(&t) { None } else { Some(x) };
    (a, b, target, rate)
}

#[derive(Clone, Copy)]
struct Candidate {
    key: (u64, u64),
    phase: f64,
    hz: f64,
    quality: f64,
}

fn nominate(bank: &CycleBank, modes: &[CycleMode], preferred: Option<(u64, u64)>) -> Option<Candidate> {
    // The ratio and broad admissible common-frequency interval are declared
    // fixture priors, not inferred meter and not access to the true clock.
    let mut candidates: Vec<Candidate> = bank.latest_relations().into_iter().filter_map(|r| {
        let (low_id, high_id) = match (r.m, r.n) {
            (4, 3) => (r.i_id, r.j_id),
            (3, 4) => (r.j_id, r.i_id),
            _ => return None,
        };
        let low = modes.iter().find(|m| m.id == low_id)?;
        let high = modes.iter().find(|m| m.id == high_id)?;
        let hz = (low.frequency_hz / 3.0 + high.frequency_hz / 4.0) / 2.0;
        if low.missing_observations != 0 || high.missing_observations != 0
            || low.confidence.min(high.confidence) < 0.15
            || r.phase_stability > 0.15 || r.freq_residual > 0.02
            || !(0.45..=0.85).contains(&hz)
        {
            return None;
        }
        Some(Candidate {
            key: (low_id, high_id),
            // Bezout: 4 - 3 = 1. Arbitrary constant phase offsets define
            // the gauge of this clock, not its physical downbeat.
            phase: wrap(high.phase - low.phase),
            hz,
            quality: low.confidence.min(high.confidence)
                * low.strength.min(high.strength) * (1.0 - r.phase_stability),
        })
    }).collect();
    if let Some(key) = preferred {
        if let Some(c) = candidates.iter().find(|c| c.key == key) {
            return Some(*c);
        }
    }
    candidates.sort_by(|a, b| b.quality.total_cmp(&a.quality).then(a.key.cmp(&b.key)));
    candidates.first().copied()
}

#[derive(Clone, Copy)]
struct Clock {
    key: (u64, u64),
    theta: f64,
    hz: f64,
    held: usize,
}

fn advance(previous: Option<Clock>, candidate: Candidate) -> (Clock, bool) {
    if let Some(old) = previous.filter(|c| c.key == candidate.key) {
        let delta = TAU * candidate.hz * DT;
        let predicted = old.theta + delta;
        let residual = wrap(candidate.phase - predicted);
        if residual.abs() <= PI / 2.0 {
            // Limited phase correction cannot reverse this clock.
            let correction = (0.15 * residual).clamp(-0.2 * delta, 0.2 * delta);
            return (Clock { key: candidate.key, theta: predicted + correction, hz: candidate.hz, held: 0 }, false);
        }
    }
    (Clock { key: candidate.key, theta: candidate.phase, hz: candidate.hz, held: 0 }, true)
}

/// Hold only the same surviving identities, for a fixed bounded duration.
/// Never assimilate target evidence under a held clock. A changed identity
/// or large reacquisition phase residual creates a new epoch.
fn clock_step(bank: &CycleBank, modes: &[CycleMode], old: Option<Clock>, hold_ticks: usize) -> Option<(Clock, bool)> {
    let candidate = nominate(bank, modes, old.map(|c| c.key));
    if let Some(previous) = old {
        if let Some(c) = candidate.filter(|c| c.key == previous.key) {
            return Some(advance(Some(previous), c));
        }
        let surviving = modes.iter().any(|m| m.id == previous.key.0)
            && modes.iter().any(|m| m.id == previous.key.1);
        if surviving && previous.held < hold_ticks {
            return Some((Clock {
                theta: previous.theta + TAU * previous.hz * DT,
                held: previous.held + 1,
                ..previous
            }, false));
        }
    }
    candidate.map(|c| advance(None, c))
}

#[derive(Clone, Copy)]
struct Policy {
    name: &'static str,
    q_cycles: f64,
    center: bool,
    hold_ticks: usize,
}

fn mode_basis(modes: &[CycleMode], delta: f64) -> Vec<f64> {
    let mut out = vec![1.0];
    for m in modes {
        let (s, c) = m.phase_at(delta).sin_cos();
        out.extend([SQRT_2 * c, SQRT_2 * s]);
    }
    out
}

#[derive(Clone, Copy, Default)]
struct Error {
    count: usize,
    sse: f64,
}

impl Error {
    fn add(&mut self, predicted: f64, actual: f64) {
        self.count += 1;
        self.sse += (predicted - actual).powi(2);
    }
    fn record(self) -> Value {
        json!({"count": self.count, "rmse": (self.count > 0).then(|| (self.sse / self.count as f64).sqrt())})
    }
}

struct Pending {
    due: usize,
    forecasts: [Option<f64>; N],
    origin: f64,
}

fn run(f: Fixture, include_target_in_bank: bool, policy: Policy) -> Value {
    let mut cfg = CycleBankConfig::default();
    cfg.f_min_hz = 0.35;
    cfg.f_max_hz = 6.0;
    cfg.q_cycles = policy.q_cycles;
    let mut bank = CycleBank::new(cfg);
    let mut oracle: Vec<Fit> = [FULL.as_slice(), PAIR.as_slice(), FULL.as_slice(), FULL.as_slice(), FULL.as_slice()]
        .iter().map(|h| Fit::new(1 + 2 * h.len())).collect();
    let mut old_theta: Option<f64> = None;
    let mut old_clock: Option<Clock> = None;
    let mut bank_full = Fit::new(17);
    let mut bank_pair = Fit::new(5);
    let mut mode_ids = Vec::new();
    let mut all_fit = Fit::new(1);
    let mut pending = VecDeque::<Pending>::new();
    let mut errors = [Error::default(); N];
    // Pairwise comparisons use identical targets and origins. In particular
    // abstaining does not silently improve a comparison.
    let pairs = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (7, 8), (7, 9), (7, 10), (7, 2), (7, 6)];
    let mut paired = [[Error::default(); 2]; 10];
    let mut eligible_origins = 0;
    let mut scored_targets = 0;
    let mut nominated = 0;
    let mut nominations_after_split = 0;
    let mut held_ticks = 0;
    let mut held_forecasts = 0;
    let mut direct_forecasts = 0;
    let mut phase_origin = 0.0;
    let mut phase_error = Error::default();
    let mut center_state: Option<[f64; 3]> = None;
    let mut resets = 0;
    let mut freq_sse = 0.0;
    let mut freq_n = 0;
    let mut last_groups = Vec::new();
    let mut bank_groups = Vec::new();
    let mut mode_count_sum = 0usize;
    let mut mode_count_n = 0usize;

    for j in 1..=(52.0 / DT).floor() as usize {
        let t = j as f64 * DT;
        let (theta, hz) = phase(f, t);
        let (a, b, target, _) = evidence(f, t);
        // Score the matured prediction before allowing the target into any
        // fit or the bank. No future target or future true phase is used.
        while pending.front().is_some_and(|v| v.due == j) {
            let p = pending.pop_front().unwrap();
            if let Some(x) = target {
                scored_targets += 1;
                for (e, y) in errors.iter_mut().zip(p.forecasts) {
                    if let Some(y) = y {
                        e.add(y, x);
                    }
                }
                for (k, &(u, v)) in pairs.iter().enumerate() {
                    if let (Some(y), Some(z)) = (p.forecasts[u], p.forecasts[v]) {
                        paired[k][0].add(y, x);
                        paired[k][1].add(z, x);
                    }
                }
                assert!(p.origin < t);
            }
        }
        let mut forecasts = [None; N];
        let horizon = HOPS as f64 * DT;
        if let Some(last) = old_theta {
            let phases = [theta, theta, TAU * NOMINAL * t, 2.0 * theta, theta / 2.0];
            let rates = [hz, hz, NOMINAL, 2.0 * hz, hz / 2.0];
            let deltas = [theta - last, theta - last, TAU * NOMINAL * DT, 2.0 * (theta - last), (theta - last) / 2.0];
            for k in 0..5 {
                let hs = if k == 1 { PAIR.as_slice() } else { FULL.as_slice() };
                assert!(oracle[k].update(deltas[k], &basis(phases[k], hs), target, *hs.last().unwrap()));
                let future = basis(phases[k] + TAU * rates[k] * horizon, hs);
                forecasts[k] = oracle[k].forecast(&future);
                if k == 0 {
                    forecasts[5] = oracle[k].naive_forecast(&future);
                    if let Some(beta) = oracle[k].coefficients() {
                        last_groups = grouped_energy(beta, &FULL, 60);
                    }
                }
            }
        }
        old_theta = Some(theta);
        forecasts[6] = target;
        // Keep a fixed channel schema. The main experiment uses anchor
        // channels only; a second steady fixture exposes the target as a
        // separate channel, so its other detected modes can enter the baseline.
        let mut values = [a, b, target.unwrap_or(0.0)];
        if policy.center {
            // Causal mean removal, 4 s e-folding time, initialized from
            // the first observed sample. No true DC or future mean used.
            let means = center_state.get_or_insert(values);
            let w = -(-DT / 4.0).exp_m1();
            for (mean, value) in means.iter_mut().zip(values.iter_mut()) {
                *mean += w * (*value - *mean);
                *value -= *mean;
            }
        }
        let mut channels = vec![CycleEvidenceChannel::new("anchor_a", values[0]), CycleEvidenceChannel::new("anchor_b", values[1])];
        if include_target_in_bank {
            assert!(target.is_some(), "target-visible fixture must be unmasked");
            channels.push(CycleEvidenceChannel::new("accent", values[2]));
        }
        bank.observe(&CycleObservation {
            sample_index: j as u64 * HOP_LENGTH as u64,
            dt_seconds: DT,
            stream_epoch: 1,
            channels,
        }).unwrap();
        let mut modes = bank.modes();
        modes.sort_by_key(|m| m.id);
        if t >= 12.0 {
            mode_count_sum += modes.len();
            mode_count_n += 1;
        }
        // Independent all-observed-mode baseline: no common-clock
        // nomination required. Reset on a change in the active identity set;
        // weight in wall time at the declared nominal scale.
        let active: Vec<CycleMode> = modes.iter().filter(|m| m.confidence >= 0.15 && m.missing_observations == 0).cloned().collect();
        let ids: Vec<u64> = active.iter().map(|m| m.id).collect();
        if ids != mode_ids {
            all_fit = Fit::new(1 + 2 * ids.len());
            mode_ids = ids;
        }
        if !mode_ids.is_empty() && all_fit.update(TAU * NOMINAL * DT, &mode_basis(&active, 0.0), target, 8) {
            forecasts[9] = all_fit.forecast(&mode_basis(&active, horizon));
        }

        if let Some((clock, fresh)) = clock_step(&bank, &modes, old_clock, policy.hold_ticks) {
            if fresh {
                resets += 1;
                bank_full = Fit::new(17);
                bank_pair = Fit::new(5);
                // Ground-truth use ONLY for post-hoc circular error metrics.
                phase_origin = wrap(clock.theta - theta);
            }
            if t >= 12.0 {
                if clock.held == 0 {
                    nominated += 1;
                    if f.split && t >= 30.0 {
                        nominations_after_split += 1;
                    }
                    freq_n += 1;
                    freq_sse += (clock.hz - hz).powi(2);
                } else {
                    held_ticks += 1;
                }
                phase_error.add(wrap(clock.theta - theta - phase_origin), 0.0);
            }
            if !fresh {
                let delta = clock.theta - old_clock.unwrap().theta;
                let observation = if clock.held == 0 { target } else { None };
                let u = bank_full.update(delta, &basis(clock.theta, &FULL), observation, 8);
                let v = bank_pair.update(delta, &basis(clock.theta, &PAIR), observation, 8);
                if u && v {
                    let future = clock.theta + TAU * clock.hz * horizon;
                    forecasts[7] = bank_full.forecast(&basis(future, &FULL));
                    forecasts[8] = bank_pair.forecast(&basis(future, &PAIR));
                    forecasts[10] = bank_full.naive_forecast(&basis(future, &FULL));
                    if let Some(beta) = bank_full.coefficients() {
                        bank_groups = grouped_energy(beta, &FULL, 60);
                    }
                    if t >= 12.0 && j + HOPS <= (52.0 / DT).floor() as usize && forecasts[7].is_some() {
                        if clock.held == 0 { direct_forecasts += 1; } else { held_forecasts += 1; }
                    }
                    old_clock = Some(clock);
                } else {
                    // Do not silently drop this origin from other baselines.
                    old_clock = None;
                }
            } else {
                old_clock = Some(clock);
            }
        } else {
            old_clock = None;
        }
        if t >= 12.0 && j + HOPS <= (52.0 / DT).floor() as usize {
            eligible_origins += 1;
            pending.push_back(Pending { due: j + HOPS, forecasts, origin: t });
        }
    }

    // These assertions concern the supplied-clock fixture and deterministic
    // causal method, not whether the production bank successfully nominates.
    // A negative bank transfer is evidence, not a failing assertion.
    assert!(errors[0].count > 100);
    if !f.masked && !f.shift {
        assert!((errors[0].sse / errors[0].count as f64).sqrt() < 0.04);
        assert!(paired[0][0].sse < paired[0][1].sse);
    }
    json!({
        "fixture": f.name, "bank_observes_target": include_target_in_bank,
        "policy": policy.name, "q_cycles": policy.q_cycles, "causal_center": policy.center, "hold_ticks": policy.hold_ticks,
        "hop_seconds": DT, "horizon_hops": HOPS, "horizon_seconds": HOPS as f64 * DT,
        "eligible_origins": eligible_origins, "scored_targets": scored_targets,
        "nominated_ticks_after_warmup": nominated,
        "post_split_nominations_after_30s": nominations_after_split,
        "clock_epochs": resets,
        "held_ticks_after_warmup": held_ticks,
        "forecast_origins_observed_clock": direct_forecasts,
        "forecast_origins_held_clock": held_forecasts,
        "clock_relative_phase_error": phase_error.record(),
        "common_frequency_rmse_hz": (freq_n > 0).then(|| (freq_sse / freq_n as f64).sqrt()),
        "mean_observed_modes_after_warmup": mode_count_sum as f64 / mode_count_n as f64,
        "forecasts": NAMES.iter().zip(errors).map(|(n, e)| ((*n).to_string(), e.record())).collect::<serde_json::Map<String, Value>>(),
        "paired": pairs.iter().zip(paired).map(|(&(a,b), e)| json!({"a":NAMES[a], "b":NAMES[b], "a_error":e[0].record(), "b_error":e[1].record()})).collect::<Vec<_>>(),
        "last_oracle_denominator_energy": last_groups,
        "last_bank_denominator_energy": bank_groups,
    })
}

#[test]
fn phase_fit_guards_and_causal_prefix() {
    assert_eq!(denominator(60, 0), 1);
    assert_eq!(denominator(60, 3), 20);
    assert_eq!(denominator(60, 4), 15);
    let mut a = Fit::new(17);
    let mut b = Fit::new(17);
    let mut prefix = Fit::new(17);
    let delta = 0.08;
    assert!(!a.update(0.0, &basis(0.0, &FULL), Some(1.0), 8));
    assert!(!a.update(-delta, &basis(0.0, &FULL), Some(1.0), 8));
    assert!(!a.update(1.0, &basis(0.0, &FULL), Some(1.0), 8));
    assert!(!a.update(delta, &basis(0.0, &FULL), Some(f64::NAN), 8));
    for j in 1..=320 {
        let theta = j as f64 * delta;
        let x = accent(theta, 0.0);
        assert!(a.update(delta, &basis(theta, &FULL), Some(x), 8));
        assert!(b.update(delta, &basis(theta + 0.73, &FULL), Some(x), 8));
        if j <= 160 {
            assert!(prefix.update(delta, &basis(theta, &FULL), Some(x), 8));
            assert_eq!(a.coefficients(), prefix.coefficients());
        }
        if j <= 78 {
            assert!(a.coefficients().is_none());
        }
        if let (Some(y), Some(z)) = (
            a.forecast(&basis(theta + 0.5, &FULL)),
            b.forecast(&basis(theta + 0.73 + 0.5, &FULL)),
        ) {
            assert!((y - z).abs() < 1e-9, "fixed phase gauge must rotate coefficients, not the prediction");
        }
    }
    assert!(a.coefficients().is_some());
    for j in 321..=700 {
        assert!(a.update(delta, &basis(j as f64 * delta, &FULL), None, 8));
    }
    assert!(a.coefficients().is_none(), "absent evidence must invalidate stale fit");
}

#[test]
fn measured_causal_phase_structure() {
    let steady = Fixture { name: "steady", drift: 0.0, shift: false, masked: false, anchor_loss: false, split: false };
    let drift = Fixture { name: "tempo_drift", drift: 0.08, ..steady };
    // Follow-up ablations declared after the initial zero-coverage run.
    // The first two settings isolate filter bandwidth; centering and bounded
    // hold are then independently varied. This is exploratory, not held-out.
    let strict_q2 = Policy { name: "raw_q2_strict", q_cycles: 2.0, center: false, hold_ticks: 0 };
    let strict_q4 = Policy { name: "raw_q4_strict", q_cycles: 4.0, ..strict_q2 };
    let centered = Policy { name: "centered_q4_strict", center: true, ..strict_q4 };
    let hold_raw = Policy { name: "raw_q4_hold", hold_ticks: 32, ..strict_q4 };
    let hold_center = Policy { name: "centered_q4_hold", center: true, ..hold_raw };
    for policy in [strict_q2, strict_q4, centered, hold_raw, hold_center] {
        emit(&run(steady, false, policy));
        emit(&run(drift, false, policy));
    }
    for fixture in [
        Fixture { name: "phase_change", shift: true, ..drift },
        Fixture { name: "omissions_and_mask", masked: true, ..drift },
        Fixture { name: "anchor_loss", anchor_loss: true, ..drift },
        Fixture { name: "split_relation", split: true, ..drift },
    ] {
        emit(&run(fixture, false, hold_center));
    }
    emit(&run(steady, true, hold_center));
    emit(&run(drift, true, hold_center));
}

#[test]
fn phase_structure_cost_probe() {
    // Host CPU, isolated one evidence channel and one clock hypothesis.
    // Do not treat timings as a real-time deadline guarantee.
    for k in [8, 32] {
        let hs: Vec<usize> = (1..=k).collect();
        let mut fit = Fit::new(1 + 2 * k);
        let mut elapsed = Vec::new();
        for j in 1..=16000 {
            let theta = j as f64 * 0.05;
            let x = accent(theta, 0.0);
            let start = Instant::now();
            assert!(fit.update(0.05, &basis(theta, &hs), Some(x), k));
            std::hint::black_box(fit.forecast(&basis(theta + 0.25, &hs)));
            if j > 2000 {
                elapsed.push(start.elapsed().as_nanos() as u64);
            }
        }
        elapsed.sort_unstable();
        let quantile = |p: f64| elapsed[((elapsed.len() - 1) as f64 * p) as usize];
        let mean = elapsed.iter().map(|&v| v as f64).sum::<f64>() / elapsed.len() as f64;
        emit(&json!({"benchmark": "isolated_fit_update_and_forecast", "harmonics": k,
            "samples": elapsed.len(), "mean_ns": mean, "p50_ns": quantile(0.5),
            "p95_ns": quantile(0.95), "p99_ns": quantile(0.99), "max_ns": elapsed.last(),
            "fit_available_at_end": fit.coefficients().is_some()}));
    }
}
