//! Offline, full-recording diagnostic. The production timebase and CycleBank
//! remain the only estimators. No audio is embedded in this example or report.
//!
//! Usage: cycle_clock_music_replay <mono-f32le.pcm> <native-rate> <report.json>
//! [source-block-frames]. Decode without resampling; Rust owns that operation.

use runtime_core::cycle_bank::{CycleBank, CycleBankConfig, CycleMode, CycleRelation};
use runtime_core::features::FEATURE_VERSION;
use runtime_core::timebase::{
    cycle_observation_from_tick, AnalysisTick, AnalysisTimebase, ANALYSIS_PIPELINE_VERSION,
    CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE,
};
use serde::Serialize;
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::f64::consts::{PI, TAU};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::{Duration, Instant};

const HORIZONS_MS: [u32; 5] = [20, 50, 100, 200, 500];
const WINDOW_SECONDS: f64 = 60.0;
const CALIBRATION_SECONDS: f64 = 15.0;
const MIN_CALIBRATION_HITS: usize = 6;
const MIN_CONFIDENCE: f64 = 0.15;
const TRACE_STRIDE: usize = 8;

#[derive(Clone)]
struct Snapshot {
    sample: u64,
    time: f64,
    onset: f64,
    modes: Vec<CycleMode>,
    relations: Vec<CycleRelation>,
}

fn wrap(x: f64) -> f64 {
    (x + PI).rem_euclid(TAU) - PI
}

fn eligible(m: &CycleMode) -> bool {
    m.missing_observations == 0
        && m.confidence >= MIN_CONFIDENCE
        && (0.5..=6.0).contains(&m.frequency_hz)
}

#[derive(Default)]
struct Moments {
    n: usize,
    sum: f64,
    sum_sq: f64,
    abs: Vec<f64>,
}

impl Moments {
    fn add(&mut self, x: f64) {
        self.n += 1;
        self.sum += x;
        self.sum_sq += x * x;
        self.abs.push(x.abs());
    }

    fn report(mut self) -> serde_json::Value {
        self.abs.sort_by(f64::total_cmp);
        if self.n == 0 {
            return json!({"count": 0, "mean": null, "rms": null,
                "median_abs": null, "p90_abs": null, "p95_abs": null});
        }
        let q = |p: f64| {
            let i = p * (self.n - 1) as f64;
            let lo = i.floor() as usize;
            let hi = i.ceil() as usize;
            self.abs[lo] + (self.abs[hi] - self.abs[lo]) * (i - lo as f64)
        };
        json!({"count": self.n, "mean": self.sum / self.n as f64,
            "rms": (self.sum_sq / self.n as f64).sqrt(),
            "median_abs": q(0.5), "p90_abs": q(0.9), "p95_abs": q(0.95)})
    }
}

fn consume(
    ticks: Vec<AnalysisTick>,
    bank: &mut CycleBank,
    snapshots: &mut Vec<Snapshot>,
    bank_time: &mut Duration,
) -> Result<(), Box<dyn Error>> {
    for tick in ticks {
        let observation = cycle_observation_from_tick(&tick).ok_or("invalid tick layout")?;
        // Keep the legacy novelty-event oracle comparable across evidence
        // versions; it is not a timing input and is not an annotated beat.
        let onset = tick.newest_base_feature(runtime_core::features::BaseFeature::OnsetEnvelope)
            .ok_or("missing legacy onset feature")?;
        let start = Instant::now();
        bank.observe(&observation)?;
        let modes = bank.modes();
        let relations = bank.latest_relations();
        *bank_time += start.elapsed();
        snapshots.push(Snapshot {
            sample: tick.sample_index,
            time: tick.time_seconds,
            onset,
            modes,
            relations,
        });
    }
    Ok(())
}

fn onsets(snapshots: &[Snapshot]) -> (f64, Vec<usize>) {
    let n = snapshots.len() as f64;
    let mean = snapshots.iter().map(|s| s.onset).sum::<f64>() / n;
    let variance = snapshots
        .iter()
        .map(|s| (s.onset - mean).powi(2))
        .sum::<f64>()
        / n;
    let threshold = mean + variance.sqrt();
    let events = (1..snapshots.len().saturating_sub(1))
        .filter(|&i| {
            let v = snapshots[i].onset;
            v > threshold && v >= snapshots[i - 1].onset && v >= snapshots[i + 1].onset
        })
        .collect();
    (threshold, events)
}

#[derive(Default)]
struct Calibration {
    hits: usize,
    cos: f64,
    sin: f64,
    confidence: f64,
}

#[derive(Serialize)]
struct Prediction {
    window: usize,
    event_sample: u64,
    event_time: f64,
    horizon_ms: u32,
    status: &'static str,
    origin_sample: Option<u64>,
    mode_id: Option<u64>,
    frequency_hz: Option<f64>,
    error_seconds: Option<f64>,
    frozen_rate_error_seconds: Option<f64>,
    half_turn_control_error_seconds: Option<f64>,
}

fn event_predictions(snapshots: &[Snapshot], events: &[usize]) -> serde_json::Value {
    let end = snapshots.last().unwrap().time;
    let mut windows = Vec::new();
    let mut predictions = Vec::new();
    for window in 0..(end / WINDOW_SECONDS).ceil() as usize {
        let begin = window as f64 * WINDOW_SECONDS;
        let cutoff = begin + CALIBRATION_SECONDS;
        let finish = (begin + WINDOW_SECONDS).min(end + f64::EPSILON);
        if cutoff >= finish {
            continue;
        }
        // Calibration uses its own prefix-only measurement threshold. The
        // full-recording event oracle is exclusively an evaluation target;
        // letting it select calibration events would leak future information
        // into the chosen identity/reference even though CycleBank is causal.
        let prefix_start = snapshots.partition_point(|s| s.time < begin);
        let prefix_end = snapshots.partition_point(|s| s.time < cutoff);
        let (calibration_threshold, local_events) = onsets(&snapshots[prefix_start..prefix_end]);
        let cal_events: Vec<usize> = local_events.into_iter().map(|i| i + prefix_start).collect();
        let mut candidates = BTreeMap::<u64, Calibration>::new();
        for &i in &cal_events {
            if i == 0 {
                continue;
            }
            let origin = &snapshots[i - 1];
            for m in origin.modes.iter().filter(|m| eligible(m)) {
                let phase = m.phase_at(snapshots[i].time - origin.time);
                let c = candidates.entry(m.id).or_default();
                c.hits += 1;
                c.cos += phase.cos();
                c.sin += phase.sin();
                c.confidence += m.confidence;
            }
        }
        let cutoff_index = snapshots
            .partition_point(|s| s.time < cutoff)
            .saturating_sub(1);
        let cutoff_snapshot = &snapshots[cutoff_index];
        let winner = candidates
            .iter()
            .filter(|(id, c)| {
                c.hits >= MIN_CALIBRATION_HITS
                    && cutoff_snapshot
                        .modes
                        .iter()
                        .any(|m| m.id == **id && eligible(m))
            })
            .max_by(|(id_a, a), (id_b, b)| {
                let score = |c: &Calibration| c.cos.hypot(c.sin) * c.confidence / c.hits as f64;
                score(a).total_cmp(&score(b)).then_with(|| id_b.cmp(id_a))
            });
        let selected = winner.map(|(&id, c)| (id, c.sin.atan2(c.cos)));
        let frozen = selected.and_then(|(id, _)| cutoff_snapshot.modes.iter().find(|m| m.id == id));
        windows.push(json!({
            "window": window, "start_seconds": begin, "calibration_end_seconds": cutoff,
            "end_seconds": finish, "calibration_events": cal_events.len(),
            "calibration_onset_threshold": calibration_threshold,
            "selected_mode_id": selected.map(|x| x.0),
            "reference_phase": selected.map(|x| x.1),
            "calibration_hits": winner.map(|x| x.1.hits),
            "phase_concentration": winner.map(|x| x.1.cos.hypot(x.1.sin) / x.1.hits as f64),
            "frozen_frequency_hz": frozen.map(|m| m.frequency_hz),
        }));
        for &i in events
            .iter()
            .filter(|&&i| snapshots[i].time >= cutoff && snapshots[i].time < finish)
        {
            let event = &snapshots[i];
            for horizon_ms in HORIZONS_MS {
                let mut row = Prediction {
                    window,
                    event_sample: event.sample,
                    event_time: event.time,
                    horizon_ms,
                    status: "no_calibrated_mode",
                    origin_sample: None,
                    mode_id: selected.map(|x| x.0),
                    frequency_hz: None,
                    error_seconds: None,
                    frozen_rate_error_seconds: None,
                    half_turn_control_error_seconds: None,
                };
                if let Some((id, reference)) = selected {
                    let horizon_cutoff = event.time - f64::from(horizon_ms) / 1000.0;
                    let count = snapshots.partition_point(|s| s.time <= horizon_cutoff);
                    if count == 0 || snapshots[count - 1].time < cutoff {
                        row.status = "before_calibration";
                    } else {
                        let origin = &snapshots[count - 1];
                        row.origin_sample = Some(origin.sample);
                        if let Some(m) = origin.modes.iter().find(|m| m.id == id && eligible(m)) {
                            row.frequency_hz = Some(m.frequency_hz);
                            if event.time - origin.time >= 1.0 / m.frequency_hz {
                                row.status = "cycle_ambiguous";
                            } else {
                                let lead = m.time_to_next(reference).unwrap();
                                row.status = "predicted";
                                row.error_seconds = Some(origin.time + lead - event.time);
                                row.half_turn_control_error_seconds = Some(
                                    origin.time + m.time_to_next(reference + PI).unwrap()
                                        - event.time,
                                );
                                if let Some(f) = frozen {
                                    // Same reference and clock epoch, frozen at calibration cutoff.
                                    // Re-origin through the canonical phase_at/time_to_next APIs.
                                    let mut at_origin = f.clone();
                                    at_origin.phase =
                                        f.phase_at(origin.time - cutoff_snapshot.time);
                                    if event.time - origin.time < 1.0 / f.frequency_hz {
                                        row.frozen_rate_error_seconds = Some(
                                            origin.time
                                                + at_origin.time_to_next(reference).unwrap()
                                                - event.time,
                                        );
                                    }
                                }
                            }
                        } else {
                            row.status = "mode_missing_or_unsupported";
                        }
                    }
                }
                predictions.push(row);
            }
        }
    }
    json!({"windows": windows, "predictions": predictions})
}

fn continuity(snapshots: &[Snapshot]) -> serde_json::Value {
    let dt = CANONICAL_HOP_LENGTH as f64 / CANONICAL_SAMPLE_RATE as f64;
    let mut innovations = Moments::default();
    let mut rate_increments = Moments::default();
    let mut mode_lives = BTreeMap::<u64, (usize, usize)>::new();
    let mut direct_runs = HashMap::<u64, usize>::new();
    let mut completed_direct_runs = Moments::default();
    let mut relation_runs = HashMap::<(u64, u64, u32, u32), usize>::new();
    let mut completed_relation_runs = Moments::default();
    let mut eligible_tick_count = 0usize;
    let mut stable_relation_tick_count = 0usize;
    let mut direct_mode_observations = 0usize;
    let mut all_mode_observations = 0usize;
    let mut stable_relation_observations = 0usize;
    let mut all_relation_observations = 0usize;
    let mut longest_direct_run = 0usize;
    let mut longest_relation_run = 0usize;
    let mut trace = Vec::new();
    for (i, s) in snapshots.iter().enumerate() {
        all_mode_observations += s.modes.len();
        let mut next_direct = HashMap::new();
        for m in &s.modes {
            let entry = mode_lives.entry(m.id).or_default();
            entry.0 += 1;
            if eligible(m) {
                entry.1 += 1;
                direct_mode_observations += 1;
                let length = direct_runs.remove(&m.id).unwrap_or(0) + 1;
                longest_direct_run = longest_direct_run.max(length);
                next_direct.insert(m.id, length);
                if i > 0 {
                    if let Some(previous) = snapshots[i - 1]
                        .modes
                        .iter()
                        .find(|p| p.id == m.id && eligible(p))
                    {
                        innovations.add(wrap(m.phase - previous.phase_at(dt)));
                        rate_increments.add((m.frequency_hz - previous.frequency_hz) / dt);
                    }
                }
            }
        }
        for length in direct_runs.values() {
            completed_direct_runs.add(*length as f64 * dt);
        }
        direct_runs = next_direct;
        if !direct_runs.is_empty() {
            eligible_tick_count += 1;
        }
        let mut next_relations = HashMap::new();
        let stable: Vec<&CycleRelation> = s
            .relations
            .iter()
            .filter(|r| {
                r.phase_stability <= 0.15
                    && s.modes.iter().any(|m| m.id == r.i_id && eligible(m))
                    && s.modes.iter().any(|m| m.id == r.j_id && eligible(m))
            })
            .collect();
        all_relation_observations += s.relations.len();
        stable_relation_observations += stable.len();
        if !stable.is_empty() {
            stable_relation_tick_count += 1;
        }
        for r in stable {
            let key = (r.i_id, r.j_id, r.m, r.n);
            let length = relation_runs.remove(&key).unwrap_or(0) + 1;
            longest_relation_run = longest_relation_run.max(length);
            next_relations.insert(key, length);
        }
        for length in relation_runs.values() {
            completed_relation_runs.add(*length as f64 * dt);
        }
        relation_runs = next_relations;
        if i % TRACE_STRIDE == 0 {
            let modes: Vec<serde_json::Value> = s
                .modes
                .iter()
                .map(|m| {
                    json!([
                        m.id,
                        m.frequency_hz,
                        m.phase,
                        m.confidence,
                        m.missing_observations
                    ])
                })
                .collect();
            trace.push(json!([
                s.sample,
                s.onset,
                modes,
                s.relations.len(),
                relation_runs.len()
            ]));
        }
    }
    for length in direct_runs.values() {
        completed_direct_runs.add(*length as f64 * dt);
    }
    for length in relation_runs.values() {
        completed_relation_runs.add(*length as f64 * dt);
    }
    let lifetimes: Vec<serde_json::Value> = mode_lives
        .into_iter()
        .map(|(id, (all, direct))| json!([id, all, direct]))
        .collect();
    let mut horizon_checks = Vec::new();
    for horizon_ms in HORIZONS_MS {
        let hops = (f64::from(horizon_ms) / 1000.0 / dt).ceil() as usize;
        let mut errors = Moments::default();
        let mut opportunities = 0usize;
        for i in 0..snapshots.len().saturating_sub(hops) {
            for m in snapshots[i].modes.iter().filter(|m| eligible(m)) {
                opportunities += 1;
                if let Some(future) = snapshots[i + hops]
                    .modes
                    .iter()
                    .find(|f| f.id == m.id && eligible(f))
                {
                    errors.add(wrap(future.phase - m.phase_at(hops as f64 * dt)));
                }
            }
        }
        horizon_checks.push(json!({"requested_horizon_ms": horizon_ms,
            "actual_horizon_seconds": hops as f64 * dt, "origin_opportunities": opportunities,
            "same_identity_future_phase_residual_rad": errors.report()}));
    }
    json!({"eligible_tick_count": eligible_tick_count,
        "stable_relation_tick_count": stable_relation_tick_count,
        "direct_mode_observations": direct_mode_observations,
        "all_mode_observations": all_mode_observations,
        "stable_relation_observations": stable_relation_observations,
        "all_relation_observations": all_relation_observations,
        "one_hop_phase_innovation_rad": innovations.report(),
        "frequency_increment_hz_per_second": rate_increments.report(),
        "direct_run_duration_seconds": completed_direct_runs.report(),
        "longest_direct_run_seconds": longest_direct_run as f64 * dt,
        "stable_relation_run_duration_seconds": completed_relation_runs.report(),
        "longest_stable_relation_run_seconds": longest_relation_run as f64 * dt,
        "mode_lifetime_columns": ["id", "present_ticks", "eligible_direct_ticks"],
        "mode_lifetimes": lifetimes,
        "future_phase_consistency": horizon_checks,
        "trace_columns": ["sample_index", "onset", "modes", "relation_count", "stable_relation_count"],
        "trace_mode_columns": ["id", "frequency_hz", "phase", "confidence", "missing_observations"],
        "trace_stride_hops": TRACE_STRIDE, "trace": trace})
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if !(4..=5).contains(&args.len()) {
        return Err("usage: cycle_clock_music_replay PCM SAMPLE_RATE OUTPUT [BLOCK_FRAMES]".into());
    }
    let sample_rate: usize = args[2].parse()?;
    if sample_rate == 0 {
        return Err("sample rate must be positive".into());
    }
    let block_frames: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(4096);
    if block_frames == 0 || block_frames > sample_rate {
        return Err("block size must be between 1 frame and 1 source second".into());
    }
    let mut input = BufReader::new(File::open(&args[1])?);
    let mut bytes = vec![0u8; block_frames * 4];
    let mut timebase = AnalysisTimebase::new();
    let mut bank = CycleBank::new(CycleBankConfig::default());
    let mut snapshots = Vec::new();
    let mut source_frames = 0u64;
    let mut bank_time = Duration::ZERO;
    let mut timebase_time = Duration::ZERO;
    loop {
        let mut n = 0;
        while n < bytes.len() {
            let read = input.read(&mut bytes[n..])?;
            if read == 0 {
                break;
            }
            n += read;
        }
        if n == 0 {
            break;
        }
        if n % 4 != 0 {
            return Err("PCM byte length is not divisible by four".into());
        }
        let samples: Vec<f32> = bytes[..n]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if samples.iter().any(|x| !x.is_finite()) {
            return Err("non-finite PCM sample".into());
        }
        let start = Instant::now();
        let ticks = timebase.ingest(&samples, sample_rate, source_frames)?;
        timebase_time += start.elapsed();
        source_frames += samples.len() as u64;
        consume(ticks, &mut bank, &mut snapshots, &mut bank_time)?;
    }
    let start = Instant::now();
    let final_ticks = timebase.flush();
    timebase_time += start.elapsed();
    consume(final_ticks, &mut bank, &mut snapshots, &mut bank_time)?;
    if snapshots.is_empty() {
        return Err("recording produced no analysis ticks".into());
    }
    let (threshold, events) = onsets(&snapshots);
    let evidence: Vec<[f64; 2]> = snapshots
        .iter()
        .map(|s| [s.sample as f64, s.onset])
        .collect();
    let report = json!({
        "schema": "cycle-clock-music-replay/1",
        "cycle_bank_version": bank.version(), "feature_version": FEATURE_VERSION,
        "analysis_pipeline_version": ANALYSIS_PIPELINE_VERSION,
        "config": bank.config(), "native_sample_rate": sample_rate,
        "source_frames": source_frames, "source_duration_seconds": source_frames as f64 / sample_rate as f64,
        "source_block_frames": block_frames, "canonical_sample_rate": CANONICAL_SAMPLE_RATE,
        "canonical_hop_length": CANONICAL_HOP_LENGTH, "tick_count": snapshots.len(),
        "last_tick_seconds": snapshots.last().unwrap().time,
        "protocol": {"window_seconds": WINDOW_SECONDS, "calibration_seconds": CALIBRATION_SECONDS,
            "minimum_calibration_hits": MIN_CALIBRATION_HITS, "minimum_confidence": MIN_CONFIDENCE,
            "eligible_frequency_range_hz": [0.5, 6.0], "horizons_ms": HORIZONS_MS,
            "onset_measurement": "global mean plus population standard deviation; local maxima; no minimum spacing",
            "calibration_onset_measurement": "separate mean plus population standard deviation within each 15-second prefix; both peak neighbors inside prefix",
            "onset_threshold": threshold, "oracle_event_count": events.len(),
            "note": "Offline onset measurements are not annotated beats. Future phase consistency is not accuracy against an independent clock."},
        "event_samples": events.iter().map(|&i| snapshots[i].sample).collect::<Vec<_>>(),
        "onset_evidence": evidence,
        "continuity": continuity(&snapshots), "evaluation": event_predictions(&snapshots, &events),
        "timing": {"cycle_bank_seconds": bank_time.as_secs_f64(),
            "timebase_seconds": timebase_time.as_secs_f64(),
            "cycle_bank_microseconds_per_hop": bank_time.as_secs_f64() * 1e6 / snapshots.len() as f64,
            "timing_scope": "bank.observe plus modes/latest_relations cloning; timebase ingest/flush excludes decode, JSON, offline scoring"},
    });
    let mut output = BufWriter::new(File::create(&args[3])?);
    serde_json::to_writer(&mut output, &report)?;
    output.write_all(b"\n")?;
    output.flush()?;
    eprintln!(
        "{} source frames, {} ticks, {} onset measurements; CycleBank {:.3}s, timebase {:.3}s",
        source_frames,
        snapshots.len(),
        events.len(),
        bank_time.as_secs_f64(),
        timebase_time.as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Vec<Snapshot>, Vec<usize>) {
        let dt = CANONICAL_HOP_LENGTH as f64 / CANONICAL_SAMPLE_RATE as f64;
        let f = 1.0 / (24.0 * dt);
        let snapshots: Vec<_> = (0..1700)
            .map(|i| {
                let time = (i + 1) as f64 * dt;
                Snapshot {
                    sample: (i + 1) * CANONICAL_HOP_LENGTH as u64,
                    time,
                    onset: if (i + 1) % 24 == 0 { 1.0 } else { 0.0 },
                    modes: vec![CycleMode {
                        id: 7,
                        frequency_hz: f,
                        phase: wrap(TAU * f * time),
                        strength: 1.0,
                        confidence: 1.0,
                        channel_support: 1.0,
                        age: i + 1,
                        missing_observations: 0,
                        frequency_slope: 0.0,
                        frequency_uncertainty: 0.0,
                    }],
                    relations: Vec::new(),
                }
            })
            .collect();
        let events = (23..1700).step_by(24).collect();
        (snapshots, events)
    }

    #[test]
    fn fixed_horizons_use_only_pre_event_post_calibration_origins() {
        let (snapshots, events) = fixture();
        let report = event_predictions(&snapshots, &events);
        let mut predicted = 0;
        for row in report["predictions"].as_array().unwrap() {
            if row["status"] != "predicted" {
                continue;
            }
            predicted += 1;
            let event = row["event_time"].as_f64().unwrap();
            let origin =
                row["origin_sample"].as_u64().unwrap() as f64 / CANONICAL_SAMPLE_RATE as f64;
            let horizon = row["horizon_ms"].as_u64().unwrap() as f64 / 1000.0;
            assert!(origin <= event - horizon);
            assert!(origin >= CALIBRATION_SECONDS);
            let difference = row["half_turn_control_error_seconds"].as_f64().unwrap()
                - row["error_seconds"].as_f64().unwrap();
            assert!((difference.abs() - 0.256).abs() < 1e-10);
        }
        assert!(predicted > 100);
    }

    #[test]
    fn future_state_mutation_cannot_change_earlier_forecasts() {
        let (snapshots, events) = fixture();
        let original = event_predictions(&snapshots, &events);
        let mut changed = snapshots.clone();
        for snapshot in changed.iter_mut().filter(|s| s.time >= 25.0) {
            snapshot.modes[0].phase = wrap(snapshot.modes[0].phase + 1.4);
            snapshot.modes[0].frequency_hz *= 1.3;
        }
        let mutated = event_predictions(&changed, &events);
        let before = |report: &serde_json::Value| {
            report["predictions"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|row| row["event_time"].as_f64().unwrap() < 25.0)
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(before(&original), before(&mutated));
        assert_ne!(original, mutated);
    }

    #[test]
    fn future_onset_evidence_cannot_change_prefix_calibration() {
        let (snapshots, _) = fixture();
        let (_, original_events) = onsets(&snapshots);
        let original = event_predictions(&snapshots, &original_events);
        let mut changed = snapshots.clone();
        for snapshot in changed.iter_mut().filter(|s| s.time >= CALIBRATION_SECONDS) {
            snapshot.onset *= 100.0;
        }
        let (_, changed_events) = onsets(&changed);
        assert!(original_events
            .iter()
            .any(|&i| snapshots[i].time < CALIBRATION_SECONDS));
        assert!(!changed_events
            .iter()
            .any(|&i| snapshots[i].time < CALIBRATION_SECONDS));
        let mutated = event_predictions(&changed, &changed_events);
        assert_eq!(original["windows"][0]["selected_mode_id"], 7);
        assert_eq!(original["windows"][0], mutated["windows"][0]);
    }

    #[test]
    fn frozen_identity_does_not_follow_replacement_modes() {
        let (mut snapshots, events) = fixture();
        for snapshot in snapshots.iter_mut().filter(|s| s.time >= 25.0) {
            snapshot.modes[0].id = 8;
        }
        let report = event_predictions(&snapshots, &events);
        let late: Vec<_> = report["predictions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row["event_time"].as_f64().unwrap() > 26.0)
            .collect();
        assert!(!late.is_empty());
        for row in late {
            assert_eq!(row["status"], "mode_missing_or_unsupported");
            assert_eq!(row["mode_id"], 7);
            assert!(row["error_seconds"].is_null());
        }
    }
}
