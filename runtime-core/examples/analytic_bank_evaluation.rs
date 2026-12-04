//! Preserved five-node evaluation plus multi-child native/WASM/browser replay.
//!
//! OUTPUT.json is transient: one shared input and sparse native output records.
//! --timings adds seven native repetitions and browser benchmark requests.
//! The numerical comparison budgets are diagnostics, never runtime policy.

#[allow(dead_code)]
#[path = "../tests/support/analytic_bank_fixture.rs"]
mod fixture;

use runtime_core::analytic_band::AnalyticBandSample;
use runtime_core::analytic_bank::{
    AnalyticBank, AnalyticBankChannelOutput, AnalyticBankConfig, AnalyticBankError,
    AnalyticBankOutput, ANALYTIC_BANK_VERSION,
};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::f64::consts::TAU;
use std::fs::File;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

fn wire<T: Serialize>(value: &T) -> Value {
    fn convert(value: &mut Value) {
        match value {
            Value::Object(fields) => {
                for (key, item) in fields {
                    if matches!(
                        key.as_str(),
                        "source_sample_index"
                            | "stream_epoch"
                            | "phase_origin_source_frame"
                            | "next_source_frame"
                            | "samples_since_reset"
                            | "startup_samples"
                    ) {
                        if let Some(n) = item.as_u64() {
                            *item = json!(n.to_string());
                        }
                    } else {
                        convert(item);
                    }
                }
            }
            Value::Array(items) => items.iter_mut().for_each(convert),
            _ => {}
        }
    }
    let mut result = serde_json::to_value(value).unwrap();
    convert(&mut result);
    result
}

fn stage_summary(samples: &[AnalyticBandSample]) -> Value {
    let mut sum_re = 0.0;
    let mut sum_im = 0.0;
    let mut weighted_re = 0.0;
    let mut weighted_im = 0.0;
    for (i, sample) in samples.iter().enumerate() {
        let weight = (1 + i % 17) as f64;
        sum_re += sample.re;
        sum_im += sample.im;
        weighted_re += weight * sample.re;
        weighted_im += weight * sample.im;
    }
    let mut points = BTreeSet::new();
    if !samples.is_empty() {
        for i in 0..=120 {
            points.insert(i * (samples.len() - 1) / 120);
        }
        for i in 0..samples.len().min(4) {
            points.insert(i);
        }
        if let Some(i) = samples.iter().position(|s| s.history_ready) {
            points.insert(i);
            if i > 0 {
                points.insert(i - 1);
            }
            if i + 1 < samples.len() {
                points.insert(i + 1);
            }
        }
    }
    json!({"count": samples.len(),
        "history_ready_count": samples.iter().filter(|s| s.history_ready).count(),
        "phase_valid_count": samples.iter().filter(|s| s.phase_valid).count(),
        "sum_re": sum_re, "sum_im": sum_im, "weighted_re": weighted_re, "weighted_im": weighted_im,
        "first": wire(&samples.first()), "last": wire(&samples.last()),
        "checkpoints": points.into_iter().map(|i| json!({"ordinal": i, "sample": wire(&samples[i])})).collect::<Vec<_>>()})
}

fn summary(output: &AnalyticBankOutput) -> Value {
    json!({"stream_epoch": output.stream_epoch.to_string(),
        "channels": output.channels.iter().map(|channel| json!({
            "acoustic": stage_summary(&channel.acoustic),
            "modulation": channel.modulation.iter().map(|child| stage_summary(child)).collect::<Vec<_>>()})).collect::<Vec<_>>()})
}

fn empty_output(bank: &AnalyticBank) -> AnalyticBankOutput {
    AnalyticBankOutput {
        stream_epoch: bank.diagnostics().stream_epoch,
        channels: bank
            .config()
            .channels
            .iter()
            .map(|channel| AnalyticBankChannelOutput {
                acoustic: Vec::new(),
                modulation: vec![Vec::new(); channel.modulation.len()],
            })
            .collect(),
    }
}

fn stream(
    bank: &mut AnalyticBank,
    samples: &[f64],
    start: u64,
    chunks: &[usize],
) -> Result<AnalyticBankOutput, AnalyticBankError> {
    let mut result = empty_output(bank);
    let mut offset = 0;
    for size in chunks.iter().copied().cycle() {
        let end = (offset + size).min(samples.len());
        let next = bank.ingest(&samples[offset..end], fixture::RATE, start + offset as u64)?;
        result.stream_epoch = next.stream_epoch;
        for (to, from) in result.channels.iter_mut().zip(next.channels) {
            to.acoustic.extend(from.acoustic);
            for (to, from) in to.modulation.iter_mut().zip(from.modulation) {
                to.extend(from);
            }
        }
        offset = end;
        if offset == samples.len() {
            break;
        }
    }
    Ok(result)
}

fn stream_operation(
    bank: &mut AnalyticBank,
    input: &[f64],
    offset: usize,
    length: usize,
    start: u64,
    chunks: &[usize],
) -> (Value, AnalyticBankOutput) {
    let output = stream(bank, &input[offset..offset + length], start, chunks).unwrap();
    let operation = json!({"op": "stream", "input": "music", "offset": offset, "length": length,
        "source_sample_rate": fixture::RATE, "source_start_frame": start.to_string(), "chunk_sizes": chunks,
        "expected": {"ok": true, "summary": summary(&output), "diagnostics": wire(&bank.diagnostics())}});
    (operation, output)
}

fn ingest_operation(bank: &mut AnalyticBank, samples: &[f64], rate: u32, start: u64) -> Value {
    let expected = match bank.ingest(samples, rate, start) {
        Ok(output) => {
            json!({"ok": true, "summary": summary(&output), "diagnostics": wire(&bank.diagnostics())})
        }
        Err(error) => {
            json!({"ok": false, "error": error.to_string(), "diagnostics": wire(&bank.diagnostics())})
        }
    };
    json!({"op": "ingest", "samples": samples, "source_sample_rate": rate,
        "source_start_frame": start.to_string(), "expected": expected})
}

fn reset_operation(bank: &mut AnalyticBank) -> Value {
    let expected = match bank.reset() {
        Ok(()) => json!({"ok": true, "diagnostics": wire(&bank.diagnostics())}),
        Err(error) => {
            json!({"ok": false, "error": error.to_string(), "diagnostics": wire(&bank.diagnostics())})
        }
    };
    json!({"op": "reset", "expected": expected})
}

fn reconfigure_operation(bank: &mut AnalyticBank, config: AnalyticBankConfig) -> Value {
    let expected = match bank.reconfigure(config.clone()) {
        Ok(()) => json!({"ok": true, "diagnostics": wire(&bank.diagnostics())}),
        Err(error) => {
            json!({"ok": false, "error": error.to_string(), "diagnostics": wire(&bank.diagnostics())})
        }
    };
    json!({"op": "reconfigure", "config": config, "expected": expected})
}

fn time(sample: &AnalyticBandSample, origin: u64) -> f64 {
    (sample.source_sample_index - origin) as f64 / f64::from(fixture::RATE)
}

fn magnitude(sample: &AnalyticBandSample) -> f64 {
    sample.re.hypot(sample.im)
}

fn selected<'a>(
    samples: &'a [AnalyticBandSample],
    origin: u64,
    begin: f64,
    end: f64,
) -> Vec<&'a AnalyticBandSample> {
    let result: Vec<_> = samples
        .iter()
        .filter(|s| s.history_ready && (begin..end).contains(&time(s, origin)))
        .collect();
    assert!(
        !result.is_empty(),
        "no history-ready samples in scoring window [{begin}, {end})"
    );
    result
}

fn mean_magnitude(samples: &[&AnalyticBandSample]) -> f64 {
    samples.iter().map(|s| magnitude(s)).sum::<f64>() / samples.len() as f64
}

/// A fixed, known-fixture phase oracle. It removes the explicit child origin
/// and the acoustic filter's phase at40Hz. It never compensates amplitude and
/// is not claimed to cancel time-varying phase dispersion in the runtime.
fn calibrated(sample: &AnalyticBandSample, origin: u64, policy: &fixture::Policy) -> [f64; 2] {
    let child_origin =
        (sample.phase_origin_source_frame - origin) as f64 / f64::from(fixture::RATE);
    let phase = -TAU * 40.0 * child_origin
        - policy.acoustic_response_at_40[1].atan2(policy.acoustic_response_at_40[0]);
    let (sine, cosine) = phase.sin_cos();
    [
        sample.re * cosine - sample.im * sine,
        sample.re * sine + sample.im * cosine,
    ]
}

fn ideal_modulation(t: f64) -> [f64; 2] {
    let phase = TAU * (fixture::modulation_cycles(t) - 40.0 * t);
    let amplitude = 0.4 * fixture::modulation_depth(t);
    [amplitude * phase.cos(), amplitude * phase.sin()]
}

fn acoustic_chirp_metrics(
    samples: &[AnalyticBandSample],
    origin: u64,
    policy: &fixture::Policy,
) -> Value {
    let points = selected(samples, origin, 18.0, 21.0);
    let (sine, cosine) = (-0.37_f64).sin_cos();
    let envelope =
        |t: f64| 0.2 + fixture::modulation_depth(t) * (TAU * fixture::modulation_cycles(t)).cos();
    let mut availability_error = 0.0;
    let mut aligned_error = 0.0;
    for sample in &points {
        let t = time(sample, origin);
        // Remove only the known input carrier phase. No acoustic transfer-phase
        // oracle is applied here: dispersion is part of the waveform error.
        let re = sample.re * cosine - sample.im * sine;
        let im = sample.re * sine + sample.im * cosine;
        availability_error += (re - envelope(t)).powi(2) + im * im;
        aligned_error += (re - envelope(t - policy.acoustic_dc_delay_seconds)).powi(2) + im * im;
    }
    json!({"scored_availability_seconds": [18.0, 21.0], "samples": points.len(),
        "normalization_amplitude": 0.06,
        "phase_reference": "remove known input carrier phase0.37rad only; no filter phase or gain correction",
        "availability_time_normalized_complex_rmse": (availability_error / points.len() as f64).sqrt() / 0.06,
        "acoustic_dc_delay_aligned_normalized_complex_rmse": (aligned_error / points.len() as f64).sqrt() / 0.06})
}

fn step_metrics(
    samples: &[AnalyticBandSample],
    origin: u64,
    event: f64,
    before: (f64, f64),
    after: (f64, f64),
    end: f64,
) -> Value {
    let low = mean_magnitude(&selected(samples, origin, before.0, before.1));
    let high = mean_magnitude(&selected(samples, origin, after.0, after.1));
    let delta = high - low;
    assert!(
        delta.is_finite() && delta > 0.0,
        "step at {event}s must have a positive finite measured increment"
    );
    let points = selected(samples, origin, event, end);
    let first50 = points
        .iter()
        .find(|s| magnitude(s) >= low + 0.5 * delta)
        .map(|s| 1000.0 * (time(s, origin) - event));
    let overshoot = points
        .iter()
        .map(|s| (magnitude(s) - high) / delta)
        .fold(0.0_f64, f64::max)
        * 100.0;
    let last_outside = points
        .iter()
        .rposition(|s| (magnitude(s) - high).abs() > 0.01 * delta.abs());
    let settling = match last_outside {
        Some(i) if i + 1 < points.len() => Some(1000.0 * (time(points[i + 1], origin) - event)),
        None => Some(1000.0 * (time(points[0], origin) - event)),
        _ => None,
    };
    json!({"event_seconds": event, "observed_until_seconds": end, "baseline_magnitude": low,
        "final_magnitude": high, "step_increment": delta, "first_50_percent_ms": first50,
        "overshoot_percent_of_increment": overshoot, "settles_within_1_percent_of_increment_ms": settling,
        "time_grid_ms": 12.5})
}

fn evaluation(policy: &fixture::Policy, output: &AnalyticBankOutput, origin: u64) -> Value {
    let first = &output.channels[0].modulation[0];
    let steady = selected(first, origin, 16.0, 18.0);
    let amplitude = mean_magnitude(&steady);
    let relative_error = (amplitude / 0.024 - 1.0).abs();
    let mut steady_re = 0.0;
    let mut steady_im = 0.0;
    for sample in &steady {
        let z = calibrated(sample, origin, policy);
        steady_re += z[0];
        steady_im += z[1];
    }
    let rejected = selected(&output.channels[1].modulation[0], origin, 16.0, 17.5);
    let rejected_rms = (rejected
        .iter()
        .map(|s| s.re * s.re + s.im * s.im)
        .sum::<f64>()
        / rejected.len() as f64)
        .sqrt();
    let rejected_db = 20.0 * (rejected_rms / 0.024).max(1.0e-15).log10();
    let chirp = selected(first, origin, 18.0, 21.0);
    let mut availability_error = 0.0;
    let mut aligned_error = 0.0;
    for sample in &chirp {
        let t = time(sample, origin);
        let z = calibrated(sample, origin, policy);
        let now = ideal_modulation(t);
        let delayed = ideal_modulation(t - policy.modulation_delay_seconds());
        availability_error += (z[0] - now[0]).powi(2) + (z[1] - now[1]).powi(2);
        aligned_error += (z[0] - delayed[0]).powi(2) + (z[1] - delayed[1]).powi(2);
    }
    let silence = selected(first, origin, 25.5, 26.0);
    let silence_rms = (silence
        .iter()
        .map(|s| s.re * s.re + s.im * s.im)
        .sum::<f64>()
        / silence.len() as f64)
        .sqrt();
    let first_ready: Vec<_> = output.channels.iter().map(|channel| json!({
        "acoustic_seconds": channel.acoustic.iter().find(|s| s.history_ready).map(|s| time(s, origin)),
        "modulation_seconds": channel.modulation.iter().flatten().find(|s| s.history_ready).map(|s| time(s, origin)),
        "modulation_phase_origin_seconds": channel.modulation.first().and_then(|child| child.first()).map(|s| (s.phase_origin_source_frame - origin) as f64 / f64::from(fixture::RATE))
    })).collect();
    let curve: Vec<_> = first.iter().filter(|s| time(s, origin) >= 16.0).step_by(8).map(|s| {
        let z = calibrated(s, origin, policy);
        json!({"time_seconds": time(s, origin), "magnitude": magnitude(s), "oracle_phase_re": z[0], "oracle_phase_im": z[1]})
    }).collect();
    json!({"policy": policy.name, "acoustic_kernel": policy.acoustic_kernel, "modulation_kernel": policy.modulation_kernel,
        "dc_delay_sum_ms": policy.dc_delay_seconds() * 1000.0,
        "acoustic_dc_delay_ms": policy.acoustic_dc_delay_seconds * 1000.0,
        "acoustic_group_delay_at_40_ms": policy.acoustic_group_delay_at_40_seconds * 1000.0,
        "modulation_dc_delay_ms": policy.modulation_dc_delay_seconds * 1000.0,
        "modulation_specific_delay_sum_ms": policy.modulation_delay_seconds() * 1000.0,
        "first_ready": first_ready,
        "steady_40hz": {"ideal_amplitude": 0.024, "mean_magnitude": amplitude,
            "relative_amplitude_error": relative_error, "phase_error_after_steady_tone_oracle_rad": steady_im.atan2(steady_re)},
        "acoustic_chirp_38_to_42hz": acoustic_chirp_metrics(&output.channels[0].acoustic, origin, policy),
        "rejected_8hz_envelope": {"rms": rejected_rms, "relative_to_40hz_target_db": rejected_db,
            "includes_16hz_power_harmonic_dc_and_alias_probe_residuals": true},
        "chirp_38_to_42hz": {"scored_availability_seconds": [18.0, 21.0], "samples": chirp.len(),
            "normalization_amplitude": 0.024, "phase_oracle": "remove exact child origin and known acoustic transfer phase at40Hz; no gain correction",
            "availability_time_normalized_complex_rmse": (availability_error / chirp.len() as f64).sqrt() / 0.024,
            "fixed_group_delay_aligned_normalized_complex_rmse": (aligned_error / chirp.len() as f64).sqrt() / 0.024},
        "depth_step": step_metrics(first, origin, 22.0, (21.0, 22.0), (23.5, 24.0), 24.0),
        "8_to_40hz_change": step_metrics(&output.channels[1].modulation[0], origin, 18.0, (16.0, 17.5), (21.0, 22.0), 20.0),
        "onset_after_silence": step_metrics(first, origin, 26.0, (25.5, 26.0), (27.5, 28.0), 28.0),
        "silence_after_1_5_seconds": {"rms": silence_rms, "relative_to_prior_0_036_amplitude": silence_rms / 0.036},
        "diagnostic_comparisons": {"illustrative_dc_delay_at_most_200ms": policy.dc_delay_seconds() <= 0.2,
            "steady_relative_amplitude_error_at_most_0_002": relative_error <= 0.002,
            "rejected_8hz_relative_rms_below_minus65db": rejected_db < -65.0},
        "modulation_curve": curve})
}

#[derive(Clone, Default, Serialize)]
struct LightStage {
    count: usize,
    sum_re: f64,
    sum_im: f64,
}
#[derive(Clone, Default, Serialize)]
struct LightChannel {
    acoustic: LightStage,
    modulation: Vec<LightStage>,
}

fn consume(light: &mut [LightChannel], output: &AnalyticBankOutput) {
    for (to, from) in light.iter_mut().zip(&output.channels) {
        for (dest, samples) in std::iter::once((&mut to.acoustic, &from.acoustic))
            .chain(to.modulation.iter_mut().zip(&from.modulation))
        {
            dest.count += samples.len();
            for sample in samples {
                dest.sum_re += sample.re;
                dest.sum_im += sample.im;
            }
        }
    }
}

fn percentile(values: &[f64], fraction: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * fraction).ceil() as usize]
}

fn benchmark(config: &AnalyticBankConfig, input: &[f64], origin: u64, name: &str) -> Value {
    let mut rows = Vec::new();
    let mut medians = Vec::new();
    for iteration in 0..8 {
        let mut bank = AnalyticBank::new(config.clone()).unwrap();
        let mut light: Vec<_> = config
            .channels
            .iter()
            .map(|channel| LightChannel {
                acoustic: LightStage::default(),
                modulation: vec![LightStage::default(); channel.modulation.len()],
            })
            .collect();
        let mut calls = Vec::with_capacity(input.len().div_ceil(128));
        let start = Instant::now();
        for (i, block) in input.chunks(128).enumerate() {
            let call = Instant::now();
            let output = bank
                .ingest(block, fixture::RATE, origin + (i * 128) as u64)
                .unwrap();
            black_box(&output);
            consume(&mut light, &output);
            calls.push(call.elapsed().as_secs_f64() * 1.0e6);
        }
        let elapsed = start.elapsed().as_secs_f64();
        if iteration > 0 {
            let ns = elapsed * 1.0e9 / input.len() as f64;
            medians.push(ns);
            rows.push(json!({"ns_per_input": ns, "elapsed_ms": elapsed * 1000.0,
                "call_us_p50": percentile(&calls, 0.50), "call_us_p95": percentile(&calls, 0.95),
                "call_us_p99": percentile(&calls, 0.99), "call_us_max": percentile(&calls, 1.0),
                "consumed": light}));
        }
    }
    json!({"name": name, "input_samples": input.len(), "chunk_size": 128,
        "ns_per_input_median": percentile(&medians, 0.5), "repetitions": rows})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(
        args.next()
            .ok_or("usage: analytic_bank_evaluation OUTPUT.json [--timings]")?,
    );
    let timings = match args.next().as_deref() {
        None => false,
        Some("--timings") => true,
        Some(_) => return Err("expected optional --timings".into()),
    };
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    let reference = fixture::reference();
    let coefficients = fixture::band::reference();
    let input = fixture::input();
    let mut input_hasher = Sha256::new();
    for value in &input {
        input_hasher.update(value.to_le_bytes());
    }
    let mut cases = Vec::new();
    let mut measurements = Vec::new();
    let mut benchmark_requests = Vec::new();
    let mut native_benchmarks = Vec::new();
    let origin = 137;
    for (i, policy) in reference.policies.iter().enumerate() {
        let config = policy.config(&coefficients);
        let mut bank = AnalyticBank::new(config.clone()).unwrap();
        let initial_diagnostics = wire(&bank.diagnostics());
        let (main_op, output) = stream_operation(
            &mut bank,
            &input,
            0,
            input.len(),
            origin,
            &[1, 127, 64, 997, 13, 512],
        );
        measurements.push(evaluation(policy, &output, origin));
        if timings {
            benchmark_requests.push(
                json!({"name": policy.name, "config": config, "input": "music",
                "offset": 0, "length": input.len(), "source_start_frame": origin.to_string(),
                "chunk_sizes": [128], "expected": {"summary": summary(&output)}}),
            );
            native_benchmarks.push(benchmark(&config, &input, origin, &policy.name));
        }
        let end = origin + input.len() as u64;
        let mut operations = vec![
            main_op,
            ingest_operation(&mut bank, &[], 1, u64::MAX),
            ingest_operation(&mut bank, &[0.25], fixture::RATE + 1, end),
            ingest_operation(&mut bank, &[0.25], fixture::RATE, end - 1),
        ];
        operations.push(
            stream_operation(
                &mut bank,
                &input,
                0,
                2 * fixture::RATE as usize,
                end + 4096,
                &[128],
            )
            .0,
        );
        operations.push(reset_operation(&mut bank));
        operations.push(ingest_operation(
            &mut bank,
            &[0.25, -0.25, 0.0],
            fixture::RATE,
            0,
        ));
        let mut invalid = config.clone();
        invalid.channels[0]
            .modulation
            .first_mut()
            .unwrap()
            .source_sample_rate += 1;
        operations.push(reconfigure_operation(&mut bank, invalid));
        operations.push(reconfigure_operation(
            &mut bank,
            reference.policies[(i + 1) % reference.policies.len()].config(&coefficients),
        ));
        let large_origin = (1_u64 << 53) + 123;
        operations.push(
            stream_operation(
                &mut bank,
                &input,
                0,
                2 * fixture::RATE as usize,
                large_origin,
                &[1, 127, 64, 997],
            )
            .0,
        );
        operations.push(ingest_operation(
            &mut bank,
            &[0.25],
            fixture::RATE,
            u64::MAX,
        ));
        operations.push(ingest_operation(
            &mut bank,
            &[f64::MAX],
            fixture::RATE,
            large_origin + 2 * u64::from(fixture::RATE),
        ));
        operations.push(ingest_operation(&mut bank, &[0.25], fixture::RATE, 0));
        operations.push(reset_operation(&mut bank));
        operations.push(ingest_operation(
            &mut bank,
            &[0.25, 0.5, 0.25],
            fixture::RATE,
            0,
        ));
        cases.push(json!({"name": policy.name, "config": config, "initial_diagnostics": initial_diagnostics, "operations": operations}));
    }
    // Additional transport coverage, separate from the historical five-node
    // filter comparison. Three siblings share one acoustic power stream but
    // retain distinct filters, phases, output rates and startup lengths.
    let mut multi_config = reference.policies[0].config(&coefficients);
    multi_config.channels.truncate(1);
    let mut second = multi_config.channels[0].modulation[0].clone();
    second.center_hz = 80.0;
    second.decimation = 7;
    second.decimation_phase = 6;
    let mut third = reference.policies[1].config(&coefficients).channels[0].modulation[0].clone();
    third.center_hz = 120.0;
    third.decimation = 5;
    third.decimation_phase = 3;
    multi_config.channels[0].modulation.extend([second, third]);
    let mut multi = AnalyticBank::new(multi_config.clone()).unwrap();
    let initial = wire(&multi.diagnostics());
    let multi_origin = (1_u64 << 53) + 401;
    let mut operations = vec![
        ingest_operation(&mut multi, &[], 0, u64::MAX),
        stream_operation(
            &mut multi,
            &input,
            0,
            input.len(),
            multi_origin,
            &[1, 31, 128, 997],
        )
        .0,
    ];
    let mut invalid = multi_config.clone();
    invalid.channels[0].modulation[2].source_sample_rate += 1;
    operations.push(reconfigure_operation(&mut multi, invalid));
    operations.push(reset_operation(&mut multi));
    operations.push(
        stream_operation(
            &mut multi,
            &input,
            0,
            2 * fixture::RATE as usize,
            u64::MAX - 2 * u64::from(fixture::RATE),
            &[127, 64, 1],
        )
        .0,
    );
    operations.push(reconfigure_operation(&mut multi, multi_config.clone()));
    operations.push(
        stream_operation(
            &mut multi,
            &input,
            0,
            2 * fixture::RATE as usize,
            73,
            &[128],
        )
        .0,
    );
    cases.push(
        json!({"name": "parallel-modulation-children", "config": multi_config,
        "initial_diagnostics": initial, "operations": operations}),
    );

    // Constructor migration is exercised by the compiled binding too. Native
    // expected output remains canonical V2 arrays, including zero-child paths.
    let canonical = reference.policies[0].config(&coefficients);
    let mut legacy = serde_json::to_value(&canonical)?;
    for channel in legacy["channels"].as_array_mut().unwrap() {
        let children = channel["modulation"].as_array().unwrap();
        channel["modulation"] = children.first().cloned().unwrap_or(Value::Null);
    }
    let migrated: AnalyticBankConfig = serde_json::from_value(legacy.clone())?;
    assert_eq!(migrated, canonical);
    let mut migration = AnalyticBank::new(migrated).unwrap();
    let initial = wire(&migration.diagnostics());
    let operations = vec![
        stream_operation(
            &mut migration,
            &input,
            0,
            2 * fixture::RATE as usize,
            137,
            &[1, 127, 64, 997],
        )
        .0,
    ];
    cases.push(json!({"name": "legacy-config-migration", "config": legacy,
        "expected_config": canonical, "initial_diagnostics": initial, "operations": operations}));
    let oracle_bytes = include_bytes!("../tests/fixtures/analytic-bank-reference.json");
    let mut result = json!({"schema": "analytic-bank-replay/2", "version": ANALYTIC_BANK_VERSION,
        "reference_fixture_sha256": format!("{:x}", Sha256::digest(oracle_bytes)),
        "input_f64_little_endian_sha256": format!("{:x}", input_hasher.finalize()),
        "inputs": {"music": {"source_sample_rate": fixture::RATE, "samples": input}},
        "cases": cases, "evaluation": measurements,
        "evaluation_scope": {"common_pre_roll_seconds": 16.0, "score_seconds": [16.0, 28.0],
            "topology": "48k PCM -> 1k/4k nominal±100Hz at800Hz plus20k nominal±1kHz at8000Hz; each narrow channel has40Hz nominal±10Hz squared-envelope child at80Hz",
            "phase_alignment": "each policy uses own exact root timestamps and child origin; phase-only oracle uses known acoustic response at40Hz; dynamic delay alignment uses acoustic groupdelay at40Hz plus child DC groupdelay",
            "budgets": "0.2% steady amplitude and−65dB selected modulation rejection extend earlier diagnostic gates;200ms DCsum is illustrative only; no product/perceptual acceptance or arbitrary transient pass/fail"}});
    if timings {
        result["benchmarks"] = json!(benchmark_requests);
        result["native_benchmarks"] = json!(native_benchmarks);
        result["native_benchmark_scope"] = json!("128-frame public bank ingestion, mixed-rate output allocation, root timestamps, readiness and count/complex-sum consumption; one warmup+seven measured repeats; excludes construction/input synthesis/JSON serialization; per-call timers included");
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    serde_json::to_writer(File::create(&path)?, &result)?;
    eprintln!(
        "wrote {} ({} cases, {} bytes, timings={timings})",
        path.display(),
        result["cases"].as_array().unwrap().len(),
        path.metadata()?.len()
    );
    Ok(())
}
