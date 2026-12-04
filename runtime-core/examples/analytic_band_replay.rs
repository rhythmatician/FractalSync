//! Generate deterministic native records for the thin WASM binding to replay.
//!
//! Run with an output path and optional --timings. The large input/output trace
//! is a transient build artifact. Only compact measured summaries are intended
//! for publication. No DSP or golden-output formulas are implemented in JS.

#[allow(dead_code)]
#[path = "../tests/support/analytic_band_fixture.rs"]
mod fixture;

use fixture::{KernelChoice, Profile, Reference};
use runtime_core::analytic_band::{
    AnalyticBand, AnalyticBandConfig, AnalyticBandSample, AnalyticKernel, ANALYTIC_BAND_VERSION,
};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

/// JSON.parse cannot preserve integer identities above 2^53. The WASM binding
/// exposes these as bigint, and its checker compares their decimal strings.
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
                            *item = Value::String(n.to_string());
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

fn ingest(band: &mut AnalyticBand, samples: &[f64], rate: u32, start: u64) -> Value {
    let expected = match band.ingest(samples, rate, start) {
        Ok(output) => {
            json!({"ok": true, "samples": wire(&output), "diagnostics": wire(&band.diagnostics())})
        }
        Err(error) => {
            json!({"ok": false, "error": error.to_string(), "diagnostics": wire(&band.diagnostics())})
        }
    };
    json!({"op": "ingest", "samples": samples, "source_sample_rate": rate,
        "source_start_frame": start.to_string(), "expected": expected})
}

fn reset(band: &mut AnalyticBand) -> Value {
    let expected = match band.reset() {
        Ok(()) => json!({"ok": true, "diagnostics": wire(&band.diagnostics())}),
        Err(error) => {
            json!({"ok": false, "error": error.to_string(), "diagnostics": wire(&band.diagnostics())})
        }
    };
    json!({"op": "reset", "expected": expected})
}

fn reconfigure(band: &mut AnalyticBand, config: AnalyticBandConfig) -> Value {
    let expected = match band.reconfigure(config.clone()) {
        Ok(()) => json!({"ok": true, "diagnostics": wire(&band.diagnostics())}),
        Err(error) => {
            json!({"ok": false, "error": error.to_string(), "diagnostics": wire(&band.diagnostics())})
        }
    };
    json!({"op": "reconfigure", "config": config, "expected": expected})
}

fn profile_case(profile: &Profile, choice: KernelChoice, alternate: &Profile) -> Value {
    let config = profile.config(choice);
    let mut band = AnalyticBand::new(config.clone()).unwrap();
    let samples = profile.input();
    let origin = if profile.source_sample_rate == 44_100 && profile.center_hz == 20_000.0 {
        (1_u64 << 53) + 17
    } else {
        137
    };
    let initial_diagnostics = wire(&band.diagnostics());
    let mut operations = vec![ingest(&mut band, &[], profile.source_sample_rate, origin)];
    let mut offset = 0_usize;
    for count in [1_usize, 127, 64, 997, 13, 512].into_iter().cycle() {
        let end = (offset + count).min(samples.len());
        operations.push(ingest(
            &mut band,
            &samples[offset..end],
            profile.source_sample_rate,
            origin + offset as u64,
        ));
        offset = end;
        if offset == samples.len() {
            break;
        }
    }
    let end = origin + samples.len() as u64;
    operations.push(ingest(&mut band, &[], profile.source_sample_rate, end));
    operations.push(ingest(
        &mut band,
        &[0.25],
        profile.source_sample_rate + 1,
        end,
    ));
    operations.push(ingest(
        &mut band,
        &[0.25],
        profile.source_sample_rate,
        end - 1,
    ));
    // A real gap resets the filter and phase origin, without synthesizing zeros.
    operations.push(ingest(
        &mut band,
        &samples[..257],
        profile.source_sample_rate,
        end + 1000,
    ));
    operations.push(reset(&mut band));
    operations.push(ingest(
        &mut band,
        &[0.25, -0.25, 0.0],
        profile.source_sample_rate,
        0,
    ));
    let mut invalid = profile.config(choice);
    invalid.decimation = 0;
    operations.push(reconfigure(&mut band, invalid));
    // Replace rate and coefficients together. Midstream rate changes without
    // this declared reconfiguration were rejected above.
    operations.push(reconfigure(&mut band, alternate.config(choice)));
    operations.push(ingest(
        &mut band,
        &alternate.input()[..257],
        alternate.source_sample_rate,
        301,
    ));
    json!({"name": format!("{}-{}", profile.name, choice.name()), "config": config,
        "initial_diagnostics": initial_diagnostics, "operations": operations})
}

fn fault_and_index_case() -> Value {
    let config = AnalyticBandConfig {
        source_sample_rate: 48_000,
        center_hz: 1000.0,
        decimation: 3,
        decimation_phase: 2,
        min_magnitude: 1.0e-12,
        kernel: AnalyticKernel::Fir {
            taps: vec![0.25, 0.5, 0.25],
        },
    };
    let mut band = AnalyticBand::new(config.clone()).unwrap();
    let initial_diagnostics = wire(&band.diagnostics());
    let mut operations = vec![
        ingest(&mut band, &[0.1, 0.2, 0.3], 48_000, u64::MAX - 1),
        ingest(&mut band, &[0.1, 0.2, 0.3], 48_000, (1_u64 << 53) + 1),
        reset(&mut band),
        ingest(&mut band, &[0.25, f64::MAX, 0.25], 48_000, 0),
        ingest(&mut band, &[0.1, 0.2, 0.3], 48_000, 0),
        reset(&mut band),
        ingest(&mut band, &[0.1, 0.2, 0.3], 48_000, u64::MAX - 3),
    ];
    operations.push(ingest(&mut band, &[0.1], 48_000, u64::MAX));
    json!({"name": "u64-and-numerical-fault-recovery", "config": config,
        "initial_diagnostics": initial_diagnostics, "operations": operations})
}

fn run_stream(
    band: &mut AnalyticBand,
    input: &[f64],
    rate: u32,
    reuse: bool,
    output: &mut Vec<AnalyticBandSample>,
) -> (usize, f64) {
    let mut output_count = 0;
    let mut checksum = 0.0;
    for (block, samples) in input.chunks(128).enumerate() {
        if reuse {
            output.clear();
            band.ingest_into(samples, rate, (block * 128) as u64, output)
                .unwrap();
        } else {
            *output = band.ingest(samples, rate, (block * 128) as u64).unwrap();
        }
        output_count += output.len();
        for sample in black_box(output.iter()) {
            checksum += sample.re + sample.im;
        }
    }
    (output_count, checksum)
}

fn benchmarks(reference: &Reference) -> (Vec<Value>, Vec<Value>) {
    let mut rows = Vec::new();
    let mut requests = Vec::new();
    for profile in &reference.profiles {
        let input = profile.input();
        for choice in KernelChoice::ALL {
            let config = profile.config(choice);
            let name = format!("{}-{}", profile.name, choice.name());
            requests.push(
                json!({"name": name, "config": config, "samples": input, "chunk_sizes": [128]}),
            );
            for reuse in [true, false] {
                let mut warmup = AnalyticBand::new(config.clone()).unwrap();
                let mut output = Vec::with_capacity(128 / config.decimation as usize + 1);
                black_box(run_stream(
                    &mut warmup,
                    &input,
                    profile.source_sample_rate,
                    reuse,
                    &mut output,
                ));
                let mut timings = Vec::new();
                let mut checksum = 0.0;
                let mut count = 0;
                for _ in 0..7 {
                    let mut band = AnalyticBand::new(config.clone()).unwrap();
                    output.clear();
                    let start = Instant::now();
                    (count, checksum) = black_box(run_stream(
                        &mut band,
                        &input,
                        profile.source_sample_rate,
                        reuse,
                        &mut output,
                    ));
                    timings.push(start.elapsed().as_secs_f64() * 1.0e9 / input.len() as f64);
                }
                let mut ordered = timings.clone();
                ordered.sort_by(f64::total_cmp);
                rows.push(json!({"name": name, "path": if reuse {"ingest_into_reused_output"} else {"ingest_allocating"},
                    "chunk_size": 128, "input_samples": input.len(), "output_samples": count,
                    "checksum": checksum, "ns_per_input_median": ordered[3], "ns_per_input_repetitions": timings}));
            }
        }
    }
    (rows, requests)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = PathBuf::from(
        args.next()
            .ok_or("usage: analytic_band_replay OUTPUT.json [--timings]")?,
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
    let mut cases = Vec::new();
    for (index, profile) in reference.profiles.iter().enumerate() {
        let alternate = &reference.profiles[(index + 2) % reference.profiles.len()];
        for choice in KernelChoice::ALL {
            cases.push(profile_case(profile, choice, alternate));
        }
    }
    cases.push(fault_and_index_case());
    let fixture_bytes = include_bytes!("../tests/fixtures/analytic-band-reference.json");
    let mut output = json!({"schema": "analytic-band-replay/1", "version": ANALYTIC_BAND_VERSION,
        "reference_fixture_sha256": format!("{:x}", Sha256::digest(fixture_bytes)),
        "cases": cases});
    if timings {
        let (rows, requests) = benchmarks(&reference);
        output["native_benchmarks"] = json!(rows);
        output["benchmarks"] = json!(requests);
        output["native_benchmark_scope"] = json!("128-sample streaming calls including input validation, mixing, persistent filtering, decimation, timestamp/validity construction and checksum consumption; excludes initialization, input synthesis and JSON serialization");
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    serde_json::to_writer(File::create(&path)?, &output)?;
    eprintln!(
        "wrote {} ({} cases, {} bytes, timings={timings})",
        path.display(),
        output["cases"].as_array().unwrap().len(),
        path.metadata()?.len()
    );
    Ok(())
}
