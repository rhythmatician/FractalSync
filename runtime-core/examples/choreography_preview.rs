//! Compile an immutable recorded rehearsal and explicit automation into a preview.
use runtime_core::choreography::{apply_automation_with_sources, crossover_targets, Automation};
use runtime_core::choreography_bridge::BridgeTrace;
use runtime_core::choreography_sawtooth::{apply_sawtooth, SawtoothTrace};
use runtime_core::choreography_tracking::{apply_recorded_tracking, TrackingTrace};
use runtime_core::historical_crossover::{analyze_pcm, normalize_historical};
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::io::{self, Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreviewInput {
    automation: Automation,
    score: Value,
    bands: Option<String>,
    #[serde(default)]
    pcm: Option<Pcm>,
    #[serde(default)]
    retuned_bands: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    sample_rate: Option<f64>,
    #[serde(default)]
    bridge_trace: Option<BridgeTrace>,
    #[serde(default)]
    sawtooth_trace: Option<SawtoothTrace>,
    #[serde(default)]
    tracking_trace: Option<TrackingTrace>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pcm {
    path: String,
    sample_rate: f64,
    normalizers: [f64; 3],
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw)?;
    let PreviewInput {
        automation,
        mut score,
        bands,
        pcm,
        retuned_bands,
        sample_rate,
        bridge_trace,
        sawtooth_trace,
        tracking_trace,
    } = serde_json::from_str(&raw)?;
    let fps = score["fps"].as_f64().ok_or("missing score fps")?;
    let frames: Vec<[f64; 10]> = serde_json::from_value(score["frames"].take())?;
    let bands: Option<Vec<[f64; 3]>> = bands
        .map(|text| -> Result<_, Box<dyn std::error::Error>> {
            text.lines()
                .map(|line| {
                    let values: Vec<f64> = line
                        .split_whitespace()
                        .map(str::parse)
                        .collect::<Result<_, _>>()?;
                    if values.len() < 3 {
                        return Err("RMS row must have at least three values".into());
                    }
                    Ok([values[0], values[1], values[2]])
                })
                .collect()
        })
        .transpose()?;
    let rate = pcm
        .as_ref()
        .map_or(sample_rate.unwrap_or(48_000.0), |p| p.sample_rate);
    let targets = crossover_targets(&automation, fps, frames.len(), rate)?;
    let retuned = if retuned_bands.is_some() {
        retuned_bands
    } else if let Some(targets) = targets {
        let pcm = pcm.ok_or("automated crossovers require decoded and calibrated source audio")?;
        let bytes = fs::read(pcm.path)?;
        if bytes.len() % 4 != 0 {
            return Err("decoded PCM is invalid".into());
        }
        let samples: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let raw = analyze_pcm(&samples, pcm.sample_rate, fps, frames.len(), Some(&targets))?;
        Some(
            raw.into_iter()
                .map(|r| normalize_historical(r, pcm.normalizers))
                .collect::<Result<Vec<_>, _>>()?,
        )
    } else {
        None
    };
    let mut output = apply_automation_with_sources(
        &frames,
        fps,
        &automation,
        bands.as_deref(),
        retuned.as_deref(),
        bridge_trace.as_ref(),
    )?;
    for edit in &automation.finale_sawtooth {
        apply_sawtooth(&mut output, fps, edit, sawtooth_trace.as_ref(), automation.reference_sha256.as_deref().unwrap_or(""))?;
    }
    if let Some(path) = &automation.verse2_path {
        output = runtime_core::choreography_path::apply_verse2_path(
            &output, fps, path, &runtime_core::manifold::ManifoldConfig::default(),
        )?;
    }
    apply_recorded_tracking(&frames,&mut output,fps,tracking_trace.as_ref(),automation.reference_sha256.as_deref().unwrap_or(""))?;
    score["frames"] = serde_json::to_value(output)?;
    println!("{}", serde_json::to_string(&score)?);
    Ok(())
}
