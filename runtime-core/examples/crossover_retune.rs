//! Re-analyse frozen mono PCM using song-wide crossover automation.
use runtime_core::choreography::{crossover_targets, Automation, CrossoverAutomation};
use runtime_core::historical_crossover::{analyze_pcm, normalize_historical};
use serde::Deserialize;
use std::{
    fs,
    io::{self, Read},
};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    pcm_path: String,
    sample_rate: f64,
    fps: f64,
    frame_count: usize,
    normalizers: [f64; 3],
    crossovers: CrossoverAutomation,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text)?;
    let input: Input = serde_json::from_str(&text)?;
    let plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: Some(input.crossovers),
        special_cases: vec![],
        scenes: vec![],
    };
    let targets = crossover_targets(&plan, input.fps, input.frame_count, input.sample_rate)?
        .ok_or("crossover edit is equivalent to defaults")?;
    let bytes = fs::read(input.pcm_path)?;
    if bytes.len() % 4 != 0 {
        return Err("decoded PCM is invalid".into());
    }
    let samples: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let raw = analyze_pcm(
        &samples,
        input.sample_rate,
        input.fps,
        input.frame_count,
        Some(&targets),
    )?;
    let bands: Vec<_> = raw
        .into_iter()
        .map(|v| normalize_historical(v, input.normalizers))
        .collect::<Result<_, _>>()?;
    println!("{}", serde_json::to_string(&bands)?);
    Ok(())
}
