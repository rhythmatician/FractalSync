//! Calibrate and validate a locally decoded reference before allowing retuning.
use runtime_core::historical_crossover::{
    analyze_pcm, historical_normalizers, normalize_historical,
};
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
    bands: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text)?;
    let input: Input = serde_json::from_str(&text)?;
    let bytes = fs::read(&input.pcm_path)?;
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
        None,
    )?;
    let normalizers = historical_normalizers(&raw)?;
    let stored: Vec<[f64; 3]> = input
        .bands
        .lines()
        .map(|line| -> Result<_, Box<dyn std::error::Error>> {
            let v: Vec<f64> = line
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<_, _>>()?;
            if v.len() < 3 {
                return Err("RMS row must have at least three values".into());
            }
            Ok([v[0], v[1], v[2]])
        })
        .collect::<Result<_, _>>()?;
    if stored.len() != raw.len() {
        return Err("saved bands and decoded audio have different clocks".into());
    }
    let mut maximum = 0.0_f64;
    for (r, old) in raw.iter().zip(stored) {
        let new = normalize_historical(*r, normalizers)?;
        for i in 0..3 {
            maximum = maximum.max((new[i] - old[i]).abs());
        }
    }
    if maximum > 2e-5 {
        return Err(
            format!("decoded audio does not match saved bands (max error {maximum:.8})").into(),
        );
    }
    println!(
        "{}",
        serde_json::json!({"normalizers":normalizers,"maximum_difference":maximum})
    );
    Ok(())
}
