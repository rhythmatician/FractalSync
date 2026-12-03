//! Apply a verified Verse 2 generator replay to an approved rehearsal.
use runtime_core::choreography_verse2::apply_verse2_delta;
use serde_json::Value;
use std::{env, fs};

fn read_score(path: &str) -> Result<Value, Box<dyn std::error::Error>> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [approved_path, baseline_path, edited_path, output_path] = args.as_slice() else {
        return Err("expected approved, baseline replay, edited replay, and output paths".into());
    };
    let mut approved = read_score(approved_path)?;
    let baseline = read_score(baseline_path)?;
    let edited = read_score(edited_path)?;
    let fps = approved["fps"].as_f64().ok_or("missing approved fps")?;
    if baseline["fps"].as_f64() != Some(fps) || edited["fps"].as_f64() != Some(fps) {
        return Err("mismatched replay clocks".into());
    }
    let original_frames: Vec<[f64; 10]> = serde_json::from_value(approved["frames"].clone())?;
    let baseline_frames: Vec<[f64; 10]> = serde_json::from_value(baseline["frames"].clone())?;
    let edited_frames: Vec<[f64; 10]> = serde_json::from_value(edited["frames"].clone())?;
    let frames = apply_verse2_delta(&original_frames, &baseline_frames, &edited_frames, fps)?;
    approved["frames"] = serde_json::to_value(frames)?;
    fs::write(output_path, serde_json::to_vec(&approved)?)?;
    Ok(())
}
