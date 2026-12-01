//! Explicit matched-export handoff validation; never mutates the live score.
use runtime_core::choreography_offline_join::{OfflineJoinEvaluator, OfflineJoinEvidence, OfflineJoinPath};
use serde::Deserialize;
use serde_json::json;
use std::{env, error::Error, fs, fs::File};

#[derive(Deserialize)]
struct Score { fps: u32, frames: Vec<Vec<f64>> }

#[derive(Deserialize)]
struct Candidate {
    kind: String,
    reference_sha256: String,
    matched_export_score_sha256: String,
    offline_clip_sha256: String,
    full_hd_clip_sha256: String,
    adjacent_paths: Vec<OfflineJoinPath>,
    discrete_palette: u8,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    if !(args.len() == 5 || args.len() == 6) {
        return Err("usage: validate_offline_join EVIDENCE REFERENCE_SCORE MATCHED_EXPORT_SCORE CLIP [CANDIDATE]".into());
    }
    let evidence_bytes = fs::read(&args[1])?;
    let reference_bytes = fs::read(&args[2])?;
    let export_bytes = fs::read(&args[3])?;
    let evidence: OfflineJoinEvidence = serde_json::from_slice(&evidence_bytes)?;
    let candidate_identity = (evidence.reference_sha256.clone(), evidence.matched_export_score_sha256.clone(),
                              evidence.offline_clip_sha256.clone(), evidence.full_hd_clip_sha256.clone());
    let score: Score = serde_json::from_slice(&export_bytes)?;
    if score.fps != 60 { return Err("matched export must use the verified 60 Hz score clock".into()); }
    let path_intervals: Vec<_> = evidence.adjacent_paths.iter().map(|path| {
        (path.times.first().copied(), path.times.last().copied())
    }).collect();
    let mut evaluator = OfflineJoinEvaluator::from_content(evidence, &reference_bytes, &export_bytes, File::open(&args[4])?)
        .map_err(|e| format!("asset or join evidence rejected: {e:?}"))?;
    let columns = [0, 1, 2, 3, 4, 9, 5, 6, 7, 10];
    let mut original_max_error: f64 = 0.;
    for (start, end) in &path_intervals {
        let first = (start.ok_or("missing path start")? * 60.).round() as usize;
        let last = (end.ok_or("missing path end")? * 60.).round() as usize;
        for index in first..=last {
            let expected = evaluator.evaluate_renderer_values(index as f64 / 60.).map_err(|e| format!("bad original path: {e:?}"))?;
            let row = score.frames.get(index).ok_or("matched score is too short")?;
            if row.len() <= 10 || row[8] != f64::from(evaluator.discrete_palette) {
                return Err(format!("matched score palette or row invalid at frame {index}").into());
            }
            for field in 0..columns.len() {
                original_max_error = original_max_error.max((expected[field] - row[columns[field]]).abs());
            }
        }
    }
    if original_max_error > 5e-9 { return Err(format!("matched export source differs: {original_max_error}").into()); }
    if args.len() == 6 {
        let mut candidate: Candidate = serde_json::from_slice(&fs::read(&args[5])?)?;
        if candidate.kind != "historical_offline_join_candidate"
            || candidate.reference_sha256 != candidate_identity.0
            || candidate.matched_export_score_sha256 != candidate_identity.1
            || candidate.offline_clip_sha256 != candidate_identity.2
            || candidate.full_hd_clip_sha256 != candidate_identity.3
        { return Err("candidate identity does not match selected historical export".into()); }
        if candidate.adjacent_paths.len() != 2 { return Err("candidate requires pre and post paths".into()); }
        let post = candidate.adjacent_paths.pop().ok_or("missing post path")?;
        let pre = candidate.adjacent_paths.pop().ok_or("missing pre path")?;
        evaluator = evaluator.with_candidate_paths(pre, post, candidate.discrete_palette)
            .map_err(|e| format!("candidate violates frozen join constraints: {e:?}"))?;
    }
    let mut adjacent_frames = Vec::new();
    for (start,end) in path_intervals {
        let first=(start.ok_or("missing path start")? * 60.).round() as usize;
        let last=(end.ok_or("missing path end")? * 60.).round() as usize;
        for index in first..=last {
            let values=evaluator.evaluate_renderer_values(index as f64/60.).map_err(|e| format!("bad candidate path: {e:?}"))?;
            adjacent_frames.push(json!({"frame":index,"values":values}));
        }
    }
    println!("{}",serde_json::to_string(&json!({
        "kind":"validated_historical_matched_export_joins", "fps":60,
        "field_order":["c_re","c_im","center_re","center_im","zoom","rotation","phase","saturation","brightness","offline_style"],
        "discrete_palette":evaluator.discrete_palette, "candidate":args.len()==6,
        "original_max_error":original_max_error, "adjacent_frames":adjacent_frames,
        "limitations":"Adjacent frames only. Frozen clip interior, discrete palette, other score frames and live rehearsal are not modified. Renderer/pixel equivalence is not proved."
    }))?);
    Ok(())
}
