//! Fit recovered authored brightness bases as non-destructive editor lanes.
//!
//! Usage: fit_brightness_bases SCORE ARTIFACT_DIR SCORE_SHA BANDS_SHA OUTPUT
//! The caller must calculate and pass the input hashes; this program checks
//! every component artifact against them and verifies each full brightness sum.
use runtime_core::choreography::{sample_quintic_keyframes, Keyframe};
use runtime_core::choreography_fit::fit_smooth_nodes;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeSet, env, fs, path::Path};

const TOLERANCE: f64 = 0.001;
const AUTHORED_IDS: &[&str] = &[
    "baseline",
    "opening_lift",
    "entry",
    "exit",
    "bridge_build",
    "pre_human",
    "human_peak",
];

#[derive(Deserialize)]
struct Component {
    id: String,
    values: Vec<f64>,
}

#[derive(Deserialize)]
struct Artifact {
    reference_sha256: String,
    bands_sha256: String,
    sample_rate_hz: f64,
    start_seconds: f64,
    end_seconds: f64,
    components: Vec<Component>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [score_path, dir, score_hash, bands_hash, output] = args.as_slice() else {
        return Err("expected score, artifact directory, score hash, bands hash and output".into());
    };
    let score: Value = serde_json::from_slice(&fs::read(score_path)?)?;
    let fps = score["fps"].as_f64().ok_or("missing score fps")?;
    let frames: Vec<[f64; 10]> = serde_json::from_value(score["frames"].clone())?;
    let cues: Vec<(f64, String)> = serde_json::from_value(score["cues"].clone())?;
    if fps != 60.0 || score_hash.len() != 64 || bands_hash.len() != 64 {
        return Err("invalid score clock or input hash".into());
    }
    let mut artifacts = Vec::new();
    for entry in fs::read_dir(Path::new(dir))? {
        let path = entry?.path();
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.starts_with("choreography-") && name.ends_with("-brightness-components.json") {
            artifacts.push(path);
        }
    }
    artifacts.sort();
    if artifacts.len() != cues.len() {
        return Err("expected one brightness artifact per scene".into());
    }
    let mut coverage = vec![0_u8; frames.len()];
    let mut output_scenes: Vec<(f64, Value)> = Vec::new();
    for path in artifacts {
        let artifact: Artifact = serde_json::from_slice(&fs::read(path)?)?;
        if artifact.reference_sha256 != *score_hash
            || artifact.bands_sha256 != *bands_hash
            || artifact.sample_rate_hz != fps
        {
            return Err("component artifact has different score, bands, or clock".into());
        }
        let first = (artifact.start_seconds * fps).round() as usize;
        let count = artifact
            .components
            .first()
            .ok_or("no brightness components")?
            .values
            .len();
        if count == 0
            || first + count > frames.len()
            || artifact
                .components
                .iter()
                .any(|c| c.values.len() != count || c.values.iter().any(|x| !x.is_finite()))
        {
            return Err("invalid brightness component samples".into());
        }
        let cue_index = cues
            .partition_point(|(time, _)| *time <= artifact.start_seconds + 1e-10)
            .checked_sub(1)
            .ok_or("component starts before first cue")?;
        let (start, name) = &cues[cue_index];
        let end = cues
            .get(cue_index + 1)
            .map_or(frames.len() as f64 / fps, |cue| cue.0);
        if (artifact.end_seconds - end).abs() >= 1.0 / fps + 1e-8
            || artifact.start_seconds - start >= 1.0 / fps + 1e-8
        {
            return Err("component clock does not match cue boundaries".into());
        }
        let selected: Vec<_> = artifact
            .components
            .iter()
            .filter(|c| AUTHORED_IDS.contains(&c.id.as_str()))
            .collect();
        if selected.iter().all(|c| c.id != "baseline") {
            return Err("missing authored baseline".into());
        }
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let sum: f64 = artifact.components.iter().map(|c| c.values[i]).sum();
            if (sum - frames[first + i][7]).abs() > 2e-12 {
                return Err("components do not reproduce brightness".into());
            }
            samples.push(selected.iter().map(|c| c.values[i]).sum::<f64>());
            coverage[first + i] = coverage[first + i].saturating_add(1);
        }
        // A plateau has exact equal samples for at least 0.1s. Keep its first
        // and last sample so a following move cannot encroach on that hold.
        // A large sampled jump is kept on both sides; it remains a one-frame
        // transition at this 60 Hz resolution, not a claimed zero-time cut.
        let mut anchors = BTreeSet::new();
        let mut holds = Vec::new();
        let mut cuts = Vec::new();
        let mut run = 0;
        for i in 1..=count {
            if i < count && (samples[i] - samples[i - 1]).abs() > 0.04 {
                anchors.insert(i - 1);
                anchors.insert(i);
                cuts.push((first + i) as f64 / fps);
            }
            if i == count || samples[i] != samples[i - 1] {
                if i - run >= 7 {
                    anchors.insert(run);
                    anchors.insert(i - 1);
                    holds.push([(first + run) as f64 / fps, (first + i - 1) as f64 / fps]);
                }
                run = i;
            }
        }
        let fit = fit_smooth_nodes(
            &samples,
            &anchors.iter().copied().collect::<Vec<_>>(),
            TOLERANCE,
        )?;
        let mut interpolation = "smooth";
        let mut max_error = fit.max_error;
        let mut keys: Vec<Value> = Vec::new();
        if *start + 1e-10 < first as f64 / fps {
            keys.push(json!({"time": start, "value": samples[0]}));
        }
        for node in &fit.nodes {
            keys.push(json!({"time": (first + node.index) as f64 / fps, "value": node.value}));
        }
        if end > (first + count - 1) as f64 / fps + 1e-10 {
            keys.push(json!({"time": end, "value": samples[count - 1]}));
        }
        // The authored intro and closing fades are quintic smoothsteps bounded
        // by constant holds. Quintic keys at those exact endpoints
        // reproduce the original sampled curves without dense flat-stop keys.
        let sparse_times: Option<Vec<f64>> = match name.as_str() {
            "Intro" => Some(vec![*start, 30.0, end]),
            "Held chords" => Some(vec![*start, 557.0, 564.1, end]),
            _ => None,
        };
        if let Some(times) = sparse_times.filter(|_| cuts.is_empty()) {
            let sparse: Vec<Keyframe> = times
                .iter()
                .map(|&time| {
                    let index = ((time * fps).round() as usize)
                        .saturating_sub(first)
                        .min(count - 1);
                    Keyframe {
                        time,
                        value: samples[index],
                    }
                })
                .collect();
            let mut error = 0.0_f64;
            for (i, sample) in samples.iter().enumerate() {
                error = error.max(
                    (sample_quintic_keyframes(&sparse, (first + i) as f64 / fps)? - sample).abs(),
                );
            }
            eprintln!(
                "candidate {} error {} keys {:?}",
                name,
                error,
                sparse.iter().map(|k| (k.time, k.value)).collect::<Vec<_>>()
            );
            if error <= TOLERANCE {
                interpolation = "quintic";
                max_error = error;
                keys = sparse
                    .iter()
                    .map(|key| json!({"time":key.time,"value":key.value}))
                    .collect();
                // The end of a sampled plateau touching a cue is the cue,
                // not the last sample before it; both have the same value.
                for hold in &mut holds {
                    if (hold[0] - first as f64 / fps).abs() < 1e-10 {
                        hold[0] = *start;
                    }
                    if (hold[1] - (first + count - 1) as f64 / fps).abs() < 1e-10 {
                        hold[1] = end;
                    }
                }
            }
        }
        let component_ids: Vec<_> = selected.iter().map(|c| c.id.as_str()).collect();
        output_scenes.push((*start, json!({"name":name,"start":start,"end":end,"components":component_ids,
            "max_error":max_error,"interpolation":interpolation,"reference_interpolation":interpolation,"keyframes":keys,"reference_keyframes":keys,
            "holds":holds,"cuts":cuts})));
    }
    if coverage.iter().any(|&count| count != 1) {
        return Err("component coverage has gaps or overlaps".into());
    }
    output_scenes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let scenes: Vec<_> = output_scenes.into_iter().map(|(_, v)| v).collect();
    fs::write(
        output,
        serde_json::to_vec(
            &json!({"reference_sha256":score_hash,"bands_sha256":bands_hash,
        "tolerance":TOLERANCE,"scenes":scenes}),
        )?,
    )?;
    Ok(())
}
