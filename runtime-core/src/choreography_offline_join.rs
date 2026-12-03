//! Source-backed handoff curves around a frozen, separately rendered clip.
//!
//! This module evaluates the historical matched-export paths only. It does
//! not decode a clip or alter live preview. Construction hashes the actual
//! score bytes and streamed clip supplied by the caller.
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::Read;

pub const OFFLINE_JOIN_FIELDS: usize = 10;
const FIELD_NAMES: [&str; OFFLINE_JOIN_FIELDS] = ["c_re", "c_im", "center_re", "center_im",
    "log_zoom", "view_rotation_rad", "palette_phase_cycles", "saturation", "light_mix", "offline_style"];
pub type JoinVector = [f64; OFFLINE_JOIN_FIELDS];
pub type JoinJet = [JoinVector; 3];

#[derive(Debug, Deserialize)]
pub struct OfflineJoinEvidence {
    pub kind: String,
    pub fps: u32,
    pub offline_fps: u32,
    pub fields: Vec<String>,
    pub reference_sha256: String,
    pub matched_export_score_sha256: String,
    pub offline_clip_sha256: String,
    pub full_hd_clip_sha256: String,
    pub nodes: Vec<OfflineBoundaryNode>,
    pub discrete_palette: DiscretePaletteConstraint,
    pub adjacent_paths: Vec<OfflineJoinPath>,
}

#[derive(Debug, Deserialize)]
pub struct OfflineBoundaryNode {
    pub boundary: String,
    pub song_seconds: f64,
    pub values: JoinVector,
    pub first_derivative_per_second: JoinVector,
    pub second_derivative_per_second_squared: JoinVector,
}

#[derive(Debug, Deserialize)]
pub struct DiscretePaletteConstraint {
    pub value: u8,
}

#[derive(Clone, Debug, Deserialize)]
pub struct OfflineJoinPath {
    pub side: String,
    pub interpolation: String,
    pub times: Vec<f64>,
    pub knot_jets: Vec<JoinJet>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OfflineJoinError {
    IdentityMismatch,
    InvalidEvidence,
    OutsideHandoffs,
    ClipReadFailed,
    BoundaryConstraintViolation,
}

    /// Internal hash-based constructor; production callers use `from_content`.
pub struct OfflineJoinEvaluator {
    pre: OfflineJoinPath,
    post: OfflineJoinPath,
    entry: JoinJet,
    exit: JoinJet,
    pub discrete_palette: u8,
}

impl OfflineJoinEvaluator {
    /// Hash actual source bytes and a streamed clip before accepting evidence.
    /// This confirms asset identity, not decoding or visual equivalence.
    pub fn from_content<R: Read>(evidence: OfflineJoinEvidence, reference_bytes: &[u8],
                                 export_bytes: &[u8], mut clip: R) -> Result<Self, OfflineJoinError> {
        let reference_hash = format!("{:x}", Sha256::digest(reference_bytes));
        let export_hash = format!("{:x}", Sha256::digest(export_bytes));
        let mut digest = Sha256::new();
        let mut buffer = [0_u8; 65536];
        loop {
            let count = clip.read(&mut buffer).map_err(|_| OfflineJoinError::ClipReadFailed)?;
            if count == 0 { break; }
            digest.update(&buffer[..count]);
        }
        let clip_hash = format!("{:x}", digest.finalize());
        Self::from_hashes(evidence, &reference_hash, &export_hash, &clip_hash)
    }

    fn from_hashes(mut evidence: OfflineJoinEvidence, reference_hash: &str,
               export_hash: &str, clip_hash: &str) -> Result<Self, OfflineJoinError> {
        if evidence.reference_sha256 != reference_hash || evidence.matched_export_score_sha256 != export_hash
            || (evidence.offline_clip_sha256 != clip_hash && evidence.full_hd_clip_sha256 != clip_hash)
        {
            return Err(OfflineJoinError::IdentityMismatch);
        }
        if evidence.kind != "frozen_offline_clip_boundary_constraints" || evidence.fps != 60
            || evidence.offline_fps != 30 || evidence.fields.iter().map(String::as_str).ne(FIELD_NAMES)
        {
            return Err(OfflineJoinError::InvalidEvidence);
        }
        if evidence.adjacent_paths.len() != 2 || evidence.nodes.len() != 2 {
            return Err(OfflineJoinError::InvalidEvidence);
        }
        let post = evidence.adjacent_paths.pop().ok_or(OfflineJoinError::InvalidEvidence)?;
        let pre = evidence.adjacent_paths.pop().ok_or(OfflineJoinError::InvalidEvidence)?;
        if pre.side != "pre" || post.side != "post" || !pre.valid() || !post.valid()
            || pre.times.last().unwrap() >= post.times.first().unwrap()
        {
            return Err(OfflineJoinError::InvalidEvidence);
        }
        let entry_node = &evidence.nodes[0];
        let exit_node = &evidence.nodes[1];
        if entry_node.boundary != "entry" || exit_node.boundary != "exit"
            || *pre.times.last().unwrap() != entry_node.song_seconds
            || *post.times.first().unwrap() != exit_node.song_seconds
        {
            return Err(OfflineJoinError::InvalidEvidence);
        }
        let entry = [entry_node.values, entry_node.first_derivative_per_second, entry_node.second_derivative_per_second_squared];
        let exit = [exit_node.values, exit_node.first_derivative_per_second, exit_node.second_derivative_per_second_squared];
        if !jets_match(&pre.evaluate(entry_node.song_seconds), &entry)
            || !jets_match(&post.evaluate(exit_node.song_seconds), &exit)
        {
            return Err(OfflineJoinError::InvalidEvidence);
        }
        Ok(Self { pre, post, entry, exit, discrete_palette: evidence.discrete_palette.value })
    }

    /// Replace adjacent paths only when both clip-facing and outer
    /// value/velocity/acceleration constraints remain satisfied across all
    /// ten fields. The frozen interior and live score are never modified.
    pub fn with_candidate_paths(mut self, pre: OfflineJoinPath, post: OfflineJoinPath,
                                palette: u8) -> Result<Self, OfflineJoinError> {
        if !pre.valid() || !post.valid() || pre.side != "pre" || post.side != "post"
            || pre.times.first() != self.pre.times.first() || pre.times.last() != self.pre.times.last()
            || post.times.first() != self.post.times.first() || post.times.last() != self.post.times.last()
            || palette != self.discrete_palette
        {
            return Err(OfflineJoinError::BoundaryConstraintViolation);
        }
        if !jets_match(&pre.evaluate(*pre.times.last().unwrap()), &self.entry)
            || !jets_match(&post.evaluate(post.times[0]), &self.exit)
            || !jets_match(&pre.evaluate(pre.times[0]), &self.pre.evaluate(self.pre.times[0]))
            || !jets_match(&post.evaluate(*post.times.last().unwrap()), &self.post.evaluate(*self.post.times.last().unwrap()))
        {
            return Err(OfflineJoinError::BoundaryConstraintViolation);
        }
        self.pre = pre;
        self.post = post;
        Ok(self)
    }

    /// Values and derivatives stay in source spaces: index 4 is natural-log
    /// zoom, angle and phase are unwrapped. Derivatives are per second.
    pub fn evaluate_jet(&self, seconds: f64) -> Result<JoinJet, OfflineJoinError> {
        if !seconds.is_finite() { return Err(OfflineJoinError::OutsideHandoffs); }
        let path = if self.pre.contains(seconds) { &self.pre }
                   else if self.post.contains(seconds) { &self.post }
                   else { return Err(OfflineJoinError::OutsideHandoffs); };
        Ok(path.evaluate(seconds))
    }

    /// Convert source-space values to the historical export's renderer values.
    /// Style is clamped only at this final presentation boundary.
    pub fn evaluate_renderer_values(&self, seconds: f64) -> Result<JoinVector, OfflineJoinError> {
        let mut values = self.evaluate_jet(seconds)?[0];
        values[4] = values[4].exp();
        values[9] = values[9].clamp(0., 1.);
        Ok(values)
    }
}

fn jets_match(a: &JoinJet, b: &JoinJet) -> bool {
    a.iter().flatten().zip(b.iter().flatten()).all(|(x,y)| x.is_finite() && y.is_finite() && (x-y).abs() <= 5e-9)
}

impl OfflineJoinPath {
    fn valid(&self) -> bool {
        self.interpolation == "piecewise quintic Hermite in declared field spaces"
            && self.times.len() >= 2 && self.times.len() == self.knot_jets.len()
            && self.times.iter().all(|x| x.is_finite())
            && self.times.windows(2).all(|x| x[0] < x[1])
            && self.knot_jets.iter().flatten().flatten().all(|x| x.is_finite())
    }
    fn contains(&self, seconds: f64) -> bool {
        seconds >= self.times[0] && seconds <= *self.times.last().unwrap()
    }
    fn evaluate(&self, seconds: f64) -> JoinJet {
        let segment = self.times.partition_point(|&t| t <= seconds).saturating_sub(1).min(self.times.len()-2);
        let h = self.times[segment+1] - self.times[segment];
        let u = (seconds-self.times[segment])/h;
        let mut result = [[0.; OFFLINE_JOIN_FIELDS]; 3];
        for field in 0..OFFLINE_JOIN_FIELDS {
            let left = self.knot_jets[segment];
            let right = self.knot_jets[segment+1];
            let p = [left[0][field],
                left[0][field]+left[1][field]*h/5.,
                left[0][field]+2.*left[1][field]*h/5.+left[2][field]*h*h/20.,
                right[0][field]-2.*right[1][field]*h/5.+right[2][field]*h*h/20.,
                right[0][field]-right[1][field]*h/5.,right[0][field]];
            let mut d1 = [0.; 5];
            let mut d2 = [0.; 4];
            for i in 0..5 { d1[i] = 5.*(p[i+1]-p[i])/h; }
            for i in 0..4 { d2[i] = 4.*(d1[i+1]-d1[i])/h; }
            result[0][field] = casteljau(&p, u);
            result[1][field] = casteljau(&d1, u);
            result[2][field] = casteljau(&d2, u);
        }
        result
    }
}

fn casteljau(values: &[f64], u: f64) -> f64 {
    let mut work = values.to_vec();
    for len in (1..work.len()).rev() {
        for i in 0..len { work[i] = work[i]*(1.-u) + work[i+1]*u; }
    }
    work[0]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn evidence() -> (OfflineJoinEvidence, Value) {
        let json = include_str!("../../docs/research/lateralus/offline-join-nodes.json");
        (serde_json::from_str(json).unwrap(), serde_json::from_str(json).unwrap())
    }

    #[test]
    fn source_paths_match_all_saved_frames_and_boundary_jets() {
        let (parsed,raw)=evidence();
        let evaluator=OfflineJoinEvaluator::from_hashes(parsed,raw["reference_sha256"].as_str().unwrap(),
            raw["matched_export_score_sha256"].as_str().unwrap(),raw["full_hd_clip_sha256"].as_str().unwrap()).unwrap();
        for path in raw["adjacent_paths"].as_array().unwrap() {
            let first=path["first_frame"].as_u64().unwrap();
            for (i,row) in path["matched_export_samples"].as_array().unwrap().iter().enumerate() {
                let actual=evaluator.evaluate_renderer_values((first+i as u64) as f64/60.).unwrap();
                for field in 0..OFFLINE_JOIN_FIELDS {
                    assert!((actual[field]-row[field].as_f64().unwrap()).abs()<5e-9, "frame {} field {field}",first+i as u64);
                }
            }
        }
        for node in raw["nodes"].as_array().unwrap() {
            let actual=evaluator.evaluate_jet(node["song_seconds"].as_f64().unwrap()).unwrap();
            for (order,key) in ["values","first_derivative_per_second","second_derivative_per_second_squared"].iter().enumerate() {
                for field in 0..OFFLINE_JOIN_FIELDS {
                    assert!((actual[order][field]-node[key][field].as_f64().unwrap()).abs()<5e-9);
                }
            }
        }
        assert_eq!(evaluator.evaluate_jet(500.), Err(OfflineJoinError::OutsideHandoffs));
    }

    #[test]
    fn rejects_other_export_identity() {
        let (parsed,raw)=evidence();
        assert!(matches!(OfflineJoinEvaluator::from_hashes(parsed,raw["reference_sha256"].as_str().unwrap(),
            raw["matched_export_score_sha256"].as_str().unwrap(),"not-the-clip"),Err(OfflineJoinError::IdentityMismatch)));
    }

    #[test]
    fn rejects_wrong_field_order() {
        let (mut parsed,raw)=evidence();
        parsed.fields.swap(0,1);
        assert!(matches!(OfflineJoinEvaluator::from_hashes(parsed,raw["reference_sha256"].as_str().unwrap(),
            raw["matched_export_score_sha256"].as_str().unwrap(),raw["offline_clip_sha256"].as_str().unwrap()),Err(OfflineJoinError::InvalidEvidence)));
    }

    #[test]
    fn hashes_actual_content_and_rejects_changed_clip() {
        let (mut parsed, _) = evidence();
        let reference = b"reference";
        let export = b"export";
        let clip = b"clip";
        parsed.reference_sha256 = format!("{:x}", Sha256::digest(reference));
        parsed.matched_export_score_sha256 = format!("{:x}", Sha256::digest(export));
        parsed.full_hd_clip_sha256 = format!("{:x}", Sha256::digest(clip));
        assert!(OfflineJoinEvaluator::from_content(parsed, reference, export, clip.as_slice()).is_ok());
        let (mut parsed, _) = evidence();
        parsed.reference_sha256 = format!("{:x}", Sha256::digest(reference));
        parsed.matched_export_score_sha256 = format!("{:x}", Sha256::digest(export));
        parsed.full_hd_clip_sha256 = format!("{:x}", Sha256::digest(clip));
        assert!(matches!(OfflineJoinEvaluator::from_content(parsed, reference, export, b"other".as_slice()),Err(OfflineJoinError::IdentityMismatch)));
    }

    #[test]
    fn editable_interior_knots_must_preserve_all_boundary_jets_and_palette() {
        let (parsed,raw)=evidence();
        let mut pre=parsed.adjacent_paths[0].clone();
        let post=parsed.adjacent_paths[1].clone();
        pre.knot_jets[1][0][0] += 0.01;
        let evaluator=OfflineJoinEvaluator::from_hashes(parsed,raw["reference_sha256"].as_str().unwrap(),
            raw["matched_export_score_sha256"].as_str().unwrap(),raw["full_hd_clip_sha256"].as_str().unwrap()).unwrap();
        assert!(evaluator.with_candidate_paths(pre.clone(),post.clone(),0).is_ok());
        pre.knot_jets.last_mut().unwrap()[1][4] += 0.01;
        let (parsed,raw)=evidence();
        let evaluator=OfflineJoinEvaluator::from_hashes(parsed,raw["reference_sha256"].as_str().unwrap(),
            raw["matched_export_score_sha256"].as_str().unwrap(),raw["full_hd_clip_sha256"].as_str().unwrap()).unwrap();
        assert!(matches!(evaluator.with_candidate_paths(pre,post.clone(),0),Err(OfflineJoinError::BoundaryConstraintViolation)));
        let (parsed,raw)=evidence();
        let pre=parsed.adjacent_paths[0].clone();
        let evaluator=OfflineJoinEvaluator::from_hashes(parsed,raw["reference_sha256"].as_str().unwrap(),
            raw["matched_export_score_sha256"].as_str().unwrap(),raw["full_hd_clip_sha256"].as_str().unwrap()).unwrap();
        assert!(matches!(evaluator.with_candidate_paths(pre,post,1),Err(OfflineJoinError::BoundaryConstraintViolation)));
    }

    #[test]
    fn rejects_outer_join_discontinuity() {
        let (parsed,raw)=evidence();
        let mut pre=parsed.adjacent_paths[0].clone();
        let post=parsed.adjacent_paths[1].clone();
        pre.knot_jets[0][2][1] += 0.01;
        let evaluator=OfflineJoinEvaluator::from_hashes(parsed,raw["reference_sha256"].as_str().unwrap(),
            raw["matched_export_score_sha256"].as_str().unwrap(),raw["full_hd_clip_sha256"].as_str().unwrap()).unwrap();
        assert!(matches!(evaluator.with_candidate_paths(pre,post,0),Err(OfflineJoinError::BoundaryConstraintViolation)));
    }
}
