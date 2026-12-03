//! Source-bound live-spiral roll and rim-center correction for unchanged c/zoom.
//! Caller must verify source hashes and reject concurrent seed, zoom or live-geometry edits.
use serde::Deserialize;
#[derive(Debug,Deserialize)]
pub struct LiveRollSource {
 pub reference_sha256:String,pub source_sha256:String,pub fps:u32,pub first_frame:usize,
 pub offline_initial_roll:f64,pub reference_input_initial_roll:f64,
 pub reference_pre_release_roll:Vec<f64>,pub reference_input_roll:Vec<f64>,pub rim_factor:Vec<f64>,
 pub roll_input_weight:Vec<f64>,pub pre_release_input_weight:Vec<f64>,
}
/// Deltas are on the recorded source clock. A changed roll branch is rejected.
pub fn apply_live_roll(frames:&mut [[f64;10]], s:&LiveRollSource,reference_hash:&str,source_hash:&str,delta:&[f64])->Result<(),String>{
 let n=s.reference_pre_release_roll.len();
 if s.reference_sha256!=reference_hash||s.source_sha256!=source_hash||s.fps!=60||n==0||s.first_frame.checked_add(n).map_or(true,|e|e>frames.len())||[s.reference_input_roll.len(),s.rim_factor.len(),s.roll_input_weight.len(),s.pre_release_input_weight.len(),delta.len()].iter().any(|&v|v!=n){return Err("Live roll source identity or frame clock mismatch".into())}
 if !s.offline_initial_roll.is_finite()||!s.reference_input_initial_roll.is_finite()||delta.iter().any(|v|!v.is_finite())||[&s.reference_pre_release_roll,&s.reference_input_roll,&s.rim_factor,&s.roll_input_weight,&s.pre_release_input_weight].iter().any(|v|v.iter().any(|x|!x.is_finite())){return Err("Non-finite live roll source".into())}
 let branch=|angle:f64|((angle-s.offline_initial_roll)/std::f64::consts::TAU).round();
 let ratio=(s.reference_input_initial_roll+delta[0]-s.offline_initial_roll)/std::f64::consts::TAU;
 if ((ratio-ratio.floor())-0.5).abs()<1e-12{return Err("Live roll branch is numerically ambiguous".into())}
 if branch(s.reference_input_initial_roll)!=branch(s.reference_input_initial_roll+delta[0]){return Err("Live roll branch changed; selected shot must be recomputed".into())}
 if delta.iter().all(|x|*x==0.0){return Ok(())}
 let mut pending=Vec::with_capacity(n);
 for i in 0..n {let roll=s.reference_pre_release_roll[i];let next=roll+delta[i]*s.pre_release_input_weight[i];let f=s.rim_factor[i];let mut row=frames[s.first_frame+i];row[2]+=(next.sin()-roll.sin())*f;row[3]+=(next.cos()-roll.cos())*f;row[9]+=delta[i]*s.roll_input_weight[i];if ![row[2],row[3],row[9]].iter().all(|v|v.is_finite()){return Err("Non-finite live roll result".into())}pending.push(row);}
 frames[s.first_frame..s.first_frame+n].copy_from_slice(&pending);Ok(())
}
#[cfg(test)]mod tests {
 use super::*;
 fn source()->LiveRollSource{serde_json::from_str(include_str!("../../docs/research/lateralus/swing-live-roll-geometry.json")).unwrap()}
 #[test]fn original_script_counterfactual_matches_all_live_frames(){
  let s=source();let mut frames=vec![[0.;10];33856];let original=frames.clone();let delta=vec![-0.041949885801813025;s.reference_input_roll.len()];
  apply_live_roll(&mut frames,&s,&s.reference_sha256,&s.source_sha256,&delta).unwrap();
  let p:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-live-rotation-counterfactual.json")).unwrap();let data=p["deltas_center_re_im_rotation"].as_array().unwrap();let first=p["first_frame"].as_u64().unwrap() as usize;
  let mut error=0.0_f64;for i in s.first_frame..(s.first_frame+s.reference_input_roll.len()){let expected=data[i-first].as_array().unwrap();for (j,k) in [2,3,9].iter().enumerate(){error=error.max((frames[i][*k]-expected[j].as_f64().unwrap()).abs());}}assert!(error<1e-12,"max correction error {error}");assert_eq!(frames[0],original[0]);
 }
 #[test]fn no_op_and_branch_failure_are_atomic(){let s=source();let mut frames=vec![[1.;10];33856];let before=frames.clone();let delta=vec![0.;s.reference_input_roll.len()];apply_live_roll(&mut frames,&s,&s.reference_sha256,&s.source_sha256,&delta).unwrap();assert_eq!(frames,before);let bad=vec![10.;delta.len()];assert!(apply_live_roll(&mut frames,&s,&s.reference_sha256,&s.source_sha256,&bad).is_err());assert_eq!(frames,before);}
}
