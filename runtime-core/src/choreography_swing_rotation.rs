//! Recorded Swing generator rotation, Human/fill retimes, finale warp, live
//! rim center and closing alignment. Live rehearsal only: callers must not use
//! this for a frozen insert/export without validating all matched boundaries.
use serde::Deserialize;
use crate::choreography_live_roll::{apply_live_roll,LiveRollSource};
#[derive(Debug,Deserialize)]
pub struct SwingRotationSource {pub reference_sha256:String,pub fps:u32,pub first_frame:usize,pub end_frame_exclusive:usize,pub initial_rotation:f64,pub initial_desired:f64,pub initial_zoom:f64,pub desired:Vec<f64>,pub target_sensitivity:Vec<f64>,pub gate_zoom:Vec<f64>,pub vocal_push:Vec<bool>}
fn s5(x:f64)->f64{let u=x.clamp(0.,1.);u*u*u*(10.+u*(-15.+6.*u))}
fn s7(x:f64)->f64{let u=x.clamp(0.,1.);u.powi(4)*(35.+u*(-84.+u*(70.-20.*u)))}
fn retime(a:&mut Vec<f64>,hold_end:f64,shift:f64,blend_start:f64,blend_span:f64){let old=a.clone();for i in 399*60..a.len(){let t=i as f64/60.;if t<hold_end{a[i]=old[399*60];}else if t<405.3{let x=(t-shift)*60.;let k=x.floor() as usize;let f=x-k as f64;let v=old[k]*(1.-f)+old[k+1]*f;let w=s7((t-blend_start)/blend_span);a[i]=v+(old[i]-v)*w;}else{break}}}
/// Caller must bind the captured source hashes and reject competing seed, zoom,
/// rotation, geometry and offline-insert edits. Evaluation is failure-atomic.
pub fn apply_swing_rotation_live(frames:&mut [[f64;10]],s:&SwingRotationSource,live:&LiveRollSource,reference_hash:&str,live_source_hash:&str,target:f64)->Result<(),String>{
 apply_swing_rotation_live_with_gate(frames,s,live,reference_hash,live_source_hash,target,None)
}
/// Optional altered generator gate; values are pre-spline zoom on the source clock.
pub fn apply_swing_rotation_live_with_gate(frames:&mut [[f64;10]],s:&SwingRotationSource,live:&LiveRollSource,reference_hash:&str,live_source_hash:&str,target:f64,gate:Option<(f64,&[f64])>)->Result<(),String>{
 apply_swing_rotation_live_with_overrides(frames,s,live,reference_hash,live_source_hash,target,gate,None)
}
/// Source-clock desired-angle additions must be evaluated before gate recurrence.
pub fn apply_swing_rotation_live_with_overrides(frames:&mut [[f64;10]],s:&SwingRotationSource,live:&LiveRollSource,reference_hash:&str,live_source_hash:&str,target:f64,gate:Option<(f64,&[f64])>,desired_delta:Option<&[f64]>)->Result<(),String>{
 let n=s.desired.len();if s.reference_sha256!=reference_hash||s.fps!=60||s.first_frame!=372*60||s.end_frame_exclusive!=527*60+1||n!=s.end_frame_exclusive-s.first_frame||[s.target_sensitivity.len(),s.gate_zoom.len(),s.vocal_push.len()].iter().any(|&x|x!=n)||frames.len()<531*60+1{return Err("Swing rotation source or frame clock mismatch".into())}
 if !target.is_finite()||![s.initial_rotation,s.initial_desired,s.initial_zoom].iter().all(|x|x.is_finite())||[&s.desired,&s.target_sensitivity,&s.gate_zoom].iter().any(|v|v.iter().any(|x|!x.is_finite())){return Err("Non-finite Swing rotation source or target".into())}
 if !(-1.2..=-1.0).contains(&target){return Err("Swing target outside independently tested range".into())}
 if let Some((initial,values))=gate {if !initial.is_finite()||initial<=0.0||values.len()!=n||values.iter().any(|z|!z.is_finite()||*z<=0.0){return Err("Invalid changed Swing source gate".into())}}
 if let Some(values)=desired_delta {if values.len()!=n||values.iter().any(|x|!x.is_finite()){return Err("Invalid changed Swing desired angle".into())}}
 if target == -1.1 && gate.is_none() && desired_delta.is_none(){return Ok(())}
 let mut base=s.initial_rotation;let mut changed=base;let mut prev=s.initial_desired;let mut prev_changed=prev;let mut prev_zoom=s.initial_zoom;let mut changed_prev_zoom=gate.map_or(s.initial_zoom,|(z,_)|z);let mut delta=vec![0.;frames.len()];
 for i in 0..n{let desired=s.desired[i];let v=desired+(target+1.1)*s.target_sensitivity[i]+desired_delta.map_or(0.,|values|values[i]);let z=s.gate_zoom[i];let changed_zoom=gate.map_or(z,|(_,values)|values[i]);if s.vocal_push[i]||(z>=2.5&&prev_zoom>=2.5){let gain=if s.vocal_push[i]{1.}else{s5((z-2.5)/0.25)};base+=(desired-prev).clamp(-0.032,0.032)*gain;}if s.vocal_push[i]||(changed_zoom>=2.5&&changed_prev_zoom>=2.5){let gain=if s.vocal_push[i]{1.}else{s5((changed_zoom-2.5)/0.25)};changed+=(v-prev_changed).clamp(-0.032,0.032)*gain;}prev=desired;prev_changed=v;prev_zoom=z;changed_prev_zoom=changed_zoom;delta[s.first_frame+i]=changed-base;}
 let original_end=base;let changed_end=changed;let vertical=std::f64::consts::FRAC_PI_2;let branch=|x:f64|((x-vertical)/std::f64::consts::PI).round();let ratio=(changed_end-vertical)/std::f64::consts::PI;if ((ratio-ratio.floor())-0.5).abs()<1e-12||branch(original_end)!=branch(changed_end){return Err("Closing alignment branch changed or ambiguous".into())}
 for i in 527*60..=531*60{delta[i]=(changed_end-original_end)*(1.-s5((i as f64/60.-527.)/4.));}
 retime(&mut delta,401.,401.-399.78333333333336,404.2,1.1);retime(&mut delta,400.95,-0.05,404.,1.3);retime(&mut delta,400.95,0.,404.,1.3);
 let before=delta.clone();for i in (437.5*60.) as usize..=(440.*60.) as usize{let t=i as f64/60.;let shift=0.75*s7((t-437.5)/0.75)*(1.-s7(t-439.));let x=(t+shift)*60.;let j=x.floor() as usize;let f=x-j as f64;delta[i]=before[j]*(1.-f)+before[j+1]*f;}
 let live_first=live.first_frame;let live_end=live_first.checked_add(live.rim_factor.len()).ok_or("Invalid live source range")?;if live_first<372*60||live_end>527*60{return Err("Invalid live rotation interval".into())}
 let mut pending=frames.to_vec();for i in 372*60..=531*60{if i<live_first||i>=live_end{pending[i][9]+=delta[i];if !pending[i][9].is_finite(){return Err("Non-finite Swing rotation output".into())}}}
 apply_live_roll(&mut pending,live,reference_hash,live_source_hash,&delta[live_first..live_end])?;frames.copy_from_slice(&pending);Ok(())
}
#[cfg(test)]mod tests{
 use super::*;
 fn sources()->(SwingRotationSource,LiveRollSource){(serde_json::from_str(include_str!("../../docs/research/lateralus/swing-long-rotation-inputs.json")).unwrap(),serde_json::from_str(include_str!("../../docs/research/lateralus/swing-live-roll-geometry.json")).unwrap())}
 #[test]fn full_original_generator_and_historical_shot_probe(){let(s,l)=sources();for (target,raw) in [(-1.2,include_str!("../../docs/research/lateralus/swing-full-rotation-probe.json")),(-1.0,include_str!("../../docs/research/lateralus/swing-full-rotation-plus-probe.json"))]{let mut a=vec![[0.;10];33856];apply_swing_rotation_live(&mut a,&s,&l,&s.reference_sha256,&l.source_sha256,target).unwrap();let p:serde_json::Value=serde_json::from_str(raw).unwrap();let rows=p["deltas"].as_array().unwrap();let first=p["first_frame"].as_u64().unwrap() as usize;let mut max=0.0_f64;for(j,row)in rows.iter().enumerate(){let v=row.as_array().unwrap();for(k,c)in[2,3,9].iter().enumerate(){max=max.max((a[first+j][*c]-v[k].as_f64().unwrap()).abs());}}assert!(max<1e-11,"target {target}: full probe max error {max}");}}
 #[test]fn no_op_and_invalid_branch_are_atomic(){let(s,l)=sources();let mut a=vec![[1.;10];33856];let before=a.clone();apply_swing_rotation_live(&mut a,&s,&l,&s.reference_sha256,&l.source_sha256,-1.1).unwrap();assert_eq!(a,before);assert!(apply_swing_rotation_live(&mut a,&s,&l,&s.reference_sha256,&l.source_sha256,1e6).is_err());assert_eq!(a,before);}
}
