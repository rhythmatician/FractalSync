//! Recovered studio finale brightness routing: low RMS and kick attack.
//! Source traces contain processed, weighted signals; they are not live inputs.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gain{pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan{pub low:Gain,pub kick:Gain}
#[derive(Debug,Deserialize)]
pub struct Source{pub reference_sha256:String,pub bands_sha256:String,pub fps:u32,pub first_frame:usize,pub end_frame_inclusive:usize,pub reference_low_gain:f64,pub reference_kick_gain:f64,pub low_drive:Vec<f64>,pub kick_drive:Vec<f64>}
/// The caller authenticates source bytes and applies this at the original composition point.
pub fn apply_finale_brightness_drives(frames:&mut [[f64;10]],fps:f64,plan:&Plan,s:&Source,reference_hash:&str,bands_hash:&str)->Result<(),String>{
 if fps!=60.||s.fps!=60||s.reference_sha256!=reference_hash||s.bands_sha256!=bands_hash||s.first_frame!=26340||s.end_frame_inclusive!=30046||s.reference_low_gain!=0.1||s.reference_kick_gain!=0.08||frames.len()<=s.end_frame_inclusive||s.low_drive.len()!=3707||s.kick_drive.len()!=3707{return Err("Finale brightness source mismatch".into())}
 for (g,reference) in [(&plan.low,0.1),(&plan.kick,0.08)]{validate(&g.keyframes).map_err(str::to_string)?;if g.reference_gain!=reference||!g.gain.is_finite()||!(0.0..=1.0).contains(&g.gain)||g.keyframes.iter().any(|k|!(0.0..=1.0).contains(&k.value)){return Err("Invalid finale brightness gain".into())}}
 if [(&plan.low,0.1),(&plan.kick,0.08)].iter().all(|(g,r)|g.gain==*r&&g.keyframes.iter().all(|k|k.value==*r)){return Ok(())}
 let mut pending=Vec::with_capacity(s.low_drive.len());for j in 0..s.low_drive.len(){let i=s.first_frame+j;let t=i as f64/fps;let lo=sample(&plan.low.keyframes,plan.low.interpolation,plan.low.gain,t)-0.1;let ki=sample(&plan.kick.keyframes,plan.kick.interpolation,plan.kick.gain,t)-0.08;let v=frames[i][7]+lo*s.low_drive[j]+ki*s.kick_drive[j];if !v.is_finite()||!(0.0..=1.0).contains(&v){return Err("Finale brightness gain produces out-of-range output".into())}pending.push(v)}for(j,v)in pending.into_iter().enumerate(){frames[s.first_frame+j][7]=v}Ok(())
}
#[cfg(test)]mod tests{use super::*;#[test]fn reference_and_joint_gains(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/finale-brightness-drives.json")).unwrap();let score:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=serde_json::from_value(score["frames"].clone()).unwrap();let g=|v|Gain{gain:v,reference_gain:v,interpolation:Interpolation::Linear,keyframes:vec![]};let mut p=Plan{low:g(0.1),kick:g(0.08)};let mut frames=original.clone();apply_finale_brightness_drives(&mut frames,60.,&p,&s,&s.reference_sha256,&s.bands_sha256).unwrap();assert_eq!(frames,original);p.low.gain=0.05;p.kick.gain=0.04;apply_finale_brightness_drives(&mut frames,60.,&p,&s,&s.reference_sha256,&s.bands_sha256).unwrap();for j in 0..s.low_drive.len(){let i=s.first_frame+j;assert!((frames[i][7]-original[i][7]+0.05*s.low_drive[j]+0.04*s.kick_drive[j]).abs()<1e-14)}assert_eq!(frames[s.first_frame-1],original[s.first_frame-1]);assert_eq!(frames[s.end_frame_inclusive+1],original[s.end_frame_inclusive+1]);let before=frames.clone();assert!(apply_finale_brightness_drives(&mut frames,60.,&p,&s,"wrong",&s.bands_sha256).is_err());assert_eq!(frames,before);}}
