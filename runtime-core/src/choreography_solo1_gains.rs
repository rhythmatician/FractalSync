//! Original Solo 1 cyan, magenta and radial source gains with frozen exit time.
use serde::Deserialize;
use crate::choreography_verse1_cyan::Cyan;
use crate::choreography_gain_curve::{sample,validate};
const SCORE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS:&str="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";
#[derive(Debug,Deserialize)]pub struct Source{pub fps:f64,pub reference_sha256:String,pub bands_sha256:String,pub first_frame:usize,pub end_frame_exclusive:usize,pub frozen_first_frame:usize,pub frozen_time:f64,pub cyan:Vec<[f64;2]>,pub magenta:Vec<[f64;2]>,pub radial:Vec<[f64;2]>}
fn check(c:&Cyan,reference:f64)->Result<(), &'static str>{if c.reference_gain!=reference||!c.gain.is_finite()||!(0.0..=2.0*reference).contains(&c.gain)||c.keyframes.iter().any(|k|!k.value.is_finite()||!(0.0..=2.0*reference).contains(&k.value)){return Err("Invalid Solo 1 source gain")};validate(&c.keyframes)}
fn value(c:Option<&Cyan>,reference:f64,t:f64)->f64{c.map_or(reference,|x|sample(&x.keyframes,x.interpolation,x.gain,t))}

/// Apply after authenticated score/source loading; then rerun the verified
/// point-of-interest tracker. Caller guards unrelated overlapping c edits.
/// All signals and the frozen cue are studio captures, not live following.
pub fn apply_solo1_gains(frames:&mut [[f64;10]],fps:f64,cyan:Option<&Cyan>,magenta:Option<&Cyan>,radial:Option<&Cyan>,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||frames.len()!=33856||s.fps!=fps||s.reference_sha256!=SCORE||s.bands_sha256!=BANDS||s.first_frame!=14876||s.end_frame_exclusive!=16345||s.frozen_first_frame!=16303||s.frozen_time!=271.71-1e-7||[&s.cyan,&s.magenta,&s.radial].iter().any(|v|v.len()!=1469||v.iter().flatten().any(|x|!x.is_finite())){return Err("Invalid Solo 1 source")}
 if let Some(x)=cyan{check(x,0.0014)?}if let Some(x)=magenta{check(x,0.005)?}if let Some(x)=radial{check(x,0.004)?}
 let mut pending=Vec::with_capacity(1469);for i in s.first_frame..s.end_frame_exclusive{let j=i-s.first_frame;let t=if i>=s.frozen_first_frame{s.frozen_time}else{i as f64/fps};let dc=value(cyan,0.0014,t)/0.0014-1.;let dm=value(magenta,0.005,t)/0.005-1.;let dr=value(radial,0.004,t)/0.004-1.;let z=[frames[i][0]+dc*s.cyan[j][0]+dm*s.magenta[j][0]+dr*s.radial[j][0],frames[i][1]+dc*s.cyan[j][1]+dm*s.magenta[j][1]+dr*s.radial[j][1]];if !z.iter().all(|x|x.is_finite()){return Err("Invalid Solo 1 seed output")};pending.push((i,z,dc==0.&&dm==0.&&dr==0.))}
 for (i,z,unchanged) in pending{if !unchanged{frames[i][0]=z[0];frames[i][1]=z[1]}}Ok(())
}

#[cfg(test)]mod tests{use super::*;use crate::choreography::{Interpolation,Keyframe};use crate::choreography_tracking::{apply_recorded_tracking,TrackingTrace};use serde_json::Value;
#[test]fn defaults_frozen_clock_and_camera_tracking(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/solo1-gains-inputs.json")).unwrap();let tracking:TrackingTrace=serde_json::from_str(include_str!("../../docs/research/lateralus/poi-tracking-weights.json")).unwrap();let proof:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/solo1-gains-inputs.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();let mut f=original.clone();apply_solo1_gains(&mut f,60.,None,None,None,&s).unwrap();assert_eq!(f,original);
 let c=Cyan{gain:0.0028,reference_gain:0.0014,interpolation:Interpolation::Linear,keyframes:vec![]};let m=Cyan{gain:0.01,reference_gain:0.005,interpolation:Interpolation::Linear,keyframes:vec![]};let r=Cyan{gain:0.008,reference_gain:0.004,interpolation:Interpolation::Linear,keyframes:vec![]};apply_solo1_gains(&mut f,60.,Some(&c),Some(&m),Some(&r),&s).unwrap();apply_recorded_tracking(&original,&mut f,60.,Some(&tracking),SCORE).unwrap();for (j,d) in proof["tracking_delta"].as_array().unwrap().iter().enumerate(){let i=14819+j;for k in 0..2{assert!((f[i][2+k]-original[i][2+k]-d[k].as_f64().unwrap()).abs()<2e-12,"tracking frame {i}")}}assert_eq!(f[14875],original[14875]);assert_eq!(f[16345],original[16345]);
 let mut clock=Cyan{gain:0.0014,reference_gain:0.0014,interpolation:Interpolation::Linear,keyframes:vec![Keyframe{time:271.70,value:0.0014},Keyframe{time:271.72,value:0.0028}]};let mut keyed=original.clone();apply_solo1_gains(&mut keyed,60.,Some(&clock),None,None,&s).unwrap();let at_freeze=sample(&clock.keyframes,clock.interpolation,clock.gain,s.frozen_time);let mut fixed=original.clone();clock.gain=at_freeze;clock.keyframes.clear();apply_solo1_gains(&mut fixed,60.,Some(&clock),None,None,&s).unwrap();assert_eq!(&keyed[16303..16345],&fixed[16303..16345]);
 let saved=f.clone();clock.gain=0.01;assert!(apply_solo1_gains(&mut f,60.,Some(&clock),None,None,&s).is_err());assert_eq!(f,saved);
}}
