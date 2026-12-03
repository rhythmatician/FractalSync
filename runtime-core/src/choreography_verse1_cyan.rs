//! Affine source response for the recorded Verse 1 cyan gain.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
const SCORE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS:&str="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";
#[derive(Clone,Debug,Deserialize)]#[serde(deny_unknown_fields)]
pub struct Cyan {pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)]pub struct Source{pub fps:f64,pub reference_sha256:String,pub source_bands_sha256:String,pub reference_gain:f64,pub spans:Vec<Span>}
#[derive(Debug,Deserialize)]pub struct Span{pub first_frame:usize,pub end_frame_exclusive:usize,pub derivative:Vec<[f64;2]>}

/// Studio-pinned source-time gain. Frozen-view probes verified negligible
/// contribution for these inputs only. Caller verifies source/score/clock
/// evidence and guards overlapping seed edits. Lobe membership is uncertified.
pub fn apply_verse1_cyan(frames:&mut [[f64;10]],fps:f64,c:Cyan,s:&Source)->Result<(), &'static str>{
 apply_response(frames,fps,c,s,0.48,0.96)
}
pub(crate) fn apply_response(frames:&mut [[f64;10]],fps:f64,c:Cyan,s:&Source,reference:f64,maximum:f64)->Result<(), &'static str>{
 if fps!=60.0||frames.len()!=33856||s.fps!=fps||s.reference_sha256!=SCORE||s.source_bands_sha256!=BANDS||s.reference_gain!=reference||c.reference_gain!=reference||!c.gain.is_finite()||!(0.0..=maximum).contains(&c.gain)||c.keyframes.iter().any(|k|!k.value.is_finite()||!(0.0..=maximum).contains(&k.value))||s.spans.len()!=2{return Err("Invalid Verse 1 lobe response source or gain")}
 validate(&c.keyframes)?;
 for (span,(first,end)) in s.spans.iter().zip([(5931,9160),(12213,13862)]) {if span.first_frame!=first||span.end_frame_exclusive!=end||span.derivative.len()!=end-first||span.derivative.iter().flatten().any(|v|!v.is_finite()){return Err("Invalid Verse 1 cyan source span")}}
 if c.keyframes.is_empty()&&c.gain==reference{return Ok(())}
 let mut pending=Vec::new();for span in &s.spans{for (j,d) in span.derivative.iter().enumerate(){let i=span.first_frame+j;let gain=sample(&c.keyframes,c.interpolation,c.gain,i as f64/fps);let z=[frames[i][0]+(gain-reference)*d[0],frames[i][1]+(gain-reference)*d[1]];if !z.iter().all(|v|v.is_finite()){return Err("Invalid Verse 1 lobe response output")};pending.push((i,z))}}
 for (i,z) in pending{frames[i][0]=z[0];frames[i][1]=z[1]}Ok(())
}
#[cfg(test)]mod tests{use super::*;use serde_json::Value;
#[test]fn source_gain_and_handoff(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/verse1-cyan-gain-inputs.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();let mut a=original.clone();let mut c:Cyan=serde_json::from_str(r#"{"gain":0.48,"reference_gain":0.48}"#).unwrap();apply_verse1_cyan(&mut a,60.,c.clone(),&s).unwrap();assert_eq!(a,original);c.gain=0.96;apply_verse1_cyan(&mut a,60.,c.clone(),&s).unwrap();assert!((5931..9160).any(|i|(a[i][0]-original[i][0]).abs()>1e-5));assert!((12213..13862).any(|i|(a[i][0]-original[i][0]).abs()>1e-5));assert_eq!(a[5930],original[5930]);assert_eq!(a[9160],original[9160]);assert_eq!(a[13862],original[13862]);let mut keyed=original.clone();c.keyframes=vec![Keyframe{time:90.,value:0.96},Keyframe{time:240.,value:0.96}];apply_verse1_cyan(&mut keyed,60.,c.clone(),&s).unwrap();assert_eq!(a,keyed);let saved=a.clone();c.keyframes[0].value=1.0;assert!(apply_verse1_cyan(&mut a,60.,c,&s).is_err());assert_eq!(a,saved)}
}
