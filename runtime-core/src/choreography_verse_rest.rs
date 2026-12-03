//! Original capped studio lyric-rest drift, before audio-reactive rendering.
use serde::Deserialize;
use crate::choreography_verse1_cyan::Cyan;
use crate::choreography_gain_curve::{sample,validate};
const SCORE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS:&str="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";
#[derive(Debug,Deserialize)]pub struct Source{pub fps:f64,pub reference_sha256:String,pub source_bands_sha256:String,pub reference_gain:f64,pub cap:f64,pub spans:Vec<Span>}
#[derive(Debug,Deserialize)]pub struct Span{pub first_frame:usize,pub end_frame_exclusive:usize,pub duration:f64,pub unit_response:Vec<[f64;2]>}
/// Caller verifies score/source bytes and guards unverified seed-route edits.
/// Pinned Verse 2 routing replay composes when applied before this correction;
/// authored path relocation remains unverified. This is recorded studio data.
pub fn apply_verse_rest(frames:&mut [[f64;10]],fps:f64,c:&Cyan,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||frames.len()!=33856||s.fps!=fps||s.reference_sha256!=SCORE||s.source_bands_sha256!=BANDS||s.reference_gain!=0.06||s.cap!=0.65||s.spans.len()!=3||c.reference_gain!=0.06||!c.gain.is_finite()||!(0.0..=0.12).contains(&c.gain)||c.keyframes.iter().any(|k|!k.value.is_finite()||!(0.0..=0.12).contains(&k.value)){return Err("Invalid Verse rest source or gain")}
 validate(&c.keyframes)?;
 for (v,(first,end,duration)) in s.spans.iter().zip([(6714,7496,124.92-111.9),(11502,11577,192.94-191.7),(12207,12269,204.47-203.45)]){if v.first_frame!=first||v.end_frame_exclusive!=end||v.duration!=duration||v.unit_response.len()!=end-first||v.unit_response.iter().flatten().any(|x|!x.is_finite()){return Err("Invalid Verse rest source span")}}
 if (c.keyframes.is_empty()&&c.gain==0.06)||(!c.keyframes.is_empty()&&c.keyframes.iter().all(|k|k.value==0.06)){return Ok(())}
 let mut pending=Vec::new();for span in &s.spans{for (j,u) in span.unit_response.iter().enumerate(){let i=span.first_frame+j;let gain=sample(&c.keyframes,c.interpolation,c.gain,i as f64/fps);let delta=(gain*span.duration).min(0.65)-(0.06*span.duration).min(0.65);let z=[frames[i][0]+delta*u[0],frames[i][1]+delta*u[1]];if !z.iter().all(|v|v.is_finite()){return Err("Invalid Verse rest output")};pending.push((i,z))}}
 for (i,z) in pending{frames[i][0]=z[0];frames[i][1]=z[1]}Ok(())
}
#[cfg(test)]mod tests{use super::*;use crate::choreography::{Interpolation,Keyframe};use crate::choreography_verse1_cyan::{apply_verse1_cyan,Source as GainSource};use serde_json::Value;
#[test]fn capped_keyed_and_composition(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/verse-rest-gain-inputs.json")).unwrap();let cs:GainSource=serde_json::from_str(include_str!("../../docs/research/lateralus/verse1-cyan-gain-inputs.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();let mut c=Cyan{gain:0.06,reference_gain:0.06,interpolation:Interpolation::Linear,keyframes:vec![]};let mut a=original.clone();apply_verse_rest(&mut a,60.,&c,&s).unwrap();assert_eq!(a,original);c.gain=0.12;apply_verse_rest(&mut a,60.,&c,&s).unwrap();assert!((11502..11577).any(|i|(a[i][0]-original[i][0]).abs()>1e-5));assert!((6714..7496).all(|i|(a[i][0]-original[i][0]).abs()<1e-12));assert_eq!(a[6713],original[6713]);assert_eq!(a[12269],original[12269]);
 let mut b=original.clone();c.keyframes=vec![Keyframe{time:100.,value:0.12},Keyframe{time:220.,value:0.12}];apply_verse_rest(&mut b,60.,&c,&s).unwrap();assert_eq!(a,b);let cyan=Cyan{gain:0.96,reference_gain:0.48,interpolation:Interpolation::Linear,keyframes:vec![]};apply_verse1_cyan(&mut a,60.,cyan.clone(),&cs).unwrap();let mut other=original.clone();apply_verse1_cyan(&mut other,60.,cyan,&cs).unwrap();apply_verse_rest(&mut other,60.,&c,&s).unwrap();assert!(a.iter().zip(&other).all(|(x,y)|(x[0]-y[0]).abs()<1e-14&&(x[1]-y[1]).abs()<1e-14));let saved=other.clone();c.gain=-1.;assert!(apply_verse_rest(&mut other,60.,&c,&s).is_err());assert_eq!(other,saved);
}
#[test]fn original_verse2_replay_composes_before_rest(){
 let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/verse-rest-gain-inputs.json")).unwrap();let proof:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/verse2-rest-composition.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();let mut edited=original.clone();for (j,r) in proof["route_delta"].as_array().unwrap().iter().enumerate(){for k in 0..2{edited[10721+j][k]+=r[k].as_f64().unwrap()}}
 let mut actual=crate::choreography_verse2::apply_verse2_delta(&original,&original,&edited,60.).unwrap();let gain=Cyan{gain:0.12,reference_gain:0.06,interpolation:Interpolation::Linear,keyframes:vec![]};apply_verse_rest(&mut actual,60.,&gain,&s).unwrap();for (j,r) in proof["combined_delta"].as_array().unwrap().iter().enumerate(){for k in 0..2{assert!((actual[10721+j][k]-(original[10721+j][k]+r[k].as_f64().unwrap())).abs()<2e-12,"frame {}",10721+j)}}
}
}
