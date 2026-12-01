//! Affine source response for the recorded Verse 1 cyan gain.
use serde::Deserialize;
const SCORE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS:&str="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";
#[derive(Clone,Copy,Debug,Deserialize)]#[serde(deny_unknown_fields)]
pub struct Cyan {pub gain:f64,pub reference_gain:f64}
#[derive(Debug,Deserialize)]pub struct Source{pub fps:f64,pub reference_sha256:String,pub source_bands_sha256:String,pub reference_gain:f64,pub spans:Vec<Span>}
#[derive(Debug,Deserialize)]pub struct Span{pub first_frame:usize,pub end_frame_exclusive:usize,pub derivative:Vec<[f64;2]>}

/// Fixed gain only: the source has frozen-time handoffs and cannot safely be
/// keyframed in output time. Caller verifies source/score bytes and guards
/// unverified overlapping seed edits. This does not guarantee lobe membership.
pub fn apply_verse1_cyan(frames:&mut [[f64;10]],fps:f64,c:Cyan,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||frames.len()!=33856||s.fps!=fps||s.reference_sha256!=SCORE||s.source_bands_sha256!=BANDS||s.reference_gain!=0.48||c.reference_gain!=0.48||!c.gain.is_finite()||!(0.0..=0.96).contains(&c.gain)||s.spans.len()!=2{return Err("Invalid Verse 1 cyan source or gain")}
 for (span,(first,end)) in s.spans.iter().zip([(5931,9160),(12213,13862)]) {if span.first_frame!=first||span.end_frame_exclusive!=end||span.derivative.len()!=end-first||span.derivative.iter().flatten().any(|v|!v.is_finite()){return Err("Invalid Verse 1 cyan source span")}}
 if c.gain==0.48{return Ok(())}
 let mut pending=Vec::new();for span in &s.spans{for (j,d) in span.derivative.iter().enumerate(){let i=span.first_frame+j;let z=[frames[i][0]+(c.gain-0.48)*d[0],frames[i][1]+(c.gain-0.48)*d[1]];if !z.iter().all(|v|v.is_finite()){return Err("Invalid Verse 1 cyan output")};pending.push((i,z))}}
 for (i,z) in pending{frames[i][0]=z[0];frames[i][1]=z[1]}Ok(())
}
#[cfg(test)]mod tests{use super::*;use serde_json::Value;
#[test]fn source_gain_and_handoff(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/verse1-cyan-gain-inputs.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();let mut a=original.clone();apply_verse1_cyan(&mut a,60.,Cyan{gain:0.48,reference_gain:0.48},&s).unwrap();assert_eq!(a,original);apply_verse1_cyan(&mut a,60.,Cyan{gain:0.96,reference_gain:0.48},&s).unwrap();assert!((5931..9160).any(|i|(a[i][0]-original[i][0]).abs()>1e-5));assert!((12213..13862).any(|i|(a[i][0]-original[i][0]).abs()>1e-5));assert_eq!(a[5930],original[5930]);assert_eq!(a[9160],original[9160]);assert_eq!(a[13862],original[13862]);let saved=a.clone();assert!(apply_verse1_cyan(&mut a,60.,Cyan{gain:1.0,reference_gain:0.48},&s).is_err());assert_eq!(a,saved)}
}
