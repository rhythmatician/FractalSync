//! Joint quadratic articulation and bilinear Verse 1 lobe-source response.
use serde::Deserialize;
use crate::choreography_verse1_cyan::Cyan;
use crate::choreography_gain_curve::{sample,validate};
const SCORE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS:&str="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";
#[derive(Debug,Deserialize)]pub struct Source{pub fps:f64,pub reference_sha256:String,pub source_bands_sha256:String,pub reference_gain:f64,pub spans:Vec<Span>}
#[derive(Debug,Deserialize)]pub struct Span{pub first_frame:usize,pub end_frame_exclusive:usize,pub linear:Vec<[f64;2]>,pub quadratic:Vec<[f64;2]>,pub cyan_cross:Vec<[f64;2]>,pub magenta_cross:Vec<[f64;2]>,pub wander_cross:Vec<[f64;2]>}
fn check(c:&Cyan,reference:f64,max:f64)->Result<(), &'static str>{if c.reference_gain!=reference||!c.gain.is_finite()||!(0.0..=max).contains(&c.gain)||c.keyframes.iter().any(|k|!k.value.is_finite()||!(0.0..=max).contains(&k.value)){return Err("Invalid Verse 1 articulation gain or joint input")};validate(&c.keyframes)}
fn at(c:Option<&Cyan>,default:f64,t:f64)->f64{c.map_or(default,|x|sample(&x.keyframes,x.interpolation,x.gain,t))}

/// Apply after cyan, magenta and wander source lanes. Caller verifies all
/// source hashes and guards other seed edits. The studio path is pinned;
/// modified seed positions are not certified to stay inside a lobe.
pub fn apply_verse1_articulation(frames:&mut [[f64;10]],fps:f64,a:&Cyan,cyan:Option<&Cyan>,magenta:Option<&Cyan>,wander:Option<&Cyan>,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||frames.len()!=33856||s.fps!=fps||s.reference_sha256!=SCORE||s.source_bands_sha256!=BANDS||s.reference_gain!=0.8||s.spans.len()!=2{return Err("Invalid Verse 1 articulation source")}
 check(a,0.8,1.0)?;if let Some(x)=cyan{check(x,0.48,0.96)?}if let Some(x)=magenta{check(x,0.14,0.28)?}if let Some(x)=wander{check(x,0.38,0.76)?}
 for (span,(first,end)) in s.spans.iter().zip([(5931,9160),(12213,13862)]){let fields=[&span.linear,&span.quadratic,&span.cyan_cross,&span.magenta_cross,&span.wander_cross];if span.first_frame!=first||span.end_frame_exclusive!=end||fields.iter().any(|v|v.len()!=end-first||v.iter().flatten().any(|x|!x.is_finite())){return Err("Invalid Verse 1 articulation span")}}
 if (a.keyframes.is_empty()&&a.gain==0.8)||(!a.keyframes.is_empty()&&a.keyframes.iter().all(|k|k.value==0.8)){return Ok(())}
 let mut pending=Vec::new();for span in &s.spans{for j in 0..span.linear.len(){let i=span.first_frame+j;let t=i as f64/fps;let g=sample(&a.keyframes,a.interpolation,a.gain,t);let dc=at(cyan,0.48,t)-0.48;let dm=at(magenta,0.14,t)-0.14;let dw=at(wander,0.38,t)-0.38;let v=std::array::from_fn::<_,2,_>(|k|frames[i][k]+(g-0.8)*span.linear[j][k]+(g*(g-1.0)+0.16)*span.quadratic[j][k]+(g-0.8)*(dc*span.cyan_cross[j][k]+dm*span.magenta_cross[j][k]+dw*span.wander_cross[j][k]));if !v.iter().all(|x|x.is_finite()){return Err("Invalid Verse 1 articulation output")};pending.push((i,v))}}
 for (i,v) in pending{frames[i][0]=v[0];frames[i][1]=v[1]}Ok(())
}

#[cfg(test)]mod tests{use super::*;use crate::choreography::{Interpolation,Keyframe};use crate::choreography_verse1_cyan::{apply_verse1_cyan,Source as GainSource};use serde_json::Value;
#[test]fn default_and_joint_cross_terms(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/verse1-articulation-inputs.json")).unwrap();let cs:GainSource=serde_json::from_str(include_str!("../../docs/research/lateralus/verse1-cyan-gain-inputs.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();let a=Cyan{gain:0.8,reference_gain:0.8,interpolation:Interpolation::Linear,keyframes:vec![]};let mut f=original.clone();apply_verse1_articulation(&mut f,60.,&a,None,None,None,&s).unwrap();assert_eq!(f,original);
 let altered=Cyan{gain:1.0,..a};let c=Cyan{gain:0.96,reference_gain:0.48,interpolation:Interpolation::Linear,keyframes:vec![]};let mut joint=original.clone();apply_verse1_cyan(&mut joint,60.,c.clone(),&cs).unwrap();apply_verse1_articulation(&mut joint,60.,&altered,Some(&c),None,None,&s).unwrap();let mut independent=original.clone();apply_verse1_cyan(&mut independent,60.,c.clone(),&cs).unwrap();apply_verse1_articulation(&mut independent,60.,&altered,None,None,None,&s).unwrap();assert!((5931..9160).any(|i|(joint[i][0]-independent[i][0]).abs()>1e-8));assert_eq!(joint[5930],original[5930]);assert_eq!(joint[9160],original[9160]);
 let mut keyed=original.clone();let mut keyed_a=altered.clone();keyed_a.keyframes=vec![Keyframe{time:90.,value:1.0},Keyframe{time:240.,value:1.0}];apply_verse1_cyan(&mut keyed,60.,c.clone(),&cs).unwrap();apply_verse1_articulation(&mut keyed,60.,&keyed_a,Some(&c),None,None,&s).unwrap();assert_eq!(joint,keyed);let saved=keyed.clone();keyed_a.keyframes[0].value=1.1;assert!(apply_verse1_articulation(&mut keyed,60.,&keyed_a,Some(&c),None,None,&s).is_err());assert_eq!(saved,keyed);
}}
