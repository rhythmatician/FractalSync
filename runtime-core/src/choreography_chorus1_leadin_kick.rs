//! Studio kick zoom through Chorus 1's lead-in and geometric camera dive.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
const SCORE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS:&str="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";
const GENERATOR:&str="dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6";
#[derive(Clone,Debug,Deserialize)]#[serde(deny_unknown_fields)]
pub struct Kick {pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)]
pub struct Source {pub fps:f64,pub reference_sha256:String,pub bands_sha256:String,pub generator_sha256:String,pub first_frame:usize,pub end_frame_exclusive:usize,pub kick_attack:Vec<f64>}
fn smooth(x:f64)->f64{let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn ease(x:f64)->f64{let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}

/// Source and score bytes must be hash-bound by caller; guard unrelated
/// overlapping camera edits. The input is a recorded studio attack.
pub fn apply_chorus1_leadin_kick(frames:&mut [[f64;10]],fps:f64,c:&Kick,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||frames.len()!=33856||s.fps!=fps||s.reference_sha256!=SCORE||s.bands_sha256!=BANDS||s.generator_sha256!=GENERATOR||s.first_frame!=9046||s.end_frame_exclusive!=9351||s.kick_attack.len()!=305||s.kick_attack.iter().any(|v|!v.is_finite()||*v<0.0)||c.reference_gain!=0.24||!c.gain.is_finite()||c.gain<0.0||c.keyframes.iter().any(|k|k.value<0.0){return Err("Invalid Chorus 1 lead-in kick source or gain")}
 validate(&c.keyframes)?;if c.keyframes.is_empty()&&c.gain==0.24{return Ok(())}
 let mut values=Vec::with_capacity(305);let bar=9.0*0.705881/2.0;
 for i in 9046..9351{let t=i as f64/fps;let lead=smooth((t-152.66+1.9)/0.36);let release=1.0-smooth((t-152.66-bar)/0.35);let response=s.kick_attack[i-9046]*lead*release;let g=sample(&c.keyframes,c.interpolation,c.gain,t);let dive=ease((t-152.66-0.60)/(155.8364645-152.66-0.60))*(1.0-ease((t-168.97+2.55)/2.45));let ratio=((1.0+g*response)/(1.0+0.24*response)).powf(1.0-dive);let z=frames[i][4]*ratio;if !z.is_finite()||z<=0.0||((frames[i][9]-frames[i-1][9]).abs()>1e-9&&z<2.5&&z+1e-12<frames[i][4].min(2.5)){return Err("Chorus 1 lead-in kick worsens a rotation constraint")};values.push(z)}
 for (f,z) in frames[9046..9351].iter_mut().zip(values){f[4]=z}Ok(())
}

#[cfg(test)]mod tests{use super::*;use serde_json::Value;
#[test]fn default_keyed_and_handoff(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/chorus1-leadin-kick-inputs.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();let mut c=Kick{gain:0.24,reference_gain:0.24,interpolation:Interpolation::Linear,keyframes:vec![]};let mut a=original.clone();apply_chorus1_leadin_kick(&mut a,60.,&c,&s).unwrap();assert_eq!(a,original);c.gain=0.48;apply_chorus1_leadin_kick(&mut a,60.,&c,&s).unwrap();assert!((9046..9351).any(|i|(a[i][4]-original[i][4]).abs()>1e-5));assert_eq!(a[9045],original[9045]);assert_eq!(a[9351],original[9351]);let mut b=original.clone();c.keyframes=vec![Keyframe{time:150.,value:0.48},Keyframe{time:156.,value:0.48}];apply_chorus1_leadin_kick(&mut b,60.,&c,&s).unwrap();assert_eq!(a,b);let before=b.clone();c.gain=-1.;assert!(apply_chorus1_leadin_kick(&mut b,60.,&c,&s).is_err());assert_eq!(b,before)}
#[test]fn leadin_composes_with_joint_mini_route(){
 use crate::choreography_chorus1::{apply_chorus1_joint,Chorus1Gains,Chorus1SourceTrace};use crate::choreography_chorus1_kick_zoom::KickZoom;
 let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/chorus1-leadin-kick-inputs.json")).unwrap();let trace:Chorus1SourceTrace=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-chorus1-source-trace.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();let bands:Vec<[f64;3]>=(0..original.len()).map(|i|[0.4+0.1*(i as f64*0.03).sin(),0.2,0.4]).collect();
 let lead=Kick{gain:0.48,reference_gain:0.24,interpolation:Interpolation::Linear,keyframes:vec![]};let mini=KickZoom{gain:0.09,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![]};let mut gains=Chorus1Gains::default();gains.approach_low*=2.;gains.mini_low*=2.;let mut a=original.clone();let mut b=original.clone();
 apply_chorus1_leadin_kick(&mut a,60.,&lead,&s).unwrap();apply_chorus1_joint(&mut a,&bands,&trace,&trace.reference_sha256,&trace.bands_sha256,gains,&mini).unwrap();apply_chorus1_joint(&mut b,&bands,&trace,&trace.reference_sha256,&trace.bands_sha256,gains,&mini).unwrap();apply_chorus1_leadin_kick(&mut b,60.,&lead,&s).unwrap();assert_eq!(a,b);assert!((a[9350][4]-original[9350][4]).abs()<1e-10);assert_eq!(a[9351][4],b[9351][4]);
}
}
