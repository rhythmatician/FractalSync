//! Original intro orbit angle, braking to the guitar-swell landing.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
use crate::choreography_intro_radial::IntroRadial;
const SCORE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS:&str="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";
#[derive(Clone,Debug,Deserialize)]#[serde(deny_unknown_fields)]
pub struct Angle {pub start_angle:f64,pub reference_start_angle:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)]pub struct OrbitSource {pub fps:f64,pub reference_sha256:String,pub bands_sha256:String,pub crash_frame:usize,pub first_frame:usize,pub end_frame_exclusive:usize,pub low:Vec<f64>}
#[derive(Debug,Deserialize)]pub struct SwellSource {pub fps:f64,pub reference_sha256:String,pub bands_sha256:String,pub first_frame:usize,pub end_frame_exclusive:usize,pub samples:Vec<SwellSample>}
#[derive(Debug,Deserialize)]pub struct SwellSample {pub low:f64}
fn s7(x:f64)->f64{let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}
fn position(t:f64,low:f64,angle0:f64,gain:f64)->[f64;2]{
 let swell=4426.0/60.0-0.62;let arrival=swell+0.24;let brake=arrival-1.20;
 if t>=arrival{return [-1.7,0.0]}
 let u=((t-brake)/1.20).clamp(0.0,1.0);let orbital=if t<brake{t}else{brake+1.20*(u+u.powi(4)*(15.0+u*(-39.0+u*(34.0-10.0*u))))};
 let angle=angle0+(std::f64::consts::PI-angle0)*orbital/arrival;let approach=s7((t-(swell-0.28))/0.52);let radius=1.88+gain*low/1.5;let r=radius+(1.7-radius)*approach;let clearance=0.06*s7(t-swell+2.2)*(1.0-s7((t-swell+0.12)/0.36));[r*angle.cos(),r*angle.sin()+clearance]
}
/// Caller verifies source bytes and guards overlapping c/radial edits. The
/// band trace and fixed crash time describe the recorded studio performance.
pub fn apply_intro_angle(frames:&mut [[f64;10]],fps:f64,c:&Angle,o:&OrbitSource,s:&SwellSource)->Result<(), &'static str>{
 let radial=IntroRadial{gain:0.19,reference_gain:0.19,interpolation:Interpolation::Linear,keyframes:vec![]};
 apply_intro_joint(frames,fps,c,&radial,o,s)
}

/// Evaluate angle and audio-driven radius together in the original orbit.
pub fn apply_intro_joint(frames:&mut [[f64;10]],fps:f64,c:&Angle,radial:&IntroRadial,o:&OrbitSource,s:&SwellSource)->Result<(), &'static str>{
 let valid=|x:f64|x.is_finite()&&x>0.0&&x<std::f64::consts::PI;
 if fps!=60.0||frames.len()!=33856||o.fps!=fps||s.fps!=fps||o.reference_sha256!=SCORE||s.reference_sha256!=SCORE||o.bands_sha256!=BANDS||s.bands_sha256!=BANDS||o.crash_frame!=4426||o.first_frame!=0||o.end_frame_exclusive!=4389||o.low.len()!=4389||s.first_frame!=4389||s.end_frame_exclusive!=4405||s.samples.len()!=16||o.low.iter().chain(s.samples.iter().map(|x|&x.low)).any(|x|!x.is_finite()||*x<0.0)||c.reference_start_angle!=1.06||!valid(c.start_angle)||c.keyframes.iter().any(|k|!valid(k.value)){return Err("Invalid intro angle source or control")}
 if radial.reference_gain!=0.19||!radial.gain.is_finite(){return Err("Invalid intro radial gain")}
 validate(&c.keyframes)?;validate(&radial.keyframes)?;if c.keyframes.is_empty()&&c.start_angle==1.06&&radial.keyframes.is_empty()&&radial.gain==0.19{return Ok(())}
 let mut values=Vec::with_capacity(4405);for i in 0..4405{let t=i as f64/fps;let low=if i<4389{o.low[i]}else{s.samples[i-4389].low};let gain=sample(&radial.keyframes,radial.interpolation,radial.gain,t);if 1.88+gain*low/1.5<=0.0{return Err("Intro radial gain makes radius nonpositive")};let a=position(t,low,sample(&c.keyframes,c.interpolation,c.start_angle,t),gain);let b=position(t,low,1.06,0.19);let v=[frames[i][0]+a[0]-b[0],frames[i][1]+a[1]-b[1]];if !v.iter().all(|x|x.is_finite())|| (t<4426.0/60.0-0.62+0.24 && v[1]<0.0){return Err("Intro angle leaves the upper half-plane")};values.push(v)}
 for (f,v) in frames[..4405].iter_mut().zip(values){f[0]=v[0];f[1]=v[1]}Ok(())
}
#[cfg(test)]mod tests{use super::*;use serde_json::Value;
 #[test]fn source_and_upper_half_plane(){let o:OrbitSource=serde_json::from_str(include_str!("../../docs/research/lateralus/intro-orbit-inputs.json")).unwrap();let s:SwellSource=serde_json::from_str(include_str!("../../docs/research/lateralus/intro-swell-inputs.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();for i in 0..4405{let low=if i<4389{o.low[i]}else{s.samples[i-4389].low};let p=position(i as f64/60.,low,1.06,0.19);assert!((p[0]-original[i][0]).abs()<1e-12&&(p[1]-original[i][1]).abs()<1e-12,"frame {i}")}
 let mut c=Angle{start_angle:1.06,reference_start_angle:1.06,interpolation:Interpolation::Linear,keyframes:vec![]};let mut f=original.clone();apply_intro_angle(&mut f,60.,&c,&o,&s).unwrap();assert_eq!(f,original);c.start_angle=0.9;apply_intro_angle(&mut f,60.,&c,&o,&s).unwrap();assert_ne!(f[1000][0],original[1000][0]);assert_eq!(f[4404],original[4404]);assert_eq!(f[4405],original[4405]);let mut keyed=original.clone();c.keyframes=vec![Keyframe{time:0.,value:0.9},Keyframe{time:74.,value:0.9}];apply_intro_angle(&mut keyed,60.,&c,&o,&s).unwrap();assert_eq!(f,keyed);let saved=f.clone();c.start_angle=3.2;assert!(apply_intro_angle(&mut f,60.,&c,&o,&s).is_err());assert_eq!(f,saved);
 let radial_source:crate::choreography_intro_radial::Source=serde_json::from_str(include_str!("../../docs/research/lateralus/intro-seed-radial.json")).unwrap();let radial=IntroRadial{gain:0.38,reference_gain:0.19,interpolation:Interpolation::Linear,keyframes:vec![]};let reference_angle=Angle{start_angle:1.06,reference_start_angle:1.06,interpolation:Interpolation::Linear,keyframes:vec![]};let mut old=original.clone();let mut joint=original.clone();crate::choreography_intro_radial::apply_intro_radial(&mut old,60.,radial.clone(),&radial_source).unwrap();apply_intro_joint(&mut joint,60.,&reference_angle,&radial,&o,&s).unwrap();assert!(old.iter().zip(&joint).all(|(a,b)|(a[0]-b[0]).abs()<1e-12&&(a[1]-b[1]).abs()<1e-12));
 let edited_angle=Angle{start_angle:0.9,..reference_angle};let mut both=original.clone();apply_intro_joint(&mut both,60.,&edited_angle,&radial,&o,&s).unwrap();assert!((0..4405).any(|i|(both[i][0]-(f[i][0]+old[i][0]-original[i][0])).abs()>1e-8));assert_eq!(both[4404],original[4404]);
 }}
