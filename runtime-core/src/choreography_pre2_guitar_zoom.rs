//! Studio guitar envelope routed to pre-chorus 2 camera zoom.
use serde::Deserialize;
use crate::choreography::{Interpolation, Keyframe};
use crate::choreography_gain_curve::{sample, validate};

const REFERENCE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS:&str="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuitarZoom {pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug, Deserialize)]
pub struct Source {pub fps:f64,pub reference_sha256:String,pub bands_sha256:String,pub prechorus2:Window}
#[derive(Debug, Deserialize)]
pub struct Window {pub first_frame:usize,pub end_frame_exclusive:usize,pub guitar_follow:Vec<f64>,pub guitar_gain:Vec<f64>,pub kick_multiplier:Vec<f64>}

/// The caller verifies source and reference bytes. The follow trace is a
/// recorded studio stem, not a live guitar detector. The independent kick
/// multiplier remains in the incoming frame throughout this operation.
pub fn apply_pre2_guitar_zoom(frames:&mut [[f64;10]],fps:f64,c:&GuitarZoom,s:&Source)->Result<(), &'static str> {
 let w=&s.prechorus2;
 if fps!=60.0 || frames.len()!=33856 || s.fps!=fps || s.reference_sha256!=REFERENCE || s.bands_sha256!=BANDS || w.first_frame!=12213 || w.end_frame_exclusive!=13862 || w.guitar_follow.len()!=1649 || w.guitar_gain.len()!=1649 || c.reference_gain!=0.21 || !c.gain.is_finite() || c.gain<0.0 || c.keyframes.iter().any(|k|k.value<0.0) || w.guitar_follow.iter().chain(&w.guitar_gain).any(|x|!x.is_finite()||*x<0.0) {return Err("Invalid Pre-chorus 2 guitar zoom source or gain")}
 validate(&c.keyframes)?;
 if c.keyframes.is_empty() && c.gain==0.21 {return Ok(())}
 let mut values=Vec::with_capacity(1649);
 for i in w.first_frame..w.end_frame_exclusive {let j=i-w.first_frame;let response=w.guitar_follow[j]*w.guitar_gain[j]/0.21;let g=sample(&c.keyframes,c.interpolation,c.gain,i as f64/fps);let z=frames[i][4]*(1.0+g*response)/(1.0+0.21*response);if !z.is_finite()||z<=0.0||((frames[i][9]-frames[i-1][9]).abs()>1e-9 && z<2.5 && z+1e-12<frames[i][4].min(2.5)){return Err("Pre-chorus 2 guitar zoom worsens a rotation constraint")};values.push(z)}
 for (frame,z) in frames[w.first_frame..w.end_frame_exclusive].iter_mut().zip(values){frame[4]=z} Ok(())
}

#[cfg(test)] mod tests { use super::*;use serde_json::Value;
 #[test] fn reference_keyed_and_handoffs() {
 let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/pre2-post2-camera.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();
 for j in 0..1649 {let z=1.35*(1.0+s.prechorus2.guitar_follow[j]*s.prechorus2.guitar_gain[j])*s.prechorus2.kick_multiplier[j]; assert!((z-original[12213+j][4]).abs()<1e-12,"frame {}",12213+j)}
 let mut c=GuitarZoom{gain:0.21,reference_gain:0.21,interpolation:Interpolation::Linear,keyframes:vec![]};let mut a=original.clone();apply_pre2_guitar_zoom(&mut a,60.,&c,&s).unwrap();assert_eq!(a,original);
 c.gain=0.42;apply_pre2_guitar_zoom(&mut a,60.,&c,&s).unwrap();assert!((12213..13862).any(|i|(a[i][4]-original[i][4]).abs()>1e-4));assert_eq!(a[12212],original[12212]);assert_eq!(a[13862],original[13862]);
 let mut b=original.clone();c.keyframes=vec![Keyframe{time:203.,value:0.42},Keyframe{time:232.,value:0.42}];apply_pre2_guitar_zoom(&mut b,60.,&c,&s).unwrap();assert_eq!(a,b);
 let prior=b.clone();c.gain=-1.;assert!(apply_pre2_guitar_zoom(&mut b,60.,&c,&s).is_err());assert_eq!(b,prior);
 }
}
