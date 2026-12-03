//! Original instrumental chorus camera push, in linear zoom units.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};

#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InstrumentalZoom {pub peak:f64,pub reference_peak:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)]
pub struct Source {pub fps:f64,pub reference_sha256:String,pub crash_seconds:f64}
const REFERENCE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
fn smooth(x:f64)->f64 {let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn push(t:f64)->f64 {let crash=4426.0/60.0;let bar=9.0*0.705881/2.0;smooth((t-crash)/bar)*smooth((98.85-t)/0.85)}

/// Caller authenticates the score and source bytes and guards other edits to
/// the same camera channels. Endpoints retain the original smooth handoff.
pub fn apply_instrumental_zoom(frames:&mut [[f64;10]],fps:f64,c:&InstrumentalZoom,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||frames.len()!=33856||s.fps!=fps||s.reference_sha256!=REFERENCE||s.crash_seconds!=4426.0/60.0||c.reference_peak!=1.72||!c.peak.is_finite()||c.peak<=0.0||c.keyframes.iter().any(|k|k.value<=0.0){return Err("Invalid instrumental chorus zoom source or target")}
 validate(&c.keyframes)?;if c.keyframes.is_empty()&&c.peak==1.72{return Ok(())}
 let first=4426;let end=5931;let mut values=Vec::with_capacity(end-first);
 for i in first..end {let t=i as f64/fps;let target=sample(&c.keyframes,c.interpolation,c.peak,t);let z=frames[i][4]*(target/1.72).powf(push(t));if !z.is_finite()||z<=0.0||((frames[i][9]-frames[i-1][9]).abs()>1e-9&&z<2.5&&z+1e-12<frames[i][4].min(2.5)){return Err("Instrumental chorus zoom worsens a rotation constraint")};values.push(z)}
 for (f,z) in frames[first..end].iter_mut().zip(values){f[4]=z}Ok(())
}

#[cfg(test)] mod tests {use super::*;use serde_json::Value;
 #[test] fn source_curve_and_keyed_handoffs(){let source:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/opening-camera-components.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();for i in 4426..5931{let expected=1.35*(1.72_f64/1.35).powf(push(i as f64/60.0));assert!((expected-original[i][4]).abs()<1e-12,"frame {i}")}
 let mut c=InstrumentalZoom{peak:1.72,reference_peak:1.72,interpolation:Interpolation::Linear,keyframes:vec![]};let mut a=original.clone();apply_instrumental_zoom(&mut a,60.,&c,&source).unwrap();assert_eq!(a,original);c.peak=2.0;apply_instrumental_zoom(&mut a,60.,&c,&source).unwrap();assert!((a[80*60][4]-2.0).abs()<1e-10);assert_eq!(a[4426],original[4426]);assert_eq!(a[5931],original[5931]);
 let mut b=original.clone();c.keyframes=vec![Keyframe{time:73.,value:2.0},Keyframe{time:99.,value:2.0}];apply_instrumental_zoom(&mut b,60.,&c,&source).unwrap();assert_eq!(a,b);let saved=b.clone();c.peak=0.0;assert!(apply_instrumental_zoom(&mut b,60.,&c,&source).is_err());assert_eq!(b,saved);
 }}
