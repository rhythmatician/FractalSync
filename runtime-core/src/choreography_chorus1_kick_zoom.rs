//! Original moving-mini kick zoom, before its later whole-camera retime.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
const REFERENCE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KickZoom {pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)]
pub struct Source {pub fps:f64,pub reference_sha256:String,pub settled:Settled}
#[derive(Debug,Deserialize)]
pub struct Settled {pub first_frame:usize,pub baseline_zoom:Vec<f64>,pub tracking_scale_factor:Vec<f64>,pub kick_attack:Vec<f64>}
fn ease(x:f64)->f64 {let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}

/// Caller verifies score/source bytes and rejects concurrent seed/zoom edits
/// until their nonlinear tracking and whole-frame retiming are recomputed.
pub fn apply_chorus1_kick_zoom(frames:&mut [[f64;10]],fps:f64,c:&KickZoom,s:&Source)->Result<(), &'static str>{
 let v=&s.settled;
 if fps!=60.0||frames.len()!=33856||s.fps!=fps||s.reference_sha256!=REFERENCE||v.first_frame!=9351||v.baseline_zoom.len()!=669||v.tracking_scale_factor.len()!=669||v.kick_attack.len()!=669||v.baseline_zoom.iter().chain(&v.tracking_scale_factor).chain(&v.kick_attack).any(|x|!x.is_finite()||*x<0.0)||c.reference_gain!=0.045||!c.gain.is_finite()||c.gain<0.0||c.keyframes.iter().any(|k|k.value<0.0){return Err("Invalid Chorus 1 kick zoom source or gain")}
 validate(&c.keyframes)?;if c.keyframes.is_empty()&&c.gain==0.045{return Ok(())}
 let mut delta=vec![0.0;33856];for j in 0..669{let i=v.first_frame+j;let t=i as f64/fps;let w=ease((t-155.84)/0.8)*(1.0-ease((t-166.2)/0.8));delta[i]=v.baseline_zoom[j]*v.tracking_scale_factor[j]*v.kick_attack[j]*w*(sample(&c.keyframes,c.interpolation,c.gain,t)-0.045)}
 let first=9351;let end=10248;let mut values=Vec::with_capacity(end-first);
 for i in first..end {let t=i as f64/fps;let clock=if t>=166.2 {t-ease((t-166.2)/4.6)} else {t};let x=clock*fps;let j=x.floor() as usize;let u=x-j as f64;let change=delta[j]*(1.0-u)+delta[j+1]*u;let z=frames[i][4]+change;if !z.is_finite()||z<=0.0||((frames[i][9]-frames[i-1][9]).abs()>1e-9&&z<2.5&&z+1e-12<frames[i][4].min(2.5)){return Err("Chorus 1 kick zoom worsens a rotation constraint")};values.push(z)}
 for (f,z) in frames[first..end].iter_mut().zip(values){f[4]=z}Ok(())
}

#[cfg(test)]mod tests {use super::*;use serde_json::Value;
#[test]fn source_replays_and_gain_edits_retime(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/chorus1-camera-components.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();
 for j in 0..s.settled.baseline_zoom.len(){let i=9351+j;let t=i as f64/60.0;if t>=166.2{break}let w=ease((t-155.84)/0.8)*(1.0-ease((t-166.2)/0.8));let z=s.settled.baseline_zoom[j]*s.settled.tracking_scale_factor[j]*(1.0+0.045*s.settled.kick_attack[j]*w);assert!((z-original[i][4]).abs()<1e-10,"frame {i}")}
 let mut c=KickZoom{gain:0.045,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![]};let mut a=original.clone();apply_chorus1_kick_zoom(&mut a,60.,&c,&s).unwrap();assert_eq!(a,original);c.gain=0.09;apply_chorus1_kick_zoom(&mut a,60.,&c,&s).unwrap();assert!((9351..10248).any(|i|(a[i][4]-original[i][4]).abs()>1e-5));assert!((10020..10248).any(|i|(a[i][4]-original[i][4]).abs()>1e-10));assert_eq!(a[9350],original[9350]);assert_eq!(a[10248],original[10248]);
 let mut b=original.clone();c.keyframes=vec![Keyframe{time:155.,value:0.09},Keyframe{time:171.,value:0.09}];apply_chorus1_kick_zoom(&mut b,60.,&c,&s).unwrap();assert_eq!(a,b);let saved=b.clone();c.gain=-1.;assert!(apply_chorus1_kick_zoom(&mut b,60.,&c,&s).is_err());assert_eq!(b,saved);
}}
