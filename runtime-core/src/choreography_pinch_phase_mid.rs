//! Recorded pinch-harmonic mid-band contribution to palette phase.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinchPhaseMid{pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)] pub struct Source{pub fps:f64,pub first_frame:usize,pub low_mid:Vec<[f64;2]>}
fn smooth(v:f64)->f64 {let x=v.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
pub fn apply_pinch_phase_mid(frames:&mut [[f64;10]],fps:f64,g:PinchPhaseMid,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||s.fps!=fps||s.first_frame!=31023||s.low_mid.len()!=2833||s.first_frame+s.low_mid.len()!=frames.len()||g.reference_gain!=0.15||!g.gain.is_finite(){return Err("Invalid pinch phase source or gain")}
 if g.keyframes.iter().any(|k|!k.time.is_finite()||!k.value.is_finite()||k.time<0.0)||g.keyframes.windows(2).any(|w|w[0].time>=w[1].time){return Err("Pinch phase keyframes must be finite and strictly time-ordered")}
 if g.keyframes.is_empty()&&g.gain==g.reference_gain{return Ok(())}
 let mut deltas=Vec::with_capacity(s.low_mid.len());
 for (i,input) in s.low_mid.iter().enumerate(){let t=(s.first_frame+i) as f64/fps;let weight=if t<531.0 {smooth((t-517.05)/0.7)*smooth((t-517.05)/2.0)}else{1.0-smooth((t-531.0)/0.7)};let gain=if g.keyframes.is_empty(){g.gain}else{let right=g.keyframes.partition_point(|k|k.time<=t);if right==0{g.keyframes[0].value}else if right==g.keyframes.len(){g.keyframes[right-1].value}else{let a=&g.keyframes[right-1];let b=&g.keyframes[right];let x=(t-a.time)/(b.time-a.time);let w=match g.interpolation{Interpolation::Linear=>x,Interpolation::Quintic=>smooth(x),Interpolation::Smooth=>x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))};a.value+(b.value-a.value)*w}};let d=(gain-g.reference_gain)*input[1]*weight;if !(frames[s.first_frame+i][5]+d).is_finite(){return Err("Pinch phase gain makes phase nonfinite")}deltas.push(d)}
 for (i,d) in deltas.into_iter().enumerate(){frames[s.first_frame+i][5]+=d}Ok(())
}
