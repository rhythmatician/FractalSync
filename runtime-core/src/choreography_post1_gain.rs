//! Recorded Post 1 low-band radial contribution, with historical handoffs.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Post1Gain{pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)] pub struct Source{pub fps:f64,pub first_frame:usize,pub reference_gain:f64,pub contribution:Vec<[f64;2]>}
#[derive(Debug,Deserialize)] pub struct Entry{pub fps:f64,pub first_source_frame:usize,pub incoming_low_deltas:Vec<[f64;2]>}
fn gain_at(g:&Post1Gain,t:f64)->f64{if g.keyframes.is_empty(){return g.gain}let right=g.keyframes.partition_point(|k|k.time<=t);if right==0{return g.keyframes[0].value}if right==g.keyframes.len(){return g.keyframes[right-1].value}let a=&g.keyframes[right-1];let b=&g.keyframes[right];let x=(t-a.time)/(b.time-a.time);let w=match g.interpolation{Interpolation::Linear=>x,Interpolation::Quintic=>x*x*x*(10.0+x*(-15.0+6.0*x)),Interpolation::Smooth=>x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))};a.value+(b.value-a.value)*w}
pub fn apply_post1_gain(frames:&mut [[f64;10]],fps:f64,g:Post1Gain,source:&Source,entry:&Entry)->Result<(), &'static str>{
 if fps!=60.0||source.fps!=fps||source.first_frame!=10198||source.contribution.len()!=565||source.first_frame+source.contribution.len()>frames.len()||source.reference_gain!=0.09||g.reference_gain!=0.09||!g.gain.is_finite(){return Err("Invalid Post 1 source or gain")}
 if entry.fps!=fps||entry.first_source_frame!=10139||entry.incoming_low_deltas.len()!=51||g.keyframes.iter().any(|k|!k.time.is_finite()||!k.value.is_finite()||k.time<0.0)||g.keyframes.windows(2).any(|w|w[0].time>=w[1].time){return Err("Invalid Post 1 entry source or keyframes")}
 if (g.keyframes.is_empty()&&g.gain==g.reference_gain)||(!g.keyframes.is_empty()&&g.keyframes.iter().all(|k|k.value==g.reference_gain)){return Ok(())}
 let mut edits=Vec::with_capacity(source.contribution.len());
 for (i,v) in source.contribution.iter().enumerate(){let t=(source.first_frame+i) as f64/fps;let mut delta=[0.0;2];if i<50 {
  let u=((t-166.2)/4.6).clamp(0.0,1.0);let shift=u.powi(4)*(35.0+u*(-84.0+u*(70.0-20.0*u)));let clock=(t-shift)*fps;let index=(clock.floor() as usize).saturating_sub(entry.first_source_frame);if index+1>=entry.incoming_low_deltas.len(){return Err("Post 1 retimed entry exceeds source")};let frac=clock-clock.floor();let left=(gain_at(&g,(entry.first_source_frame+index) as f64/fps)/g.reference_gain-1.0)*(1.0-frac);let right=(gain_at(&g,(entry.first_source_frame+index+1) as f64/fps)/g.reference_gain-1.0)*frac;for axis in 0..2{delta[axis]=left*entry.incoming_low_deltas[index][axis]+right*entry.incoming_low_deltas[index+1][axis]}
 }else{let scale=gain_at(&g,t)/g.reference_gain-1.0;for axis in 0..2{delta[axis]=scale*v[axis]}}
 for axis in 0..2{if !(frames[source.first_frame+i][axis]+delta[axis]).is_finite(){return Err("Post 1 gain makes seed nonfinite")}}edits.push(delta)}
 for (i,v) in edits.iter().enumerate(){for axis in 0..2{frames[source.first_frame+i][axis]+=v[axis]}}
 Ok(())
}
