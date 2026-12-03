//! Source-bound Human gradient width for rehearsal presentation.
//! Output is a sampled positive shader `ncycle` stream, not a score channel.
use serde::{Deserialize,Serialize};
use crate::choreography::Keyframe;

#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct GradientWidth {pub keyframes:Vec<Keyframe>,pub reference_keyframes:Vec<Keyframe>,pub handoff_seconds:f64}
#[derive(Clone,Debug,Serialize)]
pub struct GradientWidthStream {pub start_seconds:f64,pub sample_rate_hz:u32,pub values:Vec<f64>}
fn ease5(u:f64)->f64 {let x=u.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn ease7(u:f64)->f64 {let x=u.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}
fn sample(k:&[Keyframe],t:f64)->f64 {let r=k.partition_point(|n|n.time<=t);if r==0{return k[0].value}if r==k.len(){return k[r-1].value}let a=&k[r-1];let b=&k[r];a.value+(b.value-a.value)*ease7((t-a.time)/(b.time-a.time))}
/// Return no stream for an unchanged source, so the original continuous page
/// formula remains untouched. Edited output uses a 240 Hz presentation clock.
pub fn gradient_width_stream(duration:f64,c:&GradientWidth)->Result<Option<GradientWidthStream>,&'static str>{
 let a=&c.keyframes;let b=&c.reference_keyframes;let valid=|k:&Vec<Keyframe>|k.len()>=2&&k.iter().all(|n|n.time.is_finite()&&n.value.is_finite()&&n.value>0.0)&&k.windows(2).all(|w|w[0].time<w[1].time);
 if !duration.is_finite()||duration<=0.0||!valid(a)||!valid(b)||b.len()!=4||a[0].time!=b[0].time||a.last().unwrap().time!=b.last().unwrap().time||!c.handoff_seconds.is_finite()||c.handoff_seconds<=0.0||a[0].time<c.handoff_seconds||a.last().unwrap().time+c.handoff_seconds>duration{return Err("Invalid gradient width curve or handoff")}
 if a.len()==b.len()&&a.iter().zip(b).all(|(x,y)|x.time==y.time&&x.value==y.value){return Ok(None)}
 const RATE:u32=240;let start=a[0].time-c.handoff_seconds;let end=a.last().unwrap().time+c.handoff_seconds;let count=((end-start)*RATE as f64).round() as usize+1;
 let values=(0..count).map(|i|{let t=start+i as f64/RATE as f64;let original=sample(b,t);let change=sample(a,t)-original;
  let gate=if t<a[0].time{ease5((t-start)/c.handoff_seconds)}else if t>a.last().unwrap().time{1.0-ease5((t-a.last().unwrap().time)/c.handoff_seconds)}else{1.0};original+gate*change}).collect::<Vec<_>>();
 if values.iter().any(|v|!v.is_finite()||*v<=0.0||*v>f32::MAX as f64){return Err("Gradient width must remain positive and renderable")}
 Ok(Some(GradientWidthStream{start_seconds:start,sample_rate_hz:RATE,values}))
}
#[cfg(test)] mod tests {
 use super::*;
 #[test]fn unchanged_is_empty_and_edits_return_to_reference(){
  let k=|time,value|Keyframe{time,value};let reference=vec![k(2.,32.),k(3.,288.),k(4.,288.),k(5.,32.)];let mut c=GradientWidth{keyframes:reference.clone(),reference_keyframes:reference,handoff_seconds:1.};
  assert!(gradient_width_stream(10.,&c).unwrap().is_none());c.keyframes[1].value=200.;let stream=gradient_width_stream(10.,&c).unwrap().unwrap();assert_eq!(stream.start_seconds,1.);assert_eq!(stream.values[0],32.);assert_eq!(*stream.values.last().unwrap(),32.);assert_eq!(stream.values[480],200.);
 }
}
