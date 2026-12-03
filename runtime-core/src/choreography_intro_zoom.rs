//! Source-bound intro zoom with an explicit C2 return to the recorded camera.
use serde::{Deserialize,Serialize};
use crate::choreography::Keyframe;

#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct IntroZoom {pub keyframes:Vec<Keyframe>,pub reference_keyframes:Vec<Keyframe>,pub handoff_seconds:f64}
fn ease(u:f64)->f64 {let x=u.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn sample(keys:&[Keyframe],t:f64)->f64 {let r=keys.partition_point(|k|k.time<=t);if r==0{return keys[0].value}if r==keys.len(){return keys[r-1].value}let a=&keys[r-1];let b=&keys[r];a.value+(b.value-a.value)*ease((t-a.time)/(b.time-a.time))}
fn delta(c:&IntroZoom,t:f64)->f64 {let start=c.keyframes[0].time;let end=c.keyframes.last().unwrap().time;if t<start {0.0} else if t>=end {(c.keyframes.last().unwrap().value-c.reference_keyframes.last().unwrap().value)*(1.0-ease((t-end)/c.handoff_seconds))} else {sample(&c.keyframes,t)-sample(&c.reference_keyframes,t)}}
/// Add only the editable difference. The source curve and every other score
/// channel stay unchanged by default; validation is atomic.
pub fn apply_intro_zoom(frames:&mut [[f64;10]],fps:f64,c:&IntroZoom)->Result<(),&'static str>{
 let a=&c.keyframes;let b=&c.reference_keyframes;let valid=|v:&Vec<Keyframe>|v.len()>=2&&v.iter().all(|k|k.time.is_finite()&&k.value.is_finite())&&v.windows(2).all(|w|w[0].time<w[1].time);
 if !fps.is_finite()||fps<=0.0||!valid(a)||!valid(b)||b.len()!=2||a[0].time!=0.0||a[0].time!=b[0].time||a.last().unwrap().time!=b[1].time||!c.handoff_seconds.is_finite()||c.handoff_seconds<=0.0||a.last().unwrap().time+c.handoff_seconds>frames.len() as f64/fps{return Err("Invalid intro zoom curve or handoff")}
 if a.iter().zip(b).all(|(x,y)|x.time==y.time&&x.value==y.value)&&a.len()==b.len(){return Ok(())}
 let end=((a.last().unwrap().time+c.handoff_seconds)*fps).ceil() as usize;let values:Vec<_>=(0..end).map(|i|frames[i][4]+delta(c,i as f64/fps)).collect();
 if values.iter().any(|v|!v.is_finite()||*v<=0.0){return Err("Intro zoom edit produced invalid zoom")}
 for (row,v) in frames[..end].iter_mut().zip(values){row[4]=v}Ok(())
}
#[cfg(test)] mod tests {
 use super::*;
 #[test] fn endpoint_and_interior_edits_rejoin_c2(){
  let k=|time,value|Keyframe{time,value};let reference=vec![k(0.,0.72),k(30.,0.82)];let mut c=IntroZoom{keyframes:reference.clone(),reference_keyframes:reference,handoff_seconds:1.};
  let mut frames=vec![[1.;10];2000];let original=frames.clone();apply_intro_zoom(&mut frames,60.,&c).unwrap();assert_eq!(frames,original);
  c.keyframes[0].value+=0.02;c.keyframes[1].value-=0.03;c.keyframes.insert(1,k(15.,0.79));let eps=1e-4;
  for t in [15.,30.,31.] {let l=delta(&c,t-eps);let m=delta(&c,t);let r=delta(&c,t+eps);let ll=delta(&c,t-2.*eps);let rr=delta(&c,t+2.*eps);assert!(((m-l)/eps-(r-m)/eps).abs()<0.002);assert!(((m-2.*l+ll)/(eps*eps)-(rr-2.*r+m)/(eps*eps)).abs()<0.02)}
  apply_intro_zoom(&mut frames,60.,&c).unwrap();assert_ne!(frames[900][4],original[900][4]);assert_eq!(frames[900][7],original[900][7]);assert_eq!(frames[1860],original[1860]);
 }
}
