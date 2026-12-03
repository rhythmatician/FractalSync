//! Source-bound fixed Swing camera target and its coupled arrival envelopes.
use serde::{Deserialize,Serialize};
use crate::choreography::Keyframe;

#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CenterEnvelope {pub keyframes:Vec<Keyframe>,pub reference_keyframes:Vec<Keyframe>}
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct SwingCenter {pub target:[f64;2],pub reference_target:[f64;2],pub entry:CenterEnvelope,pub aim:CenterEnvelope,pub incoming_seconds:f64,pub return_start:f64,pub return_end:f64}
fn ease(u:f64)->f64 {let x=u.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn sample(keys:&[Keyframe],t:f64)->f64 {let r=keys.partition_point(|k|k.time<=t);if r==0{return keys[0].value}if r==keys.len(){return keys[r-1].value}let a=&keys[r-1];let b=&keys[r];a.value+(b.value-a.value)*ease((t-a.time)/(b.time-a.time))}
fn edited(e:&CenterEnvelope,incoming:f64,t:f64)->f64 {let a=&e.keyframes;let b=&e.reference_keyframes;if t<a[0].time {b[0].value+(a[0].value-b[0].value)*ease((t-(a[0].time-incoming))/incoming)}else{sample(a,t)}}
fn valid(e:&CenterEnvelope)->bool {let a=&e.keyframes;let b=&e.reference_keyframes;let ordered=|k:&Vec<Keyframe>|k.len()>=2&&k.iter().all(|n|n.time.is_finite()&&n.value.is_finite())&&k.windows(2).all(|w|w[0].time<w[1].time);ordered(a)&&ordered(b)&&b.len()==2&&a[0].time==b[0].time&&a.last().unwrap().time==b[1].time}
fn equal(a:&[Keyframe],b:&[Keyframe])->bool {a.len()==b.len()&&a.iter().zip(b).all(|(x,y)|x.time==y.time&&x.value==y.value)}
fn difference(c:&SwingCenter,t:f64)->[f64;2] {
 let edited_amount=edited(&c.entry,c.incoming_seconds,t)*edited(&c.aim,c.incoming_seconds,t);
 let baseline=sample(&c.entry.reference_keyframes,t)*sample(&c.aim.reference_keyframes,t);
 let gate=1.0-ease((t-c.return_start)/(c.return_end-c.return_start));
 [gate*(c.target[0]*edited_amount-c.reference_target[0]*baseline),gate*(c.target[1]*edited_amount-c.reference_target[1]*baseline)]
}
/// Apply a coupled target/envelope edit. The caller binds source references.
pub fn apply_swing_center(frames:&mut [[f64;10]],fps:f64,c:&SwingCenter)->Result<(),&'static str>{
 if !fps.is_finite()||fps<=0.0||!valid(&c.entry)||!valid(&c.aim)||!c.target.iter().chain(&c.reference_target).all(|x|x.is_finite())||!c.incoming_seconds.is_finite()||c.incoming_seconds<=0.0||!c.return_start.is_finite()||!c.return_end.is_finite()||c.return_start>=c.return_end||c.return_start<c.entry.keyframes.last().unwrap().time.max(c.aim.keyframes.last().unwrap().time)||c.entry.keyframes[0].time.min(c.aim.keyframes[0].time)<c.incoming_seconds||c.return_end>frames.len() as f64/fps{return Err("Invalid Swing center curves or handoffs")}
 if c.target==c.reference_target&&equal(&c.entry.keyframes,&c.entry.reference_keyframes)&&equal(&c.aim.keyframes,&c.aim.reference_keyframes){return Ok(())}
 let first=((c.entry.keyframes[0].time.min(c.aim.keyframes[0].time)-c.incoming_seconds)*fps).ceil() as usize;let last=(c.return_end*fps).ceil() as usize;
 let values:Vec<_>=(first..last).map(|i|{let d=difference(c,i as f64/fps);[frames[i][2]+d[0],frames[i][3]+d[1]]}).collect();
 if values.iter().flatten().any(|v|!v.is_finite()){return Err("Swing center edit exceeds numeric range")}
 for (row,value) in frames[first..last].iter_mut().zip(values){row[2]=value[0];row[3]=value[1]}Ok(())
}
#[cfg(test)] mod tests {
 use super::*;
 #[test]fn coupled_target_and_endpoint_changes_have_c2_handoffs(){
  let k=|time,value|Keyframe{time,value};let envelope=|start,end|CenterEnvelope{keyframes:vec![k(start,0.),k(end,1.)],reference_keyframes:vec![k(start,0.),k(end,1.)]};
  let mut c=SwingCenter{target:[-0.7,-0.2],reference_target:[-0.7,-0.2],entry:envelope(2.,3.),aim:envelope(2.5,4.),incoming_seconds:1.,return_start:5.,return_end:6.};
  let mut frames=vec![[1.;10];420];let original=frames.clone();apply_swing_center(&mut frames,60.,&c).unwrap();assert_eq!(frames,original);
  c.target[0]-=0.1;c.entry.keyframes[0].value=0.2;c.aim.keyframes[1].value=1.1;let h=1e-4;
  for t in [1.,1.5,2.,2.5,3.,4.,5.,6.] {let l=difference(&c,t-h)[0];let m=difference(&c,t)[0];let r=difference(&c,t+h)[0];let ll=difference(&c,t-2.*h)[0];let rr=difference(&c,t+2.*h)[0];
   assert!(((m-l)/h-(r-m)/h).abs()<0.002,"C1 at {t}");assert!(((m-2.*l+ll)/(h*h)-(rr-2.*r+m)/(h*h)).abs()<0.02,"C2 at {t}");}
  apply_swing_center(&mut frames,60.,&c).unwrap();assert_ne!(frames[270][2],original[270][2]);assert_eq!(frames[270][4],original[270][4]);assert_eq!(frames[360],original[360]);
 }
}
