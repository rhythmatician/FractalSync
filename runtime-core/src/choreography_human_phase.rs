//! Source-bound Human palette-phase slowdown with explicit C2 edit handoffs.
use serde::{Deserialize,Serialize};

#[derive(Clone,Copy,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseNode {pub time:f64,pub value:f64}
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct HumanPhase {pub keyframes:Vec<PhaseNode>,pub reference_keyframes:Vec<PhaseNode>,pub bernstein_coefficients:[f64;9],pub handoff_seconds:f64}
fn ease(u:f64)->f64 {let x=u.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn source(c:&HumanPhase,t:f64)->f64 {let start=c.reference_keyframes[0].time;let end=c.reference_keyframes[1].time;let u=(t-start)/(end-start);let mut b=c.bernstein_coefficients;for n in (1..b.len()).rev(){for i in 0..n {b[i]=b[i]*(1.0-u)+b[i+1]*u}}b[0]}
fn correction(c:&HumanPhase,t:f64)->f64 {
    let keys=&c.keyframes;let start=keys[0].time;let end=keys.last().unwrap().time;
    let v=|i:usize|keys[i].value-source(c,keys[i].time);
    if t<start{return v(0)*ease((t-(start-c.handoff_seconds))/c.handoff_seconds)}
    if t>=end{return v(keys.len()-1)*(1.0-ease((t-end)/c.handoff_seconds))}
    let r=keys.partition_point(|n|n.time<=t).clamp(1,keys.len()-1);let l=r-1;let h=keys[r].time-keys[l].time;let u=(t-keys[l].time)/h;
    let velocity=|i:usize|if i==0||i==keys.len()-1{0.0}else{(v(i+1)-v(i-1))/(keys[i+1].time-keys[i-1].time)};
    let c0=v(l);let c1=velocity(l)*h;let c2=0.0;let d=v(r)-c0-c1;let e=velocity(r)*h-c1;let f=0.0;
    let c3=10.0*d-4.0*e+0.5*f;let c4=-15.0*d+7.0*e-f;let c5=6.0*d-3.0*e+0.5*f;
    c0+u*(c1+u*(c2+u*(c3+u*(c4+u*c5))))
}
/// Apply a source-bound additive phase edit without altering other columns.
pub fn apply_human_phase(frames:&mut [[f64;10]],fps:f64,c:&HumanPhase)->Result<(),&'static str>{
    let a=&c.keyframes;let b=&c.reference_keyframes;let valid=|x:&Vec<PhaseNode>|x.len()>=2&&x.iter().all(|n|n.time.is_finite()&&n.value.is_finite())&&x.windows(2).all(|w|w[0].time<w[1].time);
    if !fps.is_finite()||fps<=0.0||!valid(a)||!valid(b)||b.len()!=2||a[0].time!=b[0].time||a.last().unwrap().time!=b[1].time||!c.bernstein_coefficients.iter().all(|x|x.is_finite())||!c.handoff_seconds.is_finite()||c.handoff_seconds<=0.0||a[0].time<c.handoff_seconds||a.last().unwrap().time+c.handoff_seconds>frames.len() as f64/fps{return Err("Invalid Human phase curve or handoff")}
    if a==b{return Ok(())}
    let first=((a[0].time-c.handoff_seconds)*fps).ceil() as usize;let last=((a.last().unwrap().time+c.handoff_seconds)*fps).ceil() as usize;
    let values:Vec<_>=(first..last).map(|i|frames[i][5]+correction(c,i as f64/fps)).collect();
    if values.iter().any(|v|!v.is_finite()){return Err("Human phase edit exceeds numeric range")}
    for (frame,value) in frames[first..last].iter_mut().zip(values){frame[5]=value}Ok(())
}
#[cfg(test)] mod tests {
 use super::*;
 #[test] fn endpoint_and_interior_edits_join_c2(){
    let reference=vec![PhaseNode{time:2.,value:1.},PhaseNode{time:4.,value:2.}];let mut c=HumanPhase{keyframes:reference.clone(),reference_keyframes:reference,bernstein_coefficients:[1.,1.125,1.25,1.375,1.5,1.625,1.75,1.875,2.],handoff_seconds:1.};
    let mut frames=vec![[1.;10];360];let original=frames.clone();apply_human_phase(&mut frames,60.,&c).unwrap();assert_eq!(frames,original);
    c.keyframes[0].value+=0.1;c.keyframes[1].value-=0.1;c.keyframes.insert(1,PhaseNode{time:3.,value:1.7});let eps=1e-4;
    for t in [1.,2.,3.,4.,5.] {let l=correction(&c,t-eps);let m=correction(&c,t);let r=correction(&c,t+eps);let ll=correction(&c,t-2.*eps);let rr=correction(&c,t+2.*eps);
        assert!(((m-l)/eps-(r-m)/eps).abs()<0.002);assert!(((m-2.*l+ll)/(eps*eps)-(rr-2.*r+m)/(eps*eps)).abs()<0.02);}
    apply_human_phase(&mut frames,60.,&c).unwrap();assert_ne!(frames[120][5],original[120][5]);assert_eq!(frames[120][7],original[120][7]);
 }
}
