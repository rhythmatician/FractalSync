//! Source-bound Swing camera zoom edits, in natural-log zoom.
//! Editable endpoint changes have explicit C2 handoffs into recorded neighbors.
use serde::{Deserialize,Serialize};

#[derive(Clone,Copy,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct ZoomNode { pub time:f64, pub value:f64 }
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct SwingZoom {
    pub keyframes:Vec<ZoomNode>,pub reference_keyframes:Vec<ZoomNode>,
    pub start_velocity:f64,pub start_acceleration:f64,pub end_velocity:f64,pub end_acceleration:f64,
    pub handoff_seconds:f64,
}
fn quintic(u:f64)->f64 {let x=u.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn hermite(a:ZoomNode,b:ZoomNode,va:f64,aa:f64,vb:f64,ab:f64,t:f64)->f64{
    let h=b.time-a.time;let u=(t-a.time)/h;
    let c0=a.value;let c1=va*h;let c2=aa*h*h/2.0;
    let d=b.value-c0-c1-c2;let e=vb*h-c1-2.0*c2;let f=ab*h*h-2.0*c2;
    let c3=10.0*d-4.0*e+0.5*f;let c4=-15.0*d+7.0*e-f;let c5=6.0*d-3.0*e+0.5*f;
    c0+u*(c1+u*(c2+u*(c3+u*(c4+u*c5))))
}
fn evaluate(keys:&[ZoomNode],curve:&SwingZoom,t:f64)->f64 {
    let r=keys.partition_point(|n|n.time<=t).clamp(1,keys.len()-1);let l=r-1;
    let derivative=|i:usize|if i==0 {(curve.start_velocity,curve.start_acceleration)} else if i==keys.len()-1 {(curve.end_velocity,curve.end_acceleration)} else {((keys[i+1].value-keys[i-1].value)/(keys[i+1].time-keys[i-1].time),0.0)};
    let (va,aa)=derivative(l);let (vb,ab)=derivative(r);hermite(keys[l],keys[r],va,aa,vb,ab,t)
}
fn delta(curve:&SwingZoom,t:f64)->f64{
    let a=&curve.keyframes;let b=&curve.reference_keyframes;let start=a[0].time;let end=a.last().unwrap().time;
    if t<start { (a[0].value-b[0].value)*quintic((t-(start-curve.handoff_seconds))/curve.handoff_seconds) }
    else if t>=end {(a.last().unwrap().value-b.last().unwrap().value)*(1.0-quintic((t-end)/curve.handoff_seconds))}
    else {evaluate(a,curve,t)-evaluate(b,curve,t)}
}
/// Apply relative to the legacy zoom; preserve its bit pattern when unchanged.
/// `approved` supplies the historical zoom/rotation gate for new-violation checks.
pub fn apply_swing_zoom(frames:&mut [[f64;10]],approved:&[[f64;10]],fps:f64,curve:&SwingZoom)->Result<(),&'static str>{
    let a=&curve.keyframes;let b=&curve.reference_keyframes;let valid=|nodes:&Vec<ZoomNode>|nodes.len()>=2&&nodes.iter().all(|n|n.time.is_finite()&&n.value.is_finite())&&nodes.windows(2).all(|n|n[0].time<n[1].time);
    if !fps.is_finite()||fps<=0.0||frames.len()!=approved.len()||!valid(a)||!valid(b)||b.len()!=2||a[0].time!=b[0].time||a.last().unwrap().time!=b.last().unwrap().time
        || ![curve.start_velocity,curve.start_acceleration,curve.end_velocity,curve.end_acceleration,curve.handoff_seconds].iter().all(|x|x.is_finite())||curve.handoff_seconds<=0.0
        || a[0].time<curve.handoff_seconds||a.last().unwrap().time+curve.handoff_seconds>frames.len() as f64/fps {return Err("Invalid Swing zoom curve or handoff")}
    if a==b{return Ok(())}
    let first=((a[0].time-curve.handoff_seconds)*fps).ceil() as usize;let last=(((a.last().unwrap().time+curve.handoff_seconds)*fps).ceil() as usize).min(frames.len());
    let mut values=Vec::with_capacity(last-first);
    for i in first..last {let value=frames[i][4]*delta(curve,i as f64/fps).exp();
        if !value.is_finite()||value<=0.0{return Err("Swing zoom edit produced invalid zoom")}
        let rotates=i>0&&(frames[i][9]-frames[i-1][9]).abs()>1e-10;
        if rotates&&approved[i][4]>=2.5&&value<2.5{return Err("Swing zoom edit would introduce rotation below 2.5x")}
        values.push(value);
    }
    for (row,value) in frames[first..last].iter_mut().zip(values){row[4]=value}Ok(())
}
#[cfg(test)] mod tests {
 use super::*;
 #[test] fn endpoint_edits_and_interior_are_c2_and_default_is_exact(){
    let reference=vec![ZoomNode{time:2.,value:0.2},ZoomNode{time:4.,value:1.}];
    let mut c=SwingZoom{keyframes:reference.clone(),reference_keyframes:reference,start_velocity:0.1,start_acceleration:0.03,end_velocity:0.2,end_acceleration:0.04,handoff_seconds:1.};
    let mut frames=vec![[1.;10];360];let original=frames.clone();apply_swing_zoom(&mut frames,&original,60.,&c).unwrap();assert_eq!(frames,original);
    c.keyframes[0].value+=0.1;c.keyframes[1].value-=0.1;c.keyframes.insert(1,ZoomNode{time:3.,value:0.8});
    let eps=1e-4;for t in [1.,2.,3.,4.,5.] {let l=delta(&c,t-eps);let m=delta(&c,t);let r=delta(&c,t+eps);assert!(((m-l)/eps-(r-m)/eps).abs()<0.002, "C1 at {t}");
      let ll=delta(&c,t-2.*eps);let rr=delta(&c,t+2.*eps);let dl=(m-2.*l+ll)/(eps*eps);let dr=(rr-2.*r+m)/(eps*eps);assert!((dl-dr).abs()<0.02,"C2 at {t}: {dl} {dr}");}
    apply_swing_zoom(&mut frames,&original,60.,&c).unwrap();assert_eq!(frames[59],original[59]);assert_eq!(frames[300],original[300]);assert_ne!(frames[120][4],original[120][4]);
 }
}
