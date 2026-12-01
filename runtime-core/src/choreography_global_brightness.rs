//! Opt-in continuous brightness edits crossing scene markers.
//! Untouched recorded frames remain the reference; these curves provide
//! editable differences, not a replacement for the recorded audio Drive.
use serde::{Deserialize,Serialize};

#[derive(Clone,Copy,Debug,Deserialize,Serialize,PartialEq)]
#[serde(rename_all="snake_case")]
pub enum CurveKind { Quintic, QuadraticOut }
#[derive(Clone,Copy,Debug,Deserialize,Serialize,PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Node { pub time:f64, pub value:f64 }
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct GlobalBrightness {
    pub interpolation:CurveKind,
    pub keyframes:Vec<Node>,
    pub reference_keyframes:Vec<Node>,
}
fn sample(nodes:&[Node],kind:CurveKind,t:f64)->f64 {
    let i=nodes.partition_point(|n|n.time<=t);
    if i==0 {return nodes[0].value} if i==nodes.len(){return nodes[i-1].value}
    let a=nodes[i-1];let b=nodes[i];let u=(t-a.time)/(b.time-a.time);
    let w=match kind {CurveKind::Quintic=>u*u*u*(10.0+u*(-15.0+6.0*u)),CurveKind::QuadraticOut=>u*(2.0-u)};
    a.value+(b.value-a.value)*w
}
/// Apply an edit to one continuous segment. Node times and finite reference
/// bounds are verified; the caller binds the reference to the loaded score.
pub fn apply_global_brightness(frames:&mut [[f64;10]],fps:f64,curve:&GlobalBrightness)->Result<(),&'static str>{
    let a=&curve.keyframes;let b=&curve.reference_keyframes;
    let valid=|nodes:&Vec<Node>| nodes.len()>=2 && nodes.iter().all(|x|x.time.is_finite()&&x.value.is_finite())
        && nodes.windows(2).all(|w|w[0].time<w[1].time);
    if !fps.is_finite()||fps<=0.0||!valid(a)||!valid(b)||a[0].time!=b[0].time||a.last().unwrap().time!=b.last().unwrap().time
        || a[0].time<0.0 || a.last().unwrap().time>frames.len() as f64/fps {return Err("Invalid global brightness curve");}
    if a[0].value!=b[0].value || a.last().unwrap().value!=b.last().unwrap().value {
        return Err("Global brightness endpoints are locked to preserve transitions");
    }
    if a==b{return Ok(())}
    let first=(a[0].time*fps).ceil() as usize;let last=((a.last().unwrap().time*fps).ceil() as usize).min(frames.len());
    let values:Vec<_>=(first..last).map(|i|frames[i][7]+sample(a,curve.interpolation,i as f64/fps)-sample(b,curve.interpolation,i as f64/fps)).collect();
    if values.iter().any(|v|!v.is_finite()){return Err("Invalid global brightness output")}
    for (frame,value) in frames[first..last].iter_mut().zip(values){frame[7]=value} Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn unchanged_is_exact_and_quadratic_edit_is_local(){
        let mut frames=vec![[0.7;10];240];let original=frames.clone();
        let mut c=GlobalBrightness{interpolation:CurveKind::QuadraticOut,keyframes:vec![Node{time:1.,value:0.5},Node{time:3.,value:1.}],reference_keyframes:vec![Node{time:1.,value:0.5},Node{time:3.,value:1.}]};
        apply_global_brightness(&mut frames,60.,&c).unwrap();assert_eq!(frames,original);
        c.keyframes.insert(1,Node{time:2.,value:0.8});apply_global_brightness(&mut frames,60.,&c).unwrap();
        assert!((frames[120][7]-(0.7-0.075)).abs()<1e-12);assert_eq!(frames[59],original[59]);assert_eq!(frames[180],original[180]);
        let edited=frames.clone();c.keyframes[0].value=0.6;
        assert!(apply_global_brightness(&mut frames,60.,&c).is_err());assert_eq!(frames,edited);
    }
}
