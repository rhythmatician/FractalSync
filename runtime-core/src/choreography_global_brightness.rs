//! Opt-in continuous brightness edits crossing scene markers.
//! Untouched recorded frames remain the reference; these curves provide
//! editable differences, not a replacement for the recorded audio Drive.
use serde::{Deserialize,Serialize};

#[derive(Clone,Copy,Debug,Deserialize,Serialize,PartialEq)]
#[serde(rename_all="snake_case")]
pub enum CurveKind { Quintic, QuadraticOut, Septic, Linear }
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
    let w=match kind {CurveKind::Quintic=>u*u*u*(10.0+u*(-15.0+6.0*u)),CurveKind::QuadraticOut=>u*(2.0-u),CurveKind::Septic=>u.powi(4)*(35.0+u*(-84.0+u*(70.0-20.0*u))),CurveKind::Linear=>u};
    a.value+(b.value-a.value)*w
}
// For an edited Human curve, preserve the original quadratic's two endpoint
// slopes and share each interior tangent between its adjacent cubic segments.
// This makes the edit difference C1-zero at both boundaries.
fn sample_edit(nodes:&[Node],kind:CurveKind,reference:&[Node],t:f64)->f64 {
    if !matches!(kind,CurveKind::QuadraticOut|CurveKind::Linear) || nodes.len()==2 {return sample(nodes,kind,t)}
    let right=nodes.partition_point(|n|n.time<=t);
    if right==0{return nodes[0].value} if right==nodes.len(){return nodes[right-1].value}
    let left=right-1;let a=nodes[left];let b=nodes[right];let h=b.time-a.time;let u=(t-a.time)/h;
    let reference_slope=(reference.last().unwrap().value-reference[0].value)/(reference.last().unwrap().time-reference[0].time);
    let tangent=|i:usize| if i==0 {
        if kind==CurveKind::Linear {reference_slope} else {2.0*reference_slope}
    } else if i==nodes.len()-1 {if kind==CurveKind::Linear {reference_slope} else {0.0}} else {
        (nodes[i+1].value-nodes[i-1].value)/(nodes[i+1].time-nodes[i-1].time)
    };
    (2.0*u*u*u-3.0*u*u+1.0)*a.value+(u*u*u-2.0*u*u+u)*h*tangent(left)
        +(-2.0*u*u*u+3.0*u*u)*b.value+(u*u*u-u*u)*h*tangent(right)
}
/// Apply an edit to one continuous segment. Node times and finite reference
/// bounds are verified; the caller binds the reference to the loaded score.
pub fn apply_global_brightness(frames:&mut [[f64;10]],fps:f64,curve:&GlobalBrightness)->Result<(),&'static str>{
    apply_global_curve(frames,fps,curve,7)
}

/// Apply the same source-bound difference model to a supported score column.
pub fn apply_global_curve(frames:&mut [[f64;10]],fps:f64,curve:&GlobalBrightness,column:usize)->Result<(),&'static str>{
    if !matches!(column,5|6|7|9) {return Err("Unsupported global curve parameter")}
    let a=&curve.keyframes;let b=&curve.reference_keyframes;
    let valid=|nodes:&Vec<Node>| nodes.len()>=2 && nodes.iter().all(|x|x.time.is_finite()&&x.value.is_finite())
        && nodes.windows(2).all(|w|w[0].time<w[1].time);
    if !fps.is_finite()||fps<=0.0||!valid(a)||!valid(b)||(matches!(curve.interpolation,CurveKind::QuadraticOut|CurveKind::Linear) && b.len()!=2)||a[0].time!=b[0].time||a.last().unwrap().time!=b.last().unwrap().time
        || a[0].time<0.0 || a.last().unwrap().time>frames.len() as f64/fps {return Err("Invalid global brightness curve");}
    if a[0].value!=b[0].value || a.last().unwrap().value!=b.last().unwrap().value {
        return Err("Global brightness endpoints are locked to preserve transitions");
    }
    if a==b{return Ok(())}
    let first=(a[0].time*fps).ceil() as usize;let last=((a.last().unwrap().time*fps).ceil() as usize).min(frames.len());
    let values:Vec<_>=(first..last).map(|i|frames[i][column]+sample_edit(a,curve.interpolation,b,i as f64/fps)-sample(b,curve.interpolation,i as f64/fps)).collect();
    if values.iter().any(|v|!v.is_finite()){return Err("Invalid global brightness output")}
    for (frame,value) in frames[first..last].iter_mut().zip(values){frame[column]=value} Ok(())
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
        let eps=1e-6;
        for t in [1.0,3.0] {let derivative=(sample_edit(&c.keyframes,c.interpolation,&c.reference_keyframes,t+eps)-sample_edit(&c.keyframes,c.interpolation,&c.reference_keyframes,t-eps))/(2.0*eps);
            let reference_derivative=if t==1.0 {0.5} else {0.0};
            // Outside the segment the edit's difference is zero; use one-sided
            // derivatives at the ends when comparing to its original curve.
            let inner=if t==1.0 {(sample_edit(&c.keyframes,c.interpolation,&c.reference_keyframes,t+eps)-sample_edit(&c.keyframes,c.interpolation,&c.reference_keyframes,t))/eps}
                else {(sample_edit(&c.keyframes,c.interpolation,&c.reference_keyframes,t)-sample_edit(&c.keyframes,c.interpolation,&c.reference_keyframes,t-eps))/eps};
            assert!(derivative.is_finite());assert!((inner-reference_derivative).abs()<1e-5);
        }
        let center=sample_edit(&c.keyframes,c.interpolation,&c.reference_keyframes,2.0);
        let left=(center-sample_edit(&c.keyframes,c.interpolation,&c.reference_keyframes,2.0-eps))/eps;
        let right=(sample_edit(&c.keyframes,c.interpolation,&c.reference_keyframes,2.0+eps)-center)/eps;
        assert!((left-right).abs()<1e-5);
        let edited=frames.clone();c.keyframes[0].value=0.6;
        assert!(apply_global_brightness(&mut frames,60.,&c).is_err());assert_eq!(frames,edited);
    }
    #[test] fn saturation_edits_leave_brightness_and_other_columns_alone(){
        let mut frames=vec![[0.7;10];240];let original=frames.clone();
        let reference=vec![Node{time:1.,value:0.78},Node{time:3.,value:0.}];
        let mut curve=GlobalBrightness{interpolation:CurveKind::Septic,keyframes:reference.clone(),reference_keyframes:reference};
        apply_global_curve(&mut frames,60.,&curve,6).unwrap();assert_eq!(frames,original);
        curve.keyframes.insert(1,Node{time:2.,value:0.5});apply_global_curve(&mut frames,60.,&curve,6).unwrap();
        assert_ne!(frames[120][6],original[120][6]);assert_eq!(frames[120][7],original[120][7]);
        assert_eq!(frames[59],original[59]);assert_eq!(frames[180],original[180]);
    }
    #[test] fn unwrapped_rotation_edit_preserves_endpoints_and_other_channels(){
        let mut frames=vec![[0.7;10];240];let original=frames.clone();
        let reference=vec![Node{time:1.,value:29.0},Node{time:3.,value:30.0}];
        let mut curve=GlobalBrightness{interpolation:CurveKind::Quintic,keyframes:reference.clone(),reference_keyframes:reference};
        apply_global_curve(&mut frames,60.,&curve,9).unwrap();assert_eq!(frames,original);
        curve.keyframes.insert(1,Node{time:2.,value:29.7});apply_global_curve(&mut frames,60.,&curve,9).unwrap();
        assert!((frames[120][9]-0.9).abs()<1e-12);assert_eq!(frames[120][4],original[120][4]);
        assert_eq!(frames[59],original[59]);assert_eq!(frames[180],original[180]);
    }
    #[test] fn phase_edit_keeps_source_rate_at_ends_and_shared_tangent_inside(){
        let reference=vec![Node{time:1.,value:7.},Node{time:3.,value:7.4}];
        let keys=vec![reference[0],Node{time:2.,value:7.4},reference[1]];let eps=1e-6;
        let value=|t|sample_edit(&keys,CurveKind::Linear,&reference,t);
        assert!(((value(1.+eps)-value(1.))/eps-0.2).abs()<1e-5);
        assert!(((value(3.)-value(3.-eps))/eps-0.2).abs()<1e-5);
        assert!(((value(2.)-value(2.-eps))/eps-(value(2.+eps)-value(2.))/eps).abs()<1e-5);
        let mut frames=vec![[0.7;10];240];let original=frames.clone();
        let curve=GlobalBrightness{interpolation:CurveKind::Linear,keyframes:keys,reference_keyframes:reference};
        apply_global_curve(&mut frames,60.,&curve,5).unwrap();assert_ne!(frames[120][5],original[120][5]);assert_eq!(frames[120][7],original[120][7]);
    }
}
