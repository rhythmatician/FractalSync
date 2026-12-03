//! Song-wide, explicitly additive brightness automation.
//!
//! This layer does not flatten or reinterpret legacy scene bases, reference
//! subtraction, audio Drive, gaps, or special cases. Its first and last
//! values hold to the song edges; an empty lane is neutral.
use serde::{Deserialize,Serialize};
use std::collections::HashSet;

#[derive(Clone,Copy,Debug,Deserialize,Serialize)]
#[serde(rename_all="snake_case")]
pub enum OffsetInterpolation { Linear, Quintic, Smooth }
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct OffsetKeyframe { pub id:String, pub time:f64, pub value:f64 }
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct BrightnessOffset { pub interpolation:OffsetInterpolation, pub keyframes:Vec<OffsetKeyframe> }

/// Add the continuous offset after legacy evaluation. Validate the entire
/// document before touching frames; no-op ticks retain their original bits.
pub fn apply_brightness_offset(frames:&mut [[f64;10]],fps:f64,lane:&BrightnessOffset)->Result<(),&'static str>{
    if !fps.is_finite() || fps<=0.0 {return Err("Invalid brightness offset clock")}
    let duration=frames.len() as f64/fps;let mut ids=HashSet::new();
    for (i,node) in lane.keyframes.iter().enumerate(){
        if node.id.trim().is_empty() || !ids.insert(&node.id) || !node.time.is_finite() || !node.value.is_finite()
            || node.time<0.0 || node.time>duration || (i>0 && lane.keyframes[i-1].time>=node.time) {
            return Err("Brightness offset nodes need unique IDs, finite values and ordered times within the song");
        }
    }
    if lane.keyframes.is_empty(){return Ok(())}
    let sample=|time:f64|{
        let right=lane.keyframes.partition_point(|node|node.time<=time);
        if right==0 {return lane.keyframes[0].value}
        if right==lane.keyframes.len(){return lane.keyframes[right-1].value}
        let a=&lane.keyframes[right-1];let b=&lane.keyframes[right];let u=(time-a.time)/(b.time-a.time);
        let w=match lane.interpolation {OffsetInterpolation::Linear=>u,OffsetInterpolation::Quintic=>u*u*u*(10.0+u*(-15.0+6.0*u)),OffsetInterpolation::Smooth=>u.powi(4)*(35.0+u*(-84.0+u*(70.0-20.0*u)))};
        a.value+(b.value-a.value)*w
    };
    let edits:Vec<f64>=(0..frames.len()).map(|i|sample(i as f64/fps)).collect();
    if edits.iter().zip(frames.iter()).any(|(v,f)| !v.is_finite() || !(f[7]+v).is_finite()) {return Err("Brightness offset exceeds numeric range")}
    for (frame,offset) in frames.iter_mut().zip(edits){if offset!=0.0 {frame[7]+=offset}}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(id:&str,time:f64,value:f64)->OffsetKeyframe{OffsetKeyframe{id:id.into(),time,value}}
    #[test] fn offsets_interpolate_across_cue_times_and_hold_at_song_edges(){
        let mut frames=vec![[0.5;10];10];let lane=BrightnessOffset{interpolation:OffsetInterpolation::Linear,keyframes:vec![key("a",2.,-0.2),key("b",6.,0.2)]};
        apply_brightness_offset(&mut frames,1.,&lane).unwrap();
        assert!((frames[0][7]-0.3).abs()<1e-12);assert!((frames[4][7]-0.5).abs()<1e-12);assert!((frames[9][7]-0.7).abs()<1e-12);
        for f in frames {assert_eq!(f[6],0.5)}
    }
    #[test] fn neutral_and_invalid_are_atomic(){
        let mut frames=vec![[0.5;10];4];let original=frames.clone();
        let mut lane=BrightnessOffset{interpolation:OffsetInterpolation::Linear,keyframes:vec![]};
        apply_brightness_offset(&mut frames,1.,&lane).unwrap();assert_eq!(frames,original);
        lane.keyframes=vec![key("same",1.,0.1),key("same",2.,0.2)];
        assert!(apply_brightness_offset(&mut frames,1.,&lane).is_err());assert_eq!(frames,original);
    }
}
