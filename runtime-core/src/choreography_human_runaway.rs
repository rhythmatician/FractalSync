//! Recovered constant Human runaway amplitude; tracker is applied separately.
use num_complex::Complex64 as C;
use serde::Deserialize;

const REFERENCE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const SPLINE:&str="c7085d49cd34defdbbcb9a10c9cac31e095fba5d01b7567edc862373573d7add";
const RELEASE:&str="3f5a28d9c99bf4f88ca27423986556810365aec7ee0811754d33e57b05136604";

#[derive(Clone,Copy,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HumanRunaway {pub gain:f64,pub reference_gain:f64}

#[derive(Debug,Deserialize)]
pub struct Source {
    pub reference_sha256:String,pub spline_sha256:String,pub release_sha256:String,
    pub fps:f64,pub first_frame:usize,pub release_first_frame:usize,pub end_frame_exclusive:usize,
    pub start:[f64;2],pub endpoint:[f64;2],pub release_velocity:[f64;2],
    pub held_seed:Vec<[f64;2]>,pub pre_runaway_seed:Vec<[f64;2]>,
}

fn ease(x:f64)->f64{let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}
fn point(v:[f64;2])->C{C::new(v[0],v[1])}

/// Caller must hash source bytes, reject conflicting seed edits, and apply
/// recorded period-two landmark tracking to the final edited seed afterward.
pub fn apply_human_runaway(frames:&mut [[f64;10]],fps:f64,control:HumanRunaway,source:&Source)->Result<(), &'static str>{
    if fps!=60.0 || source.fps!=fps || frames.len()<24081 || source.reference_sha256!=REFERENCE || source.spline_sha256!=SPLINE || source.release_sha256!=RELEASE || source.first_frame!=23940 || source.release_first_frame!=24057 || source.end_frame_exclusive!=24081 || source.held_seed.len()!=117 || source.pre_runaway_seed.len()!=24 || control.reference_gain!=0.012 || !control.gain.is_finite(){return Err("Invalid Human runaway source, gain, or clock")}
    if source.start.iter().chain(source.endpoint.iter()).chain(source.release_velocity.iter()).chain(source.held_seed.iter().flatten()).chain(source.pre_runaway_seed.iter().flatten()).any(|v|!v.is_finite()){return Err("Invalid Human runaway samples")}
    let scale=control.gain/0.012-1.0;let start=point(source.start);let endpoint=point(source.endpoint);let velocity=point(source.release_velocity);
    let updates:Vec<_>=(source.first_frame..source.end_frame_exclusive).map(|i|{
        let delta=if i<source.release_first_frame {(point(source.held_seed[i-source.first_frame])-start)*scale} else {let dt=i as f64/fps-400.95;(endpoint-start+velocity*dt)*(scale*(1.0-ease(dt/0.4)))};
        [if delta.re==0.0 {frames[i][0]} else {frames[i][0]+delta.re},if delta.im==0.0 {frames[i][1]} else {frames[i][1]+delta.im}]
    }).collect();
    if updates.iter().flatten().any(|v|!v.is_finite()){return Err("Human runaway edit exceeds numeric range")}
    for (frame,value) in frames[source.first_frame..source.end_frame_exclusive].iter_mut().zip(updates){frame[0]=value[0];frame[1]=value[1]} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use crate::choreography_tracking::{apply_recorded_tracking,TrackingTrace};
    use serde_json::Value;
    #[test] fn source_release_gain_and_tracking() {
        let source:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/human-runaway-inputs.json")).unwrap();
        let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();
        let raw=score["frames"].as_array().unwrap();let original:Vec<[f64;10]>=raw.iter().map(|row|std::array::from_fn(|i|row[i].as_f64().unwrap())).collect();
        for (i,seed) in source.held_seed.iter().enumerate(){assert_eq!(*seed,[original[source.first_frame+i][0],original[source.first_frame+i][1]])}
        let endpoint=point(source.endpoint);let velocity=point(source.release_velocity);
        for (i,prior) in source.pre_runaway_seed.iter().enumerate(){let dt=(source.release_first_frame+i) as f64/60.0-400.95;let candidate=endpoint+velocity*dt;let predicted=candidate+(point(*prior)-candidate)*ease(dt/0.4);let actual=C::new(original[source.release_first_frame+i][0],original[source.release_first_frame+i][1]);assert!((predicted-actual).norm()<1e-12,"release frame {i}")}
        let mut frames=original.clone();let mut control=HumanRunaway{gain:0.012,reference_gain:0.012};apply_human_runaway(&mut frames,60.0,control,&source).unwrap();assert_eq!(frames,original);
        control.gain=0.006;apply_human_runaway(&mut frames,60.0,control,&source).unwrap();assert_ne!(frames[24000][0],original[24000][0]);assert_eq!(frames[24081],original[24081]);
        let trace:TrackingTrace=serde_json::from_str(include_str!("../../docs/research/lateralus/poi-tracking-weights.json")).unwrap();apply_recorded_tracking(&original,&mut frames,60.0,Some(&trace),REFERENCE).unwrap();assert_ne!(frames[24000][2],original[24000][2]);
        let saved=frames.clone();control.reference_gain=0.0;assert!(apply_human_runaway(&mut frames,60.0,control,&source).is_err());assert_eq!(frames,saved);
    }
}
