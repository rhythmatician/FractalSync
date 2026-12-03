//! Original studio zoom/rotation source-clock advance at the finale entrance.
use serde::Deserialize;

const REFERENCE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const ZOOM_SOURCE:&str="5c386667cc093db805ad95535cf77e99c8f5eb6aba9aea4e63c638e969c71662";
const ROTATION_SOURCE:&str="7d16e3340641c643f520ab7fd552f6d76b289f13bb9f56828af0f407b46f221e";

#[derive(Clone,Copy,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinaleCameraWarp {pub amount_seconds:f64,pub reference_amount_seconds:f64}

#[derive(Debug,Deserialize)]
pub struct Source {
    pub reference_sha256:String,pub zoom_source_sha256:String,pub rotation_source_sha256:String,
    pub fps:f64,pub source_first_frame:usize,pub source_zoom:Vec<f64>,pub source_rotation:Vec<f64>,
}

fn ease(x:f64)->f64 {let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}
fn shift(time:f64,amount:f64)->f64 {amount*ease((time-437.5)/0.75)*(1.0-ease((time-439.0)/1.0))}
fn interpolate(values:&[f64],first:usize,fps:f64,time:f64)->Option<f64>{
    let position=time*fps-first as f64;
    if !position.is_finite() || position<0.0 || position>(values.len()-1) as f64 {return None}
    let i=position.floor() as usize;
    if i+1==values.len(){return Some(values[i])}
    let w=position-i as f64;Some(values[i]*(1.0-w)+values[i+1]*w)
}

/// Caller must hash-check source bytes and guard conflicting camera edits.
/// Interpolation replays historical recorded frames, not a C2 spline.
pub fn apply_finale_camera_warp(frames:&mut [[f64;10]],fps:f64,control:FinaleCameraWarp,source:&Source)->Result<(), &'static str>{
    if fps!=60.0 || frames.len()!=33856 || control.reference_amount_seconds!=0.75 || !control.amount_seconds.is_finite() || !(0.0..=0.75).contains(&control.amount_seconds) || source.fps!=fps || source.reference_sha256!=REFERENCE || source.zoom_source_sha256!=ZOOM_SOURCE || source.rotation_source_sha256!=ROTATION_SOURCE || source.source_first_frame!=26249 || source.source_zoom.len()!=153 || source.source_rotation.len()!=153 || source.source_zoom.iter().any(|v|!v.is_finite()||*v<=0.0) || source.source_rotation.iter().any(|v|!v.is_finite()){return Err("Invalid finale camera warp source or amount")}
    if control.amount_seconds==0.75 {return Ok(())}
    let first=26250;let end=26401;
    let mut values=Vec::with_capacity(end-first);
    for i in first..end {
        let t=i as f64/fps;let edited=t+shift(t,control.amount_seconds);let original=t+shift(t,0.75);
        let ez=interpolate(&source.source_zoom,source.source_first_frame,fps,edited).ok_or("Finale warp exceeds source coverage")?;
        let oz=interpolate(&source.source_zoom,source.source_first_frame,fps,original).ok_or("Finale warp exceeds source coverage")?;
        let er=interpolate(&source.source_rotation,source.source_first_frame,fps,edited).ok_or("Finale warp exceeds source coverage")?;
        let or=interpolate(&source.source_rotation,source.source_first_frame,fps,original).ok_or("Finale warp exceeds source coverage")?;
        let dz=ez-oz;let dr=er-or;
        values.push([if dz==0.0{frames[i][4]}else{frames[i][4]+dz},if dr==0.0{frames[i][9]}else{frames[i][9]+dr}]);
    }
    let mut previous=frames[first-1][9];
    for [zoom,rotation] in &values {if !zoom.is_finite()||*zoom<=0.0||!rotation.is_finite(){return Err("Invalid finale camera warp output")}if (rotation-previous).abs()>1e-9 && *zoom<2.5{return Err("Finale warp rotates below 2.5x")}previous=*rotation;}
    if (frames[end][9]-previous).abs()>1e-9 && frames[end][4]<2.5 {return Err("Finale warp rotates below 2.5x at exit")}
    for (frame,[zoom,rotation]) in frames[first..end].iter_mut().zip(values){frame[4]=zoom;frame[9]=rotation} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use serde_json::Value;
    #[test] fn reference_replay_and_floor_guard(){
        let source:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/finale-camera-warp.json")).unwrap();
        let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();
        let rows=score["frames"].as_array().unwrap();let original:Vec<[f64;10]>=rows.iter().map(|row|std::array::from_fn(|i|row[i].as_f64().unwrap())).collect();
        for i in 26250..26401 {let t=i as f64/60.0;let time=t+shift(t,0.75);let z=interpolate(&source.source_zoom,source.source_first_frame,60.0,time).unwrap();let r=interpolate(&source.source_rotation,source.source_first_frame,60.0,time).unwrap();assert!((z-original[i][4]).abs()<1e-10);assert!((r-original[i][9]).abs()<1e-10)}
        let mut frames=original.clone();let mut c=FinaleCameraWarp{amount_seconds:0.75,reference_amount_seconds:0.75};apply_finale_camera_warp(&mut frames,60.0,c,&source).unwrap();assert_eq!(frames,original);
        c.amount_seconds=0.375;assert!(apply_finale_camera_warp(&mut frames,60.0,c,&source).is_err());assert_eq!(frames,original);
        c.amount_seconds=0.0;apply_finale_camera_warp(&mut frames,60.0,c,&source).unwrap();assert_ne!(frames[26300][4],original[26300][4]);assert_eq!(frames[26250],original[26250]);assert_eq!(frames[26400],original[26400]);assert_eq!(frames[26249],original[26249]);assert_eq!(frames[26401],original[26401]);assert_eq!(frames[26300][0..4],original[26300][0..4]);
    }
}
