//! Studio pinch-to-held vertical roll: original timing, movable on holds.
use serde::Deserialize;

const FIRST:usize=31249;
const END:usize=31860;
const START_VALUE:f64=29.025433138934257;
const END_VALUE:f64=29.845130209103033;

#[derive(Clone,Copy,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutroRollTiming {pub start_seconds:f64,pub end_seconds:f64,pub reference_start_seconds:f64,pub reference_end_seconds:f64}

fn smooth(x:f64)->f64{let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn roll(t:f64,start:f64,end:f64)->f64{START_VALUE+(END_VALUE-START_VALUE)*smooth((t-start)/(end-start))}

/// Caller binds the approved score and rejects upstream/overlapping rotation
/// edits that invalidate the inherited start or nearest vertical target.
pub fn apply_outro_roll_timing(frames:&mut [[f64;10]],fps:f64,control:OutroRollTiming)->Result<(), &'static str>{
    if fps!=60.0 || frames.len()!=33856 || control.reference_start_seconds!=527.0 || control.reference_end_seconds!=531.0 || !control.start_seconds.is_finite() || !control.end_seconds.is_finite() || control.start_seconds<FIRST as f64/60.0 || control.end_seconds>531.0 || control.start_seconds>=control.end_seconds {return Err("Invalid outro roll timing")}
    if control.start_seconds==527.0 && control.end_seconds==531.0{return Ok(())}
    let values:Vec<_>=(FIRST..END).map(|i|{let t=i as f64/fps;let delta=roll(t,control.start_seconds,control.end_seconds)-roll(t,527.0,531.0);if delta==0.0 {frames[i][9]} else {frames[i][9]+delta}}).collect();
    let mut previous=frames[FIRST-1][9];
    for (i,rotation) in values.iter().enumerate(){let zoom=frames[FIRST+i][4];if !rotation.is_finite()||!zoom.is_finite()||zoom<=0.0{return Err("Invalid outro roll output")}if (rotation-previous).abs()>1e-9 && zoom<2.5{return Err("Outro roll rotates below 2.5x")}previous=*rotation}
    if (frames[END][9]-previous).abs()>1e-9 && frames[END][4]<2.5{return Err("Outro roll rotates below 2.5x at exit")}
    for (frame,value) in frames[FIRST..END].iter_mut().zip(values){frame[9]=value} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;use serde_json::Value;
    #[test] fn source_holds_and_timing_controls(){
        let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let raw=score["frames"].as_array().unwrap();let original:Vec<[f64;10]>=raw.iter().map(|r|std::array::from_fn(|j|r[j].as_f64().unwrap())).collect();
        for i in FIRST..END {assert!((roll(i as f64/60.0,527.0,531.0)-original[i][9]).abs()<1e-12,"frame {i}")}
        let mut c=OutroRollTiming{start_seconds:527.0,end_seconds:531.0,reference_start_seconds:527.0,reference_end_seconds:531.0};let mut frames=original.clone();apply_outro_roll_timing(&mut frames,60.0,c).unwrap();assert_eq!(frames,original);
        c.start_seconds=524.0;c.end_seconds=530.0;apply_outro_roll_timing(&mut frames,60.0,c).unwrap();assert_ne!(frames[526*60][9],original[526*60][9]);assert_eq!(frames[FIRST-1],original[FIRST-1]);assert_eq!(frames[END],original[END]);assert_eq!(frames[526*60][0..9],original[526*60][0..9]);
        let saved=frames.clone();c.start_seconds=520.0;assert!(apply_outro_roll_timing(&mut frames,60.0,c).is_err());assert_eq!(frames,saved);
    }
    #[test] fn rotating_below_floor_is_rejected_atomically(){
        let mut frames=vec![[1.0;10];33856];let original=frames.clone();let c=OutroRollTiming{start_seconds:524.0,end_seconds:530.0,reference_start_seconds:527.0,reference_end_seconds:531.0};assert!(apply_outro_roll_timing(&mut frames,60.0,c).is_err());assert_eq!(frames,original);
    }
}
