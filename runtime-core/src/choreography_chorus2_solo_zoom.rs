//! Original Chorus 2 to Solo 1 log-zoom transition, with editable timing.
use serde::Deserialize;

#[derive(Clone,Copy,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chorus2SoloZoom {
    pub start_seconds:f64,
    pub end_seconds:f64,
    pub reference_start_seconds:f64,
    pub reference_end_seconds:f64,
}

fn ease(x:f64)->f64 {let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}
fn log_zoom(time:f64,start:f64,end:f64)->f64 {20.0_f64.ln()+(3.4_f64/20.0).ln()*ease((time-start)/(end-start))}

/// Timing may move within the score's verified neighboring plateaus. Camera
/// center/rotation are unchanged; the caller binds the score and checks for
/// conflicting zoom replacements. This is not an offline-clip edit.
pub fn apply_chorus2_solo_zoom(frames:&mut [[f64;10]],fps:f64,control:Chorus2SoloZoom)->Result<(), &'static str>{
    if fps!=60.0 || frames.len()!=33856 || control.reference_start_seconds!=246.98 || control.reference_end_seconds!=249.38 || !control.start_seconds.is_finite() || !control.end_seconds.is_finite() || control.start_seconds<234.55 || control.end_seconds>271.71 || control.start_seconds>=control.end_seconds {return Err("Invalid Chorus 2 to Solo 1 transition timing")}
    if control.start_seconds==246.98 && control.end_seconds==249.38 {return Ok(())}
    let first=14073;let end=16303;
    let values:Vec<_>=(first..end).map(|i|{let t=i as f64/fps;let delta=log_zoom(t,control.start_seconds,control.end_seconds)-log_zoom(t,246.98,249.38);if delta==0.0 {frames[i][4]} else {frames[i][4]*delta.exp()}}).collect();
    for (j,zoom) in values.iter().enumerate(){
        let i=first+j;
        if !zoom.is_finite()||*zoom<=0.0 {return Err("Invalid Chorus 2 transition zoom")}
        let turning=(frames[i][9]-frames[i-1][9]).abs()>1e-9;
        if turning && *zoom<2.5 {return Err("Chorus 2 transition rotates below 2.5x")}
    }
    for (frame,value) in frames[first..end].iter_mut().zip(values){frame[4]=value} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use serde_json::Value;
    #[test] fn source_plateaus_and_transition_match_and_edits_are_atomic(){
        let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();
        let raw=score["frames"].as_array().unwrap();let original:Vec<[f64;10]>=raw.iter().map(|row|std::array::from_fn(|j|row[j].as_f64().unwrap())).collect();
        for i in 14073..16303 {let expected=log_zoom(i as f64/60.0,246.98,249.38).exp();assert!((expected-original[i][4]).abs()<1e-11,"frame {i}")}
        let mut control=Chorus2SoloZoom{start_seconds:246.98,end_seconds:249.38,reference_start_seconds:246.98,reference_end_seconds:249.38};let mut frames=original.clone();apply_chorus2_solo_zoom(&mut frames,60.0,control).unwrap();assert_eq!(frames,original);
        control.start_seconds=245.0;control.end_seconds=250.0;apply_chorus2_solo_zoom(&mut frames,60.0,control).unwrap();assert_ne!(frames[246*60][4],original[246*60][4]);assert_eq!(frames[14072],original[14072]);assert_eq!(frames[16303],original[16303]);assert_eq!(frames[248*60][0..4],original[248*60][0..4]);assert_eq!(frames[248*60][5..],original[248*60][5..]);
        let saved=frames.clone();control.start_seconds=234.0;assert!(apply_chorus2_solo_zoom(&mut frames,60.0,control).is_err());assert_eq!(frames,saved);
    }
    #[test] fn rejects_changed_zoom_below_rotation_floor(){
        let mut frames=vec![[1.0;10];33856];for (i,f) in frames.iter_mut().enumerate(){f[4]=1.0;f[9]=i as f64*0.01}
        let saved=frames.clone();let c=Chorus2SoloZoom{start_seconds:245.0,end_seconds:250.0,reference_start_seconds:246.98,reference_end_seconds:249.38};assert!(apply_chorus2_solo_zoom(&mut frames,60.0,c).is_err());assert_eq!(frames,saved);
    }
}
