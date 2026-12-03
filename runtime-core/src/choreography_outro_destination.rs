//! Original final dust destination along the negative real axis.
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
use serde::Deserialize;

#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutroDestination {
    pub target:f64,
    pub reference_target:f64,
    #[serde(default)]pub interpolation:Interpolation,
    #[serde(default)]pub keyframes:Vec<Keyframe>,
}

fn weight(time:f64)->f64 {let x=((time-546.0)/18.25).clamp(0.0,1.0);x*x*(3.0-2.0*x)}

/// Caller binds reference score and rejects conflicting seed replacements.
/// Negative-real targets preserve the original vertical dust-axis angle;
/// a general complex target needs the camera-roll calculation recomputed.
pub fn apply_outro_destination(frames:&mut [[f64;10]],fps:f64,control:&OutroDestination)->Result<(), &'static str>{
    if fps!=60.0 || frames.len()<33856 || control.reference_target != -10.0 || !control.target.is_finite() || control.target>=0.0 {return Err("Invalid outro target or score clock")}
    validate(&control.keyframes)?;
    if control.keyframes.iter().any(|key| !(546.0..=564.2666666666667).contains(&key.time)||key.value>=0.0){return Err("Outro target keys must be negative real and within its source interval")}
    let updates:Vec<_>=(546*60..33856).map(|i|{let t=i as f64/fps;let target=sample(&control.keyframes,control.interpolation,control.target,t);let delta=(target+10.0)*weight(t);if delta==0.0 {frames[i][0]} else {frames[i][0]+delta}}).collect();
    if updates.iter().any(|v|!v.is_finite()){return Err("Outro target exceeds numeric range")}
    for (frame,value) in frames[546*60..33856].iter_mut().zip(updates){frame[0]=value} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use serde_json::Value;
    #[test] fn source_destination_and_keyed_handoffs_match() {
        let data:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-pinch-held-c-components.json")).unwrap();
        let signals=data["signals"].as_array().unwrap();let get=|name:&str|signals.iter().find(|entry|entry["id"]==name).unwrap()["values"].as_array().unwrap();
        let real=get("exit_re");let imag=get("exit_im");for i in 0..real.len(){let t=(31023+i) as f64/60.0;assert!((real[i].as_f64().unwrap()+10.0*weight(t)).abs()<1e-12);assert_eq!(imag[i].as_f64().unwrap(),0.0)}
        let mut frames=vec![[1.0;10];33857];let original=frames.clone();let mut c=OutroDestination{target:-10.0,reference_target:-10.0,interpolation:Interpolation::Linear,keyframes:vec![]};
        apply_outro_destination(&mut frames,60.0,&c).unwrap();assert_eq!(frames,original);
        c.keyframes=vec![Keyframe{time:546.0,value:-10.0},Keyframe{time:564.25,value:-5.0}];apply_outro_destination(&mut frames,60.0,&c).unwrap();assert_eq!(frames[546*60],original[546*60]);assert!((frames[564*60+15][0]-6.0).abs()<1e-12);assert_eq!(frames[564*60+15][1..],original[564*60+15][1..]);assert_eq!(frames[33856],original[33856]);
        let saved=frames.clone();c.target=1.0;assert!(apply_outro_destination(&mut frames,60.0,&c).is_err());assert_eq!(frames,saved);
    }
    #[test] fn target_composes_with_held_seed_and_drift_sources() {
        use crate::choreography_pinch_held_drift::{apply_pinch_held_drift,Lane,PinchHeldDrift,Source as DriftSource};
        use crate::choreography_outro_seed::{apply_outro_seed,OutroSeedGains,Source as SeedSource};
        let drift_source:DriftSource=serde_json::from_str(include_str!("../../docs/research/lateralus/pinch-drift-inputs.json")).unwrap();
        let seed_source:SeedSource=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-pinch-held-c-components.json")).unwrap();
        let lane=|gain,reference_gain|Lane{gain,reference_gain,interpolation:Interpolation::Linear,keyframes:vec![]};
        let drift=PinchHeldDrift{pinch_re:lane(0.007,0.007),pinch_im:lane(0.008,0.008),held_re:lane(0.003,0.005),held_im:lane(0.004,0.009)};
        let seed=OutroSeedGains{cyan:0.006,magenta:0.003,reference_cyan:0.013,reference_magenta:0.008,interpolation:Interpolation::Linear,cyan_keyframes:vec![],magenta_keyframes:vec![]};
        let target=OutroDestination{target:-5.0,reference_target:-10.0,interpolation:Interpolation::Linear,keyframes:vec![]};
        let baseline=vec![[1.0;10];33856];let mut combined=baseline.clone();let mut pieces=vec![baseline.clone();3];
        apply_outro_destination(&mut combined,60.0,&target).unwrap();apply_pinch_held_drift(&mut combined,60.0,&drift,&drift_source).unwrap();apply_outro_seed(&mut combined,60.0,seed.clone(),&seed_source).unwrap();
        apply_outro_destination(&mut pieces[0],60.0,&target).unwrap();apply_pinch_held_drift(&mut pieces[1],60.0,&drift,&drift_source).unwrap();apply_outro_seed(&mut pieces[2],60.0,seed,&seed_source).unwrap();
        for i in 546*60..33856 {for axis in 0..2 {let expected=1.0+pieces.iter().map(|piece|piece[i][axis]-1.0).sum::<f64>();assert!((combined[i][axis]-expected).abs()<1e-12,"frame {i}")}}
    }
}
