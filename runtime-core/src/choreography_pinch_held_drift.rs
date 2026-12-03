//! Original studio pinch/held timed seed drift, with source-time amplitudes.
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
use num_complex::Complex64 as C;
use serde::Deserialize;

const REFERENCE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const SPIRAL:&str="07d540e3e8a8340fe1fd38b072e57e5c3daacfbc63f5ca319c0b125093224a11";

#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lane {pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}

#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinchHeldDrift {pub pinch_re:Lane,pub pinch_im:Lane,pub held_re:Lane,pub held_im:Lane}

#[derive(Debug,Deserialize)]
pub struct Source {pub reference_sha256:String,pub spiral_evidence_sha256:String,pub fps:f64,pub first_frame:usize,pub end_frame_exclusive:usize,pub overlay:Vec<f64>}

fn smooth(x:f64)->f64 {let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn value(lane:&Lane,t:f64)->f64 {sample(&lane.keyframes,lane.interpolation,lane.gain,t)}

fn contribution(time:f64,overlay:f64,control:&PinchHeldDrift)->C {
    let pinch_time=if time<531.0 {time} else {531.0-1e-7};
    let age=pinch_time-517.05;
    let mix=smooth((time-531.0)/0.7);
    let weight=smooth(age/2.0)*(if time<531.0 {smooth(age/0.7)} else {1.0-mix});
    let pinch=C::new(value(&control.pinch_re,pinch_time)*(age*0.62).sin(),value(&control.pinch_im,pinch_time)*(age*0.44).sin())*weight*(1.0-overlay);
    if time<531.0 {return pinch}
    let held_age=time-531.0;
    let progress=((time-546.0)/18.25).clamp(0.0,1.0);
    let exit=progress*progress*(3.0-2.0*progress);
    pinch+C::new(value(&control.held_re,time)*(held_age*0.64).sin(),value(&control.held_im,time)*(held_age*0.53).sin())*mix*(1.0-exit)
}

fn lane(gain:f64)->Lane {Lane{gain,reference_gain:gain,interpolation:Interpolation::Linear,keyframes:vec![]}}

/// Caller must hash actual source bytes and reject conflicting seed
/// replacements. The saved overlay is a studio path, not a live tracker.
pub fn apply_pinch_held_drift(frames:&mut [[f64;10]],fps:f64,control:&PinchHeldDrift,source:&Source)->Result<(), &'static str>{
    if fps!=60.0 || source.fps!=fps || source.first_frame!=31023 || source.end_frame_exclusive!=33856 || frames.len()<source.end_frame_exclusive || source.overlay.len()!=source.end_frame_exclusive-source.first_frame || source.reference_sha256!=REFERENCE || source.spiral_evidence_sha256!=SPIRAL || source.overlay.iter().any(|v|!v.is_finite()||!(0.0..=1.0).contains(v)){return Err("Invalid pinch drift source or clock")}
    for (item,reference) in [(&control.pinch_re,0.007),(&control.pinch_im,0.008),(&control.held_re,0.005),(&control.held_im,0.009)] {
        if item.reference_gain!=reference || !item.gain.is_finite(){return Err("Invalid pinch drift gain")}
        validate(&item.keyframes)?;
        if item.keyframes.iter().any(|key| !(517.05..=564.2666666666667).contains(&key.time)){return Err("Pinch drift keyframes outside source interval")}
    }
    let reference=PinchHeldDrift{pinch_re:lane(0.007),pinch_im:lane(0.008),held_re:lane(0.005),held_im:lane(0.009)};
    let updates:Vec<_>=(source.first_frame..source.end_frame_exclusive).map(|i|{let t=i as f64/fps;let overlay=source.overlay[i-source.first_frame];let d=contribution(t,overlay,control)-contribution(t,overlay,&reference);[if d.re==0.0 {frames[i][0]} else {frames[i][0]+d.re},if d.im==0.0 {frames[i][1]} else {frames[i][1]+d.im}]}).collect();
    if updates.iter().flatten().any(|v|!v.is_finite()){return Err("Pinch drift edit exceeds numeric range")}
    for (frame,value) in frames[source.first_frame..source.end_frame_exclusive].iter_mut().zip(updates){frame[0]=value[0];frame[1]=value[1]} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use serde_json::Value;
    #[test] fn source_parity_handoffs_and_keyed_edits() {
        let source:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/pinch-drift-inputs.json")).unwrap();
        let trace:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-pinch-held-c-components.json")).unwrap();
        let signals=trace["signals"].as_array().unwrap();let get=|name:&str|signals.iter().find(|entry|entry["id"]==name).unwrap()["values"].as_array().unwrap();
        let re=get("drift_re");let im=get("drift_im");let c=PinchHeldDrift{pinch_re:lane(0.007),pinch_im:lane(0.008),held_re:lane(0.005),held_im:lane(0.009)};
        for (i,(a,b)) in re.iter().zip(im).enumerate(){let z=contribution((source.first_frame+i) as f64/60.0,source.overlay[i],&c);assert!((z.re-a.as_f64().unwrap()).abs()<1e-12 && (z.im-b.as_f64().unwrap()).abs()<1e-12,"frame {}",source.first_frame+i)}
        let original=vec![[1.0;10];source.end_frame_exclusive+1];let mut frames=original.clone();apply_pinch_held_drift(&mut frames,60.0,&c,&source).unwrap();assert_eq!(frames,original);
        let mut edited=c.clone();edited.pinch_re.keyframes=vec![Keyframe{time:530.0,value:0.0},Keyframe{time:531.0,value:0.014},Keyframe{time:532.0,value:0.0}];
        apply_pinch_held_drift(&mut frames,60.0,&edited,&source).unwrap();let i=531*60+15;let t=i as f64/60.0;let frozen=531.0-1e-7;let expected=original[i][0]+contribution(t,source.overlay[i-source.first_frame],&edited).re-contribution(t,source.overlay[i-source.first_frame],&c).re;assert!((frames[i][0]-expected).abs()<1e-15);assert!(value(&edited.pinch_re,frozen)>0.0139);assert_eq!(frames[532*60],original[532*60]);assert_eq!(frames[source.end_frame_exclusive],original[source.end_frame_exclusive]);
        let saved=frames.clone();edited.held_im.reference_gain=0.0;assert!(apply_pinch_held_drift(&mut frames,60.0,&edited,&source).is_err());assert_eq!(frames,saved);
    }
    #[test] fn timed_drift_composes_with_distinct_audio_sources() {
        use crate::choreography_pinch_seed_high::{apply_pinch_seed_high,PinchSeedHigh,Source as HighSource};
        use crate::choreography_outro_seed::{apply_outro_seed,OutroSeedGains,Source as OutroSource};
        let source:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/pinch-drift-inputs.json")).unwrap();
        let high:HighSource=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-pinch-held-c-components.json")).unwrap();
        let low:OutroSource=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-pinch-held-c-components.json")).unwrap();
        let mut drift=PinchHeldDrift{pinch_re:lane(0.007),pinch_im:lane(0.008),held_re:lane(0.005),held_im:lane(0.009)};drift.pinch_re.gain=0.003;
        let hi=PinchSeedHigh{gain:0.001,reference_gain:0.003,interpolation:Interpolation::Linear,keyframes:vec![]};
        let lo=OutroSeedGains{cyan:0.007,magenta:0.004,reference_cyan:0.013,reference_magenta:0.008,interpolation:Interpolation::Linear,cyan_keyframes:vec![],magenta_keyframes:vec![]};
        let baseline=vec![[1.0;10];source.end_frame_exclusive];let mut all=baseline.clone();let mut parts=vec![baseline.clone();3];
        apply_pinch_held_drift(&mut all,60.0,&drift,&source).unwrap();apply_pinch_seed_high(&mut all,60.0,hi.clone(),&high).unwrap();apply_outro_seed(&mut all,60.0,lo.clone(),&low).unwrap();
        apply_pinch_held_drift(&mut parts[0],60.0,&drift,&source).unwrap();apply_pinch_seed_high(&mut parts[1],60.0,hi,&high).unwrap();apply_outro_seed(&mut parts[2],60.0,lo,&low).unwrap();
        for i in source.first_frame..source.end_frame_exclusive {for axis in 0..2 {let expected=1.0+parts.iter().map(|p|p[i][axis]-1.0).sum::<f64>();assert!((all[i][axis]-expected).abs()<1e-12,"frame {i}")}}
    }
}
