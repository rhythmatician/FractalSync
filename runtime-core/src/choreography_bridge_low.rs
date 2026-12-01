//! Recovered studio bridge low-band seed responses and held endpoints.
use crate::choreography::{Interpolation, Keyframe};
use crate::choreography_gain_curve::{sample, validate};
use serde::Deserialize;

const REFERENCE: &str = "adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS: &str = "7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gain {
    pub gain: f64,
    pub reference_gain: f64,
    #[serde(default)] pub interpolation: Interpolation,
    #[serde(default)] pub keyframes: Vec<Keyframe>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeLow { pub quiet: Gain, pub kick: Gain }

#[derive(Debug, Deserialize)]
pub struct Source {
    pub reference_sha256: String,
    pub bands_sha256: String,
    pub fps: f64,
    pub first_frame: usize,
    pub end_frame_exclusive: usize,
    pub low: Vec<f64>,
}

fn smooth(x: f64) -> f64 { let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x)) }
fn smooth7(x: f64) -> f64 { let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x))) }
fn alignment(t: f64) -> f64 { let age=t-20327.0/60.0;smooth7((t-338.0+1.35)/1.35)*(1.0-smooth7((age-0.34)/0.75)) }
fn eval(t: f64, low: f64, lane: &Gain) -> f64 {
    sample(&lane.keyframes,lane.interpolation,lane.gain,t)*low*(1.0-alignment(t))
}

fn contribution(t: f64, frame: usize, control: &BridgeLow, source: &Source) -> f64 {
    let low = |f: usize| source.low[f-source.first_frame];
    if t < 290.0 { return eval(290.0,low(290*60),&control.quiet); }
    let end = || eval(371.0,low(371*60),&control.kick);
    if t >= 371.0 { return end()*(1.0-smooth((t-371.0)/6.0)); }
    let kick_cue=20327.0/60.0;
    let cue=[289.0,297.0,305.0,322.0,kick_cue].into_iter().filter(|cue|*cue<=t).last().unwrap();
    let mix=if cue==kick_cue {1.0} else {smooth((t-cue)/0.7)};
    let lane=if cue==kick_cue {&control.kick} else {&control.quiet};
    // The frozen prior view receives this frame's raw low, but its own gain
    // and alignment are evaluated at the original frozen source time.
    let current=eval(t,low(frame),lane)*mix+eval(cue-1e-7,low(frame),&control.quiet)*(1.0-mix);
    let fade=smooth((t-370.5)/0.5);
    current*(1.0-fade)+end()*fade
}

/// Caller must verify the actual source file hash and reject conflicting
/// operations that replace the same seed; metadata strings alone do not bind
/// the supplied sample bytes.
pub fn apply_bridge_low(frames: &mut [[f64;10]], fps: f64, control: &BridgeLow, source: &Source) -> Result<(), &'static str> {
    if fps!=60.0 || frames.len()<377*60 || source.fps!=fps || source.first_frame!=289*60 || source.end_frame_exclusive!=371*60+1 || source.low.len()!=source.end_frame_exclusive-source.first_frame || source.reference_sha256!=REFERENCE || source.bands_sha256!=BANDS || source.low.iter().any(|v| !v.is_finite()) {return Err("Invalid bridge low source or clock")}
    for (lane, reference) in [(&control.quiet,0.005),(&control.kick,0.045)] {
        if lane.reference_gain!=reference || !lane.gain.is_finite() {return Err("Invalid bridge low gain")}
        validate(&lane.keyframes)?;
        if lane.keyframes.iter().any(|key| !(289.0..=377.0).contains(&key.time)) {return Err("Bridge low keyframes outside source interval")}
    }
    let reference=BridgeLow{quiet: Gain{gain:0.005,reference_gain:0.005,interpolation:Interpolation::Linear,keyframes:vec![]},kick:Gain{gain:0.045,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![]}};
    let updates:Vec<_>=(289*60..377*60).map(|i|{let delta=contribution(i as f64/fps,i,control,source)-contribution(i as f64/fps,i,&reference,source);if delta==0.0 {frames[i][0]} else {frames[i][0]+delta}}).collect();
    if updates.iter().any(|value| !value.is_finite()) {return Err("Bridge low edit exceeds numeric range")}
    for (frame,value) in frames[289*60..377*60].iter_mut().zip(updates){frame[0]=value} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use serde_json::Value;
    #[test] fn matches_all_original_sources_and_keeps_neutral_score() {
        let source:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/bridge-low-inputs.json")).unwrap();
        let trace:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-bridge-c-components.json")).unwrap();
        let signals=trace["signals"].as_array().unwrap();
        let get=|name:&str| signals.iter().find(|entry|entry["id"]==name).unwrap()["values"].as_array().unwrap();
        let low=get("low_re");let held=get("held_low_re");
        let c=BridgeLow{quiet:Gain{gain:0.005,reference_gain:0.005,interpolation:Interpolation::Linear,keyframes:vec![]},kick:Gain{gain:0.045,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![]}};
        for (i,(a,b)) in low.iter().zip(held).enumerate(){let expected=a.as_f64().unwrap()+b.as_f64().unwrap();assert!((contribution((289*60+i) as f64/60.0,289*60+i,&c,&source)-expected).abs()<1e-12,"frame {}",289*60+i)}
        let mut frames=vec![[1.0;10];377*60+1];let original=frames.clone();apply_bridge_low(&mut frames,60.0,&c,&source).unwrap();assert_eq!(frames,original);
        let mut changed=c.clone();changed.kick.gain=0.0;apply_bridge_low(&mut frames,60.0,&changed,&source).unwrap();assert_eq!(frames[300*60],original[300*60]);assert_ne!(frames[350*60][0],original[350*60][0]);assert_eq!(frames[350*60][1..],original[350*60][1..]);assert_eq!(frames[377*60],original[377*60]);
        let saved=frames.clone();changed.quiet.reference_gain=0.0;assert!(apply_bridge_low(&mut frames,60.0,&changed,&source).is_err());assert_eq!(frames,saved);
    }
    #[test] fn keyframes_follow_held_source_times() {
        let source:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/bridge-low-inputs.json")).unwrap();
        let c=BridgeLow{quiet:Gain{gain:0.005,reference_gain:0.005,interpolation:Interpolation::Linear,keyframes:vec![Keyframe{time:289.0,value:0.0},Keyframe{time:290.0,value:0.01}]},kick:Gain{gain:0.045,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![Keyframe{time:371.0,value:0.02},Keyframe{time:377.0,value:0.08}]}};
        let held_early=0.01*source.low[290*60-source.first_frame]*(1.0-alignment(290.0));
        let held_late=0.02*source.low[371*60-source.first_frame]*(1.0-alignment(371.0));
        assert!((contribution(289.0,289*60,&c,&source)-held_early).abs()<1e-15);
        assert!((contribution(371.0,371*60,&c,&source)-held_late).abs()<1e-15);
        assert!((contribution(374.0,374*60,&c,&source)-held_late*0.5).abs()<1e-15);
    }
}
