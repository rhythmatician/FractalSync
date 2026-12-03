//! Source-time keyed bridge real-axis route and kick-target alignment.
use crate::choreography::{Interpolation, Keyframe};
use crate::choreography_gain_curve::{sample, validate};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lane {
    pub value: f64,
    pub reference_value: f64,
    #[serde(default)] pub interpolation: Interpolation,
    #[serde(default)] pub keyframes: Vec<Keyframe>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeAnchor {
    pub route_start: Lane,
    pub route_span: Lane,
    pub kick_target: Lane,
}

fn smooth(x: f64) -> f64 { let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x)) }
fn smooth7(x: f64) -> f64 { let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x))) }
fn value(lane: &Lane, time: f64) -> f64 { sample(&lane.keyframes,lane.interpolation,lane.value,time) }

fn anchor(time: f64, control: &BridgeAnchor) -> f64 {
    let age=(time-289.0).max(0.0);
    let route_age=if age<50.0 {age*41.0/50.0} else {41.0+(age-50.0)*42.0/33.0};
    let route=value(&control.route_start,time)+value(&control.route_span,time)*smooth(route_age/83.0);
    let kick_age=time-20327.0/60.0;
    let alignment=smooth7((time-338.0+1.35)/1.35)*(1.0-smooth7((kick_age-0.34)/0.75));
    route*(1.0-alignment)+value(&control.kick_target,time)*alignment
}

fn contribution(time: f64, control: &BridgeAnchor) -> f64 {
    if time<290.0 {return anchor(290.0,control)}
    if time>=371.0 {return anchor(371.0,control)*(1.0-smooth((time-371.0)/6.0))}
    let kick_cue=20327.0/60.0;
    let cue=[289.0,297.0,305.0,322.0,kick_cue].into_iter().filter(|cue|*cue<=time).last().unwrap();
    let mix=if cue==kick_cue {1.0} else {smooth((time-cue)/0.7)};
    let current=anchor(time,control)*mix+anchor(cue-1e-7,control)*(1.0-mix);
    let fade=smooth((time-370.5)/0.5);
    current*(1.0-fade)+anchor(371.0,control)*fade
}

fn lane(value: f64) -> Lane {Lane{value,reference_value:value,interpolation:Interpolation::Linear,keyframes:vec![]}}

/// Caller must bind the approved score identity and reject conflicting seed
/// replacement operations. This uses the recorded studio timebase.
pub fn apply_bridge_anchor(frames: &mut [[f64;10]], fps: f64, control: &BridgeAnchor) -> Result<(), &'static str> {
    if fps!=60.0 || frames.len()<377*60 {return Err("Invalid bridge anchor score or clock")}
    for (item,reference) in [(&control.route_start,-1.95),(&control.route_span,1.07),(&control.kick_target,-1.425922026)] {
        if item.reference_value!=reference || !item.value.is_finite() {return Err("Invalid bridge anchor control")}
        validate(&item.keyframes)?;
        if item.keyframes.iter().any(|key| !(289.0..=377.0).contains(&key.time)) {return Err("Bridge anchor keyframes outside source interval")}
    }
    let original=BridgeAnchor{route_start:lane(-1.95),route_span:lane(1.07),kick_target:lane(-1.425922026)};
    let updates:Vec<_>=(289*60..377*60).map(|i|{let time=i as f64/fps;let delta=contribution(time,control)-contribution(time,&original);if delta==0.0 {frames[i][0]} else {frames[i][0]+delta}}).collect();
    if updates.iter().any(|v|!v.is_finite()) {return Err("Bridge anchor edit exceeds numeric range")}
    for (frame,value) in frames[289*60..377*60].iter_mut().zip(updates){frame[0]=value} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use serde_json::Value;
    #[test] fn reproduces_source_and_edits_atomic() {
        let trace:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-bridge-c-components.json")).unwrap();
        let signals=trace["signals"].as_array().unwrap();
        let get=|name:&str|signals.iter().find(|entry|entry["id"]==name).unwrap()["values"].as_array().unwrap();
        let actual=get("anchor_re");let held=get("held_anchor_re");
        let mut c=BridgeAnchor{route_start:lane(-1.95),route_span:lane(1.07),kick_target:lane(-1.425922026)};
        for (i,(a,b)) in actual.iter().zip(held).enumerate(){let expected=a.as_f64().unwrap()+b.as_f64().unwrap();assert!((contribution((289*60+i) as f64/60.0,&c)-expected).abs()<1e-12,"frame {}",289*60+i)}
        let mut frames=vec![[1.0;10];377*60+1];let original=frames.clone();apply_bridge_anchor(&mut frames,60.0,&c).unwrap();assert_eq!(frames,original);
        c.route_start.value=-1.90;apply_bridge_anchor(&mut frames,60.0,&c).unwrap();assert_ne!(frames[300*60][0],original[300*60][0]);assert_eq!(frames[300*60][1..],original[300*60][1..]);assert_eq!(frames[377*60],original[377*60]);
        let before=frames.clone();c.route_span.reference_value=0.0;assert!(apply_bridge_anchor(&mut frames,60.0,&c).is_err());assert_eq!(frames,before);
    }
    #[test] fn keys_follow_held_source_times() {
        let mut c=BridgeAnchor{route_start:lane(-1.95),route_span:lane(1.07),kick_target:lane(-1.425922026)};
        c.route_start.keyframes=vec![Keyframe{time:289.0,value:-1.8},Keyframe{time:290.0,value:-1.7},Keyframe{time:371.0,value:-1.6},Keyframe{time:377.0,value:-1.5}];
        assert_eq!(contribution(289.0,&c),anchor(290.0,&c));
        assert_eq!(contribution(371.0,&c),anchor(371.0,&c));
        assert!((contribution(374.0,&c)-anchor(371.0,&c)*0.5).abs()<1e-15);
    }
    #[test] fn simultaneous_sources_keep_separate_contributions() {
        use crate::choreography_bridge_low::{apply_bridge_low,BridgeLow,Gain,Source as LowSource};
        use crate::choreography_bridge_six::{apply_bridge_six,BridgeSixGain};
        use crate::choreography_bridge_thump::{apply_bridge_thump,BridgeThump,Source as ThumpSource};
        let low:LowSource=serde_json::from_str(include_str!("../../docs/research/lateralus/bridge-low-inputs.json")).unwrap();
        let attack:ThumpSource=serde_json::from_str(include_str!("../../docs/research/lateralus/bridge-thump-inputs.json")).unwrap();
        let anchor=BridgeAnchor{route_start:Lane{value:-1.90,..lane(-1.95)},route_span:lane(1.07),kick_target:lane(-1.425922026)};
        let gain=|value,reference_gain|Gain{gain:value,reference_gain,interpolation:Interpolation::Linear,keyframes:vec![]};
        let bass=BridgeLow{quiet:gain(0.003,0.005),kick:gain(0.03,0.045)};
        let six=BridgeSixGain{gain:0.002,reference_gain:0.004,interpolation:Interpolation::Linear,keyframes:vec![]};
        let thump=BridgeThump{gain:0.2,reference_gain:0.365,interpolation:Interpolation::Linear,keyframes:vec![]};
        let baseline=vec![[1.0;10];377*60+1];let mut combined=baseline.clone();
        apply_bridge_anchor(&mut combined,60.0,&anchor).unwrap();apply_bridge_low(&mut combined,60.0,&bass,&low).unwrap();apply_bridge_six(&mut combined,60.0,&six).unwrap();apply_bridge_thump(&mut combined,60.0,&thump,&attack).unwrap();
        let mut pieces=vec![baseline.clone();4];apply_bridge_anchor(&mut pieces[0],60.0,&anchor).unwrap();apply_bridge_low(&mut pieces[1],60.0,&bass,&low).unwrap();apply_bridge_six(&mut pieces[2],60.0,&six).unwrap();apply_bridge_thump(&mut pieces[3],60.0,&thump,&attack).unwrap();
        for i in 289*60..377*60 {let expected=1.0+pieces.iter().map(|piece|piece[i][0]-1.0).sum::<f64>();assert!((combined[i][0]-expected).abs()<1e-12,"frame {i}");assert_eq!(combined[i][1..],baseline[i][1..]);}
        assert_eq!(combined[289*60-1],baseline[289*60-1]);assert_eq!(combined[377*60],baseline[377*60]);
    }
}
