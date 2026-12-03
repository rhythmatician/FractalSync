//! Recovered studio kick-thump seed response, including nonlinear cap.
use crate::choreography::{Interpolation, Keyframe};
use crate::choreography_gain_curve::{sample, validate};
use serde::Deserialize;

const REFERENCE: &str = "adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS: &str = "7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeThump {
    pub gain: f64,
    pub reference_gain: f64,
    #[serde(default)] pub interpolation: Interpolation,
    #[serde(default)] pub keyframes: Vec<Keyframe>,
}

#[derive(Debug, Deserialize)]
pub struct Source {
    pub reference_sha256: String,
    pub bands_sha256: String,
    pub fps: f64,
    pub first_frame: usize,
    pub end_frame_exclusive: usize,
    pub bridge_attack: Vec<f64>,
}

fn smooth(x: f64) -> f64 { let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x)) }
fn smooth7(x: f64) -> f64 { let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x))) }
fn contribution(time: f64, attack: f64, gain: f64) -> f64 {
    let age=time-20327.0/60.0;
    let alignment=smooth7((time-338.0+1.35)/1.35)*(1.0-smooth7((age-0.34)/0.75));
    let excess=(attack-0.12).max(0.0);
    let armed=smooth7((age+0.22)/0.17);
    let weight=if time>=290.0 {1.0-smooth((time-370.5)/0.5)} else {0.0};
    (gain*excess*smooth(excess/0.035)).min(0.074)*armed*alignment*weight
}

/// Caller must hash-check actual source bytes and reject operations that
/// replace the same seed. Source metadata alone does not authenticate bytes.
pub fn apply_bridge_thump(frames: &mut [[f64;10]], fps: f64, control: &BridgeThump, source: &Source) -> Result<(), &'static str> {
    if fps!=60.0 || frames.len()<377*60 || source.fps!=fps || source.first_frame!=289*60 || source.end_frame_exclusive!=377*60 || source.bridge_attack.len()!=source.end_frame_exclusive-source.first_frame || source.reference_sha256!=REFERENCE || source.bands_sha256!=BANDS || source.bridge_attack.iter().any(|v|!v.is_finite()) || control.reference_gain!=0.365 || !control.gain.is_finite() {return Err("Invalid bridge thump source, gain, or clock")}
    validate(&control.keyframes)?;
    if control.keyframes.iter().any(|key| !(289.0..=377.0).contains(&key.time)) {return Err("Bridge thump keyframes outside source interval")}
    let updates:Vec<_>=(289*60..377*60).map(|i|{
        let t=i as f64/fps;let attack=source.bridge_attack[i-source.first_frame];
        let gain=sample(&control.keyframes,control.interpolation,control.gain,t);
        let delta=contribution(t,attack,gain)-contribution(t,attack,0.365);
        if delta==0.0 {frames[i][0]} else {frames[i][0]+delta}
    }).collect();
    if updates.iter().any(|v|!v.is_finite()) {return Err("Bridge thump edit exceeds numeric range")}
    for (frame,value) in frames[289*60..377*60].iter_mut().zip(updates){frame[0]=value} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use serde_json::Value;
    #[test] fn reproduces_original_and_recomputes_cap() {
        let source:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/bridge-thump-inputs.json")).unwrap();
        let trace:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-bridge-c-components.json")).unwrap();
        let signals=trace["signals"].as_array().unwrap();
        let get=|name:&str|signals.iter().find(|v|v["id"]==name).unwrap()["values"].as_array().unwrap();
        let actual=get("thump_re");let held=get("held_thump_re");
        for (i,(a,b)) in actual.iter().zip(held).enumerate(){let expected=a.as_f64().unwrap()+b.as_f64().unwrap();assert!((contribution((289*60+i) as f64/60.0,source.bridge_attack[i],0.365)-expected).abs()<1e-12,"frame {}",289*60+i)}
        let mut frames=vec![[1.0;10];377*60+1];let original=frames.clone();let mut c=BridgeThump{gain:0.365,reference_gain:0.365,interpolation:Interpolation::Linear,keyframes:vec![]};
        apply_bridge_thump(&mut frames,60.0,&c,&source).unwrap();assert_eq!(frames,original);
        c.gain=10.0;apply_bridge_thump(&mut frames,60.0,&c,&source).unwrap();assert_ne!(frames,original);assert_eq!(frames[330*60],original[330*60]);assert_eq!(frames[377*60],original[377*60]);
        let before=frames.clone();c.reference_gain=0.0;assert!(apply_bridge_thump(&mut frames,60.0,&c,&source).is_err());assert_eq!(frames,before);
        let time=20327.0/60.0+0.2;let one=contribution(time,1.0,1.0);let ten=contribution(time,1.0,10.0);assert_eq!(one,ten);
        let mut keyed=BridgeThump{gain:0.365,reference_gain:0.365,interpolation:Interpolation::Linear,keyframes:vec![Keyframe{time:338.0,value:0.0},Keyframe{time:339.0,value:0.365}]};
        let mut edited=original.clone();apply_bridge_thump(&mut edited,60.0,&keyed,&source).unwrap();
        for i in 338*60..339*60 {let t=i as f64/60.0;let attack=source.bridge_attack[i-source.first_frame];let g=0.365*(t-338.0);let expected=original[i][0]+contribution(t,attack,g)-contribution(t,attack,0.365);assert!((edited[i][0]-expected).abs()<1e-15)}
        keyed.keyframes.reverse();let saved=edited.clone();assert!(apply_bridge_thump(&mut edited,60.0,&keyed,&source).is_err());assert_eq!(edited,saved);
    }
}
