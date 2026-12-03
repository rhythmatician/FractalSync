//! Recovered studio bridge six-eighth seed pulse and its held handoffs.
//!
//! The timing is the authored studio clock, not a live beat detector.  Edits
//! retain the captured score and add only changed-minus-reference pulse.
use crate::choreography::{Interpolation, Keyframe};
use crate::choreography_gain_curve::{sample, validate};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeSixGain {
    pub gain: f64,
    pub reference_gain: f64,
    #[serde(default)]
    pub interpolation: Interpolation,
    #[serde(default)]
    pub keyframes: Vec<Keyframe>,
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x*x*x*(10.0+x*(-15.0+6.0*x))
}

fn smooth7(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))
}

fn aligned(time: f64, amplitude: f64) -> f64 {
    let phase = (time-289.0)/(0.705881*0.5);
    let pulse = amplitude*(0.5+0.5*(std::f64::consts::TAU*phase/6.0).cos()).powi(6);
    let kick_age = time-20327.0/60.0;
    let alignment = smooth7((time-338.0+1.35)/1.35)*(1.0-smooth7((kick_age-0.34)/0.75));
    pulse*(1.0-alignment)
}

fn contribution(time: f64, gain: &BridgeSixGain) -> f64 {
    let at = |t: f64| aligned(t, sample(&gain.keyframes, gain.interpolation, gain.gain, t));
    if time < 290.0 { return at(290.0); }
    if time >= 371.0 { return at(371.0)*(1.0-smooth((time-371.0)/6.0)); }
    let kick_cue = 20327.0/60.0;
    let cue = [289.0,297.0,305.0,322.0,kick_cue].into_iter().filter(|cue| *cue <= time).last().unwrap();
    let mix = if cue == kick_cue { 1.0 } else { smooth((time-cue)/0.7) };
    let current = at(time)*mix+at(cue-1e-7)*(1.0-mix);
    let fade = smooth((time-370.5)/0.5);
    current*(1.0-fade)+at(371.0)*fade
}

/// Apply a source-backed keyed amplitude. Caller must bind the reference
/// score identity and must not stack another edit that replaces the same c.
pub fn apply_bridge_six(frames: &mut [[f64; 10]], fps: f64, gain: &BridgeSixGain) -> Result<(), &'static str> {
    if fps != 60.0 || frames.len() < 377*60 || gain.reference_gain != 0.004 || !gain.gain.is_finite() {
        return Err("Invalid bridge six source, clock, or gain");
    }
    validate(&gain.keyframes)?;
    if gain.keyframes.iter().any(|key| !(289.0..=377.0).contains(&key.time)) {
        return Err("Bridge six keyframes must lie within its source interval");
    }
    let reference = BridgeSixGain { gain: 0.004, reference_gain: 0.004, interpolation: Interpolation::Linear, keyframes: vec![] };
    let updates: Vec<_> = (289*60..377*60).map(|i| {
        let time = i as f64/fps;
        let delta = contribution(time, gain)-contribution(time, &reference);
        if delta == 0.0 { frames[i][0] } else { frames[i][0]+delta }
    }).collect();
    if updates.iter().any(|value| !value.is_finite()) { return Err("Bridge six edit exceeds numeric range"); }
    for (frame, value) in frames[289*60..377*60].iter_mut().zip(updates) { frame[0] = value; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn original_matches_all_captured_pulse_frames_and_zero_gain_removes_it() {
        let source: Value = serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-bridge-c-components.json")).unwrap();
        let signals = source["signals"].as_array().unwrap();
        let find = |name: &str| signals.iter().find(|item| item["id"] == name).unwrap()["values"].as_array().unwrap();
        let pulse = find("pulse_re");
        let held = find("held_pulse_re");
        let gain = BridgeSixGain { gain: 0.004, reference_gain: 0.004, interpolation: Interpolation::Linear, keyframes: vec![] };
        for (i, (a, b)) in pulse.iter().zip(held).enumerate() {
            let expected = a.as_f64().unwrap()+b.as_f64().unwrap();
            let actual = contribution((289*60+i) as f64/60.0, &gain);
            assert!((actual-expected).abs() < 1e-12, "frame {}", 289*60+i);
        }
        let mut frames = vec![[1.0; 10]; 377*60+1];
        let original = frames.clone();
        apply_bridge_six(&mut frames, 60.0, &gain).unwrap();
        assert_eq!(frames, original);
        let zero = BridgeSixGain { gain: 0.0, ..gain };
        apply_bridge_six(&mut frames, 60.0, &zero).unwrap();
        assert_eq!(frames[289*60-1], original[289*60-1]);
        assert_eq!(frames[377*60], original[377*60]);
        assert!(frames[300*60][0] < original[300*60][0]);
        assert_eq!(frames[300*60][1..], original[300*60][1..]);
    }

    #[test]
    fn keyframes_follow_frozen_source_times_and_invalid_edits_are_atomic() {
        let gain = BridgeSixGain {
            gain: 0.004, reference_gain: 0.004, interpolation: Interpolation::Linear,
            keyframes: vec![Keyframe { time: 289.0, value: 0.0 }, Keyframe { time: 290.0, value: 0.008 },
                Keyframe { time: 371.0, value: 0.002 }, Keyframe { time: 377.0, value: 0.01 }],
        };
        assert_eq!(contribution(289.0, &gain), aligned(290.0, 0.008));
        assert_eq!(contribution(371.0, &gain), aligned(371.0, 0.002));
        assert!((contribution(374.0, &gain)-aligned(371.0, 0.002)*0.5).abs() < 1e-15);
        let mut frames = vec![[1.0;10]; 377*60+1];
        let original = frames.clone();
        let bad = BridgeSixGain { reference_gain: 0.0, ..gain };
        assert!(apply_bridge_six(&mut frames, 60.0, &bad).is_err());
        assert_eq!(frames, original);
    }
}
