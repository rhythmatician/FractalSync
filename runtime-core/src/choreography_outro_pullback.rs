//! Source-time pullback and exit factors for the recorded held-chord outro.
use serde::Deserialize;

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutroPullback {
    pub pullback_start: f64,
    pub pullback_duration: f64,
    pub exit_start: f64,
    pub exit_duration: f64,
}

impl Default for OutroPullback {
    fn default() -> Self {
        Self { pullback_start: 533.0, pullback_duration: 31.25, exit_start: 546.0, exit_duration: 18.25 }
    }
}

fn smooth(v: f64) -> f64 { let x = v.clamp(0.0, 1.0); x*x*x*(10.0+x*(-15.0+6.0*x)) }
fn factors(t: f64, c: OutroPullback) -> f64 {
    let remaining = (1.0-(t-c.pullback_start)/c.pullback_duration).clamp(0.0, 1.0);
    let pull = smooth(1.0-remaining.powi(3));
    let p = ((t-c.exit_start)/c.exit_duration).clamp(0.0, 1.0);
    let exit = p*p*(3.0-2.0*p);
    (1.05_f64/2.4).powf(pull)*(0.32_f64/1.05).powf(exit)
}

/// Apply ratios to the already composed zoom, preserving the recorded kick
/// factor. The caller must authenticate the reference score and reject
/// incompatible overlapping zoom/rotation edits. Inputs are studio-bound.
pub fn apply_outro_pullback(frames: &mut [[f64;10]], fps: f64, c: OutroPullback) -> Result<(), &'static str> {
    if fps != 60.0 || frames.len() != 33856 ||
        ![c.pullback_start,c.pullback_duration,c.exit_start,c.exit_duration].iter().all(|v| v.is_finite()) ||
        c.pullback_start < 531.7 || c.exit_start < 531.7 || c.pullback_duration <= 0.0 || c.exit_duration <= 0.0 ||
        c.pullback_start+c.pullback_duration > 564.25 || c.exit_start+c.exit_duration > 564.25 {
        return Err("Invalid outro pullback timing");
    }
    let reference = OutroPullback::default();
    if c.pullback_start == reference.pullback_start && c.pullback_duration == reference.pullback_duration && c.exit_start == reference.exit_start && c.exit_duration == reference.exit_duration { return Ok(()); }
    let first = 531*60;
    let mut values = Vec::with_capacity(frames.len()-first);
    for i in first..frames.len() {
        let t = i as f64/fps;
        let blend = smooth((t-531.0)/0.7);
        let ratio = (factors(t,c)/factors(t,reference)).powf(blend);
        let zoom = frames[i][4]*ratio;
        if !zoom.is_finite() || zoom <= 0.0 || ((frames[i][9]-frames[i-1][9]).abs()>1e-9 && zoom<2.5) { return Err("Outro pullback violates zoom or rotation constraints"); }
        values.push(zoom);
    }
    for (frame, zoom) in frames[first..].iter_mut().zip(values) { frame[4] = zoom; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::choreography::{Interpolation, Keyframe};
    use crate::choreography_outro_zoom_kick::{apply_outro_zoom_kick, OutroZoomKick, OutroZoomKickTrace};
    use serde_json::Value;
    #[test]
    fn preserves_reference_and_composes_with_keyed_kick() {
        let score: Value = serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();
        let original: Vec<[f64;10]> = score["frames"].as_array().unwrap().iter().map(|r| std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();
        let trace: OutroZoomKickTrace = serde_json::from_str(include_str!("../../docs/research/lateralus/outro-camera-components.json")).unwrap();
        let mut base=original.clone(); apply_outro_pullback(&mut base,60.0,OutroPullback::default()).unwrap(); assert_eq!(base,original);
        let setting=OutroZoomKick {gain:0.24,reference_gain:0.32,interpolation:Interpolation::Linear,keyframes:Vec::<Keyframe>::new()};
        let c=OutroPullback {pullback_start:532.0,pullback_duration:30.0,exit_start:545.0,exit_duration:18.0};
        let mut a=original.clone(); apply_outro_zoom_kick(&mut a,60.0,setting.clone(),&trace).unwrap(); apply_outro_pullback(&mut a,60.0,c).unwrap();
        let mut b=original.clone(); apply_outro_pullback(&mut b,60.0,c).unwrap(); apply_outro_zoom_kick(&mut b,60.0,setting,&trace).unwrap();
        assert!(a.iter().zip(b.iter()).all(|(x,y)|(x[4]-y[4]).abs()<1e-12));
        assert!((a[540*60][4]-original[540*60][4]).abs()>1e-5); assert_eq!(a[531*60-1],original[531*60-1]);
        let saved=a.clone(); assert!(apply_outro_pullback(&mut a,60.0,OutroPullback{exit_duration:0.0,..c}).is_err()); assert_eq!(a,saved);
        let mut rotating=original.clone(); rotating[540*60][9]=rotating[540*60-1][9]+0.1; rotating[540*60][4]=1.0;
        let saved=rotating.clone(); assert!(apply_outro_pullback(&mut rotating,60.0,c).is_err()); assert_eq!(rotating,saved);
    }
}
