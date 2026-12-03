//! Recorded studio kick envelope mapped to held-chord camera zoom.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutroZoomKick {pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)]
pub struct OutroZoomKickTrace {pub fps:f64,pub zoom_first_frame:usize,pub zoom_frames:Vec<ZoomFrame>}
#[derive(Debug,Deserialize)]
pub struct ZoomFrame {pub kick_attack:f64,pub transition_blend:f64}
fn smooth(t:f64)->f64 {let x=t.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
pub fn apply_outro_zoom_kick(frames:&mut [[f64;10]],fps:f64,setting:OutroZoomKick,trace:&OutroZoomKickTrace)->Result<(), &'static str>{
 if fps!=60.0||trace.fps!=fps||trace.zoom_first_frame!=531*60||trace.zoom_first_frame+trace.zoom_frames.len()!=frames.len()||setting.reference_gain!=0.32||!setting.gain.is_finite(){return Err("Invalid outro zoom kick source or setting")}
 validate(&setting.keyframes)?;
 if (setting.keyframes.is_empty()&&setting.gain==setting.reference_gain)||(!setting.keyframes.is_empty()&&setting.keyframes.iter().all(|k|k.value==setting.reference_gain)){return Ok(())}
 let mut ratios=Vec::with_capacity(trace.zoom_frames.len());
 for (offset,source) in trace.zoom_frames.iter().enumerate(){
  let t=(trace.zoom_first_frame+offset) as f64/fps;
  let attack=source.kick_attack*(1.0-smooth((t-552.25)/12.0));
  let numerator=1.0+sample(&setting.keyframes,setting.interpolation,setting.gain,t)*attack;let denominator=1.0+setting.reference_gain*attack;
  if !attack.is_finite()||!source.transition_blend.is_finite()||numerator<=0.0||denominator<=0.0{return Err("Kick gain makes the geometric zoom nonpositive")}
  let ratio=(numerator/denominator).powf(source.transition_blend);
  if !ratio.is_finite()||!(frames[trace.zoom_first_frame+offset][4]*ratio).is_finite(){return Err("Kick gain makes zoom nonfinite")}
  ratios.push(ratio);
 }
 for (offset,ratio) in ratios.into_iter().enumerate(){frames[trace.zoom_first_frame+offset][4]*=ratio;}
 Ok(())
}
#[cfg(test)] mod tests {use super::*;
 #[test]fn preserves_default_and_rejects_invalid(){let mut frames=vec![[1.0;10];531*60+2];let trace=OutroZoomKickTrace{fps:60.0,zoom_first_frame:531*60,zoom_frames:vec![ZoomFrame{kick_attack:1.0,transition_blend:0.0},ZoomFrame{kick_attack:1.0,transition_blend:1.0}]};let before=frames.clone();apply_outro_zoom_kick(&mut frames,60.0,OutroZoomKick{gain:0.32,reference_gain:0.32,interpolation:Interpolation::Linear,keyframes:vec![]},&trace).unwrap();assert_eq!(frames,before);assert!(apply_outro_zoom_kick(&mut frames,60.0,OutroZoomKick{gain:-2.0,reference_gain:0.32,interpolation:Interpolation::Linear,keyframes:vec![]},&trace).is_err());assert_eq!(frames,before);}
}
