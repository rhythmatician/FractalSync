//! Studio held-chord low/mid palette phase response and entrance blend.
use serde::Deserialize;
use crate::choreography_pinch_phase_mid::Source;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutroPhaseGains{pub low:f64,pub mid:f64,pub reference_low:f64,pub reference_mid:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub low_keyframes:Vec<Keyframe>,#[serde(default)]pub mid_keyframes:Vec<Keyframe>}
fn smooth(v:f64)->f64{let x=v.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
pub fn apply_outro_phase_gains(frames:&mut [[f64;10]],fps:f64,g:OutroPhaseGains,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||s.fps!=fps||s.first_frame!=31023||s.low_mid.len()!=2833||s.first_frame+s.low_mid.len()!=frames.len()||g.reference_low!=0.18||g.reference_mid!=0.36||!g.low.is_finite()||!g.mid.is_finite(){return Err("Invalid outro phase source or gains")}
 validate(&g.low_keyframes)?;validate(&g.mid_keyframes)?;
 let low_unchanged=if g.low_keyframes.is_empty(){g.low==g.reference_low}else{g.low_keyframes.iter().all(|k|k.value==g.reference_low)};
 let mid_unchanged=if g.mid_keyframes.is_empty(){g.mid==g.reference_mid}else{g.mid_keyframes.iter().all(|k|k.value==g.reference_mid)};
 if low_unchanged&&mid_unchanged{return Ok(())}
 let mut deltas=Vec::with_capacity(s.low_mid.len());for (i,input) in s.low_mid.iter().enumerate(){let t=(s.first_frame+i) as f64/fps;let low=sample(&g.low_keyframes,g.interpolation,g.low,t);let mid=sample(&g.mid_keyframes,g.interpolation,g.mid,t);let d=((low-g.reference_low)*input[0]+(mid-g.reference_mid)*input[1])*smooth((t-531.0)/0.7);if !(frames[s.first_frame+i][5]+d).is_finite(){return Err("Outro phase gain makes phase nonfinite")}deltas.push(d)}
 for (i,d) in deltas.into_iter().enumerate(){frames[s.first_frame+i][5]+=d}Ok(())
}
