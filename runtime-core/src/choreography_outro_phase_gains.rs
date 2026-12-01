//! Studio held-chord low/mid palette phase response and entrance blend.
use serde::Deserialize;
use crate::choreography_pinch_phase_mid::Source;
#[derive(Clone,Copy,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutroPhaseGains{pub low:f64,pub mid:f64,pub reference_low:f64,pub reference_mid:f64}
fn smooth(v:f64)->f64{let x=v.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
pub fn apply_outro_phase_gains(frames:&mut [[f64;10]],fps:f64,g:OutroPhaseGains,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||s.fps!=fps||s.first_frame!=31023||s.low_mid.len()!=2833||s.first_frame+s.low_mid.len()!=frames.len()||g.reference_low!=0.18||g.reference_mid!=0.36||!g.low.is_finite()||!g.mid.is_finite(){return Err("Invalid outro phase source or gains")}
 if g.low==g.reference_low&&g.mid==g.reference_mid{return Ok(())}
 let mut deltas=Vec::with_capacity(s.low_mid.len());for (i,input) in s.low_mid.iter().enumerate(){let t=(s.first_frame+i) as f64/fps;let d=((g.low-g.reference_low)*input[0]+(g.mid-g.reference_mid)*input[1])*smooth((t-531.0)/0.7);if !(frames[s.first_frame+i][5]+d).is_finite(){return Err("Outro phase gain makes phase nonfinite")}deltas.push(d)}
 for (i,d) in deltas.into_iter().enumerate(){frames[s.first_frame+i][5]+=d}Ok(())
}
