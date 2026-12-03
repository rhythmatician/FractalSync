//! Recorded bridge phase-anchor gain, including Swing and Human fill release.
//! Source is a future studio mid-band sample, not a causal live signal.
use serde::{Deserialize,Serialize};
#[derive(Debug,Deserialize)]
pub struct BridgePhaseAnchorSource{pub reference_sha256:String,pub fps:u32,pub first_frame:usize,pub end_frame_exclusive:usize,pub mid_at_300:f64,pub reference_gain:f64,pub reference_fill_unwrapped_offset:f64,pub freeze:Vec<f64>}
#[derive(Clone,Copy,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct BridgePhaseAnchorGain{pub gain:f64,pub reference_gain:f64}
fn ease(x:f64)->f64{let u=x.clamp(0.,1.);u.powi(4)*(35.+u*(-84.+u*(70.-20.*u)))}
/// Caller must bind original source bytes and reject overlapping phase changes.
/// Offline insert/export remains separate from this recorded live-score seam.
pub fn apply_bridge_phase_anchor(frames:&mut [[f64;10]],source:&BridgePhaseAnchorSource,reference_hash:&str,plan:BridgePhaseAnchorGain)->Result<(),String>{
 if source.reference_sha256!=reference_hash||source.fps!=60||source.first_frame!=289*60||source.end_frame_exclusive!=24318||source.freeze.len()!=83*60||frames.len()<source.end_frame_exclusive||source.reference_gain!=0.05||plan.reference_gain!=0.05{return Err("Bridge phase anchor source mismatch".into())}
 if !plan.gain.is_finite()||!(0.0..=1.5).contains(&plan.gain)||!source.mid_at_300.is_finite()||!source.reference_fill_unwrapped_offset.is_finite()||source.freeze.iter().any(|x|!x.is_finite()){return Err("Invalid bridge anchor gain or source".into())}
 let shift=(plan.gain-plan.reference_gain)*source.mid_at_300;let x=source.reference_fill_unwrapped_offset+shift;let frac=x-x.floor();if (frac-0.5).abs()<1e-12||x.round()!=source.reference_fill_unwrapped_offset.round(){return Err("Human fill phase branch changed or ambiguous".into())}
 if plan.gain==plan.reference_gain{return Ok(())}
 let mut pending=Vec::with_capacity(source.end_frame_exclusive-source.first_frame);
 for i in source.first_frame..source.end_frame_exclusive{let weight=if i<372*60{source.freeze[i-source.first_frame]}else if i<24057{1.}else{1.-ease((i as f64/60.-400.95)/1.25)};let v=frames[i][5]+shift*weight;if !v.is_finite(){return Err("Invalid bridge phase output".into())}pending.push(v)}
 for(i,v)in(source.first_frame..source.end_frame_exclusive).zip(pending){frames[i][5]=v}Ok(())
}
#[cfg(test)]mod tests{
 use super::*;
 fn source()->BridgePhaseAnchorSource{serde_json::from_str(include_str!("../../docs/research/lateralus/bridge-phase-anchor-inputs.json")).unwrap()}
 #[test]fn original_phase_commands_match_two_counterfactuals(){let s=source();let p:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/bridge-phase-anchor-probe.json")).unwrap();for(j,gain)in[0.,0.1].iter().enumerate(){let mut frames=vec![[0.;10];33856];apply_bridge_phase_anchor(&mut frames,&s,&s.reference_sha256,BridgePhaseAnchorGain{gain:*gain,reference_gain:0.05}).unwrap();let expected=p["deltas"][j].as_array().unwrap();let mut max=0.0_f64;for(i,row)in expected.iter().enumerate(){max=max.max((frames[s.first_frame+i][5]-row.as_f64().unwrap()).abs());}assert!(max<1e-12,"max error {max}");}}
 #[test]fn default_and_bad_source_are_atomic(){let s=source();let mut frames=vec![[1.;10];33856];let original=frames.clone();apply_bridge_phase_anchor(&mut frames,&s,&s.reference_sha256,BridgePhaseAnchorGain{gain:0.05,reference_gain:0.05}).unwrap();assert_eq!(frames,original);assert!(apply_bridge_phase_anchor(&mut frames,&s,"bad",BridgePhaseAnchorGain{gain:0.1,reference_gain:0.05}).is_err());assert_eq!(frames,original);}
}
