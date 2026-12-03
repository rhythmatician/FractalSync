//! Original bridge zoom target and its coupled Swing rotation gate.
//! Recorded studio source, live rehearsal only; frozen export unsupported.
use serde::Deserialize;
use crate::choreography_swing_rotation::{apply_swing_rotation_live_with_gate,SwingRotationSource};
use crate::choreography_live_roll::LiveRollSource;
#[derive(Debug,Deserialize)]
pub struct BridgeZoomSource{pub reference_sha256:String,pub fps:u32,pub first_frame:usize,pub end_frame_exclusive:usize,pub generator_timed_zoom:Vec<f64>,pub generator_transition_from:Vec<f64>,pub generator_transition_weight:Vec<f64>}
fn s5(x:f64)->f64{let u=x.clamp(0.,1.);u*u*u*(10.+u*(-15.+6.*u))}
/// Caller must bind all source hashes and reject competing zoom, rotation,
/// seed and live geometry edits. Incoming frames may include CycleBank zoom
/// adjustments only if their source clock and original joins are preserved.
pub fn apply_bridge_zoom_live(frames:&mut [[f64;10]],bridge:&BridgeZoomSource,swing:&SwingRotationSource,live:&LiveRollSource,reference_hash:&str,live_source_hash:&str,target:f64)->Result<(),String>{
 apply_bridge_zoom_impl(frames,bridge,swing,live,reference_hash,live_source_hash,target,true)
}
fn apply_bridge_zoom_impl(frames:&mut [[f64;10]],bridge:&BridgeZoomSource,swing:&SwingRotationSource,live:&LiveRollSource,reference_hash:&str,live_source_hash:&str,target:f64,enforce_floor:bool)->Result<(),String>{
 let n=bridge.generator_timed_zoom.len();if bridge.reference_sha256!=reference_hash||bridge.fps!=60||bridge.first_frame!=289*60||bridge.end_frame_exclusive!=22272||n!=bridge.end_frame_exclusive-bridge.first_frame||bridge.generator_transition_from.len()!=n||bridge.generator_transition_weight.len()!=n||swing.gate_zoom.len()!=swing.desired.len()||swing.gate_zoom.len()<72||frames.len()<531*60+1{return Err("Bridge zoom source or clock mismatch".into())}
 if !target.is_finite()||!(1.2..=1.5).contains(&target)||[&bridge.generator_timed_zoom,&bridge.generator_transition_from,&bridge.generator_transition_weight,&swing.gate_zoom].iter().any(|v|v.iter().any(|x|!x.is_finite())){return Err("Invalid bridge zoom target or source".into())}
 if target==1.35{return Ok(())}let diff=target-1.35;let mut pending=frames.to_vec();
 for j in 0..n{let i=bridge.first_frame+j;let t=i as f64/60.;let previous=bridge.generator_transition_from[j];let current=bridge.generator_timed_zoom[j];let weight=if t<297.{s5((t-289.)/0.05)}else{bridge.generator_transition_weight[j]};let next_previous=previous+if t<297.{0.}else{diff};let next_current=current+diff;if previous<=0.||current<=0.||next_previous<=0.||next_current<=0.{return Err("Bridge zoom generator target is nonpositive".into())}let old=previous*(current/previous).powf(weight);let new=next_previous*(next_current/next_previous).powf(weight);pending[i][4]+=new-old;if !pending[i][4].is_finite()||pending[i][4]<=0.{return Err("Invalid bridge zoom result".into())}}
 let start=1.4317048483120958_f64;let next=start+diff;if next<=0.{return Err("Invalid Swing spline start".into())}let shift=(next/start).ln();for i in 22272..22560{let u=(i as f64/60.-371.2)/4.8;pending[i][4]*=(shift*(1.-s5(u))).exp();if !pending[i][4].is_finite()||pending[i][4]<=0.{return Err("Invalid Swing spline zoom".into())}}
 let mut gate=swing.gate_zoom.clone();let first=gate[0];if first+diff<=0.{return Err("Invalid Swing gate source".into())}for (i,z) in gate.iter_mut().take(72).enumerate(){let weight=1.-s5(i as f64/60./1.1);*z*=((first+diff)/first).powf(weight);}
 apply_swing_rotation_live_with_gate(&mut pending,swing,live,reference_hash,live_source_hash,-1.1,Some((swing.initial_zoom+diff,&gate)))?;
 // Preserve any old below-floor frames, but reject new visible rotations below 2.5x.
 for i in 1..=531*60{let turns=(pending[i][9]-pending[i-1][9]).abs()>1e-10;let old_turns=(frames[i][9]-frames[i-1][9]).abs()>1e-10;if enforce_floor&&turns&&pending[i][4]<2.5&&(frames[i][4]>=2.5||!old_turns){return Err(format!("Bridge zoom would introduce rotation below 2.5x at {i}, zoom {}, original {}, old_turns {old_turns}",pending[i][4],frames[i][4]))}}
 frames.copy_from_slice(&pending);Ok(())
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn recorded_counterfactual_and_default(){let b:BridgeZoomSource=serde_json::from_str(include_str!("../../docs/research/lateralus/bridge-zoom-baseline.json")).unwrap();let s:SwingRotationSource=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-long-rotation-inputs.json")).unwrap();let l:LiveRollSource=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-live-roll-geometry.json")).unwrap();let score:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let frames:Vec<[f64;10]>=serde_json::from_value(score["frames"].clone()).unwrap();let mut a=frames.clone();apply_bridge_zoom_live(&mut a,&b,&s,&l,&b.reference_sha256,&l.source_sha256,1.35).unwrap();assert_eq!(a,frames);assert!(apply_bridge_zoom_live(&mut a,&b,&s,&l,&b.reference_sha256,&l.source_sha256,1.45).is_err());assert_eq!(a,frames);for(target,raw)in[(1.45,include_str!("../../docs/research/lateralus/bridge-zoom-full-probe.json")),(1.36,include_str!("../../docs/research/lateralus/bridge-zoom-full-small-probe.json"))]{a=frames.clone();if target==1.45{apply_bridge_zoom_impl(&mut a,&b,&s,&l,&b.reference_sha256,&l.source_sha256,target,false).unwrap()}else{apply_bridge_zoom_live(&mut a,&b,&s,&l,&b.reference_sha256,&l.source_sha256,target).unwrap()}let p:serde_json::Value=serde_json::from_str(raw).unwrap();let rows=p["deltas"].as_array().unwrap();let first=p["first_frame"].as_u64().unwrap() as usize;let mut max=0.0_f64;for(j,row)in rows.iter().enumerate(){let v=row.as_array().unwrap();for(k,c)in[2,3,4,9].iter().enumerate(){max=max.max((a[first+j][*c]-frames[first+j][*c]-v[k].as_f64().unwrap()).abs());}}assert!(max<1e-11,"target {target} counterfactual max {max}");}}
}
