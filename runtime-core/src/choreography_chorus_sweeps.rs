//! Original three cumulative chorus phase sweeps on the studio clock.
use serde::Deserialize;

#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChorusSweeps {pub cycles:[f64;3],pub reference_cycles:[f64;3]}

const WINDOWS:[(f64,f64);3]=[(4426.0/60.0,98.85),(152.66,169.97),(231.02,247.93)];
fn ease(x:f64)->f64 {let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}

/// The authored offsets carry through all later live-score frames. Callers
/// bind the score identity and must not silently apply this to a frozen clip.
pub fn apply_chorus_sweeps(frames:&mut [[f64;10]],fps:f64,control:&ChorusSweeps)->Result<(), &'static str>{
    if fps!=60.0 || frames.len()!=33856 || control.reference_cycles!=[2.5;3] || control.cycles.iter().any(|x|!x.is_finite()){return Err("Invalid chorus sweep source or clock")}
    let updates:Vec<_>=(0..frames.len()).map(|i|{let t=i as f64/fps;let delta=(0..3).map(|j|(control.cycles[j]-2.5)*ease((t-WINDOWS[j].0)/(WINDOWS[j].1-WINDOWS[j].0))).sum::<f64>();if delta==0.0 {frames[i][5]} else {frames[i][5]+delta}}).collect();
    if updates.iter().any(|v|!v.is_finite()){return Err("Chorus phase sweep exceeds numeric range")}
    for (frame,value) in frames.iter_mut().zip(updates){frame[5]=value} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use serde_json::Value;
    #[test] fn original_sweeps_reproduce_source_and_carry_changes() {
        let src:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/early-phase-components.json")).unwrap();
        let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();
        let generator=src["generator_phase"].as_array().unwrap();let correction=src["prior_correction"].as_array().unwrap();let frames=score["frames"].as_array().unwrap();
        for i in 0..generator.len(){let t=i as f64/60.0;let offsets=WINDOWS.iter().map(|(start,end)|2.5*ease((t-start)/(end-start))).sum::<f64>();let value=generator[i].as_f64().unwrap()+correction[i].as_f64().unwrap()+offsets;assert!((value-frames[i][5].as_f64().unwrap()).abs()<1e-12,"frame {i}")}
        let original=vec![[1.0;10];33856];let mut out=original.clone();let mut c=ChorusSweeps{cycles:[2.5;3],reference_cycles:[2.5;3]};apply_chorus_sweeps(&mut out,60.0,&c).unwrap();assert_eq!(out,original);
        c.cycles=[2.87,2.5,2.5];apply_chorus_sweeps(&mut out,60.0,&c).unwrap();assert_eq!(out[4425],original[4425]);assert!((out[400*60][5]-1.37).abs()<1e-12);assert_eq!(out[400*60][0..5],original[400*60][0..5]);
        let saved=out.clone();c.reference_cycles[0]=0.0;assert!(apply_chorus_sweeps(&mut out,60.0,&c).is_err());assert_eq!(out,saved);
    }
    #[test] fn carries_compose_with_human_and_finale_automation() {
        use crate::choreography_finale_phase_sweep::{apply_finale_phase_sweep,FinalePhaseSweep};
        use crate::choreography_human_phase::{apply_human_phase,HumanPhase,PhaseNode};
        let reference=vec![PhaseNode{time:396.0,value:12.394799727691964},PhaseNode{time:399.0,value:12.694799727691965}];
        let mut edited=reference.clone();edited[0].value+=0.1;edited[1].value-=0.1;
        let human=HumanPhase{keyframes:edited,reference_keyframes:reference,bernstein_coefficients:[12.394799727691964,12.469799727691964,12.544799727691965,12.619799727691964,12.694799727691965,12.694799727691965,12.694799727691965,12.694799727691965,12.694799727691965],handoff_seconds:1.0};
        let chorus=ChorusSweeps{cycles:[2.87,2.5,2.5],reference_cycles:[2.5;3]};let finale=FinalePhaseSweep{cycles:1.4,reference_cycles:1.0};
        let base=vec![[1.0;10];33856];let mut all=base.clone();let mut pieces=vec![base.clone();3];
        apply_chorus_sweeps(&mut all,60.0,&chorus).unwrap();apply_human_phase(&mut all,60.0,&human).unwrap();apply_finale_phase_sweep(&mut all,60.0,finale).unwrap();
        apply_chorus_sweeps(&mut pieces[0],60.0,&chorus).unwrap();apply_human_phase(&mut pieces[1],60.0,&human).unwrap();apply_finale_phase_sweep(&mut pieces[2],60.0,finale).unwrap();
        for i in 0..base.len(){let expected=1.0+pieces.iter().map(|part|part[i][5]-1.0).sum::<f64>();assert!((all[i][5]-expected).abs()<1e-12,"frame {i}")}
    }
}
