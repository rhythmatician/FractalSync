//! Source-backed, performance-timed finale palette-phase sweep.
//! The integrated phase change carries through the rest of the song.
use serde::{Deserialize,Serialize};
#[derive(Clone,Copy,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct FinalePhaseSweep {pub cycles:f64,pub reference_cycles:f64}
fn ease(u:f64)->f64 {let x=u.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}
/// Add the edited-minus-recorded sweep to unwrapped phase. This uses the
/// historical fixed studio interval and is not a causal live tracker.
pub fn apply_finale_phase_sweep(frames:&mut [[f64;10]],fps:f64,sweep:FinalePhaseSweep)->Result<(),&'static str>{
 if fps!=60.0||frames.len()<=517*60||!sweep.cycles.is_finite()||sweep.reference_cycles!=1.0{return Err("Invalid finale phase sweep or studio clock")}
 let delta=sweep.cycles-sweep.reference_cycles;if delta==0.0{return Ok(())}
 let first=443*60;let end=517*60;let mut area=vec![0.0;end-first+1];
 let rate=|i:usize|{let t=i as f64/fps;ease((t-443.0)/2.0)*(1.0-ease((t-514.0)/3.0))};
 let mut prior=rate(first);for i in first+1..=end {let next=rate(i);area[i-first]=area[i-first-1]+(prior+next)/(2.0*fps);prior=next}
 let total=area[end-first];if !total.is_finite()||total<=0.0{return Err("Invalid finale sweep normalization")}
 let values:Vec<_>=(first..frames.len()).map(|i|{let w=if i<=end{area[i-first]/total}else{1.0};frames[i][5]+delta*w}).collect();
 if values.iter().any(|v|!v.is_finite()){return Err("Finale phase sweep exceeds numeric range")}
 for (frame,value) in frames[first..].iter_mut().zip(values){frame[5]=value}Ok(())
}
#[cfg(test)] mod tests {
 use super::*;
 #[test]fn sweep_is_neutral_by_default_and_carries_edits(){
  let mut frames=vec![[0.5;10];34000];let original=frames.clone();let mut c=FinalePhaseSweep{cycles:1.,reference_cycles:1.};
  apply_finale_phase_sweep(&mut frames,60.,c).unwrap();assert_eq!(frames,original);
  c.cycles=1.5;apply_finale_phase_sweep(&mut frames,60.,c).unwrap();assert_eq!(frames[443*60-1],original[443*60-1]);assert_eq!(frames[443*60],original[443*60]);
  assert!((frames[517*60][5]-1.0).abs()<1e-12);assert!((frames[33999][5]-1.0).abs()<1e-12);assert_eq!(frames[517*60][7],original[517*60][7]);
 }
}
