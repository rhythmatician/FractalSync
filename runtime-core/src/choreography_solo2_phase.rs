//! Studio-bound Solo 2 phase target; response carries through subsequent scenes.
use serde::Deserialize;

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Solo2PhaseCycles { pub cycles:f64, pub reference_cycles:f64 }

pub fn apply_solo2_phase(frames:&mut [[f64;10]],fps:f64,setting:Solo2PhaseCycles,response:&[f64])->Result<(), &'static str>{
 const FIRST:usize=24318;
 if fps!=60.0 || frames.len()<FIRST+2263 || response.len()!=2263 || setting.reference_cycles!=10.0 || !setting.cycles.is_finite() || response.iter().any(|x|!x.is_finite()) {return Err("Invalid Solo 2 phase source or setting")}
 let delta=setting.cycles-setting.reference_cycles;
 if delta==0.0{return Ok(())}
 for (i,frame) in frames.iter().enumerate().skip(FIRST){
  let amount=if i-FIRST<response.len(){response[i-FIRST]}else{1.0};
  if !(frame[5]+delta*amount).is_finite(){return Err("Solo 2 phase change is not finite")}
 }
 for (i,frame) in frames.iter_mut().enumerate().skip(FIRST){
  let amount=if i-FIRST<response.len(){response[i-FIRST]}else{1.0};
  frame[5]+=delta*amount;
 }
 Ok(())
}

#[cfg(test)]
mod tests {
 use super::*;
 #[test] fn neutral_and_carried(){
  let mut frames=vec![[0.5;10];34000];let before=frames.clone();let response=vec![1.0;2263];
  apply_solo2_phase(&mut frames,60.0,Solo2PhaseCycles{cycles:10.0,reference_cycles:10.0},&response).unwrap();assert_eq!(frames,before);
  apply_solo2_phase(&mut frames,60.0,Solo2PhaseCycles{cycles:11.0,reference_cycles:10.0},&response).unwrap();assert_eq!(frames[24317],before[24317]);assert_eq!(frames[33999][5],1.5);assert_eq!(frames[33999][4],0.5);
 }
}
