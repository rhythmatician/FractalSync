//! Source-bound discrete stored-palette choices on the song clock.
//! Browser verse color transfers and palette phase/width are separate.
use serde::{Deserialize,Serialize};
use std::collections::HashSet;

#[derive(Clone,Debug,PartialEq,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct PaletteKey {pub id:String,pub time:f64,pub value:u8}
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(untagged)]
pub enum PaletteChoice {Constant(PaletteConstant),Steps(PaletteSteps)}
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct PaletteConstant {pub constant:u8}
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct PaletteSteps {pub keyframes:Vec<PaletteKey>,pub reference_keyframes:Vec<PaletteKey>}
fn valid(keys:&[PaletteKey],duration:f64)->bool {
 let mut ids=HashSet::new();!keys.is_empty()&&keys[0].time==0.0&&keys.iter().enumerate().all(|(i,k)|
   !k.id.trim().is_empty()&&ids.insert(&k.id)&&k.value<=4&&k.time.is_finite()&&k.time>=0.0&&k.time<duration&&(i==0||keys[i-1].time<k.time))
}
fn sample(keys:&[PaletteKey],time:f64)->u8 {let r=keys.partition_point(|k|k.time<=time);keys[r.saturating_sub(1)].value}
/// Apply an explicit constant or step sequence. The caller verifies the
/// recorded source hash and, for steps, the reference nodes against evidence.
pub fn apply_palette_choice(frames:&mut [[f64;10]],fps:f64,choice:&PaletteChoice)->Result<(),&'static str>{
 if !fps.is_finite()||fps<=0.0||frames.is_empty(){return Err("Invalid palette choice clock")}
 let duration=frames.len() as f64/fps;
 match choice {
  PaletteChoice::Constant(c)=>{if c.constant>4{return Err("Palette choice must be one of modes 0 through 4")}
    for frame in frames{frame[8]=f64::from(c.constant)}},
  PaletteChoice::Steps(s)=>{
    if !valid(&s.keyframes,duration)||!valid(&s.reference_keyframes,duration){return Err("Palette steps need unique IDs, ordered song times and valid modes")}
    if s.keyframes==s.reference_keyframes{return Ok(())}
    for (i,frame) in frames.iter_mut().enumerate(){frame[8]=f64::from(sample(&s.keyframes,i as f64/fps))}
  }
 } Ok(())
}
#[cfg(test)] mod tests {
 use super::*;
 fn k(id:&str,time:f64,value:u8)->PaletteKey{PaletteKey{id:id.into(),time,value}}
 #[test]fn default_is_exact_and_edits_are_stepwise_across_cues(){
  let mut frames=vec![[0.5;10];8];let original=frames.clone();let reference=vec![k("a",0.,0),k("b",4.,1)];
  let mut steps=PaletteSteps{keyframes:reference.clone(),reference_keyframes:reference};
  apply_palette_choice(&mut frames,1.,&PaletteChoice::Steps(steps.clone())).unwrap();assert_eq!(frames,original);
  steps.keyframes[1].time=3.;steps.keyframes[1].value=4;apply_palette_choice(&mut frames,1.,&PaletteChoice::Steps(steps)).unwrap();
  assert_eq!(frames[2][8],0.);assert_eq!(frames[3][8],4.);assert_eq!(frames[7][8],4.);assert_eq!(frames[3][7],original[3][7]);
 }
 #[test]fn constants_and_invalid_choices_are_atomic(){
  let mut frames=vec![[0.5;10];8];let original=frames.clone();
  assert!(apply_palette_choice(&mut frames,1.,&PaletteChoice::Constant(PaletteConstant{constant:5})).is_err());assert_eq!(frames,original);
  apply_palette_choice(&mut frames,1.,&PaletteChoice::Constant(PaletteConstant{constant:2})).unwrap();assert!(frames.iter().all(|f|f[8]==2.));
 }
}
