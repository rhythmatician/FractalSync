//! Song-wide source saturation baseline, including later historical edits.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
const CUES:[f64;24]=[0.,73.76666666666667,98.85,124.04,152.66,168.97,178.68,203.55,231.02,247.93,271.71,289.,297.,305.,322.,20327.0/60.0,372.,399.,399.78333333333336,405.3,439.,499.68,517.05,531.];
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SaturationBase { pub value:f64, pub reference_value:f64, #[serde(default)]pub interpolation:Interpolation, #[serde(default)]pub keyframes:Vec<Keyframe> }
fn quintic(x:f64)->f64 {let x=x.clamp(0.,1.);x*x*x*(10.+x*(-15.+6.*x))}
fn septic(x:f64)->f64 {let x=x.clamp(0.,1.);x.powi(4)*(35.+x*(-84.+x*(70.-20.*x)))}
fn value(section:usize,base:f64)->f64 {match section {5|10=>1.,11..=15=>0.83,_=>base}}
fn generator<F:Fn(f64)->f64>(t:f64,base:&F)->f64 {let section=CUES.partition_point(|x|*x<=t).saturating_sub(1);let current=value(section,base(t));if section<2{return current}let duration=if [11,17,18].contains(&section){0.05}else if [16,21].contains(&section){1.1}else{0.7};let previous=value(section-1,base(CUES[section]-1e-7));previous+(current-previous)*quintic((t-CUES[section])/duration)}
fn historical<F:Fn(f64)->f64>(t:f64,base:&F)->f64 {let mut result=generator(t,base);if (166.2..170.8).contains(&t){let clock=(t-septic((t-166.2)/4.6))*60.;let lo=clock.floor();let f=clock-lo;result=generator(lo/60.,base)*(1.-f)+generator((lo+1.)/60.,base)*f}if (396. ..405.3).contains(&t){result=if t<400.95{base(t)*(1.-septic((t-397.2)/3.75))}else{base(t)*septic((t-400.95)/0.55)}}result}
/// Caller binds the approved score, and guards conflicting saturation edits.
pub fn apply_saturation_base(frames:&mut [[f64;10]],fps:f64,c:SaturationBase)->Result<(),&'static str>{
 if fps!=60.||frames.len()!=33856||c.reference_value!=0.78||!c.value.is_finite()||!(0.6..=0.9).contains(&c.value)||c.keyframes.iter().any(|k|!k.value.is_finite()||!(0.6..=0.9).contains(&k.value)){return Err("Invalid saturation baseline")}
 validate(&c.keyframes)?;if (c.keyframes.is_empty()&&c.value==c.reference_value)||(!c.keyframes.is_empty()&&c.keyframes.iter().all(|k|k.value==c.reference_value)){return Ok(())}
 let base=|t:f64|sample(&c.keyframes,c.interpolation,c.value,t);let reference=|_:f64|c.reference_value;
 let mut values=Vec::with_capacity(frames.len());for i in 0..frames.len(){let t=i as f64/fps;let v=frames[i][6]+historical(t,&base)-historical(t,&reference);if !v.is_finite()||!(0.0..=1.0).contains(&v){return Err("Saturation baseline produces an out-of-range value")};values.push(v)}for (frame,v) in frames.iter_mut().zip(values){frame[6]=v}Ok(())
}
#[cfg(test)]mod tests{use super::*;use serde_json::Value;
#[test]fn replay_and_baseline(){let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();for(i,f)in original.iter().enumerate(){assert!((historical(i as f64/60.,&|_|0.78)-f[6]).abs()<2e-12,"frame {i}")};let mut out=original.clone();let mut c=SaturationBase{value:0.78,reference_value:0.78,interpolation:Interpolation::Linear,keyframes:vec![]};apply_saturation_base(&mut out,60.,c.clone()).unwrap();assert_eq!(out,original);c.value=0.6;apply_saturation_base(&mut out,60.,c).unwrap();assert!((out[0][6]-0.6).abs()<1e-14);assert_eq!(out[175*60][6],original[175*60][6]);assert!(out[399*60][6]<original[399*60][6]);for (a,b)in out.iter().zip(&original){for j in [0,1,2,3,4,5,7,8,9]{assert_eq!(a[j],b[j])}}}
#[test]fn varying_source_clock_matches_generator(){let p:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/saturation-varying-probe.json")).unwrap();let values=p["values"].as_array().unwrap();assert_eq!(values.len(),33856);for(i,v)in values.iter().enumerate(){let t=i as f64/60.;let expected=generator(t,&|x|0.75+0.1*(0.2*x).sin());assert!((expected-v.as_f64().unwrap()).abs()<2e-12,"frame {i}")}}
}
