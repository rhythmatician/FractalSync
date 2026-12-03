//! Source-bound pinch high-band magenta contribution and outgoing handoff.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinchSeedHigh{pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)]pub struct Source{pub sample_rate_hz:f64,pub start_seconds:f64,pub signals:Vec<Signal>}
#[derive(Debug,Deserialize)]pub struct Signal{pub id:String,pub values:Vec<f64>}
pub fn apply_pinch_seed_high(frames:&mut [[f64;10]],fps:f64,g:PinchSeedHigh,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||s.sample_rate_hz!=fps||s.start_seconds!=517.05||g.reference_gain!=0.003||!g.gain.is_finite(){return Err("Invalid pinch high-band source or gain")}
 let first=31023;let end=31902;let find=|id:&str|s.signals.iter().find(|x|x.id==id).map(|x|x.values.as_slice()).ok_or("Missing pinch high-band seed term");let re=find("high_re")?;let im=find("high_im")?;
 if re.len()+first!=frames.len()||im.len()!=re.len()||end>frames.len(){return Err("Pinch high-band seed trace has wrong length")}
 validate(&g.keyframes)?;
 if (g.keyframes.is_empty()&&g.gain==g.reference_gain)||(!g.keyframes.is_empty()&&g.keyframes.iter().all(|k|k.value==g.reference_gain)){return Ok(())}
 let scales:Vec<f64>=(first..end).map(|i|sample(&g.keyframes,g.interpolation,g.gain,i as f64/fps)/g.reference_gain-1.0).collect();
 for i in first..end{let j=i-first;if !(frames[i][0]+scales[j]*re[j]).is_finite()||!(frames[i][1]+scales[j]*im[j]).is_finite(){return Err("Pinch high-band gain makes seed nonfinite")}}
 for i in first..end{let j=i-first;frames[i][0]+=scales[j]*re[j];frames[i][1]+=scales[j]*im[j]}Ok(())
}
