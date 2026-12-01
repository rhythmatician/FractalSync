//! Source-bound held-chord seed responses, including the original entry blend.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutroSeedGains{pub cyan:f64,pub magenta:f64,pub reference_cyan:f64,pub reference_magenta:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub cyan_keyframes:Vec<Keyframe>,#[serde(default)]pub magenta_keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)] pub struct Source{pub sample_rate_hz:f64,pub start_seconds:f64,pub signals:Vec<Signal>}
#[derive(Debug,Deserialize)] pub struct Signal{pub id:String,pub values:Vec<f64>}
pub fn apply_outro_seed(frames:&mut [[f64;10]],fps:f64,g:OutroSeedGains,source:&Source)->Result<(), &'static str>{
 if fps!=60.0||source.sample_rate_hz!=fps||source.start_seconds!=517.05||g.reference_cyan!=0.013||g.reference_magenta!=0.008||!g.cyan.is_finite()||!g.magenta.is_finite(){return Err("Invalid held-chord seed source or gain")}
 let first=(source.start_seconds*fps).round() as usize;
 let find=|id:&str|source.signals.iter().find(|s|s.id==id).map(|s|s.values.as_slice()).ok_or("Missing held-chord seed term");
 let cr=find("cyan_re")?;let ci=find("cyan_im")?;let mr=find("magenta_re")?;let mi=find("magenta_im")?;
 if [cr,ci,mr,mi].iter().any(|v|v.len()+first!=frames.len()){return Err("Held-chord seed trace has wrong length")}
 validate(&g.cyan_keyframes)?;validate(&g.magenta_keyframes)?;
 let cyan_unchanged=if g.cyan_keyframes.is_empty(){g.cyan==g.reference_cyan}else{g.cyan_keyframes.iter().all(|k|k.value==g.reference_cyan)};
 let magenta_unchanged=if g.magenta_keyframes.is_empty(){g.magenta==g.reference_magenta}else{g.magenta_keyframes.iter().all(|k|k.value==g.reference_magenta)};
 if cyan_unchanged&&magenta_unchanged{return Ok(())}
 let mut deltas=Vec::with_capacity(frames.len()-531*60);
 for i in 531*60..frames.len(){let j=i-first;let t=i as f64/fps;let a=sample(&g.cyan_keyframes,g.interpolation,g.cyan,t)/g.reference_cyan-1.0;let b=sample(&g.magenta_keyframes,g.interpolation,g.magenta,t)/g.reference_magenta-1.0;let delta=[a*cr[j]+b*mr[j],a*ci[j]+b*mi[j]];if !(frames[i][0]+delta[0]).is_finite()||!(frames[i][1]+delta[1]).is_finite(){return Err("Held-chord seed edit is not finite")}deltas.push(delta)}
 for (j,d) in deltas.iter().enumerate(){frames[531*60+j][0]+=d[0];frames[531*60+j][1]+=d[1];}
 Ok(())
}
