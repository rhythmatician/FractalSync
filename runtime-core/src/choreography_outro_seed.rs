//! Source-bound held-chord seed responses, including the original entry blend.
use serde::Deserialize;
#[derive(Clone,Copy,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutroSeedGains{pub cyan:f64,pub magenta:f64,pub reference_cyan:f64,pub reference_magenta:f64}
#[derive(Debug,Deserialize)] pub struct Source{pub sample_rate_hz:f64,pub start_seconds:f64,pub signals:Vec<Signal>}
#[derive(Debug,Deserialize)] pub struct Signal{pub id:String,pub values:Vec<f64>}
pub fn apply_outro_seed(frames:&mut [[f64;10]],fps:f64,g:OutroSeedGains,source:&Source)->Result<(), &'static str>{
 if fps!=60.0||source.sample_rate_hz!=fps||source.start_seconds!=517.05||g.reference_cyan!=0.013||g.reference_magenta!=0.008||!g.cyan.is_finite()||!g.magenta.is_finite(){return Err("Invalid held-chord seed source or gain")}
 let first=(source.start_seconds*fps).round() as usize;
 let find=|id:&str|source.signals.iter().find(|s|s.id==id).map(|s|s.values.as_slice()).ok_or("Missing held-chord seed term");
 let cr=find("cyan_re")?;let ci=find("cyan_im")?;let mr=find("magenta_re")?;let mi=find("magenta_im")?;
 if [cr,ci,mr,mi].iter().any(|v|v.len()+first!=frames.len()){return Err("Held-chord seed trace has wrong length")}
 if g.cyan==g.reference_cyan&&g.magenta==g.reference_magenta{return Ok(())}
 let a=g.cyan/g.reference_cyan-1.0;let b=g.magenta/g.reference_magenta-1.0;
 for i in 531*60..frames.len(){let j=i-first; if !(frames[i][0]+a*cr[j]+b*mr[j]).is_finite()||!(frames[i][1]+a*ci[j]+b*mi[j]).is_finite(){return Err("Held-chord seed edit is not finite")}}
 for i in 531*60..frames.len(){let j=i-first;frames[i][0]+=a*cr[j]+b*mr[j];frames[i][1]+=a*ci[j]+b*mi[j];}
 Ok(())
}
