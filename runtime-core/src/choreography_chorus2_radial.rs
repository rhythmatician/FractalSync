//! Ordered Chorus 2 radial/cyan replay with the original outgoing handoff.
use num_complex::Complex64 as C;
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chorus2Radial{pub scale:f64,pub reference_scale:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)]pub struct Source{pub fps:f64,pub first_frame:usize,pub exit_first_frame:usize,pub end_frame_exclusive:usize,pub samples:Vec<Sample>}
#[derive(Debug,Deserialize)]pub struct Sample{pub low:f64,pub low_smoothed:f64}
fn smooth(v:f64)->f64{let x=v.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn radial(t:f64,low:f64,scale:f64)->C{
 let age=t-231.02;let m=C::from_polar(1.0,2.81+0.14*(age*0.22).sin());let normal=(m-m*m)/2.0;let shore=normal/normal.norm()*(0.105*low*scale);
 let direction=C::from_polar(1.0,2.82+0.105*(age*0.22).sin()+0.012*(age*1.55).sin());let base=1.034*direction;let extra=0.012*(low/1.5).clamp(0.0,1.0)*scale*direction;let exterior=extra/2.0-((base+extra)*(base+extra)-base*base)/4.0;
 let lean=smooth((age-0.47)/0.33);((1.0-lean)*shore+lean*exterior)*smooth(age/0.7)
}
fn cyan(t:f64,low:f64,smoothed:f64,scale:f64)->C{
 let age=t-231.02;let m=C::from_polar(1.0,2.81+0.14*(age*0.22).sin());let normal=(m-m*m)/2.0;
 let shore=m/2.0-m*m/4.0+normal/normal.norm()*(0.105*(smoothed*scale-0.60)+0.012*(age*1.55).sin());
 let disc=C::new(1.0,0.0)-4.0*shore;if disc.im==0.0&&disc.re<=0.0{return C::new(0.0,0.0)}
 let multiplier=C::new(1.0,0.0)-disc.sqrt();if multiplier.norm()<=1.0{return C::new(0.0,0.0)}
 let rate=-2.0/(multiplier*(1.0-multiplier));rate.conj()/rate.norm()*(0.034*(low-0.55))*smooth(age/0.7)*(1.0-smooth((age-0.47)/0.33))
}
fn exit(t:f64,low:f64,scale:f64)->C{
 let age:f64=247.93-1e-7-231.02;let direction=C::from_polar(1.0,2.82+0.105*(age*0.22).sin()+0.012*(age*1.55).sin());let base=1.034*direction;let extra=0.012*(low/1.5).clamp(0.0,1.0)*scale*direction;
 (extra/2.0-((base+extra)*(base+extra)-base*base)/4.0)*(1.0-smooth((t-247.93)/0.7))
}
pub fn apply_chorus2_radial(frames:&mut [[f64;10]],fps:f64,g:Chorus2Radial,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||s.fps!=fps||s.first_frame!=13862||s.exit_first_frame!=14876||s.end_frame_exclusive!=14918||s.samples.len()!=1056||frames.len()<s.end_frame_exclusive||g.reference_scale!=1.0||!g.scale.is_finite(){return Err("Invalid Chorus 2 radial source or scale")}
 validate(&g.keyframes)?;
 if (g.keyframes.is_empty()&&g.scale==1.0)||(!g.keyframes.is_empty()&&g.keyframes.iter().all(|k|k.value==1.0)){return Ok(())}
 let frozen=s.samples[s.exit_first_frame-s.first_frame].low_smoothed;let mut deltas=Vec::with_capacity(s.samples.len());
 for (i,row) in s.samples.iter().enumerate(){let frame=s.first_frame+i;let t=frame as f64/fps;let source_time=if frame<s.exit_first_frame{t}else{247.93-1e-7};let scale=sample(&g.keyframes,g.interpolation,g.scale,source_time);let diff=if frame<s.exit_first_frame{radial(t,row.low_smoothed,scale)-radial(t,row.low_smoothed,1.0)+cyan(t,row.low,row.low_smoothed,scale)-cyan(t,row.low,row.low_smoothed,1.0)}else{exit(t,frozen,scale)-exit(t,frozen,1.0)};if !(frames[frame][0]+diff.re).is_finite()||!(frames[frame][1]+diff.im).is_finite(){return Err("Chorus 2 radial edit is not finite")};deltas.push(diff)}
 for (i,d) in deltas.into_iter().enumerate(){frames[s.first_frame+i][0]+=d.re;frames[s.first_frame+i][1]+=d.im;}Ok(())
}
